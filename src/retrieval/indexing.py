"""Indexing for Task 1 retrieval (extensible).

First implementation: dense retrieval. Each corpus chunk is embedded with a
local HuggingFace model and stored in LlamaIndex's SimpleVectorStore
(in-memory, persistable to disk). Each chunk becomes exactly one node whose
id is the corpus_id required by the submission — no re-chunking.

Extend by subclassing BaseIndexer (e.g. BM25Indexer, HybridIndexer) and
adding it to a similar registry.

Usage:
    from src.retrieval.indexing import DenseIndexer
    indexer = DenseIndexer()
    indexer.build(corpus_documents, persist_dir="indexes/finqabench")
    hits = indexer.retrieve(query, top_k=100)  # -> [(corpus_id, score), ...]
"""


import json
import os
from pathlib import Path

from dotenv import load_dotenv
from llama_index.core import StorageContext, VectorStoreIndex, load_index_from_storage
from llama_index.core.schema import Document, TextNode
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from src.retrieval.cleaning import TextCleaner, get_cleaner

try:
    from rank_bm25 import BM25Okapi
except ImportError:  # pragma: no cover - rank_bm25 is an optional dependency
    BM25Okapi = None

# .env is the config file for machine-specific paths (EMBEDDING_CACHE_DIR).
load_dotenv()
CACHE_FOLDER = os.environ.get("EMBEDDING_CACHE_DIR") or str(
    Path(__file__).resolve().parents[2] / "embedding"
)

class BaseIndexer:
    """Build a retriever over a corpus and (optionally) persist/load it.

    Subclasses implement build(), load(), and retrieve(). The `cleaner`
    decides how chunk text is normalized before embedding/indexing.
    """

    name = "base"

    def __init__(self, cleaner: TextCleaner | None = None) -> None:
        self.cleaner = cleaner or get_cleaner("trim")

    def build(self, documents: list[Document], persist_dir: str | Path | None = None) -> None:
        raise NotImplementedError

    def load(self, persist_dir: str | Path) -> None:
        raise NotImplementedError

    def retrieve(self, query: str, top_k: int = 100) -> list[tuple[str, float]]:
        """Return ranked (corpus_id, score) pairs for the query."""
        raise NotImplementedError


def resolve_device(device: str = "auto") -> str:
    """Map "auto" to the best available torch device: cuda -> mps -> cpu."""
    if device != "auto":
        return device
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


INDEX_META_FILE = "index_meta.json"
EMBEDDINGS_FILE = "embeddings.npy"
IDS_FILE = "ids.json"


def index_dir_for(
    dataset: str,
    indexer: str,
    model: str | None = None,
    max_length: int | None = None,
    cleaner: str = "trim",
    root: str | Path = "indexes",
) -> Path:
    """Model-aware index path, e.g. indexes/finqa__dense__bge-m3__L2048__trim.

    The model name MUST be in the path: otherwise two embedders share a folder
    and one silently loads the other's (differently-sized) vectors.
    """
    parts = [dataset, indexer]
    if model:
        parts.append(model.split("/")[-1])
    if max_length:
        parts.append(f"L{max_length}")
    parts.append(cleaner)
    return Path(root) / "__".join(parts)


class DenseIndexer(BaseIndexer):
    """Dense retrieval with HuggingFace embeddings + SimpleVectorStore.

    Args:
        model_name: HuggingFace model id (default BGE-base, per the roadmap).
        cleaner: text cleaning applied before embedding.
        query_instruction: optional BGE-style instruction prepended to
            queries at retrieval time (documents are NOT prefixed). For
            asymmetric retrieval BGE recommends
            "Represent this sentence for searching relevant passages: ".
            Default "" keeps the previous behaviour exactly.
        max_length: embedder window in tokens. None = the model's own limit
            (8192 for bge-m3 - pass 2048 explicitly to bound memory/time).
        embed_batch_size: texts per forward pass (large batches are NOT
            faster at 2048 tokens; tune per device).
        device: "auto" (cuda -> mps -> cpu) | "cuda" | "mps" | "cpu".
        fp16: load the model in float16 (needed for speed on a Colab T4).
        persist_format: "llama" (LlamaIndex JSON store, legacy default) or
            "npy" (embeddings.npy float16 + ids.json: ~10x smaller, quick to
            sync through Drive). `load()` auto-detects either.
    """

    name = "dense"

    def __init__(
        self,
        model_name: str = "BAAI/bge-base-en-v1.5",
        cleaner: TextCleaner | None = None,
        query_instruction: str = "",
        max_length: int | None = None,
        embed_batch_size: int = 10,
        device: str = "auto",
        fp16: bool = False,
        persist_format: str = "llama",
    ) -> None:
        super().__init__(cleaner)
        if persist_format not in ("llama", "npy"):
            raise ValueError(f"persist_format must be 'llama' or 'npy', got {persist_format!r}")
        self.model_name = model_name
        self.query_instruction = query_instruction
        self.persist_format = persist_format
        self.device = resolve_device(device)
        extra: dict = {}
        if fp16:
            import torch

            extra["model_kwargs"] = {"torch_dtype": torch.float16}
        self.embed_model = HuggingFaceEmbedding(
            model_name=model_name,
            normalize=True,
            cache_folder=CACHE_FOLDER,
            show_progress_bar=True,
            device=self.device,
            max_length=max_length,
            embed_batch_size=embed_batch_size,
            **extra,
        )
        # Effective window (None resolves to the model's own limit).
        self.max_length = self.embed_model.max_length
        self._index: VectorStoreIndex | None = None
        self._embeddings = None  # (n, d) float32, kept for export
        self._ids: list[str] = []

    # -- persistence metadata ------------------------------------------------
    def _meta(self, n_nodes: int, embed_dim: int) -> dict:
        from datetime import datetime, timezone

        return {
            "model_name": self.model_name,
            "max_length": self.max_length,
            "cleaner": self.cleaner.name,
            "embed_dim": embed_dim,
            "n_nodes": n_nodes,
            "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }

    def _check_meta(self, persist_dir: Path) -> None:
        """Fail loudly if the persisted index was built with other settings.

        A 768-d BGE-base index queried with 1024-d M3 vectors is a silent,
        catastrophic bug; a different max_length/cleaner silently changes
        what was embedded.
        """
        path = persist_dir / INDEX_META_FILE
        if not path.exists():
            return  # legacy index without metadata: cannot verify
        meta = json.loads(path.read_text())
        want = {
            "model_name": self.model_name,
            "max_length": self.max_length,
            "cleaner": self.cleaner.name,
        }
        bad = {k: (meta.get(k), v) for k, v in want.items() if meta.get(k) != v}
        if bad:
            raise ValueError(
                f"Index at {persist_dir} does not match this indexer "
                f"(persisted, requested): {bad}"
            )

    def _unique_nodes(self, documents: list[Document]) -> list[TextNode]:
        # One node per chunk, keyed by corpus_id. Duplicate ids (e.g. some
        # FinDER chunks) are collapsed to the first occurrence.
        nodes: list[TextNode] = []
        seen: set[str] = set()
        for doc in documents:
            if doc.id_ in seen:
                continue
            seen.add(doc.id_)
            nodes.append(
                TextNode(
                    id_=doc.id_,
                    text=self.cleaner.clean(doc.text),
                    metadata=doc.metadata,
                )
            )
        return nodes

    def build(self, documents: list[Document], persist_dir: str | Path | None = None) -> None:
        import numpy as np

        nodes = self._unique_nodes(documents)
        # Longest-first: LlamaIndex embeds in insertion order, so sorting by
        # length cuts padding waste (large at 2048 tokens) and surfaces an
        # OOM immediately. Retrieval is order-independent.
        nodes.sort(key=lambda n: len(n.text), reverse=True)
        self._index = VectorStoreIndex(
            nodes=nodes, embed_model=self.embed_model, show_progress=True
        )
        emb = self._index.vector_store.data.embedding_dict
        self._ids = [n.node_id for n in nodes]
        self._embeddings = np.asarray([emb[i] for i in self._ids], dtype=np.float32)
        if persist_dir is not None:
            self._persist(Path(persist_dir))

    def _persist(self, persist_dir: Path) -> None:
        persist_dir.mkdir(parents=True, exist_ok=True)
        if self.persist_format == "npy":
            self.export_embeddings(persist_dir)
        else:
            self._index.storage_context.persist(str(persist_dir))
        meta = self._meta(len(self._ids), int(self._embeddings.shape[1]))
        (persist_dir / INDEX_META_FILE).write_text(json.dumps(meta, indent=2))

    def export_embeddings(self, path: str | Path) -> None:
        """Write embeddings.npy (float16) + ids.json for use on another machine."""
        if self._embeddings is None:
            raise RuntimeError("Nothing to export: build() or load() an npy index first.")
        import numpy as np

        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        np.save(path / EMBEDDINGS_FILE, self._embeddings.astype(np.float16))
        (path / IDS_FILE).write_text(json.dumps(self._ids))

    def load_from_embeddings(self, path: str | Path, documents: list[Document]) -> None:
        """Rebuild the index from exported vectors without re-embedding.

        `documents` supplies node text/metadata; vectors are matched by id.
        """
        import numpy as np

        path = Path(path)
        self._check_meta(path)
        vectors = np.load(path / EMBEDDINGS_FILE).astype(np.float32)
        ids = json.loads((path / IDS_FILE).read_text())
        by_id = {n.node_id: n for n in self._unique_nodes(documents)}
        missing = [i for i in ids if i not in by_id]
        if missing:
            raise ValueError(
                f"{len(missing)} persisted ids not in the supplied corpus "
                f"(e.g. {missing[:3]}) - wrong dataset?"
            )
        nodes = []
        for cid, vec in zip(ids, vectors):
            node = by_id[cid]
            node.embedding = vec.tolist()
            nodes.append(node)
        # Nodes already carry embeddings, so LlamaIndex does not re-embed.
        self._index = VectorStoreIndex(nodes=nodes, embed_model=self.embed_model)
        self._embeddings, self._ids = vectors, ids

    def load(self, persist_dir: str | Path, documents: list[Document] | None = None) -> None:
        persist_dir = Path(persist_dir)
        if (persist_dir / EMBEDDINGS_FILE).exists():
            if documents is None:
                raise ValueError("Loading an npy index requires `documents` (node text).")
            self.load_from_embeddings(persist_dir, documents)
            return
        self._check_meta(persist_dir)
        storage_context = StorageContext.from_defaults(persist_dir=str(persist_dir))
        self._index = load_index_from_storage(storage_context, embed_model=self.embed_model)

    def retrieve(self, query: str, top_k: int = 100) -> list[tuple[str, float]]:
        if self._index is None:
            raise RuntimeError("Index not built or loaded. Call build() or load() first.")
        if self.query_instruction:
            # BGE asymmetric-retrieval convention: instruction on the QUERY
            # side only. Documents/corpus embeddings are never prefixed, and
            # cross-encoder rerankers take the raw query (no prefix).
            query = f"{self.query_instruction}{query}"
        retriever = self._index.as_retriever(similarity_top_k=top_k)
        results = retriever.retrieve(query)
        return [(r.node.node_id, float(r.score or 0.0)) for r in results]


class KeywordIndexer(BaseIndexer):
    """Sparse keyword retrieval with BM25 (rank_bm25).

    Complements dense retrieval: exact term matches (tickers, company names,
    numbers, table tokens) that embeddings often miss. Each corpus chunk is
    one BM25 document keyed by corpus_id — same contract as DenseIndexer.

    Tokenization is a simple lowercase alphanumeric split; the `cleaner`
    still normalizes text before tokenizing.

    Args:
        include_title: prepend `metadata["title"]` to each chunk's text before
            tokenizing. This fixes the asymmetry with DenseIndexer, which
            embeds title metadata via LlamaIndex's default node formatting.
            For FinDER the title carries the company ticker and section name
            (e.g. "CPNG Farfetch Acquisition"), so this is high-impact.

    Usage:
        indexer = KeywordIndexer(include_title=True)
        indexer.build(corpus_documents, persist_dir="indexes/finqabench_kw")
        hits = indexer.retrieve("apple revenue 2022", top_k=100)
    """

    name = "keyword"

    def __init__(
        self,
        cleaner: TextCleaner | None = None,
        include_title: bool = False,
    ) -> None:
        super().__init__(cleaner)
        self.include_title = include_title
        self._bm25: BM25Okapi | None = None
        self._ids: list[str] = []
        self._corpus_tokens: list[list[str]] = []

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        import re

        return re.findall(r"[a-z0-9]+", text.lower())

    def build(self, documents: list[Document], persist_dir: str | Path | None = None) -> None:
        if BM25Okapi is None:
            raise RuntimeError(
                "rank_bm25 is not installed. Run: uv add rank_bm25"
            )
        corpus: list[list[str]] = []
        seen: set[str] = set()
        for doc in documents:
            if doc.id_ in seen:
                continue
            seen.add(doc.id_)
            self._ids.append(doc.id_)
            text = self.cleaner.clean(doc.text)
            if self.include_title:
                title = self.cleaner.clean(doc.metadata.get("title", ""))
                if title:
                    text = f"{title}\n{text}"
            corpus.append(self._tokenize(text))
        self._corpus_tokens = corpus
        self._bm25 = BM25Okapi(corpus)
        if persist_dir is not None:
            self._persist(str(persist_dir))

    def _persist(self, persist_dir: str | Path) -> None:
        import json

        path = Path(persist_dir)
        path.mkdir(parents=True, exist_ok=True)
        state = {
            "ids": self._ids,
            # Tokenized corpus so BM25 can be rebuilt exactly without
            # re-reading the source JSONL.
            "corpus": self._corpus_tokens,
            "include_title": self.include_title,
        }
        (path / "keyword_index.json").write_text(json.dumps(state))

    def load(self, persist_dir: str | Path) -> None:
        if BM25Okapi is None:
            raise RuntimeError("rank_bm25 is not installed. Run: uv add rank_bm25")
        import json

        state = json.loads((Path(persist_dir) / "keyword_index.json").read_text())
        self._ids = state["ids"]
        self._corpus_tokens = state["corpus"]
        self.include_title = state.get("include_title", False)
        self._bm25 = BM25Okapi(self._corpus_tokens)

    def retrieve(self, query: str, top_k: int = 100) -> list[tuple[str, float]]:
        if self._bm25 is None:
            raise RuntimeError("Index not built or loaded. Call build() or load() first.")
        scores = self._bm25.get_scores(self._tokenize(query))
        ranked = sorted(range(len(self._ids)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [(self._ids[i], float(scores[i])) for i in ranked if scores[i] > 0]


SPLADE_MODEL = "opensearch-project/opensearch-neural-sparse-encoding-v2-distill"


def _to_csr(t):
    """torch sparse COO (n, vocab) -> scipy CSR on CPU."""
    from scipy.sparse import csr_matrix

    t = t.coalesce().cpu()
    rows, cols = t.indices().numpy()
    return csr_matrix((t.values().float().numpy(), (rows, cols)), shape=tuple(t.shape))


class SpladeIndexer(BaseIndexer):
    """Learned sparse retrieval (SPLADE-style) via sentence-transformers SparseEncoder.

    Same contract as KeywordIndexer(include_title=True): one entry per
    corpus_id, text = "title\\ntext". Score = dot product of the sparse
    query and document vectors (scipy CSR, brute force; no vector DB).
    shortcut: brute-force CSR dot product over the whole corpus, fine for ~14k
    chunks; move to an inverted index if a corpus gets into the millions.
    """

    name = "splade"

    def __init__(
        self,
        model_name: str = SPLADE_MODEL,
        cleaner: TextCleaner | None = None,
        batch_size: int = 16,
    ) -> None:
        super().__init__(cleaner)
        import torch
        from sentence_transformers import SparseEncoder

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model = SparseEncoder(model_name, device=device, cache_folder=CACHE_FOLDER)
        self.batch_size = batch_size
        self._ids: list[str] = []
        self._matrix = None
        self.n_truncated = 0

    def build(self, documents: list[Document], persist_dir: str | Path | None = None) -> None:
        texts: list[str] = []
        seen: set[str] = set()
        for doc in documents:
            if doc.id_ in seen:
                continue
            seen.add(doc.id_)
            self._ids.append(doc.id_)
            text = self.cleaner.clean(doc.text)
            title = self.cleaner.clean(doc.metadata.get("title", ""))
            texts.append(f"{title}\n{text}" if title else text)
        lengths = [len(ids) for ids in self.model.tokenizer(texts)["input_ids"]]
        self.n_truncated = sum(n > self.model.max_seq_length for n in lengths)
        print(f"SPLADE: {self.n_truncated}/{len(texts)} passages exceed "
              f"{self.model.max_seq_length} tokens and are truncated")
        self._matrix = _to_csr(self.model.encode_document(
            texts, batch_size=self.batch_size, show_progress_bar=True
        ))
        if persist_dir is not None:
            import json
            from scipy.sparse import save_npz

            path = Path(persist_dir)
            path.mkdir(parents=True, exist_ok=True)
            save_npz(path / "splade_matrix.npz", self._matrix)
            (path / "splade_index.json").write_text(json.dumps({
                "ids": self._ids,
                "max_seq_length": self.model.max_seq_length,
                "n_truncated": self.n_truncated,
            }))

    def load(self, persist_dir: str | Path) -> None:
        import json
        from scipy.sparse import load_npz

        path = Path(persist_dir)
        state = json.loads((path / "splade_index.json").read_text())
        self._ids = state["ids"]
        self.n_truncated = state["n_truncated"]
        self._matrix = load_npz(path / "splade_matrix.npz")

    def retrieve(self, query: str, top_k: int = 100) -> list[tuple[str, float]]:
        if self._matrix is None:
            raise RuntimeError("Index not built or loaded. Call build() or load() first.")
        q = _to_csr(self.model.encode_query([query]))
        scores = (self._matrix @ q.T).toarray().ravel()
        ranked = sorted(range(len(self._ids)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [(self._ids[i], float(scores[i])) for i in ranked if scores[i] > 0]
