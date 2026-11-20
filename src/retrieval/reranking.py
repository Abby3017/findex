"""Reranking of retrieved candidates (extensible).

A reranker re-scores the top-N candidates from first-stage retrieval with a
stronger (usually cross-encoder) model and returns a re-ordered list. This is
a pure transform over (corpus_id, text) candidates — it knows nothing about
the index, so it works identically over dense, BM25, or hybrid candidates.

Add a strategy by subclassing BaseReranker and registering it in RERANKERS.

Usage:
    from src.retrieval.reranking import get_reranker
    reranker = get_reranker("cross_encoder")
    reranked = reranker.rerank(query, candidates=[(cid, text), ...], top_k=10)
"""

from __future__ import annotations


class BaseReranker:
    """Re-order retrieved candidates. Override `rerank`."""

    name = "base"

    def rerank(
        self,
        query: str,
        candidates: list[tuple[str, str]],
        top_k: int = 10,
    ) -> list[tuple[str, float]]:
        """Return ranked (corpus_id, score) pairs."""
        raise NotImplementedError


class NoopReranker(BaseReranker):
    """Passthrough: keeps retrieval order, assigns descending dummy scores.

    Useful so the runner pipeline is unconditional — `--reranker none` keeps
    the baseline path while exercising the same code shape.
    """

    name = "none"

    def rerank(
        self,
        query: str,
        candidates: list[tuple[str, str]],
        top_k: int = 10,
    ) -> list[tuple[str, float]]:
        return [(cid, float(-i)) for i, (cid, _) in enumerate(candidates[:top_k])]


class CrossEncoderReranker(BaseReranker):
    """Cross-encoder reranker via sentence-transformers.

    A cross-encoder scores the (query, passage) pair jointly — far stronger
    than bi-encoder similarity, but too expensive for first-stage retrieval
    over the whole corpus, which is why it runs only over top-N candidates.

    Default model is BGE-reranker-base (per the roadmap). Swap for
    `BAAI/bge-reranker-v2-m3` for multilingual / longer context.

    Args:
        model_name: HuggingFace cross-encoder model id.
        max_length: max sequence length; longer passages are truncated.
        device: "mps" on Apple Silicon, "cuda" on GPU, "cpu" otherwise.
        maxp_window: if > 0, enable MaxP (sliding-window) scoring for long
            passages. Each passage is split into overlapping windows of this
            many *passage* tokens (query tokens are reserved separately), each
            window is scored, and the maximum score is taken as the passage
            score. This lets a 512-position-embedding model (e.g.
            bge-reranker-base) effectively "see" up to 2048+ tokens without
            swapping to a larger model.
        maxp_stride: token stride between consecutive MaxP windows.
        maxp_max_tokens: hard cap on total passage tokens to window over
            (default 2048). Prevents runaway tokenization on very long chunks.
    """

    name = "cross_encoder"

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-base",
        max_length: int = 512,
        device: str = "auto",
        maxp_window: int = 0,
        maxp_stride: int = 256,
        maxp_max_tokens: int = 2048,
        batch_size: int = 32,
        fp16: bool = False,
    ) -> None:
        from sentence_transformers import CrossEncoder

        from src.retrieval.indexing import resolve_device

        self.model_name = model_name
        self.device = resolve_device(device)
        self.model = CrossEncoder(
            model_name, max_length=max_length, device=self.device
        )
        if fp16:
            self.model.model.half()
        # sentence-transformers' default (32) is far too large at 2048 tokens.
        self.batch_size = batch_size
        self.max_length = max_length
        self.maxp_window = maxp_window
        self.maxp_stride = maxp_stride
        self.maxp_max_tokens = maxp_max_tokens

    def _tokenize(self, text: str) -> list[int]:
        """Return token ids for a text using the cross-encoder tokenizer."""
        tokenizer = self.model.tokenizer
        return tokenizer.encode(
            text, add_special_tokens=False, truncation=False
        )

    def _window_texts(self, query: str, text: str) -> list[str]:
        """Window texts to score for one passage under MaxP.

        A 512-position model cannot see a whole long passage, so we slide a
        window of `maxp_window` passage tokens across the text (shrunk to the
        budget left after the query). The caller scores every window in ONE
        batched predict call and keeps the maximum per passage.
        """
        query_ids = self._tokenize(query)
        # Reserve tokens for query + CLS/SEP. A 512-limit model can usually
        # accept ~440 passage tokens after a short query.
        budget = self.max_length - len(query_ids) - 4
        window_size = min(self.maxp_window, budget)
        if window_size <= 0:
            return [text]  # query too long: single truncated-window scoring
        passage_ids = self._tokenize(text)[: self.maxp_max_tokens]
        if len(passage_ids) <= window_size:
            return [text]  # passage fits in one window

        decode = self.model.tokenizer.decode
        windows: list[str] = []
        start = 0
        while start + window_size <= len(passage_ids):
            windows.append(
                decode(passage_ids[start : start + window_size], skip_special_tokens=True)
            )
            start += self.maxp_stride
            # Always include the final tail window if it would be skipped.
            if start + window_size > len(passage_ids) and start < len(passage_ids):
                windows.append(
                    decode(passage_ids[-window_size:], skip_special_tokens=True)
                )
                break
        return windows

    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Score (query, text) pairs; sentence-transformers sorts by length
        internally, so padding waste stays low at long windows."""
        if not pairs:
            return []
        scores = self.model.predict(
            pairs, convert_to_numpy=True, batch_size=self.batch_size
        )
        return [float(s) for s in scores]

    def score_candidates(self, query: str, texts: list[str]) -> list[float]:
        """Relevance score per candidate text (MaxP-aware). Pure scoring, so
        callers can cache scores keyed by (model, max_length, query, doc)."""
        if not texts:
            return []
        if self.maxp_window > 0:
            # Batch ALL windows of ALL candidates into one predict call.
            windows_per_candidate = [self._window_texts(query, t) for t in texts]
            flat = [w for windows in windows_per_candidate for w in windows]
            flat_scores = self.score_pairs([(query, w) for w in flat])
            scores: list[float] = []
            i = 0
            for windows in windows_per_candidate:
                scores.append(max(flat_scores[i : i + len(windows)]))
                i += len(windows)
            return scores
        return self.score_pairs([(query, t) for t in texts])

    def rerank(
        self,
        query: str,
        candidates: list[tuple[str, str]],
        top_k: int = 10,
    ) -> list[tuple[str, float]]:
        if not candidates:
            return []
        scores =self.score_candidates(query, [text for _, text in candidates])
        ranked = sorted(
            zip((cid for cid, _ in candidates), scores),
            key=lambda x: float(x[1]),
            reverse=True,
        )
        return [(cid, float(score)) for cid, score in ranked[:top_k]]


RERANKERS: dict[str, type[BaseReranker]] = {
    cls.name: cls for cls in (NoopReranker, CrossEncoderReranker)
}


def get_reranker(name: str, **kwargs) -> BaseReranker:
    if name not in RERANKERS:
        raise KeyError(
            f"Unknown reranker {name!r}. Available: {sorted(RERANKERS)}"
        )
    return RERANKERS[name](**kwargs)
