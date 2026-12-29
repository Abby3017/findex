"""Embeds pieces with a small pretrained model and scores them."""

import dataclasses
import hashlib
import pathlib

import numpy as np
import sentence_transformers
import torch

_BATCH_SIZE = 64
_PART_SIZE = 8192


@dataclasses.dataclass(frozen=True)
class EmbeddingModel:
    """A Hugging Face embedding model.

    Attributes:
        name: The model id.
        question_prefix: Text the model expects in front of a question.
    """

    name: str
    question_prefix: str = ""


BGE_SMALL = EmbeddingModel(
    "BAAI/bge-small-en-v1.5",
    "Represent this sentence for searching relevant passages: ",
)
# bge-small trained on TAT-QA. It has not seen the other three datasets.
BGE_SMALL_TATQA = EmbeddingModel(
    "marcusfridjohansson/bge-small-finance-matryoshka"
)
# bge-small trained on questions about the text of 10-K reports.
BGE_SMALL_10K = EmbeddingModel("vivekkopthsd/finance-retriever-bge-small")


def _load_model(
    model: EmbeddingModel,
) -> sentence_transformers.SentenceTransformer:
    """Loads the model in bfloat16, which is several times faster on CPU."""
    return sentence_transformers.SentenceTransformer(
        model.name,
        device="cpu",
        trust_remote_code=False,
        model_kwargs={"dtype": torch.bfloat16},
    )


def _encode(
    model: sentence_transformers.SentenceTransformer, texts: list[str]
) -> np.ndarray:
    vectors = model.encode(
        texts,
        batch_size=_BATCH_SIZE,
        normalize_embeddings=True,
        convert_to_tensor=True,
        show_progress_bar=False,
    )
    return vectors.float().numpy()


def embed_texts(
    texts: list[str],
    cache_dir: pathlib.Path,
    embedding_model: EmbeddingModel = BGE_SMALL,
) -> np.ndarray:
    """Embeds texts and keeps finished parts on disk.

    Args:
        texts: The texts to embed. Repeated texts are embedded once.
        cache_dir: Folder for the vectors. A stopped run continues from the
            last finished part.
        embedding_model: The model to use.

    Returns:
        An array of shape (texts, dimensions) with unit vectors.
    """
    unique = sorted(set(texts), key=lambda text: (len(text), text))
    key = hashlib.sha256("\0".join([embedding_model.name, *unique]).encode())
    folder = cache_dir / key.hexdigest()[:16]
    folder.mkdir(parents=True, exist_ok=True)
    model, parts = None, []
    for start in range(0, len(unique), _PART_SIZE):
        path = folder / f"{start:08d}.npy"
        if not path.exists():
            model = model or _load_model(embedding_model)
            vectors = _encode(model, unique[start : start + _PART_SIZE])
            unfinished = path.with_suffix(".tmp.npy")
            np.save(unfinished, vectors.astype(np.float16))
            unfinished.rename(path)
            print(f"embedded {start + len(vectors)}/{len(unique)}", flush=True)
        parts.append(np.load(path).astype(np.float32))
    position = {text: index for index, text in enumerate(unique)}
    return np.concatenate(parts)[[position[text] for text in texts]]


def score_texts(
    questions: list[str],
    texts: list[str],
    cache_dir: pathlib.Path,
    embedding_model: EmbeddingModel = BGE_SMALL,
) -> np.ndarray:
    """Returns cosine similarities of shape (questions, texts)."""
    prefixed = [embedding_model.question_prefix + q for q in questions]
    question_vectors = _encode(_load_model(embedding_model), prefixed)
    return question_vectors @ embed_texts(texts, cache_dir, embedding_model).T
