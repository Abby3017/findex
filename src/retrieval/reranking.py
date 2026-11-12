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
        device: str = "mps",
        maxp_window: int = 0,
        maxp_stride: int = 256,
        maxp_max_tokens: int = 2048,
    ) -> None:
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(
            model_name, max_length=max_length, device=device
        )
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

    def _maxp_score(self, query: str, text: str) -> float:
        """Score a passage with sliding-window MaxP.

        Reserves 64 tokens for the query + special tokens, then slides
        windows of `maxp_window` passage tokens across the text. The maximum
        window score is the passage score.
        """
        query_ids = self._tokenize(query)
        # Reserve tokens for query + CLS/SEP/Sep. A 512-limit model can
        # usually accept ~440 passage tokens after a short query; we keep a
        # conservative budget of max_length - len(query_ids) - 4.
        budget = self.max_length - len(query_ids) - 4
        window_size = min(self.maxp_window, budget)
        if window_size <= 0:
            # Query is too long; fall back to standard single-window scoring.
            pairs = [(query, text)]
            return float(self.model.predict(pairs, convert_to_numpy=True)[0])

        passage_ids = self._tokenize(text)[: self.maxp_max_tokens]
        if len(passage_ids) <= window_size:
            pairs = [(query, text)]
            return float(self.model.predict(pairs, convert_to_numpy=True)[0])

        tokenizer = self.model.tokenizer
        best_score = -float("inf")
        # Slide windows and score each.
        start = 0
        while start + window_size <= len(passage_ids):
            window_ids = passage_ids[start : start + window_size]
            window_text = tokenizer.decode(window_ids, skip_special_tokens=True)
            score = float(
                self.model.predict(
                    [(query, window_text)], convert_to_numpy=True
                )[0]
            )
            if score > best_score:
                best_score = score
            start += self.maxp_stride
            # Always include the final tail window if it would be skipped.
            if start + window_size > len(passage_ids) and start < len(passage_ids):
                tail_ids = passage_ids[-window_size:]
                tail_text = tokenizer.decode(tail_ids, skip_special_tokens=True)
                tail_score = float(
                    self.model.predict(
                        [(query, tail_text)], convert_to_numpy=True
                    )[0]
                )
                if tail_score > best_score:
                    best_score = tail_score
                break
        return best_score

    def rerank(
        self,
        query: str,
        candidates: list[tuple[str, str]],
        top_k: int = 10,
    ) -> list[tuple[str, float]]:
        if not candidates:
            return []
        if self.maxp_window > 0:
            scores = [
                self._maxp_score(query, text) for _, text in candidates
            ]
        else:
            pairs = [(query, text) for _, text in candidates]
            scores = self.model.predict(pairs, convert_to_numpy=True)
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
