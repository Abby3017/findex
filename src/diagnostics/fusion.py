"""Rank- and score-fusion utilities: RRF, candidate union, and CombSUM.

RRF operates on ranked document-id lists only; CombSUM uses the raw retrieval
scores (min-max normalized per query) so that the stronger retriever can
dominate the fusion. All functions are pure: they never mutate inputs and
deduplicate by the stable corpus document id.
"""

from __future__ import annotations

# Standard TREC-style RRF damping constant. Equal weights over all input
# lists ("equal-weight RRF"); deliberately NOT tuned at this stage, per the
# task's constraint to preserve the existing configuration.
RRF_K = 60


def rrf_fuse(
    ranked_lists: dict[str, list[str]],
    weights: dict[str, float] | None = None,
    k: int = RRF_K,
    top_k: int | None = None,
) -> list[tuple[str, float]]:
    """Reciprocal-rank fusion of several ranked id lists.

    score(d) = sum over systems s of w_s / (k + rank_s(d)).
    A document absent from a system simply contributes nothing for that
    system (it is not treated as rank infinity, which would be a no-op
    anyway since the term would be zero).

    Deterministic ordering: score desc, then best single-system rank, then
    document id — so repeated runs on the same inputs give identical output.

    Args:
        ranked_lists: system name -> ranked list of corpus doc ids.
        weights: system name -> weight (default 1.0 for every system).
        k: RRF damping constant (default 60).
        top_k: truncate the fused ranking to this many documents.

    Returns:
        Fused ranking as (doc_id, rrf_score) pairs.
    """
    weights = weights or {name: 1.0 for name in ranked_lists}
    scores: dict[str, float] = {}
    best_rank: dict[str, int] = {}
    for name, ids in ranked_lists.items():
        w = weights.get(name, 1.0)
        for rank, doc_id in enumerate(ids, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + w / (k + rank)
            if doc_id not in best_rank or rank < best_rank[doc_id]:
                best_rank[doc_id] = rank
    ranked = sorted(scores, key=lambda d: (-scores[d], best_rank[d], d))
    if top_k is not None:
        ranked = ranked[:top_k]
    return [(doc_id, scores[doc_id]) for doc_id in ranked]


def mm_normalize(scores: dict[str, float]) -> dict[str, float]:
    """Theoretical Min-Max normalization of a score dictionary to [0, 1].

    If all scores are identical, every document receives 0.0 (no relative
    preference). This matches the 2nd-place solution's fusion recipe and
    makes scores from different retrievers comparable before summation.
    """
    if not scores:
        return {}
    min_s, max_s = min(scores.values()), max(scores.values())
    if max_s == min_s:
        return {doc_id: 0.0 for doc_id in scores}
    return {doc_id: (score - min_s) / (max_s - min_s) for doc_id, score in scores.items()}


def comb_sum_fuse(
    ranked_scores: dict[str, dict[str, float]],
    weights: dict[str, float] | None = None,
    top_k: int | None = None,
) -> list[tuple[str, float]]:
    """Min-Max normalized weighted CombSUM fusion over score distributions.

    For each retriever, raw scores are min-max normalized to [0, 1] per query,
    then weighted and summed. Documents are sorted by fused score descending;
    ties broken by best original rank, then doc id.

    Args:
        ranked_scores: system name -> {doc_id: raw_score}. The insertion
            order of each inner dict is assumed to be rank order (used for
            tie-breaking); if a plain dict is passed, Python 3.7+ preserves
            insertion order.
        weights: system name -> weight. Default 1.0 for every system.
        top_k: truncate the fused ranking to this many documents.

    Returns:
        Fused ranking as (doc_id, fused_score) pairs.
    """
    weights = weights or {name: 1.0 for name in ranked_scores}
    # Normalize each retriever independently.
    normalized = {name: mm_normalize(scores) for name, scores in ranked_scores.items()}

    # Track best original rank for deterministic tie-breaking.
    best_rank: dict[str, int] = {}
    for name, scores in ranked_scores.items():
        for rank, doc_id in enumerate(scores, start=1):
            if doc_id not in best_rank or rank < best_rank[doc_id]:
                best_rank[doc_id] = rank

    fused: dict[str, float] = {}
    for name, norm_scores in normalized.items():
        w = weights.get(name, 1.0)
        for doc_id, score in norm_scores.items():
            fused[doc_id] = fused.get(doc_id, 0.0) + w * score

    ranked = sorted(
        fused.items(),
        key=lambda item: (-item[1], best_rank.get(item[0], 999_999), item[0]),
    )
    if top_k is not None:
        ranked = ranked[:top_k]
    return ranked


def candidate_union(
    ranked_lists: dict[str, list[str]],
) -> tuple[list[str], dict[str, dict[str, int]]]:
    """Deduplicated union of several ranked lists, preserving rank + source.

    The union is materialized in round-robin (tiered interleaved) order —
    tier 1 takes the first document of each list (in dict insertion order),
    tier 2 the second, and so on — skipping documents already seen. This
    gives a deterministic, rank-respecting ordering so that cut-off metrics
    (Recall@k, nDCG@k) *can* be reported for the union, but coverage
    conclusions in the report always rely on pool recall over the FULL
    union, which does not depend on this ordering at all.

    Returns:
        (ordered_union_ids, info) where info[doc_id] maps each system name
        to that document's rank in that system's list. Systems that did not
        retrieve the document omit the key entirely (callers render this
        as null rather than treating the document as non-relevant).
    """
    order: list[str] = []
    info: dict[str, dict[str, int]] = {}
    seen: set[str] = set()
    max_len = max((len(ids) for ids in ranked_lists.values()), default=0)
    for tier in range(max_len):
        for name, ids in ranked_lists.items():
            if tier >= len(ids):
                continue
            doc_id = ids[tier]
            info.setdefault(doc_id, {})[name] = tier + 1
            if doc_id not in seen:
                seen.add(doc_id)
                order.append(doc_id)
    return order, info
