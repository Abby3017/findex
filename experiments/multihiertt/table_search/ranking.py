"""Turns piece scores into one score per passage (idea 5)."""

import numpy as np

from experiments.multihiertt.table_search import pieces as pieces_lib


def scale_by_best(scores: np.ndarray) -> np.ndarray:
    """Divides each question's scores by its best score."""
    return scores / np.maximum(scores.max(axis=1, keepdims=True), 1e-9)


def best_per_passage(
    scores: np.ndarray, owners: np.ndarray, passage_count: int
) -> np.ndarray:
    """Keeps the best piece of every passage, so each is ranked once.

    Args:
        scores: Array of shape (questions, pieces).
        owners: The passage index of every piece.
        passage_count: Number of passages.

    Returns:
        An array of shape (questions, passages). Passages without a piece
        get 0.
    """
    best = np.zeros((passage_count, scores.shape[0]))
    np.maximum.at(best, owners, scores.T)
    return best.T


def pool_pieces(
    scores: np.ndarray,
    pieces: list[pieces_lib.Piece],
    passage_count: int,
    other_kind_bonus: float = 0.0,
) -> np.ndarray:
    """Scores a passage by its best piece plus a bonus for the other kind.

    The best table piece and the best paragraph are found separately. The
    better one counts in full and the other one by `other_kind_bonus`, so a
    passage without a table loses nothing.

    Args:
        scores: Array of shape (questions, pieces).
        pieces: The pieces, in the order of the columns of `scores`.
        passage_count: Number of passages.
        other_kind_bonus: Share of the weaker kind that is added.

    Returns:
        An array of shape (questions, passages).
    """
    owners = np.array([piece.passage_index for piece in pieces])
    is_text = np.array(
        [piece.kind is pieces_lib.PieceKind.PARAGRAPH for piece in pieces]
    )
    text_best = best_per_passage(
        scores[:, is_text], owners[is_text], passage_count
    )
    table_best = best_per_passage(
        scores[:, ~is_text], owners[~is_text], passage_count
    )
    stronger = np.maximum(text_best, table_best)
    weaker = np.minimum(text_best, table_best)
    return stronger + other_kind_bonus * weaker


def vote_per_passage(
    scores: np.ndarray,
    owners: np.ndarray,
    passage_count: int,
    depth: int = 100,
    rank_constant: int = 60,
) -> np.ndarray:
    """Lets the best pieces of a question vote for their passages.

    Each of the `depth` best pieces gives its passage 1 / (rank_constant +
    rank), with ranks from 1. The votes of a passage are added, so several
    matching pieces count for more than one.

    Args:
        scores: Array of shape (questions, pieces).
        owners: The passage index of every piece.
        passage_count: Number of passages.
        depth: How many pieces vote.
        rank_constant: Larger values make the ranks count more alike.

    Returns:
        An array of shape (questions, passages). Passages without a vote
        get 0.
    """
    order = np.argsort(-scores, axis=1, kind="stable")[:, :depth]
    votes = 1 / (rank_constant + 1 + np.arange(order.shape[1]))
    totals = np.zeros((scores.shape[0], passage_count))
    for row, best_pieces in zip(totals, order):
        np.add.at(row, owners[best_pieces], votes)
    return totals
