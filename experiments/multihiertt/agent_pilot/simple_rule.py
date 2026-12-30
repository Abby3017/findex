"""Approach B: moves up passages that continue the best results.

All numbers were fixed before any score was computed. They were chosen so
that about three of the ten first passages change, which needs no labels.
"""

import numpy as np

from experiments.multihiertt.agent_pilot import clues

_START_PASSAGES = 5
_WEIGHT = 0.7
_WEAKEST_RELATION = 1.0
_FULL_RELATION = 2.0


def move_related_up(scores: np.ndarray, index: clues.ClueIndex) -> np.ndarray:
    """Adds a bonus to the relatives of each question's best passages.

    Args:
        scores: Array of shape (questions, passages) from the frozen search.
        index: The clues of all passages.

    Returns:
        New scores of the same shape. A relative gets up to 0.7 of the score
        of the passage that led to it, on top of its own score.
    """
    scaled = scores / np.maximum(scores.max(axis=1, keepdims=True), 1e-9)
    relations: dict[int, np.ndarray] = {}
    result = scaled.copy()
    for row, own in enumerate(scaled):
        bonus = np.zeros(len(own))
        for start in np.argsort(-own, kind="stable")[:_START_PASSAGES]:
            if start not in relations:
                strength = index.relate(int(start))
                relations[start] = np.where(
                    strength >= _WEAKEST_RELATION,
                    np.minimum(1, strength / _FULL_RELATION),
                    0,
                )
            bonus = np.maximum(bonus, own[start] * relations[start])
        result[row] += _WEIGHT * bonus
    return result
