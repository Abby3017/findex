"""BM25 over pieces, using single words and pairs of neighbouring words."""

import collections

import numpy as np
import scipy.sparse

from experiments.multihiertt.table_search import tokenizer

_K1 = 1.5
_B = 0.75


def _terms(text: str) -> list[str]:
    """Returns the words of `text` followed by its neighbouring word pairs."""
    words = tokenizer.tokenize(text)
    pairs = [f"{left} {right}" for left, right in zip(words, words[1:])]
    return words + pairs


def score_texts(questions: list[str], texts: list[str]) -> np.ndarray:
    """Scores every text for every question.

    Only terms that occur in a question are counted, which gives the same
    scores as a full index at a fraction of the time and memory.

    Args:
        questions: The search texts.
        texts: The texts to be ranked.

    Returns:
        An array of shape (questions, texts).
    """
    question_terms = [collections.Counter(_terms(q)) for q in questions]
    term_ids: dict[str, int] = {}
    for counts in question_terms:
        for term in counts:
            term_ids.setdefault(term, len(term_ids))

    rows, columns, counts_in_text = [], [], []
    lengths = np.zeros(len(texts))
    for row, text in enumerate(texts):
        words = tokenizer.tokenize(text)
        lengths[row] = len(words)
        pairs = (f"{a} {b}" for a, b in zip(words, words[1:]))
        found = collections.Counter(w for w in words if w in term_ids)
        found.update(pair for pair in pairs if pair in term_ids)
        for term, count in found.items():
            rows.append(row)
            columns.append(term_ids[term])
            counts_in_text.append(count)

    row_ids, column_ids = np.array(rows), np.array(columns)
    frequency = np.array(counts_in_text, dtype=float)
    text_count = np.bincount(column_ids, minlength=len(term_ids))
    rarity = np.log(
        1 + (len(texts) - text_count + 0.5) / (text_count + 0.5)
    )
    length_factor = 1 - _B + _B * lengths[row_ids] / lengths.mean()
    weights = (
        rarity[column_ids]
        * frequency
        * (_K1 + 1)
        / (frequency + _K1 * length_factor)
    )
    text_matrix = scipy.sparse.csr_matrix(
        (weights, (row_ids, column_ids)), shape=(len(texts), len(term_ids))
    )
    question_matrix = scipy.sparse.lil_matrix(
        (len(questions), len(term_ids))
    )
    for row, counts in enumerate(question_terms):
        for term, count in counts.items():
            question_matrix[row, term_ids[term]] = count
    return (question_matrix.tocsr() @ text_matrix.T).toarray()
