"""A keyword search that answers a new free-text query in about a second.

It uses the same BM25 settings, words, word pairs, text windows and table
rows as the frozen search. The frozen search also scores quoted labels and
nearby words, which take too long to compute for one query at a time.
"""

import collections
import dataclasses

import numpy as np

from experiments.multihiertt.table_search import pieces
from experiments.multihiertt.table_search import table_parser
from experiments.multihiertt.table_search import text_cleanup
from experiments.multihiertt.table_search import tokenizer

_K1 = 1.5
_B = 0.75
_WINDOW_WORDS = 128
_WINDOW_OVERLAP = 64
_WRONG_YEAR_FACTOR = 0.5


@dataclasses.dataclass
class PieceWords:
    """The words of many pieces, stored one after the other.

    Attributes:
        vocabulary: A number for every known word.
        words: The word numbers of all pieces in reading order.
        pieces: The piece of every entry in `words`.
        owners: The passage of every piece.
    """

    vocabulary: dict[str, int]
    words: np.ndarray
    pieces: np.ndarray
    owners: np.ndarray

    def score(self, query: str, passage_count: int) -> np.ndarray:
        """Returns the BM25 score of the best piece of every passage."""
        piece_count = len(self.owners)
        lengths = np.bincount(self.pieces, minlength=piece_count)
        saturation = _K1 * (1 - _B + _B * lengths / lengths.mean())
        words = [
            self.vocabulary.get(w, -1) for w in tokenizer.tokenize(query)
        ]
        terms = collections.Counter([(word,) for word in words])
        terms.update(zip(words, words[1:]))
        scores = np.zeros(piece_count)
        for term, repeats in terms.items():
            matches = self.words == term[0]
            if len(term) == 2:
                follows = self.words[1:] == term[1]
                same_piece = self.pieces[1:] == self.pieces[:-1]
                matches[:-1] &= follows & same_piece
                matches[-1] = False
            frequency = np.bincount(
                self.pieces[matches], minlength=piece_count
            )
            found = (frequency > 0).sum()
            rarity = np.log(1 + (piece_count - found + 0.5) / (found + 0.5))
            weight = frequency * (_K1 + 1) / (frequency + saturation)
            scores += repeats * rarity * weight
        best = np.zeros(passage_count)
        np.maximum.at(best, self.owners, scores)
        return best


def _store(texts: list[str], owners: list[int]) -> PieceWords:
    vocabulary: dict[str, int] = {}
    words, piece_ids = [], []
    for piece, text in enumerate(texts):
        for word in tokenizer.tokenize(text):
            words.append(vocabulary.setdefault(word, len(vocabulary)))
            piece_ids.append(piece)
    return PieceWords(
        vocabulary,
        np.array(words, dtype=np.int32),
        np.array(piece_ids, dtype=np.int32),
        np.array(owners),
    )


@dataclasses.dataclass
class TextSearch:
    """Searches passages by text windows and table rows."""

    windows: PieceWords
    rows: PieceWords
    years: list[set[str]]

    def search(self, query: str, count: int) -> list[int]:
        """Returns the best passages for `query`, best first."""
        total = np.zeros(len(self.years))
        for part in (self.windows, self.rows):
            scores = part.score(query, len(self.years))
            total += scores / max(scores.max(), 1e-9)
        wanted = text_cleanup.find_years(query)
        if wanted:
            missing = [wanted.isdisjoint(found) for found in self.years]
            total[missing] *= _WRONG_YEAR_FACTOR
        best = np.argsort(-total, kind="stable")[:count]
        return [int(i) for i in best if total[i] > 0]


def build(
    texts: list[str], passages: list[table_parser.ParsedPassage]
) -> TextSearch:
    """Prepares the search.

    Args:
        texts: The raw passages.
        passages: The same passages, parsed.
    """
    cleaned = [text_cleanup.clean_text(text) for text in texts]
    windows, owners = [], []
    for index, text in enumerate(cleaned):
        parts = pieces.split_words(text, _WINDOW_WORDS, _WINDOW_OVERLAP)
        windows += parts
        owners += [index] * len(parts)
    rows = pieces.build_pieces(
        passages, frozenset({pieces.PieceKind.ROW, pieces.PieceKind.PARAGRAPH})
    )
    return TextSearch(
        windows=_store(windows, owners),
        rows=_store(
            [row.text for row in rows], [row.passage_index for row in rows]
        ),
        years=[text_cleanup.find_years(text) for text in cleaned],
    )
