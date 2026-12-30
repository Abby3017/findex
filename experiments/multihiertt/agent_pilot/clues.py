"""Finds likely neighbours of a passage from its text alone.

No language model, no labels and no ids are used. A clue is something two
parts of one report share: rare names, exact amounts, years, and wording
where one part ends and the other begins.
"""

import collections
import dataclasses
import math
import re

import numpy as np
import scipy.sparse

from experiments.multihiertt.table_search import text_cleanup
from experiments.multihiertt.table_search import tokenizer

_EDGE_WORDS = 60
_MIN_CAPITAL_SHARE = 0.9
_MAX_NAME_SHARE = 0.05
_MAX_AMOUNT_PASSAGES = 20
_YEAR_WEIGHT = 0.25

_NAME_PATTERN = re.compile(r"\b[A-Z][A-Za-z0-9&\-]{2,}")
_WORD_PATTERN = re.compile(r"\b[A-Za-z][A-Za-z0-9&\-]{2,}")
_AMOUNT_PATTERN = re.compile(r"(?<![\w.,])\d[\d,]*(?:\.\d+)?(?![\w])")
_ANNOUNCES_PATTERN = re.compile(
    r"(?::|\bas follows|\bfollowing(?: \w+){0,3} tables?\b.*"
    r"|\btables? (?:below|that follows?)\b.*)[\s.(\w)$,]{0,40}$",
    re.IGNORECASE,
)


def read_lines(text: str) -> list[str]:
    """Returns the lines of `text` that are not empty."""
    return [line.strip() for line in text.split("\n") if line.strip()]


def announces_table(text: str) -> bool:
    """Tells whether the last line promises a table that is not there."""
    last = read_lines(text)[-1]
    return "|" not in last and bool(_ANNOUNCES_PATTERN.search(last[-200:]))


def starts_with_table(text: str) -> bool:
    """Tells whether a table begins within the first two lines."""
    return any(line.startswith("|") for line in read_lines(text)[:2])


def ends_unfinished(text: str) -> bool:
    """Tells whether the last line is text that stops inside a sentence."""
    last = read_lines(text)[-1]
    return "|" not in last and bool(re.search(r"[a-z,]$", last))


def starts_unfinished(text: str) -> bool:
    """Tells whether the first line begins inside a sentence."""
    return bool(re.match(r"[a-z,;)]", read_lines(text)[0]))


def find_amounts(text: str) -> set[str]:
    """Returns exact amounts with three or more digits, without years."""
    found = set()
    for match in _AMOUNT_PATTERN.findall(text):
        amount = match.strip(",").replace(",", "")
        digits = amount.replace(".", "").strip("0")
        is_year = re.fullmatch(r"(?:19|20)\d\d", amount)
        if len(digits) >= 3 and not is_year:
            found.add(amount)
    return found


def find_names(texts: list[str]) -> list[set[str]]:
    """Returns the words of each text that are nearly always capitalised.

    Args:
        texts: All passages, so that "Revenue" can be told from "Alcoa".
    """
    capital, total = collections.Counter(), collections.Counter()
    for text in texts:
        total.update(word.lower() for word in _WORD_PATTERN.findall(text))
        capital.update(word.lower() for word in _NAME_PATTERN.findall(text))
    names = {
        word
        for word, count in capital.items()
        if count >= _MIN_CAPITAL_SHARE * total[word]
    }
    return [
        {word.lower() for word in _NAME_PATTERN.findall(text)} & names
        for text in texts
    ]


def _weigh(keys: list[set[str]], max_count: float) -> scipy.sparse.csr_matrix:
    """Turns sets into unit vectors in which rare keys weigh more.

    Keys that occur once or in more than `max_count` sets are left out.
    """
    counts = collections.Counter(key for found in keys for key in found)
    kept = [k for k, count in counts.items() if 2 <= count <= max_count]
    columns = {key: column for column, key in enumerate(sorted(kept))}
    data, column_ids, row_starts = [], [], [0]
    for found in keys:
        for key in sorted(found & columns.keys()):
            data.append(math.log(len(keys) / counts[key]))
            column_ids.append(columns[key])
        row_starts.append(len(data))
    matrix = scipy.sparse.csr_matrix(
        (np.array(data, dtype=float), column_ids, row_starts),
        shape=(len(keys), len(columns)),
    )
    squares = np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel()
    norms = np.maximum(np.sqrt(squares), 1e-9)
    return (scipy.sparse.diags(1 / norms) @ matrix).tocsr()


@dataclasses.dataclass
class ClueIndex:
    """Everything needed to compare one passage with all others.

    Attributes:
        names: Unit vectors of rare names, one row per passage.
        amounts: Unit vectors of exact amounts.
        years: The years each passage names.
        heads: Unit vectors of the first words.
        tails: Unit vectors of the last words.
        announces: Whether the end promises a table.
        opens_table: Whether the passage starts with a table.
        stops_short: Whether the end is inside a sentence.
        resumes: Whether the start is inside a sentence.
    """

    names: scipy.sparse.csr_matrix
    amounts: scipy.sparse.csr_matrix
    years: list[set[str]]
    heads: scipy.sparse.csr_matrix
    tails: scipy.sparse.csr_matrix
    announces: np.ndarray
    opens_table: np.ndarray
    stops_short: np.ndarray
    resumes: np.ndarray

    def relate(self, passage: int) -> np.ndarray:
        """Returns how strongly every passage is related to `passage`.

        Shared names, shared amounts and matching edges count up to 1 each
        and shared years up to 0.25. The sum doubles when one passage breaks
        off where the other could go on.
        """

        def compare(matrix, other) -> np.ndarray:
            return (matrix @ other[passage].T).toarray().ravel()

        own_years = self.years[passage]
        years = np.array(
            [
                len(own_years & found) / max(1, len(own_years | found))
                for found in self.years
            ]
        )
        follows = compare(self.heads, self.tails)
        precedes = compare(self.tails, self.heads)
        fits_after = (self.announces[passage] & self.opens_table) | (
            self.stops_short[passage] & self.resumes
        )
        fits_before = (self.opens_table[passage] & self.announces) | (
            self.resumes[passage] & self.stops_short
        )
        shared = compare(self.names, self.names)
        shared += compare(self.amounts, self.amounts) + _YEAR_WEIGHT * years
        after = (shared + follows) * (1 + fits_after)
        before = (shared + precedes) * (1 + fits_before)
        related = np.maximum(after, before)
        related[passage] = 0
        return related


def build_index(texts: list[str]) -> ClueIndex:
    """Reads the clues of all passages."""
    cleaned = [text_cleanup.clean_text(text) for text in texts]
    edges = [text.split() for text in cleaned]
    heads = [
        set(tokenizer.tokenize(" ".join(w[:_EDGE_WORDS]))) for w in edges
    ]
    tails = [
        set(tokenizer.tokenize(" ".join(w[-_EDGE_WORDS:]))) for w in edges
    ]
    # Both edges share one vocabulary, so their vectors can be compared.
    both = _weigh(heads + tails, 2 * _MAX_NAME_SHARE * len(texts))
    return ClueIndex(
        names=_weigh(find_names(cleaned), _MAX_NAME_SHARE * len(texts)),
        amounts=_weigh(
            [find_amounts(text) for text in cleaned], _MAX_AMOUNT_PASSAGES
        ),
        years=[text_cleanup.find_years(text) for text in cleaned],
        heads=both[: len(texts)],
        tails=both[len(texts) :],
        announces=np.array([announces_table(text) for text in cleaned]),
        opens_table=np.array([starts_with_table(text) for text in cleaned]),
        stops_short=np.array([ends_unfinished(text) for text in cleaned]),
        resumes=np.array([starts_unfinished(text) for text in cleaned]),
    )
