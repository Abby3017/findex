"""Passage scores that do not come from single pieces."""

import collections
import math

import numpy as np

from experiments.multihiertt.table_search import table_parser
from experiments.multihiertt.table_search import text_cleanup
from experiments.multihiertt.table_search import tokenizer

_MAX_LABEL_WORDS = 12
_PAIR_WINDOW = 16
_WRONG_YEAR_FACTOR = 0.5
_K1 = 1.5
_B = 0.75

Label = tuple[str, ...]


def _label_words(label: str) -> Label:
    return tuple(tokenizer.tokenize(label))


def _table_labels(table: table_parser.Table) -> set[Label]:
    """Returns the row labels, headings and column headers of a table."""
    texts = [table.corner, *table.headers]
    texts += [row.label for row in table.rows]
    texts += [row.parent for row in table.rows]
    labels = {_label_words(text) for text in texts}
    return {
        label
        for label in labels
        if label and not all(word.isdigit() for word in label)
    }


def _find_quoted_labels(question: str, known: set[Label]) -> set[Label]:
    """Cuts a question into the longest runs of words that are labels."""
    words = _label_words(question)
    found, start = set(), 0
    while start < len(words):
        longest = min(_MAX_LABEL_WORDS, len(words) - start)
        for size in range(longest, 0, -1):
            if words[start : start + size] in known:
                found.add(words[start : start + size])
                start += size
                break
        else:
            start += 1
    return found


def score_quoted_labels(
    questions: list[str], passages: list[table_parser.ParsedPassage]
) -> np.ndarray:
    """Rewards tables that hold the labels and years a question quotes.

    Args:
        questions: The questions.
        passages: The parsed passages.

    Returns:
        An array of shape (questions, passages) with the best table of every
        passage. Rare labels count more.
    """
    table_keys, owners = [], []
    for index, passage in enumerate(passages):
        for table in passage.tables:
            table_keys.append(_table_labels(table) | table.years)
            owners.append(index)
    scores = np.zeros((len(questions), len(passages)))
    if not table_keys:
        return scores
    table_count = collections.Counter(k for keys in table_keys for k in keys)
    known = {key for key in table_count if isinstance(key, tuple)}
    tables_with = collections.defaultdict(list)
    for table_id, keys in enumerate(table_keys):
        for key in keys:
            tables_with[key].append(table_id)
    for row, question in enumerate(questions):
        table_scores = np.zeros(len(table_keys))
        wanted = _find_quoted_labels(question, known)
        for key in wanted | text_cleanup.find_years(question):
            if key in table_count:
                rarity = math.log(len(table_keys) / table_count[key])
                table_scores[tables_with[key]] += rarity
        np.maximum.at(scores[row], owners, table_scores)
    return scores


def _question_pairs(question: str) -> set[tuple[str, str]]:
    """Returns word pairs that are neighbours or one word apart."""
    words = tokenizer.tokenize(question)
    pairs = set()
    for gap in (1, 2):
        for left, right in zip(words, words[gap:]):
            if left != right:
                pairs.add(tuple(sorted((left, right))))
    return pairs


def _count_near(first: list[int], second: list[int]) -> int:
    """Counts places in `first` with one of `second` close by."""
    other = np.array(second)
    places = np.array(first)
    after = np.searchsorted(other, places)
    next_place = other[np.minimum(after, len(other) - 1)]
    previous = other[np.maximum(after - 1, 0)]
    distance = np.minimum(abs(next_place - places), abs(previous - places))
    return int((distance < _PAIR_WINDOW).sum())


def score_nearby_pairs(questions: list[str], texts: list[str]) -> np.ndarray:
    """Rewards passages where pairs of question words stand close together.

    Args:
        questions: The questions.
        texts: The full text of every passage.

    Returns:
        An array of shape (questions, passages).
    """
    pairs_by_question = [_question_pairs(question) for question in questions]
    wanted = {w for pairs in pairs_by_question for pair in pairs for w in pair}
    places: dict[str, dict[int, list[int]]] = collections.defaultdict(dict)
    lengths = np.zeros(len(texts))
    for index, text in enumerate(texts):
        words = tokenizer.tokenize(text)
        lengths[index] = len(words)
        for place, word in enumerate(words):
            if word in wanted:
                places[word].setdefault(index, []).append(place)
    saturation = _K1 * (1 - _B + _B * lengths / lengths.mean())

    def score_pair(pair: tuple[str, str]) -> np.ndarray:
        first, second = (places.get(word, {}) for word in pair)
        frequency = np.zeros(len(texts))
        for index in first.keys() & second.keys():
            rare, common = first[index], second[index]
            if len(rare) > len(common):
                rare, common = common, rare
            frequency[index] = _count_near(rare, common)
        found = (frequency > 0).sum()
        rarity = math.log(1 + (len(texts) - found + 0.5) / (found + 0.5))
        return rarity * frequency * (_K1 + 1) / (frequency + saturation)

    all_pairs = {pair for pairs in pairs_by_question for pair in pairs}
    pair_scores = {pair: score_pair(pair) for pair in sorted(all_pairs)}
    scores = np.zeros((len(questions), len(texts)))
    for row, pairs in enumerate(pairs_by_question):
        for pair in sorted(pairs):
            scores[row] += pair_scores[pair]
    return scores


def year_factors(questions: list[str], texts: list[str]) -> np.ndarray:
    """Halves passages that name none of the years in the question.

    Args:
        questions: The questions.
        texts: The full text of every passage.

    Returns:
        An array of shape (questions, passages) with 1.0 or 0.5. Questions
        without a year get 1.0 everywhere.
    """
    text_years = [text_cleanup.find_years(text) for text in texts]
    factors = np.ones((len(questions), len(texts)))
    for row, question in enumerate(questions):
        years = text_cleanup.find_years(question)
        if years:
            missing = [years.isdisjoint(found) for found in text_years]
            factors[row, missing] = _WRONG_YEAR_FACTOR
    return factors
