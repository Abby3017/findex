"""Text cleaning for corpus chunks (extensible).

Cleaning is applied to chunk text before embedding. The baseline is a
conservative trim: financial text (numbers, signs, markdown tables) should
not be altered without measuring the effect on nDCG@10.

Each cleaner is a pure transform over the chunk's text string. Add a new
strategy by subclassing TextCleaner and registering it in CLEANERS.

Usage:
    from src.retrieval.cleaning import get_cleaner
    cleaner = get_cleaner("trim")
    cleaned = cleaner.clean(doc.text)
"""

class TextCleaner:
    """Base text cleaner. Override `clean` to transform chunk text."""

    name = "identity"

    def clean(self, text: str) -> str:
        return text


class TrimCleaner(TextCleaner):
    """Strip surrounding whitespace; leave internal structure intact."""

    name = "trim"

    def clean(self, text: str) -> str:
        return text.strip()


class CollapseWhitespaceCleaner(TextCleaner):
    """Trim and collapse runs of whitespace. Flattens markdown tables —
    useful as a contrast experiment on table-heavy datasets."""

    name = "collapse_whitespace"

    def clean(self, text: str) -> str:
        return " ".join(text.split())


import re


class TableNormalizeCleaner(TextCleaner):
    """Replace markdown-table separators with spaces, then collapse whitespace.

    FinDER chunks carry pipe/markdown tables whose cells are glued together
    with runs of '#' and '|' (e.g. "## Total net revenues##$##24,383####").
    collapse_whitespace is a no-op on these (verified: only 77/13,867 chunks
    change, none change their token sequence) because the artifacts are not
    whitespace runs. This cleaner turns the separators into spaces so cell
    values become ordinary whitespace-delimited tokens for both the BGE
    tokenizer and the BM25 regex tokenizer.

    Deliberately conservative: single '#' (markdown headings) is kept;
    the structure of numbers/currency is untouched; no paraphrasing.
    """

    name = "table_normalize"

    def clean(self, text: str) -> str:
        text = re.sub(r"#{2,}", " ", text)  # table cell separators ("##", "####")
        text = re.sub(r"\|+", " ", text)  # pipe-table delimiters
        return " ".join(text.split())


class LemmatizeCleaner(TextCleaner):
    """Reduce words to their root form (lemma), protecting entities/numbers.

    Lowercases and lemmatizes alphabetic words (noun+verb, since financial
    queries mix "purchases/revenues/purchased"). Tokens containing digits
    and short ALL-CAPS tokens (tickers like MSFT, AAPL, JNJ) are kept
    verbatim so entity/number exact-match signals survive. Original
    documents remain untouched — cleaning applies only on the indexing and
    query-embedding path.
    """

    name = "lemmatize"

    def __init__(self) -> None:
        self._lemmatizer = None  # lazy: NLTK only loads when this cleaner is used

    @property
    def lemmatizer(self):
        if self._lemmatizer is None:
            from nltk.stem import WordNetLemmatizer

            self._lemmatizer = WordNetLemmatizer()
        return self._lemmatizer

    def clean(self, text: str) -> str:
        lemmatize = self.lemmatizer.lemmatize
        cleaner = self

        def _lemmatize_word(match: re.Match) -> str:
            word = match.group(0)
            if word.isupper() and len(word) <= 5:  # ticker-like: MSFT, AAPL, JNJ
                return word
            root = lemmatize(lemmatize(word.lower(), "v"), "n")  # verb then noun
            return root

        # Only pure-letter runs are touched; anything containing digits
        # (amounts, years, ids) is left exactly as-is.
        return re.sub(r"[A-Za-z]+", _lemmatize_word, text)


CLEANERS: dict[str, TextCleaner] = {
    cls.name: cls()
    for cls in (
        TextCleaner,
        TrimCleaner,
        CollapseWhitespaceCleaner,
        TableNormalizeCleaner,
        LemmatizeCleaner,
    )
}


def get_cleaner(name: str) -> TextCleaner:
    if name not in CLEANERS:
        raise KeyError(f"Unknown cleaner {name!r}. Available: {sorted(CLEANERS)}")
    return CLEANERS[name]
