"""Cleans passages once, before anything is indexed (idea 1).

ConvFinQA and FinQA lost the backslash-u of their Unicode escapes, so an em
dash (U+2014) became the number 2014 and an apostrophe (U+2019) became 2019.
Those false years look real to a search engine and must be repaired first.
"""

import dataclasses
import re

_DASH = "\u2014"
_TEMPORAL_WORDS = frozenset(
    "in of on at by to from for since until through during before after "
    "between and or the fiscal calendar year years quarter ended ending "
    "january february march april may june july august september october "
    "november december".split()
)
_UNIT_SCALES = {"thousand": 1e3, "million": 1e6, "billion": 1e9}
_UNIT_PATTERN = re.compile(
    r"\b(?:in|of|\$)\s+(?:us\s+|u\.s\.\s+)?(?:dollars\s+in\s+)?"
    r"(thousand|million|billion)s?\b",
    re.IGNORECASE,
)
_YEAR_PATTERN = re.compile(r"\b(?:19|20)\d\d\b")


@dataclasses.dataclass(frozen=True)
class Number:
    """A table value in a form that can be compared and calculated with.

    Attributes:
        raw: The text as printed.
        value: The number after signs, percent and unit are applied, or None
            when the cell is empty or a dash.
        unit: "percent", "thousand", "million", "billion" or "unknown".
    """

    raw: str
    value: float | None
    unit: str


def find_years(text: str) -> set[str]:
    """Returns the four-digit years named in `text`."""
    return set(_YEAR_PATTERN.findall(text))


def find_unit(text: str) -> str:
    """Returns the scale stated in `text`, such as "million", or "unknown"."""
    match = _UNIT_PATTERN.search(text)
    return match.group(1).lower() if match else "unknown"


def parse_number(cell: str, table_unit: str = "unknown") -> Number | None:
    """Turns a printed table value into a `Number`.

    Args:
        cell: The cell text, for example "$ (1,200)" or "12%".
        table_unit: The unit stated once for the whole table. It is not
            applied to percentages. An unknown unit leaves the value unscaled.

    Returns:
        The parsed number, or None when the cell is not a number.
    """
    text = cell.strip()
    if text in {_DASH, "-", "\u2013"}:
        return Number(raw=cell, value=None, unit=table_unit)
    match = re.fullmatch(
        r"[$\u20ac\u00a3]?\s*(\()?\s*[$\u20ac\u00a3]?\s*(-)?\s*[$\u20ac\u00a3]?"
        r"\s*(\d[\d,]*(?:\.\d+)?|\.\d+)\s*(%)?\s*\)?\s*(%)?",
        text,
    )
    if not match:
        return None
    value = float(match.group(3).replace(",", ""))
    if match.group(1) or match.group(2):
        value = -value
    if match.group(4) or match.group(5):
        return Number(raw=cell, value=value / 100, unit="percent")
    scale = _UNIT_SCALES.get(table_unit, 1.0)
    return Number(raw=cell, value=value * scale, unit=table_unit)


def has_lost_punctuation(texts: list[str]) -> bool:
    """Tells whether a collection shows the damaged Unicode escapes.

    A collection is damaged when "company 2019s" is common and no real em dash
    is left anywhere.

    Args:
        texts: All passages of the collection.
    """
    broken = sum(len(re.findall(r"[a-z] 2019s\b", text)) for text in texts)
    return broken > 0.01 * len(texts) and not any(_DASH in t for t in texts)


def repair_punctuation(text: str) -> str:
    """Restores quotes, apostrophes and dashes in running text.

    A lone 2013 or 2014 becomes a dash only between words that cannot
    introduce a date, so "in 2014" and "december 31 , 2014" are kept.
    """
    text = re.sub(r"(?<=\w) 2019(s|t|re|ve|ll|d|m)\b", r"'\1", text)
    text = re.sub(r"\b201c\s*(?=\w)", '"', text)
    text = re.sub(r"\s*\b201d\b", '"', text)

    def replace_dash(match: re.Match[str]) -> str:
        if match.group(1).lower() in _TEMPORAL_WORDS:
            return match.group(0)
        return f"{match.group(1)} {_DASH} "

    return re.sub(
        r"\b([a-zA-Z]{2,}) 201[34] (?=[a-zA-Z(])(?!and\b|compared\b)",
        replace_dash,
        text,
    )


def repair_cell(cell: str) -> str:
    """Restores a dash that a body cell shows as 2013 or 2014."""
    return _DASH if re.fullmatch(r"\$?\s*201[34]\s*%?", cell) else cell


def clean_cell(cell: str) -> str:
    """Removes the repeated bracket form: "$ -6731 ( 6731 )" is "$ -6731"."""
    return re.sub(
        r"(-?[\d.,]+(?:\s*%)?)\s*\(\s*[\d.,]+\s*%?\s*\)$", r"\1", cell
    )


def clean_label(label: str) -> str:
    """Removes footnote marks: "Occupancy-2" and "Total (a)(b)"."""
    label = re.sub(r"(?:\s*\((?:\d{1,2}|[a-z])\))+\s*(?=:|$)", "", label)
    return re.sub(r"(?<=[A-Za-z0-9).])-\d{1,2}$", "", label).strip(" :")


def clean_text(text: str) -> str:
    """Splits glued words and dates and drops control characters."""
    text = text.replace("\x80\x99", "'")
    text = re.sub("[\x80-\x9f]+", " ", text)
    text = re.sub(r"\b(\d{1,2})((?:19|20)\d\d)\b", r"\1 \2", text)
    text = re.sub(r"(?<=[a-z)])(?=(?:19|20)\d\d\b)", " ", text)
    return re.sub(r"(?<=[a-z])(?=[A-Z][a-z])", " ", text)
