"""Reads passages into paragraphs and tables with headers and context."""

import dataclasses
import re

from experiments.multihiertt.table_search import text_cleanup

_MAX_HEADER_ROWS = 4
_MAX_CAPTION_WORDS = 15


@dataclasses.dataclass
class TableRow:
    """One body row.

    Attributes:
        parent: The heading row above it, such as "Equity", or "".
        label: The first cell.
        values: The other cells, aligned with `Table.headers`.
    """

    parent: str
    label: str
    values: list[str]


@dataclasses.dataclass
class Table:
    """A table with the context that explains it.

    Attributes:
        corner: Header text above the row labels.
        headers: One text per value column, all header levels joined.
        rows: Body rows in reading order.
        caption: The end of the line before the table, or "".
        caption_source: "title" for a printed title, "guessed" for any other
            preceding line, or "none".
        section: The closest short heading above the table, or "".
        unit: The stated scale, or "unknown".
    """

    corner: str
    headers: list[str]
    rows: list[TableRow]
    caption: str = ""
    caption_source: str = "none"
    section: str = ""
    unit: str = "unknown"

    @property
    def years(self) -> set[str]:
        """The years named in the headers and row labels."""
        labels = " ".join(f"{row.parent} {row.label}" for row in self.rows)
        return text_cleanup.find_years(" ".join(self.headers) + " " + labels)


@dataclasses.dataclass
class ParsedPassage:
    """A passage split into its paragraphs and tables."""

    paragraphs: list[str]
    tables: list[Table]


def _is_table_line(line: str) -> bool:
    return line.startswith("|") or " | " in line


def _is_rule(line: str) -> bool:
    return bool(re.fullmatch(r"[-\s|]*-{3}[-\s|]*", line))


def _split_cells(line: str) -> list[str]:
    if line.startswith("|"):
        line = line.strip().strip("|")
    return [" ".join(cell.split()) for cell in line.split("|")]


def _is_amount(cell: str) -> bool:
    has_word = re.search(r"[A-Za-z]{3}", cell)
    is_year = re.fullmatch(r"\D*(?:19|20)\d\d\D*", cell)
    return bool(re.search(r"\d", cell)) and not has_word and not is_year


def _count_header_rows(rows: list[list[str]]) -> int:
    """Counts leading rows that hold words or years but no amounts."""
    count = 1
    for row in rows[1:_MAX_HEADER_ROWS]:
        filled = [cell for cell in row[1:] if cell]
        if not filled or any(_is_amount(cell) for cell in filled):
            break
        count += 1
    return count


def _join_header_levels(rows: list[list[str]], width: int) -> list[str]:
    headers = []
    for column in range(width):
        levels = [r[column] for r in rows if column < len(r) and r[column]]
        headers.append(" ".join(dict.fromkeys(levels)))
    return headers


def _build_table(
    rows: list[list[str]], header_count: int | None, damaged: bool, clean: bool
) -> Table:
    """Builds a table from its cell rows.

    Args:
        rows: Every row, header rows first.
        header_count: Number of header rows if a rule line marked them.
        damaged: Whether dashes were lost and must be restored.
        clean: Whether footnote marks and repeated values are removed.
    """
    if header_count is None:
        header_count = _count_header_rows(rows)
    width = max(len(row) for row in rows)
    headers = _join_header_levels(rows[:header_count], width)
    if clean:
        headers = [text_cleanup.clean_label(header) for header in headers]
    body, parent = [], ""
    for row in rows[header_count:]:
        label, values = row[0], row[1:]
        if damaged:
            values = [text_cleanup.repair_cell(value) for value in values]
        if clean:
            label = text_cleanup.clean_label(label)
            values = [text_cleanup.clean_cell(value) for value in values]
        if not any(values):
            parent = label
            continue
        body.append(TableRow(parent=parent, label=label, values=values))
        if label.lower().startswith("total"):
            parent = ""
    return Table(corner=headers[0], headers=headers[1:], rows=body)


def _add_context(table: Table, lines_before: list[str]) -> None:
    """Fills caption, section and unit from the text above the table."""
    if lines_before:
        last = lines_before[-1]
        table.caption = " ".join(last.split()[-_MAX_CAPTION_WORDS:])
        is_title = re.match(r"table \d+", last, re.IGNORECASE)
        table.caption_source = "title" if is_title else "guessed"
    for line in reversed(lines_before[:-1]):
        if len(line.split()) <= 10 and not line.rstrip().endswith("."):
            table.section = line.strip()
            break
    context = " ".join([table.corner, *table.headers, *lines_before[-1:]])
    table.unit = text_cleanup.find_unit(context)


def parse_passage(text: str, clean: bool, damaged: bool) -> ParsedPassage:
    """Splits a passage into paragraphs and tables.

    Args:
        text: The raw passage.
        clean: Whether to apply the number and label clean-up (idea 1).
        damaged: Whether the collection lost its Unicode punctuation. Only
            used when `clean` is set.

    Returns:
        The paragraphs and tables in reading order.
    """
    text = text_cleanup.clean_text(text)
    damaged = damaged and clean
    paragraphs, tables = [], []
    text_lines: list[str] = []
    all_lines_before: list[str] = []
    table_rows: list[list[str]] = []
    header_count = None

    def finish_table() -> None:
        nonlocal table_rows, header_count
        if table_rows:
            table = _build_table(table_rows, header_count, damaged, clean)
            _add_context(table, all_lines_before)
            tables.append(table)
        table_rows, header_count = [], None

    def finish_paragraph() -> None:
        nonlocal text_lines
        if text_lines:
            paragraphs.append(" ".join(text_lines))
        text_lines = []

    for line in text.split("\n"):
        if _is_rule(line):
            header_count = len(table_rows) or None
        elif _is_table_line(line):
            finish_paragraph()
            table_rows.append(_split_cells(line))
        elif line.strip():
            finish_table()
            if damaged:
                line = text_cleanup.repair_punctuation(line)
            text_lines.append(line)
            all_lines_before.append(line)
    finish_table()
    finish_paragraph()
    return ParsedPassage(paragraphs=paragraphs, tables=tables)
