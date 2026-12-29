"""Cuts parsed passages into the pieces that are searched (ideas 2 to 4)."""

import dataclasses
import enum

from experiments.multihiertt.table_search import table_parser

_MAX_GROUP_ROWS = 12
_MIN_GROUP_ROWS = 3
_WINDOW_WORDS = 128
_WINDOW_OVERLAP = 64


class PieceKind(enum.Enum):
    """What a piece was made from."""

    PARAGRAPH = "paragraph"
    ROW = "row"
    ROW_GROUP = "row group"
    COLUMN = "column"
    SUMMARY = "table summary"


class ContextStyle(enum.Enum):
    """Which context line is put in front of a table piece (idea 3)."""

    NONE = "none"
    CAPTION = "caption"
    FULL = "caption, section, unit and years"


@dataclasses.dataclass(frozen=True)
class Piece:
    """A searchable text and the way back to its source.

    Attributes:
        text: The text that is searched.
        kind: What the piece was made from.
        passage_index: Position of the passage in the evaluation set.
        table_index: Position of the table in the passage, or None.
        row_range: First and last body row covered, or None.
    """

    text: str
    kind: PieceKind
    passage_index: int
    table_index: int | None = None
    row_range: tuple[int, int] | None = None


def split_words(text: str, size: int, overlap: int) -> list[str]:
    """Cuts `text` into windows of `size` words that share `overlap` words."""
    words = text.split()
    last_start = max(1, len(words) - overlap)
    starts = range(0, last_start, size - overlap)
    return [" ".join(words[start : start + size]) for start in starts]


def _context_line(table: table_parser.Table, style: ContextStyle) -> str:
    if style is ContextStyle.NONE:
        return ""
    if style is ContextStyle.CAPTION:
        return table.caption
    unit = "" if table.unit == "unknown" else f"in {table.unit}s"
    years = " ".join(sorted(table.years))
    return " ".join([table.section, table.caption, unit, years])


def _row_text(row: table_parser.TableRow, headers: list[str]) -> str:
    """Writes a row as "parent label | header: value; header: value"."""
    pairs = []
    for index, value in enumerate(row.values):
        if value:
            header = headers[index] if index < len(headers) else ""
            pairs.append(f"{header}: {value}")
    return f"{row.parent} {row.label} | " + "; ".join(pairs)


def group_rows(rows: list[table_parser.TableRow]) -> list[tuple[int, int]]:
    """Finds natural row groups.

    Rows under the same heading form a group. Without headings, neighbouring
    rows with the same label do. Small groups are joined with the next one and
    long groups are cut by row count.

    Args:
        rows: The body rows of a table.

    Returns:
        The first and last row index of every group.
    """
    if len(rows) <= _MAX_GROUP_ROWS:
        return [(0, len(rows) - 1)] if rows else []
    has_headings = any(row.parent for row in rows)
    keys = [row.parent if has_headings else row.label for row in rows]
    groups, first = [], 0
    for index in range(1, len(rows) + 1):
        is_end = index == len(rows) or keys[index] != keys[index - 1]
        if is_end and (index - first >= _MIN_GROUP_ROWS or index == len(rows)):
            for start in range(first, index, _MAX_GROUP_ROWS):
                end = min(start + _MAX_GROUP_ROWS, index) - 1
                groups.append((start, end))
            first = index
    return groups


def _row_pieces(
    table: table_parser.Table, context: str, passage: int, table_index: int
) -> list[Piece]:
    return [
        Piece(
            text=f"{context} {table.corner} {_row_text(row, table.headers)}",
            kind=PieceKind.ROW,
            passage_index=passage,
            table_index=table_index,
            row_range=(index, index),
        )
        for index, row in enumerate(table.rows)
    ]


def _group_pieces(
    table: table_parser.Table, context: str, passage: int, table_index: int
) -> list[Piece]:
    header = " | ".join([table.corner, *table.headers])
    result = []
    for first, last in group_rows(table.rows):
        lines = [
            " | ".join([f"{row.parent} {row.label}", *row.values])
            for row in table.rows[first : last + 1]
        ]
        result.append(
            Piece(
                text="\n".join([context, header, *lines]),
                kind=PieceKind.ROW_GROUP,
                passage_index=passage,
                table_index=table_index,
                row_range=(first, last),
            )
        )
    return result


def _column_pieces(
    table: table_parser.Table, context: str, passage: int, table_index: int
) -> list[Piece]:
    result = []
    for column, header in enumerate(table.headers):
        cells = [
            f"{row.parent} {row.label}: {row.values[column]}"
            for row in table.rows
            if column < len(row.values) and row.values[column]
        ]
        if cells:
            result.append(
                Piece(
                    text=f"{context} {table.corner} {header} | "
                    + "; ".join(cells),
                    kind=PieceKind.COLUMN,
                    passage_index=passage,
                    table_index=table_index,
                    row_range=(0, len(table.rows) - 1),
                )
            )
    return result


def _summary_piece(
    table: table_parser.Table, passage: int, table_index: int
) -> Piece:
    """Describes a whole table: context, columns and row labels, no values."""
    labels = "; ".join(f"{row.parent} {row.label}" for row in table.rows)
    headers = " | ".join([table.corner, *table.headers])
    context = _context_line(table, ContextStyle.FULL)
    return Piece(
        text=f"{context} | {headers} | {labels}",
        kind=PieceKind.SUMMARY,
        passage_index=passage,
        table_index=table_index,
        row_range=(0, len(table.rows) - 1),
    )


def build_pieces(
    passages: list[table_parser.ParsedPassage],
    kinds: frozenset[PieceKind],
    context_style: ContextStyle = ContextStyle.NONE,
) -> list[Piece]:
    """Cuts every passage into the requested kinds of pieces.

    Args:
        passages: The parsed passages.
        kinds: Which pieces to make.
        context_style: The context line put in front of rows, groups and
            columns.

    Returns:
        All pieces, ordered by passage.
    """
    builders = {
        PieceKind.ROW: _row_pieces,
        PieceKind.ROW_GROUP: _group_pieces,
        PieceKind.COLUMN: _column_pieces,
    }
    result = []
    for passage_index, passage in enumerate(passages):
        if PieceKind.PARAGRAPH in kinds:
            for paragraph in passage.paragraphs:
                for window in split_words(
                    paragraph, _WINDOW_WORDS, _WINDOW_OVERLAP
                ):
                    result.append(
                        Piece(window, PieceKind.PARAGRAPH, passage_index)
                    )
        for table_index, table in enumerate(passage.tables):
            context = _context_line(table, context_style)
            for kind, builder in builders.items():
                if kind in kinds:
                    result += builder(
                        table, context, passage_index, table_index
                    )
            if PieceKind.SUMMARY in kinds:
                result.append(
                    _summary_piece(table, passage_index, table_index)
                )
    return result
