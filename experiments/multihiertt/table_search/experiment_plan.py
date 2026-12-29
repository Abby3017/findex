"""The experiments of this round. All versions were fixed before scoring."""

import dataclasses

from experiments.multihiertt.table_search import pieces
from experiments.multihiertt.table_search import pipeline

_Kind = pieces.PieceKind
_Style = pieces.ContextStyle
_ROWS_AND_TEXT = frozenset({_Kind.PARAGRAPH, _Kind.ROW})

START = pipeline.SearchConfig()
CLEANED = pipeline.SearchConfig(clean=True)
# Frozen on the development questions before the check on TAT-QA and FinQA.
# No version of ideas 2 to 5 passed the rule in run_experiments.py, so this
# is the cleaned setup, which already holds table rows and text windows.
FINAL = CLEANED


@dataclasses.dataclass(frozen=True)
class Experiment:
    """One version of one idea.

    Attributes:
        idea: The idea it belongs to, such as "3".
        name: A short description for the result tables.
        changes: The `SearchConfig` fields it sets.
    """

    idea: str
    name: str
    changes: dict[str, object]

    def apply(self, config: pipeline.SearchConfig) -> pipeline.SearchConfig:
        """Returns `config` with the changes of this experiment."""
        changes = dict(self.changes)
        added_kinds = changes.pop("add_main_kinds", frozenset())
        if added_kinds:
            changes["main_kinds"] = config.main_kinds | added_kinds
        return dataclasses.replace(config, **changes)


SINGLE_EXPERIMENTS = (
    Experiment(
        "2", "rows removed, text only",
        {"main_kinds": frozenset({_Kind.PARAGRAPH})},
    ),
    Experiment(
        "2", "+ embeddings of rows",
        {"embedding_kinds": frozenset({_Kind.ROW})},
    ),
    Experiment(
        "2", "+ embeddings of rows and text",
        {"embedding_kinds": _ROWS_AND_TEXT},
    ),
    Experiment(
        "3", "caption on every row", {"context_style": _Style.CAPTION}
    ),
    Experiment(
        "3", "caption, section, unit and years on every row",
        {"context_style": _Style.FULL},
    ),
    Experiment(
        "3", "+ one summary per table", {"extra_kind": _Kind.SUMMARY}
    ),
    Experiment(
        "4a", "row groups instead of rows",
        {"main_kinds": frozenset({_Kind.PARAGRAPH, _Kind.ROW_GROUP})},
    ),
    Experiment(
        "4a", "row groups compete with rows",
        {"add_main_kinds": frozenset({_Kind.ROW_GROUP})},
    ),
    Experiment(
        "4a", "+ row groups as a separate score",
        {"extra_kind": _Kind.ROW_GROUP},
    ),
    Experiment(
        "4b", "columns instead of rows",
        {"main_kinds": frozenset({_Kind.PARAGRAPH, _Kind.COLUMN})},
    ),
    Experiment(
        "4b", "columns compete with rows",
        {"add_main_kinds": frozenset({_Kind.COLUMN})},
    ),
    Experiment(
        "4b", "+ columns as a separate score", {"extra_kind": _Kind.COLUMN}
    ),
    Experiment(
        "5", "+ a quarter of the other kind", {"other_kind_bonus": 0.25}
    ),
    Experiment(
        "5", "+ half of the other kind", {"other_kind_bonus": 0.5}
    ),
    Experiment(
        "5", "table and text added in full", {"other_kind_bonus": 1.0}
    ),
)
