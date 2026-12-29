"""Puts cleaning, pieces, signals and pooling together into one search."""

import dataclasses
import functools
import pathlib

import numpy as np

from experiments.multihiertt.table_search import bm25
from experiments.multihiertt.table_search import evaluation
from experiments.multihiertt.table_search import pieces as pieces_lib
from experiments.multihiertt.table_search import ranking
from experiments.multihiertt.table_search import signals
from experiments.multihiertt.table_search import table_parser
from experiments.multihiertt.table_search import text_cleanup

_Kind = pieces_lib.PieceKind
_WINDOW_WORDS = 128
_WINDOW_OVERLAP = 64


@dataclasses.dataclass(frozen=True)
class SearchConfig:
    """Settings of one experiment. The defaults are the starting setup.

    Attributes:
        clean: Idea 1, repair and normalise text and numbers.
        main_kinds: Pieces that compete for the best piece of a passage.
        context_style: Idea 3, the context line on table pieces.
        extra_kind: Ideas 3 and 4, a kind of piece scored on its own.
        extra_weight: Weight of the extra score.
        other_kind_bonus: Idea 5, share of the weaker of table and text.
        embedding_kinds: Idea 2, pieces that are also searched by embedding.
        embedding_weight: Weight of the embedding score.
    """

    clean: bool = False
    main_kinds: frozenset[_Kind] = frozenset({_Kind.PARAGRAPH, _Kind.ROW})
    context_style: pieces_lib.ContextStyle = pieces_lib.ContextStyle.NONE
    extra_kind: _Kind | None = None
    extra_weight: float = 0.5
    other_kind_bonus: float = 0.0
    embedding_kinds: frozenset[_Kind] = frozenset()
    embedding_weight: float = 0.5


class TableSearch:
    """Scores every passage of an evaluation set for every question.

    Results that several experiments share are computed once.
    """

    def __init__(
        self, data: evaluation.EvaluationSet, cache_dir: pathlib.Path
    ) -> None:
        """Prepares a search over `data`.

        Args:
            data: The questions and passages.
            cache_dir: Folder for embedding vectors.
        """
        self._data = data
        self._cache_dir = cache_dir
        self._damaged = text_cleanup.has_lost_punctuation(data.texts)
        self._passage_count = len(data.texts)

    @functools.cache
    def _questions(self, clean: bool) -> list[str]:
        questions = [
            text_cleanup.clean_text(text) for text in self._data.questions
        ]
        if clean and self._damaged:
            questions = [text_cleanup.repair_punctuation(q) for q in questions]
        return questions

    @functools.cache
    def _passages(self, clean: bool) -> list[table_parser.ParsedPassage]:
        return [
            table_parser.parse_passage(text, clean, self._damaged)
            for text in self._data.texts
        ]

    @functools.cache
    def _full_texts(self, clean: bool) -> list[str]:
        """Returns whole passages in reading form, with cleaned tables."""
        texts = []
        for raw, passage in zip(self._data.texts, self._passages(clean)):
            if not clean:
                texts.append(text_cleanup.clean_text(raw))
                continue
            parts = list(passage.paragraphs)
            for table in passage.tables:
                parts.append(" | ".join([table.corner, *table.headers]))
                parts += [
                    " | ".join([row.parent, row.label, *row.values])
                    for row in table.rows
                ]
            texts.append("\n".join(parts))
        return texts

    @functools.cache
    def _pieces(
        self,
        clean: bool,
        kinds: frozenset[_Kind],
        style: pieces_lib.ContextStyle,
    ) -> list[pieces_lib.Piece]:
        return pieces_lib.build_pieces(self._passages(clean), kinds, style)

    @functools.cache
    def _shared_scores(self, clean: bool) -> np.ndarray:
        """Adds the scores that no table idea changes."""
        questions = self._questions(clean)
        texts = self._full_texts(clean)
        windows, owners = [], []
        for index, text in enumerate(texts):
            parts = pieces_lib.split_words(
                text, _WINDOW_WORDS, _WINDOW_OVERLAP
            )
            windows += parts
            owners += [index] * len(parts)
        window_scores = ranking.best_per_passage(
            bm25.score_texts(questions, windows),
            np.array(owners),
            self._passage_count,
        )
        label_scores = signals.score_quoted_labels(
            questions, self._passages(clean)
        )
        pair_scores = signals.score_nearby_pairs(questions, texts)
        return (
            ranking.scale_by_best(window_scores)
            + ranking.scale_by_best(label_scores)
            + ranking.scale_by_best(pair_scores)
        )

    @functools.cache
    def _piece_scores(
        self,
        clean: bool,
        kinds: frozenset[_Kind],
        style: pieces_lib.ContextStyle,
        bonus: float,
    ) -> np.ndarray:
        pieces = self._pieces(clean, kinds, style)
        scores = bm25.score_texts(
            self._questions(clean), [piece.text for piece in pieces]
        )
        pooled = ranking.pool_pieces(
            scores, pieces, self._passage_count, bonus
        )
        return ranking.scale_by_best(pooled)

    @functools.cache
    def _embedding_scores(
        self,
        clean: bool,
        kinds: frozenset[_Kind],
        style: pieces_lib.ContextStyle,
        bonus: float,
    ) -> np.ndarray:
        # Imported here because loading the model library takes seconds.
        # pylint: disable-next=import-outside-toplevel
        from experiments.multihiertt.table_search import embeddings

        pieces = self._pieces(clean, kinds, style)
        scores = embeddings.score_texts(
            self._questions(clean),
            [piece.text for piece in pieces],
            self._cache_dir,
        )
        pooled = ranking.pool_pieces(
            np.maximum(scores, 0), pieces, self._passage_count, bonus
        )
        # Cosine scores are all alike, so the 100th best counts as zero.
        floor = -np.sort(-pooled, axis=1)[:, 99:100]
        return ranking.scale_by_best(np.maximum(pooled - floor, 0))

    def search(self, config: SearchConfig) -> np.ndarray:
        """Returns scores of shape (questions, passages) for a setup."""
        scores = self._shared_scores(config.clean) + self._piece_scores(
            config.clean,
            config.main_kinds,
            config.context_style,
            config.other_kind_bonus,
        )
        if config.extra_kind is not None:
            scores = scores + config.extra_weight * self._piece_scores(
                config.clean,
                frozenset({config.extra_kind}),
                config.context_style,
                0.0,
            )
        if config.embedding_kinds:
            scores = scores + config.embedding_weight * self._embedding_scores(
                config.clean,
                config.embedding_kinds,
                config.context_style,
                config.other_kind_bonus,
            )
        factors = signals.year_factors(
            self._questions(config.clean), self._full_texts(config.clean)
        )
        return scores * factors

    def pieces_per_passage(self, config: SearchConfig) -> float:
        """Returns how many pieces a passage has on average in a setup."""
        kinds = set(config.main_kinds)
        if config.extra_kind is not None:
            kinds.add(config.extra_kind)
        pieces = self._pieces(
            config.clean, frozenset(kinds), config.context_style
        )
        return len(pieces) / self._passage_count
