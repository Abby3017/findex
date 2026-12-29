"""Loads questions and labels, and scores rankings.

Ids are used only to look up labels. Passages are put in the order of a hash
of their text, so neither file order nor ids can break a tie.
"""

import dataclasses
import hashlib
import json
import pathlib

import numpy as np

from experiments.multihiertt import score as fixed_score

_DEV_DATASETS = ("multiheirtt", "convfinqa")
_CHECK_FILES = {
    "tatqa": ("tatqa_corpus", "tatqa_queries", "TATQA_qrels.tsv"),
    "finqa": ("finqa_corpus", "finqa_queries", "FinQA_qrels.tsv"),
}
_RANKING_DEPTH = 100
_BOOTSTRAP_ROUNDS = 2000


@dataclasses.dataclass
class EvaluationSet:
    """Questions, passages and labels of one dataset.

    Attributes:
        name: The dataset name.
        questions: The question texts.
        texts: The raw passage texts.
        question_ids: Ids in the order of `questions`, for labels only.
        passage_ids: Ids in the order of `texts`, for labels only.
        labels: The ids of the correct passages for every question id.
    """

    name: str
    questions: list[str]
    texts: list[str]
    question_ids: list[str]
    passage_ids: list[str]
    labels: dict[str, set[str]]


@dataclasses.dataclass(frozen=True)
class Result:
    """Scores of one setup.

    Attributes:
        ndcg: Mean nDCG@10.
        recall: Mean recall@100.
        first_correct: Share of questions with a correct passage first.
        any_in_ten: Share of questions with a correct passage in the top 10.
        ndcg_by_question: nDCG@10 of every question.
    """

    ndcg: float
    recall: float
    first_correct: float
    any_in_ten: float
    ndcg_by_question: np.ndarray


def _make_set(
    name: str,
    corpus: dict[str, str],
    questions: dict[str, str],
    labels: dict[str, set[str]],
) -> EvaluationSet:
    def text_hash(passage_id: str) -> str:
        return hashlib.sha256(corpus[passage_id].encode()).hexdigest()

    passage_ids = sorted(corpus, key=text_hash)
    question_ids = list(labels)
    return EvaluationSet(
        name=name,
        questions=[questions[i] for i in question_ids],
        texts=[corpus[i] for i in passage_ids],
        question_ids=question_ids,
        passage_ids=passage_ids,
        labels=labels,
    )


def load_dev_set(name: str) -> EvaluationSet:
    """Loads the development half of MultiHiertt or ConvFinQA.

    Args:
        name: "multiheirtt" or "convfinqa".

    Raises:
        ValueError: If the dataset has no development half.
    """
    if name not in _DEV_DATASETS:
        raise ValueError(f"{name!r} is not one of {_DEV_DATASETS}")
    corpus, questions, dev_labels, _ = fixed_score.load(name)
    return _make_set(name, corpus, questions, dev_labels)


def _read_texts(path: pathlib.Path) -> dict[str, str]:
    with path.open(encoding="utf-8") as lines:
        records = [json.loads(line) for line in lines]
    return {
        r["_id"]: f"{r.get('title') or ''}\n{r['text']}".strip()
        for r in records
    }


def load_check_set(name: str, data_dir: pathlib.Path) -> EvaluationSet:
    """Loads all labelled questions of TAT-QA or FinQA for the final check.

    Args:
        name: "tatqa" or "finqa".
        data_dir: Folder with the FinanceRAG challenge files. They are not
            part of this repository.
    """
    corpus_name, questions_name, labels_name = _CHECK_FILES[name]
    corpus = _read_texts(data_dir / f"{corpus_name}.jsonl" / "corpus.jsonl")
    questions = _read_texts(
        data_dir / f"{questions_name}.jsonl" / "queries.jsonl"
    )
    labels: dict[str, set[str]] = {}
    label_lines = (data_dir / labels_name).read_text(encoding="utf-8")
    for line in label_lines.splitlines()[1:]:
        question_id, passage_id, _ = line.split("\t")
        labels.setdefault(question_id, set()).add(passage_id)
    return _make_set(name, corpus, questions, labels)


def evaluate(data: EvaluationSet, scores: np.ndarray) -> Result:
    """Scores a ranking with the fixed scoring code of the project.

    Args:
        data: The evaluation set.
        scores: Array of shape (questions, passages), higher is better.
    """
    ranked = {}
    for question_id, row in zip(data.question_ids, scores):
        best = np.argsort(-row, kind="stable")[:_RANKING_DEPTH]
        ranked[question_id] = [data.passage_ids[index] for index in best]
    by_question = fixed_score.scores(ranked, data.labels)
    is_correct = [
        [passage in data.labels[q] for passage in ranked[q][:10]]
        for q in data.question_ids
    ]
    return Result(
        ndcg=by_question[:, 0].mean(),
        recall=by_question[:, 1].mean(),
        first_correct=float(np.mean([hits[0] for hits in is_correct])),
        any_in_ten=float(np.mean([any(hits) for hits in is_correct])),
        ndcg_by_question=by_question[:, 0],
    )


def difference_range(result: Result, base: Result) -> tuple[float, float]:
    """Returns the 95% bootstrap range of the nDCG gain over `base`."""
    gains = result.ndcg_by_question - base.ndcg_by_question
    generator = np.random.default_rng(0)
    samples = generator.choice(gains, (_BOOTSTRAP_ROUNDS, len(gains)))
    low, high = np.percentile(samples.mean(axis=1), [2.5, 97.5])
    return float(low), float(high)
