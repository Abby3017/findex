"""Tests for the table reranking run. No model is downloaded."""

import json

import numpy as np
import pytest

from src import resource_usage
from src import run_table_rerank as run
from experiments.multihiertt.table_search import evaluation


def _make_data():
    texts = [
        "| | 2017 | 2016 |\n| Net sales | $10 | $9 |\n| Costs | 4 | 3 |",
        "Net income rose in 2017 because of lower taxes.",
        "The board approved a new share plan for employees.",
    ]
    return evaluation.EvaluationSet(
        name="tatqa",
        questions=["What were net sales in 2017?", "Who got the share plan?"],
        texts=texts,
        question_ids=["q1", "q2"],
        passage_ids=["a", "b", "c"],
        labels={"q1": {"a"}, "q2": {"c"}},
    )


class _FakeReranker:
    """Prefers long passages and counts its calls."""

    def __init__(self):
        self.calls = 0

    def score(self, pool, texts):
        self.calls += 1
        scores = [float(len(text)) for text in texts]
        return run.RerankRecord(pool.question_id, scores, 0.5, 40, 0)


def test_run_resumes_and_reports(tmp_path, monkeypatch):
    data = _make_data()
    monkeypatch.setattr(run, "_load_dataset", lambda name, folder: data)
    fake = _FakeReranker()
    assert run.rerank_dataset(data, "bge", fake, tmp_path, 1, lambda: 60)
    path = tmp_path / "scores" / "bge_tatqa.jsonl"
    with path.open("a", encoding="utf-8") as output:
        output.write('\n{"question_id": "q2", "sco')  # A session was cut here.
    assert run.rerank_dataset(data, "bge", fake, tmp_path, None, lambda: 60)
    assert fake.calls == 2
    assert set(run.load_records(tmp_path, "bge", "tatqa")) == {"q1", "q2"}
    loading = {"step": "load model", "model": "bge", "seconds": 3.0}
    loading["cpu_memory_gb"] = 1.0
    with (tmp_path / "sessions.jsonl").open("a", encoding="utf-8") as output:
        output.write("\n" + json.dumps(loading))
    run.write_report(tmp_path, tmp_path)
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "| tatqa | bge | 2 | search only |" in report
    assert "Wh per 1,000 questions" in report
    assert "| load model | bge |" in report
    rows = (tmp_path / "per_query.csv").read_text(encoding="utf-8")
    assert len(rows.splitlines()) == 3


def test_run_stops_when_time_is_up(tmp_path):
    fake = _FakeReranker()
    finished = run.rerank_dataset(
        _make_data(), "bge", fake, tmp_path, None, lambda: 0
    )
    assert not finished and fake.calls == 0


def test_mix_scores_goes_from_search_to_reranker():
    pool = run.Pool("q", "", ["a", "b"], [2.0, 1.0])
    record = run.RerankRecord("q", [-5.0, 5.0], 1.0, 1, 0)
    np.testing.assert_allclose(run.mix_scores(pool, record, 0.0), [1, 0])
    np.testing.assert_allclose(run.mix_scores(pool, record, 0.9), [0.1, 0.9])


def test_ndcg_matches_the_fixed_scoring():
    from experiments.multihiertt import score

    ranked = ["x", "a", "y", "b"]
    labels = {"q": {"a", "b", "c"}}
    expected = score.scores({"q": ranked}, labels)[0, 0]
    # pylint: disable-next=protected-access
    value, rank = run._ndcg_and_rank(ranked, labels["q"])
    assert value == pytest.approx(expected) and rank == 2


def test_usage_meter_measures_time():
    with resource_usage.UsageMeter() as meter:
        sum(range(1000))
    assert meter.usage.seconds > 0 and meter.usage.cpu_memory_gb > 0
    json.dumps(meter.usage.seconds)
