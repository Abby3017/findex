"""Pure-function tests for the Phoenix importer (no Phoenix server needed)."""

import pandas as pd
import pytest

from src.phoenix_import import (
    build_diffs, compare_configs, config_name, experiment_metrics,
    metric_annotations, span_attributes,
)


def row(**kw):
    base = {"dataset": "ds", "dense": "D2", "rerank": "R4", "query_id": "q1", "n_relevant": 1,
            "first_relevant_rank": 3, "pool_rank": 7, "rel_tokens_max": 900,
            "length_bucket": "513-1024", "ndcg@10": 0.5, "mrr@10": 1 / 3, "recall@10": 1.0,
            "hits@10": 1, "pool_recall@100": 1.0}
    return base | kw


def test_config_name():
    assert config_name("D2", "R0") == "D2"
    assert config_name("D2", "R4") == "D2+R4"


def test_span_attributes_flattens_documents_and_marks_missing_as_minus_one():
    docs = [{"document.id": "c1", "document.score": 0.9}, {"document.id": "c2", "document.score": 0.1}]
    a = span_attributes(row(first_relevant_rank=float("nan"), pool_rank=None), "what is x", docs)
    assert a["config"] == "D2+R4" and a["input.value"] == "what is x"
    assert a["first_relevant_rank"] == -1 and a["pool_rank"] == -1
    assert a["retrieval.documents.1.document.id"] == "c2"
    assert a["length_bucket"] == "513-1024"


def test_metric_annotations_hit_flag():
    assert metric_annotations(row())["hit@10"] == 1.0
    ann = metric_annotations(row(**{"hits@10": 0}))
    assert ann["hit@10"] == 0.0 and ann["ndcg@10"] == 0.5


def test_experiment_metrics_hand_computed():
    ev = experiment_metrics()
    out = {"retrieved": ["a", "b", "c"], "pool_recall@100": 0.75}
    exp = {"relevant_ids": ["c"]}
    assert ev["ndcg@10"](out, exp) == pytest.approx(0.5)  # 1/log2(4)
    assert ev["mrr@10"](out, exp) == pytest.approx(1 / 3)
    assert ev["hit@10"](out, exp) == 1.0 and ev["recall@10"](out, exp) == 1.0
    assert ev["pool_recall@100"](out, exp) == 0.75


def frame():
    return pd.DataFrame([
        row(dense="D0", rerank="R0", query_id="q1", **{"hits@10": 0, "ndcg@10": 0.0}),
        row(dense="D2", rerank="R0", query_id="q1", **{"hits@10": 1, "ndcg@10": 1.0}),  # rescue
        row(dense="D0", rerank="R0", query_id="q2", **{"hits@10": 1, "ndcg@10": 1.0}),
        row(dense="D2", rerank="R0", query_id="q2", **{"hits@10": 0, "ndcg@10": 0.0}),  # regression
        row(dense="D0", rerank="R0", query_id="q3", **{"hits@10": 1, "ndcg@10": 0.5}),
        row(dense="D2", rerank="R0", query_id="q3", **{"hits@10": 1, "ndcg@10": 0.5}),  # same
    ])


def test_compare_configs_rescue_regression_same():
    d = compare_configs(frame(), ("D0", "R0"), ("D2", "R0")).set_index("query_id")
    assert d.loc["q1", "status"] == "rescue" and d.loc["q1", "delta"] == 1.0
    assert d.loc["q2", "status"] == "regression" and d.loc["q2", "delta"] == -1.0
    assert d.loc["q3", "status"] == "same-hit" and d.loc["q3", "delta"] == 0.0


def test_compare_configs_ignores_queries_missing_from_one_side():
    pq = frame()
    pq = pq[~((pq["query_id"] == "q3") & (pq["dense"] == "D2"))]
    assert set(compare_configs(pq, ("D0", "R0"), ("D2", "R0"))["query_id"]) == {"q1", "q2"}


def test_build_diffs_adds_dataset_and_skips_missing_configs():
    diffs = build_diffs(frame())
    assert set(diffs["dataset"]) == {"ds"}
    assert set(diffs["new"]) == {"D2"}  # only D0 and D2 exist, so only D0->D2 is produced
