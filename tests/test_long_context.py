"""Tests for the long-context pipeline pieces that run without any model download."""

import pytest
from llama_index.core.embeddings import MockEmbedding
from llama_index.core.schema import Document

import src.retrieval.indexing as indexing
from src.evaluate import bootstrap_ci
from src.retrieval.indexing import DenseIndexer, index_dir_for
from src.run_long_context_benchmark import (
    ScoreCache, aggregate, length_bucket, make_row,
)


class StubEmbedding(MockEmbedding):
    """Deterministic fake embedder with the attributes DenseIndexer reads."""

    max_length: int = 512


@pytest.fixture
def stub_embedder(monkeypatch):
    def factory(model_name, max_length=None, **_):
        return StubEmbedding(embed_dim=8, max_length=max_length or 512)

    monkeypatch.setattr(indexing, "HuggingFaceEmbedding", factory)


def docs():
    return [Document(id_=f"c{i}", text=f"chunk number {i} " * (i + 1)) for i in range(3)]


# --- bootstrap_ci -----------------------------------------------------------
def test_bootstrap_ci_constant_improvement_has_tight_positive_ci():
    a, b = [0.2, 0.4, 0.6, 0.8], [0.3, 0.5, 0.7, 0.9]  # every query +0.1
    ci = bootstrap_ci(a, b, n=200, seed=0)
    assert ci["delta"] == pytest.approx(0.1)
    assert ci["lo"] == pytest.approx(0.1) and ci["hi"] == pytest.approx(0.1)


def test_bootstrap_ci_mixed_differences_straddle_zero():
    ci = bootstrap_ci([0, 1, 0, 1], [1, 0, 1, 0], n=500, seed=0)  # diffs +1,-1,+1,-1
    assert ci["delta"] == 0.0
    assert ci["lo"] < 0 < ci["hi"]


def test_bootstrap_ci_rejects_unpaired():
    with pytest.raises(ValueError):
        bootstrap_ci([1.0], [1.0, 2.0])


# --- index path / metadata ---------------------------------------------------
def test_index_dir_is_model_aware():
    a = index_dir_for("finqa", "dense", "BAAI/bge-m3", 2048, "trim")
    b = index_dir_for("finqa", "dense", "BAAI/bge-base-en-v1.5", 512, "trim")
    assert a.name == "finqa__dense__bge-m3__L2048__trim"
    assert a != b


def test_npy_roundtrip_and_mismatch_raises(stub_embedder, tmp_path):
    ix = DenseIndexer(model_name="stub/a", max_length=2048, persist_format="npy", device="cpu")
    ix.build(docs(), persist_dir=tmp_path)
    assert (tmp_path / "embeddings.npy").exists() and (tmp_path / "index_meta.json").exists()

    same = DenseIndexer(model_name="stub/a", max_length=2048, device="cpu")
    same.load(tmp_path, documents=docs())  # same settings: loads without re-embedding
    assert len(same.retrieve("chunk", top_k=3)) == 3

    for bad in (
        {"model_name": "stub/b", "max_length": 2048},  # other model
        {"model_name": "stub/a", "max_length": 512},  # other window
    ):
        other = DenseIndexer(device="cpu", **bad)
        with pytest.raises(ValueError, match="does not match"):
            other.load(tmp_path, documents=docs())


def test_load_with_wrong_corpus_raises(stub_embedder, tmp_path):
    ix = DenseIndexer(model_name="stub/a", max_length=512, persist_format="npy", device="cpu")
    ix.build(docs(), persist_dir=tmp_path)
    with pytest.raises(ValueError, match="not in the supplied corpus"):
        ix.load(tmp_path, documents=[Document(id_="zzz", text="x")])


# --- benchmark helpers -------------------------------------------------------
def test_length_bucket_edges():
    assert [length_bucket(n) for n in (512, 513, 1024, 1025, 2048, 2049)] == [
        "<=512", "513-1024", "513-1024", "1025-2048", "1025-2048", ">2048",
    ]


def test_make_row_and_aggregate_hand_computed():
    pool = ["a", "b", "c", "d"]
    row = make_row("ds", "D0", "R0", "q1", pool, {"c"}, pool, {"c": 700}, eval_k=10)
    assert row["first_relevant_rank"] == 3 and row["pool_rank"] == 3
    assert row["ndcg@10"] == pytest.approx(0.5)  # 1/log2(4)
    assert row["mrr@10"] == pytest.approx(1 / 3)
    assert row["length_bucket"] == "513-1024"
    assert row["pool_recall@10"] == 1.0
    miss = make_row("ds", "D0", "R0", "q2", pool, {"zzz"}, pool, {}, eval_k=10)
    agg = aggregate([row, miss], 10)
    assert agg["n_evaluated_queries"] == 2 and agg["n_zero_hit_queries"] == 1
    assert agg["ndcg@10"] == pytest.approx(0.25)


def test_score_cache_persists_and_survives_torn_line(tmp_path):
    cfg = {"model": "x/rr", "max_length": 2048}
    c = ScoreCache(tmp_path, cfg, "trim")
    c.put("ds", "q1", "c1", 0.5)
    c.flush()
    with c.path.open("a") as f:
        f.write('{"d": "ds", "q": "q1", "c": "c2", "s"')  # session cut mid-write
    again = ScoreCache(tmp_path, cfg, "trim")
    assert again.scores == {("ds", "q1", "c1"): 0.5}
