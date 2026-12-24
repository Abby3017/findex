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


# --- --finder-context (FinDER context-aware mode) ----------------------------
import argparse  # noqa: E402

import pandas as pd  # noqa: E402

from src.data_reader import Dataset  # noqa: E402
from src.run_long_context_benchmark import (  # noqa: E402
    Runner, blend_rank, filter_pool, fuse_stage1,
)


def test_fuse_stage1_alpha_020_hand_computed():
    # dense mm: a=1, b=0.5, c=0 ; bm25 mm: c=1, a=0 (b absent)
    fused = dict(fuse_stage1([("a", 2.0), ("b", 1.5), ("c", 1.0)], [("c", 4.0), ("a", 2.0)], alpha=0.2))
    assert fused == pytest.approx({"a": 0.8, "b": 0.4, "c": 0.2})
    assert [c for c, _ in fuse_stage1([("a", 2.0), ("b", 1.5), ("c", 1.0)], [("c", 4.0), ("a", 2.0)],
                                      top_k=2)] == ["a", "b"]


def test_blend_rank_beta_hand_computed():
    pool = ["x", "y", "z"]
    rr = {"x": 0.0, "y": 10.0, "z": 5.0}            # mm: 0, 1, .5
    s1 = {"x": 1.0, "y": 0.0, "z": 0.5, "w": 0.2}  # mm over full pool: 1, 0, .5
    assert blend_rank(pool, s1, rr, beta=0.0) == ["y", "z", "x"]
    # beta=.1: x=.1, y=.9, z=.5 ; beta=.95: x=.9525.. beats y=.05
    assert blend_rank(pool, s1, rr, beta=0.1) == ["y", "z", "x"]
    assert blend_rank(pool, s1, rr, beta=0.95)[0] == "x"


def test_filter_pool_ticker_and_fallback():
    pool = ["AAPL_1", "MSFT_1", "AAPL_2"]
    assert filter_pool(pool, "Apple AAPL capex guidance") == ["AAPL_1", "AAPL_2"]
    assert filter_pool(pool, "capex guidance for nobody") == pool          # no ticker detected
    assert filter_pool(["MSFT_1"], "AAPL capex") == ["MSFT_1"]              # empty -> keep pool


def test_score_cache_title_tag_separates_files(tmp_path):
    cfg = {"model": "x/rr", "max_length": 512}
    plain, titled = ScoreCache(tmp_path, cfg, "trim"), ScoreCache(tmp_path, cfg, "trim", tag="title")
    assert plain.path != titled.path and plain.path.name == "rr__L512__mp0__trim.jsonl"
    plain.put("d", "q", "c", 1.0)
    plain.flush()
    assert ScoreCache(tmp_path, cfg, "trim", tag="title").scores == {}


def test_finder_context_end_to_end_with_stubs(stub_embedder, tmp_path):
    corpus = [Document(id_=i, text=t, metadata={"title": ti}) for i, t, ti in [
        ("AAPL_1", "iphone revenue grew", "AAPL Revenue"), ("AAPL_2", "supply chain risk", "AAPL Risk"),
        ("MSFT_1", "azure revenue grew", "MSFT Revenue"), ("MSFT_2", "cloud capex", "MSFT Capex")]]
    queries = [Document(id_="q1", text="AAPL revenue growth")]
    ds = Dataset("finder", corpus, queries, pd.DataFrame({"query_id": ["q1"], "corpus_id": ["AAPL_1"], "score": [1]}))
    args = argparse.Namespace(
        artifacts_root=str(tmp_path), out_dir="out", max_minutes=None, cleaner="trim", resume=False,
        eval_k=10, dense=["D1"], rerank_on=None, embed_batch_size=2, device="cpu", fp16=False,
        rerank_batch_size=2, rerank_depth=30, rerank_sample=200, seed=0, finder_general=False, unified=False)
    r = Runner(args)

    seen = []

    class StubReranker:
        def score_candidates(self, q, texts):
            seen.append((q, texts))
            return [float("revenue" in t) for t in texts]

    r.reranker = lambda rid: StubReranker()
    r.run_finder_context(ds, queries, {"q1": {"AAPL_1"}}, {"AAPL_1": 10}, ["R3"])
    agg = r.bench["aggregate"]
    assert "finder|D1+ctx|R0" in agg and "finder|D1+ctx|R3" in agg
    assert agg["finder|D1+ctx|R3"]["ndcg@10"] == 1.0
    q, texts = seen[0]
    assert q == "AAPL revenue growth"                       # raw (un-expanded) query
    assert all(t.startswith(("AAPL", "MSFT")) and "\n" in t for t in texts)  # title\ntext
    assert len(texts) == 2                                  # ticker filter kept only AAPL_*
    assert (tmp_path / "rerank_cache" / "bge-reranker-v2-m3__L512__mp0__trim__title.jsonl").exists()
    from src.run_long_context_benchmark import write_report
    write_report(r.out_dir, 10)  # report still renders with +ctx rows
    assert "D1+ctx" in (r.out_dir / "report.md").read_text()


def test_finder_general_filters_by_title_company_before_the_cut(stub_embedder, tmp_path, monkeypatch):
    import json

    import src.run_long_context_benchmark as b
    for name, obj in {"query_keywords.json": {"q1": "revenue", "q2": "revenue", "q3": "revenue"},
                      "query_entities.json": {"q1": ["Nvidia"], "q2": [], "q3": ["Tesla"]},
                      "wikidata_alias_table.json": {"NVDA": ["Nvidia"], "MSFT": ["Microsoft"], "TSLA": ["Tesla"]}}.items():
        (tmp_path / name).write_text(json.dumps(obj))
    monkeypatch.setattr(b, "GEN_ASSETS", tmp_path)
    monkeypatch.setattr(b, "POOL_K", 1)  # unfiltered, only one passage would survive the cut
    corpus = [Document(id_=i, text=t, metadata={"title": ti}) for i, t, ti in [
        ("a", "revenue revenue", "MSFT Revenue"), ("b", "other text", "NVDA Risk"), ("c", "revenue", "Microsoft")]]
    queries = [Document(id_="q1", text="nvidia risks"), Document(id_="q2", text="revenue"),
               Document(id_="q3", text="tesla revenue")]
    ds = Dataset("finder", corpus, queries, pd.DataFrame())
    r = Runner(argparse.Namespace(
        artifacts_root=str(tmp_path), out_dir="out", max_minutes=None, cleaner="trim", resume=False,
        eval_k=10, dense=["D1"], rerank_on=None, embed_batch_size=2, device="cpu", fp16=False,
        rerank_batch_size=2, rerank_depth=30, rerank_sample=200, seed=0, finder_general=True, unified=False))
    r.run_finder_context(ds, queries, {q.id_: {"b"} for q in queries}, {"b": 5}, [], b.GEN_SUFFIX)
    raw = json.loads((r.out_dir / "raw_runs" / "finder__D1+gen.json").read_text())
    assert [c for c, _ in raw["q1"]] == ["b"]  # company comes from the title, not the id
    assert raw["q2"] and raw["q3"]             # no company named / company not in corpus: search everything


def test_typo_companies_ignores_real_words_and_limits_errors_by_length():
    from src.retrieval.auto_expansion import AliasMatcher
    from src.run_long_context_benchmark import typo_companies
    m = AliasMatcher({"AAPL": ["Apple"], "AMZN": ["Woot"], "MSFT": ["Microsoft"]})
    assert typo_companies("revenue of appl", m, {"revenue"}) == {"AAPL"}
    assert typo_companies("micorsoft", m, set()) == {"MSFT"}  # swapped letters = 2 errors, long word
    assert typo_companies("what", m, set()) == set()          # 2 errors on a short word
    assert typo_companies("wood", m, {"wood"}) == set()       # 1 error, but a real word


def test_filter_years_drops_only_passages_about_other_years():
    from src.run_long_context_benchmark import corpus_years, filter_years
    years = corpus_years([Document(id_=i, text=t) for i, t in [
        ("asked", "sales in 2012"), ("both", "2012 vs 2013"), ("other", "sales in 2013"),
        ("none", "sales grew"), ("number", "paid 120125 dollars")]])
    hits = [(i, 1.0) for i in years]
    assert [i for i, _ in filter_years(hits, years, "revenue in 2012?")] == ["asked", "both", "none", "number"]
    assert filter_years(hits, years, "revenue?") == hits


@pytest.mark.parametrize("suffix", ["+uni", "+uni_splade"])
def test_unified_end_to_end_with_stubs(stub_embedder, tmp_path, monkeypatch, suffix):
    import json

    import src.run_long_context_benchmark as b
    (tmp_path / "kw.json").write_text(json.dumps({"finqa": {"q1": "net sales", "q2": "net sales"}}))
    monkeypatch.setattr(b, "UNI_KEYWORDS", tmp_path / "kw.json")
    ds = Dataset("finqa", [Document(id_=i, text=t, metadata={"title": ""}) for i, t in [
        ("a", "net sales 2012"), ("b", "net sales 2013"), ("c", "net sales")]],
        [Document(id_=q, text="sales in 2012") for q in ("q1", "q2")], pd.DataFrame())
    r = Runner(b.build_parser().parse_args(["--datasets", "finqa", "--dense", "D1", "--unified",
                                            "--rerank-sample", "1", "--artifacts-root", str(tmp_path)]))

    class StubReranker:
        def score_candidates(self, q, texts):
            assert q == "sales in 2012"  # raw query, no keywords
            return [float("2012" in t) for t in texts]

    r.reranker = lambda rid: StubReranker()
    bm25 = b.KeywordIndexer(cleaner=r.cleaner)
    bm25.build(ds.corpus)
    r.splade_index = lambda ds: bm25  # same retrieve() contract, no model download
    r.run_finder_context(ds, ds.queries, {"q1": {"a"}, "q2": {"a"}}, {"a": 3}, ["R4"], suffix)
    agg = r.bench["aggregate"]
    assert {c for c, _ in json.loads((r.out_dir / "raw_runs" / f"finqa__D1{suffix}.json").read_text())["q1"]} == {"a", "c"}
    assert agg[f"finqa|D1{suffix}|R4"]["ndcg@10"] == 1.0
    assert [agg[f"finqa|D1{suffix}|{k}"]["n_evaluated_queries"] for k in ("R0", "R0_sample", "R4")] == [2, 1, 1]
