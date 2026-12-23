"""Hand-computed tests for the math and heuristics every reported number
depends on.

If these fail, the benchmark numbers in the README and analysis docs are
wrong — that is the whole point of this file. Each expected value was
computed by hand (formulas in the docstrings of the modules under test),
not by calling the code under test.

Run: uv run pytest tests/ -q
"""

import math

from src.diagnostics.fusion import (
    candidate_union,
    comb_sum_fuse,
    mm_normalize,
    rrf_fuse,
)
from src.evaluate import ndcg_at_k, recall_at_k, reciprocal_rank
from src.retrieval.cleaning import get_cleaner
from src.retrieval.query_expansion import DeterministicExpander
from src.run_finder_rerank import detect_target_tickers, id_matches_ticker


# ---------------------------------------------------------------- nDCG@k
# DCG(rank r) = 1/log2(r+1); IDCG = the same sum over the ideal ranking.

def test_ndcg_perfect_ranking_is_one():
    rel = {"a", "b", "c"}
    assert ndcg_at_k(["a", "b", "c", "x"], rel, k=10) == 1.0


def test_ndcg_single_relevant_at_rank_1():
    # DCG = 1/log2(2) = 1; IDCG = 1 -> 1.0
    assert ndcg_at_k(["a", "x", "y"], {"a"}, k=10) == 1.0


def test_ndcg_single_relevant_at_rank_3():
    # DCG = 1/log2(4) = 0.5; IDCG = 1 -> 0.5
    assert ndcg_at_k(["x", "y", "a"], {"a"}, k=10) == 0.5


def test_ndcg_two_relevant_at_ranks_2_and_4():
    # DCG = 1/log2(3) + 1/log2(5) = 0.630930 + 0.430677 = 1.061606
    # IDCG = 1 + 1/log2(3) = 1.630930
    # nDCG = 1.061606 / 1.630930 = 0.650921
    got = ndcg_at_k(["x", "a", "y", "b"], {"a", "b"}, k=10)
    assert abs(got - 0.650921) < 1e-5


def test_ndcg_relevant_beyond_cutoff_scores_zero():
    assert ndcg_at_k(["x"] * 10 + ["a"], {"a"}, k=10) == 0.0


def test_ndcg_no_relevant_docs_scores_zero():
    assert ndcg_at_k(["x", "y"], set(), k=10) == 0.0


def test_ndcg_more_relevant_than_k_is_one_when_topk_full():
    # 12 relevant docs, only 10 slots: ideal_hits = min(12, 10) = 10,
    # so a top-10 filled entirely with relevant docs is still perfect.
    rel = {f"d{i}" for i in range(12)}
    assert ndcg_at_k([f"d{i}" for i in range(10)], rel, k=10) == 1.0


# ---------------------------------------------------------------- Recall@k

def test_recall_full_hit():
    assert recall_at_k(["a", "b"], {"a", "b"}, k=10) == 1.0


def test_recall_half_hit():
    assert recall_at_k(["a", "x"], {"a", "b"}, k=10) == 0.5


def test_recall_ignores_hits_beyond_k():
    assert recall_at_k(["x"] * 10 + ["a"], {"a"}, k=10) == 0.0


def test_recall_no_relevant_docs_scores_zero():
    assert recall_at_k(["a"], set(), k=10) == 0.0


def test_reciprocal_rank():
    assert reciprocal_rank(["x", "a"], {"a"}, k=10) == 0.5
    assert reciprocal_rank(["x", "x"], {"a"}, k=10) == 0.0


# ---------------------------------------------------------------- RRF fusion
# score(d) = sum_s w_s / (k + rank_s(d)), k = 60.

def test_rrf_overlap_ranks_with_tie_break():
    # a: 1/61 (list1 rank1) + 1/62 (list2 rank2) = b mirrored -> a == b > c.
    # Tie broken by best single-system rank (both 1) then doc id -> a first.
    fused = rrf_fuse({"one": ["a", "b", "c"], "two": ["b", "a"]})
    assert [d for d, _ in fused] == ["a", "b", "c"]


def test_rrf_weights_break_symmetry():
    # Weight 2 on list1: a = 2/61 + 1/62 > b = 2/62 + 1/61.
    fused = rrf_fuse(
        {"one": ["a", "b"], "two": ["b", "a"]},
        weights={"one": 2.0, "two": 1.0},
    )
    assert [d for d, _ in fused] == ["a", "b"]
    scores = dict(fused)
    assert abs(scores["a"] - (2 / 61 + 1 / 62)) < 1e-12


def test_rrf_top_k_truncates():
    fused = rrf_fuse({"one": ["a", "b", "c"]}, top_k=2)
    assert [d for d, _ in fused] == ["a", "b"]


# ------------------------------------------------- Min-Max + CombSUM fusion

def test_mm_normalize_maps_min_max_to_0_1():
    assert mm_normalize({"a": 2.0, "b": 4.0, "c": 3.0}) == {
        "a": 0.0,
        "b": 1.0,
        "c": 0.5,
    }


def test_mm_normalize_constant_scores_all_zero():
    assert mm_normalize({"a": 5.0, "b": 5.0}) == {"a": 0.0, "b": 0.0}


def test_mm_normalize_empty():
    assert mm_normalize({}) == {}


def test_combsum_dense_dominant_order():
    # bm25 mm: min=2, max=8 -> a=0, b=1, c=(4-2)/(8-2)=1/3.
    # fused = 0.8*dn + 0.2*bn: a=0.8, b=0.2, c=0.2*(1/3)=1/15 -> order a, b, c.
    dense = {"a": 0.9, "b": 0.5}
    bm25 = {"a": 2.0, "b": 8.0, "c": 4.0}
    fused = comb_sum_fuse(
        {"dense": dense, "bm25": bm25},
        weights={"dense": 0.8, "bm25": 0.2},
    )
    assert [d for d, _ in fused] == ["a", "b", "c"]
    scores = dict(fused)
    assert abs(scores["a"] - 0.8) < 1e-12
    assert abs(scores["b"] - 0.2) < 1e-12
    assert abs(scores["c"] - 1 / 15) < 1e-12


def test_combsum_top_k_truncates():
    dense = {"a": 0.9, "b": 0.5}
    bm25 = {"a": 2.0, "b": 8.0, "c": 4.0}
    fused = comb_sum_fuse(
        {"dense": dense, "bm25": bm25},
        weights={"dense": 0.8, "bm25": 0.2},
        top_k=2,
    )
    assert [d for d, _ in fused] == ["a", "b"]


# ---------------------------------------------------------- candidate union

def test_candidate_union_round_robin_with_ranks():
    order, info = candidate_union({"one": ["a", "b"], "two": ["b", "c"]})
    assert order == ["a", "b", "c"]
    assert info["a"] == {"one": 1}
    assert info["b"] == {"two": 1, "one": 2}  # first sighting keeps tier-1 rank
    assert info["c"] == {"two": 2}


# ------------------------------------------------------ ticker detection

def test_detect_tickers_by_ticker_symbol():
    assert detect_target_tickers("CPNG free cash flow") == ["CPNG"]
    assert detect_target_tickers("TSLA Capex guidance in 2024") == ["TSLA"]


def test_detect_tickers_by_company_name():
    assert detect_target_tickers(
        "How much revenue does Microsoft generate from contracts with customers?"
    ) == ["MSFT"]
    assert detect_target_tickers("Capex guidance Alphabet") == ["GOOGL"]


def test_detect_tickers_typo_alias():
    assert detect_target_tickers("Which region contributes most to revenue of APPL?") == ["AAPL"]


def test_detect_tickers_berkshire_finds_brk_prefixes():
    found = detect_target_tickers("Who runs berkshire")
    assert "BRK.A" in found  # BRK.B may also appear (multi-class company)


def test_detect_tickers_no_company_returns_empty():
    assert detect_target_tickers("What is free cash flow?") == []


def test_id_matches_ticker():
    assert id_matches_ticker("MSFT20230001", ["MSFT"])
    assert not id_matches_ticker("AAPL20230001", ["MSFT"])
    assert id_matches_ticker("BRK.A20230007", ["BRK.A"])


# ---------------------------------------------------- deterministic expander

def test_deterministic_expander_appends_synonyms_keeps_original():
    exp = DeterministicExpander(cleaner=get_cleaner("trim"))
    out = exp.expand("CPNG free cash flow")
    # Original wording first, then the aliases/jargon expansions.
    assert out.startswith("CPNG free cash flow")
    assert "Coupang" in out
    assert "operating cash flow" in out


def test_deterministic_expander_no_match_returns_query_cleaned():
    exp = DeterministicExpander(cleaner=get_cleaner("trim"))
    out = exp.expand("  some unrelated question  ")
    assert out == "some unrelated question"


def test_deterministic_expander_jargon():
    exp = DeterministicExpander(cleaner=get_cleaner("trim"))
    out = exp.expand("ADBE share repurchase")
    assert "Adobe" in out
    assert "treasury stock" in out



def test_reverse_tickers_off_by_default_and_name_adds_ticker():
    trim = get_cleaner("trim")
    assert DeterministicExpander(cleaner=trim).expand("Coupang leases") == "Coupang leases"
    exp = DeterministicExpander(cleaner=trim, reverse_tickers=True)
    assert exp.expand("Coupang leases") == "Coupang leases CPNG"
    assert exp.expand("Who runs berkshire").endswith("BRK.A BRK.B")
    # P&G maps via two name words; the ticker is added once.
    assert exp.expand("Procter & Gamble dividends") == "Procter & Gamble dividends PG"
    # Ticker already in the query: nothing extra beyond the forward expansion.
    assert exp.expand("CPNG leases") == DeterministicExpander(cleaner=trim).expand("CPNG leases")


# ---------------------------------------------------------- SPLADE scoring

def test_splade_retrieve_is_sparse_dot_product():
    import torch
    from scipy.sparse import csr_matrix

    from src.retrieval.indexing import SpladeIndexer

    class _Stub:  # query vector: term0=2, term2=1
        def encode_query(self, _):
            return torch.tensor([[2.0, 0.0, 1.0]]).to_sparse()

    idx = SpladeIndexer.__new__(SpladeIndexer)  # skip model download
    idx.model, idx._ids = _Stub(), ["a", "b", "c"]
    idx._matrix = csr_matrix([[1.0, 0, 0], [0, 5.0, 0], [1.0, 0, 3.0]])
    # a = 2*1 = 2, b = 0 (dropped), c = 2*1 + 1*3 = 5
    assert idx.retrieve("q", top_k=10) == [("c", 5.0), ("a", 2.0)]
