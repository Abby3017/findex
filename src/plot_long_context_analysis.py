"""Figures + paired statistics for the long-context embedder/reranker benchmark.

Reads the artifacts written by ``run_long_context_benchmark`` (kept under
``analysis/artifacts/long_context/``) and writes PNG figures and a paired
rerank-vs-first-stage table to ``analysis/figures/long_context/``.

Config legend: D0 bge-base@512 | D1 bge-m3@512 | D2 bge-m3@2048
               R0 none | R1 reranker-base@512 | R2 R1 + MaxP 448/224
               R3 reranker-v2-m3@512 | R4 reranker-v2-m3@2048

Usage:
    uv run python -m src.plot_long_context_analysis
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"figure.dpi": 150, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})
ND = "ndcg@10"
PASSAGE = ["finqabench", "financebench", "finder"]
TABLE = ["tatqa", "finqa", "convfinqa", "multiheirtt"]
ALL = PASSAGE + TABLE
BUCKETS = ["<=512", "513-1024", "1025-2048", ">2048"]
DCOL = {"D0": "#9aa5b1", "D1": "#4c78a8", "D2": "#1b3a6b"}
RCOL = {"R1": "#e7a35c", "R2": "#d1603d", "R3": "#7fb069", "R4": "#2e7d32"}


def first_stage(pq: pd.DataFrame, ds: str, dense: str) -> pd.Series:
    s = pq[(pq.dataset == ds) & (pq.dense == dense) & (pq.rerank == "R0")]
    return s.set_index("query_id")[ND]


def paired_rerank_table(pq: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Rerank vs first stage on the SAME sampled queries, paired bootstrap CI."""
    rng = np.random.default_rng(seed)
    rows = []
    for ds in ALL:
        rr = pq[(pq.dataset == ds) & (pq.rerank != "R0")]
        parent = rr.dense.iloc[0]
        base = first_stage(pq, ds, parent)
        for r in ["R1", "R2", "R3", "R4"]:
            a = rr[rr.rerank == r].set_index("query_id")[ND]
            d = (a - base.loc[a.index]).to_numpy()
            boot = np.array([rng.choice(d, len(d)).mean() for _ in range(n_boot)])
            rows.append(dict(dataset=ds, first_stage=parent, rerank=r, n=len(d),
                             base=base.loc[a.index].mean(), reranked=a.mean(), delta=d.mean(),
                             ci_lo=np.percentile(boot, 2.5), ci_hi=np.percentile(boot, 97.5),
                             win=(d > 0).mean(), loss=(d < 0).mean(),
                             oracle=np.maximum(a, base.loc[a.index]).mean()))
    return pd.DataFrame(rows)


def fig_dense(pq, out):
    fig, ax = plt.subplots(figsize=(9, 4))
    w = 0.26
    for i, d in enumerate(["D0", "D1", "D2"]):
        v = [first_stage(pq, ds, d).mean() for ds in ALL]
        ax.bar(np.arange(len(ALL)) + (i - 1) * w, v, w, label=d, color=DCOL[d])
    ax.set_xticks(range(len(ALL)), ALL, rotation=20)
    ax.set_ylabel("nDCG@10 (all labelled queries)")
    ax.set_title("Dense first stage: D0 bge-base@512 → D1 bge-m3@512 → D2 bge-m3@2048")
    ax.legend()
    fig.tight_layout(); fig.savefig(out / "fig1_dense_ablation.png"); plt.close(fig)


def fig_length(pq, out):
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), sharey=True)
    for ax, ds in zip(axes, TABLE):
        for d in ["D0", "D1", "D2"]:
            s = pq[(pq.dataset == ds) & (pq.dense == d) & (pq.rerank == "R0")]
            g = s.groupby("length_bucket")[ND].agg(["mean", "size"]).reindex(BUCKETS)
            ax.plot(BUCKETS, g["mean"], marker="o", color=DCOL[d], label=d)
        n = pq[(pq.dataset == ds) & (pq.dense == "D0") & (pq.rerank == "R0")].length_bucket.value_counts()
        ax.set_xticks(range(4), [f"{b}\n(n={n.get(b, 0)})" for b in BUCKETS], fontsize=7)
        ax.set_title(ds)
    axes[0].set_ylabel("nDCG@10"); axes[0].legend()
    fig.suptitle("nDCG@10 by length of the longest relevant chunk (M3 tokens)")
    fig.tight_layout(); fig.savefig(out / "fig2_length_stratified.png"); plt.close(fig)


def fig_forest(tab, out):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=False)
    for ax, group, title in zip(axes, [PASSAGE, TABLE], ["Passage datasets", "Table-heavy datasets"]):
        ticks, labels, y = [], [], 0.0
        for ds in group[::-1]:
            for r in ["R4", "R3", "R2", "R1"]:
                row = tab[(tab.dataset == ds) & (tab.rerank == r)].iloc[0]
                ax.errorbar(row.delta, y, xerr=[[row.delta - row.ci_lo], [row.ci_hi - row.delta]],
                            fmt="o", color=RCOL[r], capsize=3)
                ticks.append(y); labels.append(f"{ds} {r}"); y += 1
            y += 0.8
        ax.axvline(0, color="k", lw=1)
        ax.set_yticks(ticks, labels, fontsize=7)
        ax.set_xlabel("Δ nDCG@10 vs first stage (95% paired bootstrap CI)")
        ax.set_title(title)
    fig.suptitle("Does reranking beat its own first stage? (same sampled queries)")
    fig.tight_layout(); fig.savefig(out / "fig3_reranker_vs_first_stage.png"); plt.close(fig)


def fig_cost(tab, cost, out):
    fig, ax = plt.subplots(figsize=(7, 4.6))
    for r in ["R1", "R2", "R3", "R4"]:
        sub = tab[(tab.rerank == r) & tab.dataset.isin(TABLE)]
        lat = np.mean([cost[f"{d}|{p}|{r}"]["query_p50_ms"] for d, p in zip(sub.dataset, sub.first_stage)])
        ax.scatter(lat, sub.delta.mean(), s=140, color=RCOL[r])
        ax.annotate(r, (lat, sub.delta.mean()), textcoords="offset points", xytext=(8, 6))
    ax.set_xlabel("Rerank latency per query, p50 ms (30 candidates, T4 fp16; mean of 4 table datasets)")
    ax.set_ylabel("Mean Δ nDCG@10 vs first stage")
    ax.set_title("Quality vs latency on table-heavy datasets")
    fig.tight_layout(); fig.savefig(out / "fig4_quality_vs_latency.png"); plt.close(fig)


def fig_failure(pq, out):
    tiers = ["rank 1", "rank 2-10", "rank 11-100", "pool miss"]
    cols = ["#2e7d32", "#9ccc65", "#f2c14e", "#c0392b"]
    fig, ax = plt.subplots(figsize=(12, 4))
    xs, labels, w = [], [], 0.8
    for i, ds in enumerate(ALL):
        for j, d in enumerate(["D0", "D1", "D2"]):
            s = pq[(pq.dataset == ds) & (pq.dense == d) & (pq.rerank == "R0")]
            fr = s.pool_rank.fillna(np.inf)  # rank of first relevant chunk in the top-100 pool
            share = [(fr == 1).mean(), ((fr > 1) & (fr <= 10)).mean(),
                     ((fr > 10) & (fr <= 100)).mean(), (fr > 100).mean()]
            x = i * 4 + j
            bottom = 0
            for sh, c, t in zip(share, cols, tiers):
                ax.bar(x, sh, bottom=bottom, color=c, label=t if (i == 0 and j == 0) else None)
                bottom += sh
            xs.append(x); labels.append(d)
    ax.set_xticks(xs, labels, fontsize=7)
    for i, ds in enumerate(ALL):
        ax.text(i * 4 + 1, -0.13, ds, ha="center", fontsize=8)
    ax.set_ylabel("share of queries")
    fig.suptitle("Failure budget of the dense first stage (where the first relevant chunk lands)")
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.tight_layout(); fig.savefig(out / "fig5_failure_budget.png"); plt.close(fig)


def fig_pool(pq, out):
    fig, ax = plt.subplots(figsize=(8, 4.4))
    depths = [10, 20, 30, 50, 100]
    for ds in ALL:
        best = "D1" if ds == "multiheirtt" else "D2"
        s = pq[(pq.dataset == ds) & (pq.dense == best) & (pq.rerank == "R0")]
        ax.plot(depths, [s[f"pool_recall@{d}"].mean() for d in depths], marker="o", label=ds)
    ax.axvline(30, color="k", ls="--", lw=1); ax.text(31, 0.02, "rerank depth = 30", fontsize=8)
    ax.set_xlabel("candidate depth"); ax.set_ylabel("pool recall (ceiling for any reranker)")
    ax.set_title("Reranking ceiling: relevant chunk must already be in the pool")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(out / "fig6_pool_ceiling.png"); plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--artifacts", default="analysis/artifacts/long_context")
    p.add_argument("--out", default="analysis/figures/long_context")
    a = p.parse_args()
    art, out = Path(a.artifacts), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pq = pd.read_csv(art / "per_query.csv", dtype={"query_id": str})
    cost = json.loads((art / "cost.json").read_text())
    tab = paired_rerank_table(pq)
    tab.round(4).to_csv(out / "rerank_vs_first_stage.csv", index=False)
    fig_dense(pq, out); fig_length(pq, out); fig_forest(tab, out)
    fig_cost(tab, cost, out); fig_failure(pq, out); fig_pool(pq, out)
    print(tab.round(3).to_string())
    print("wrote figures to", out)


if __name__ == "__main__":
    main()
