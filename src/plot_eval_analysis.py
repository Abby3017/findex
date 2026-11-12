"""Analysis figures for the Passage Retrieval benchmark (per_query.csv).

Reads results/passage_retrieval/per_query.csv (written by src.run_benchmark)
and writes PNG figures + a failure breakdown to reports/figures/.

Figures:
    fig1_benchmark_bars.png     nDCG@10 / Recall@10 per dataset, none vs reranker
    fig2_ndcg_distribution.png per-query nDCG@10 histograms per dataset/config
    fig3_first_relevant_rank.png where the 1st relevant chunk lands (rank)
    fig4_reranker_delta.png     per-query nDCG delta caused by the reranker
    fig5_headroom.png           pool Recall@100 vs achieved Recall@10 (headroom)

Usage:
    uv run python -m src.plot_eval_analysis --per-query results/passage_retrieval/per_query.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"figure.dpi": 150, "axes.grid": True, "grid.alpha": 0.3})
CONFIGS = ("none", "cross_encoder")
LABELS = {"none": "dense only (no reranker)", "cross_encoder": "+ cross-encoder reranker"}
COLORS = {"none": "#4c72b0", "cross_encoder": "#c44e52"}


def load(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["config"] = df["config"].replace({"cross_encoder": "cross_encoder"})
    return df


def fig_benchmark_bars(df: pd.DataFrame, out: Path, eval_k: int = 10) -> None:
    agg = (
        df.groupby(["dataset", "config"])[[f"ndcg@{eval_k}", f"recall@{eval_k}"]]
        .mean()
        .reset_index()
    )
    datasets = sorted(df["dataset"].unique())
    x = np.arange(len(datasets))
    width = 0.2

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric, title in zip(
        axes, (f"ndcg@{eval_k}", f"recall@{eval_k}"), (f"nDCG@{eval_k}", f"Recall@{eval_k}")
    ):
        for i, cfg in enumerate(CONFIGS):
            vals = [
                agg[(agg.dataset == d) & (agg.config == cfg)][metric].values
                for d in datasets
            ]
            vals = [v[0] if len(v) else 0.0 for v in vals]
            ax.bar(x + (i - 0.5) * width, vals, width, label=LABELS[cfg], color=COLORS[cfg])
        ax.set_xticks(x, datasets)
        ax.set_ylim(0, 1)
        ax.set_title(title)
        ax.set_ylabel(metric)
    axes[0].legend()
    fig.suptitle("Passage Retrieval benchmark — dense retrieval vs +reranker")
    fig.tight_layout()
    fig.savefig(out / "fig1_benchmark_bars.png", bbox_inches="tight")
    plt.close(fig)


def fig_ndcg_distribution(df: pd.DataFrame, out: Path, eval_k: int = 10) -> None:
    datasets = sorted(df["dataset"].unique())
    fig, axes = plt.subplots(1, len(datasets), figsize=(4 * len(datasets), 3.5), squeeze=False)
    for ax, d in zip(axes[0], datasets):
        for cfg in CONFIGS:
            vals = df[(df.dataset == d) & (df.config == cfg)][f"ndcg@{eval_k}"]
            bins = np.linspace(0, 1, 11)
            ax.hist(vals, bins=bins, alpha=0.6, label=LABELS[cfg], color=COLORS[cfg])
        ax.set_title(f"{d} (n={len(df[(df.dataset == d) & (df.config == 'none')])})")
        ax.set_xlabel(f"per-query nDCG@{eval_k}")
    axes[0][0].set_ylabel("queries")
    axes[0][-1].legend()
    fig.suptitle("Per-query nDCG distribution — mass at 0 = unrecoverable failures")
    fig.tight_layout()
    fig.savefig(out / "fig2_ndcg_distribution.png", bbox_inches="tight")
    plt.close(fig)


def fig_first_relevant_rank(df: pd.DataFrame, out: Path, eval_k: int = 10) -> None:
    """Rank (1-10) of the first relevant chunk; >10 / none = miss."""
    fig, axes = plt.subplots(1, len(CONFIGS), figsize=(10, 4), squeeze=False)
    for ax, cfg in zip(axes[0], CONFIGS):
        sub = df[df.config == cfg]
        ranks = sub["first_relevant_rank"].fillna(eval_k + 1).clip(upper=eval_k + 1)
        counts = ranks.value_counts().reindex(range(1, eval_k + 2), fill_value=0)
        colors = ["#55a868"] * eval_k + ["#c44e52"]
        ax.bar(counts.index.astype(str).tolist(), counts.values, color=colors)
        ax.set_title(LABELS[cfg])
        ax.set_xlabel(f"rank of 1st relevant chunk ({eval_k + 1} = miss)")
    axes[0][0].set_ylabel("queries")
    fig.suptitle("Where does the first relevant chunk land in the top-10?")
    fig.tight_layout()
    fig.savefig(out / "fig3_first_relevant_rank.png", bbox_inches="tight")
    plt.close(fig)


def fig_reranker_delta(df: pd.DataFrame, out: Path, eval_k: int = 10) -> None:
    """Per-query nDCG change from adding the reranker."""
    base = df[df.config == "none"].set_index(["dataset", "query_id"])[f"ndcg@{eval_k}"]
    rerk = df[df.config == "cross_encoder"].set_index(["dataset", "query_id"])[f"ndcg@{eval_k}"]
    delta = (rerk - base).dropna()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(delta, bins=np.linspace(-1, 1, 21), color="#4c72b0", alpha=0.8)
    axes[0].axvline(0, color="k", lw=1)
    axes[0].set_title(f"per-query ΔnDCG@{eval_k} (reranker − no reranker)")
    axes[0].set_xlabel("ΔnDCG (negative = reranker hurt)")

    ds_names = sorted(delta.index.get_level_values(0).unique())
    means = [delta.xs(d, level=0).mean() for d in ds_names]
    axes[1].bar(ds_names, means, color="#c44e52")
    axes[1].set_title("mean ΔnDCG by dataset")
    axes[1].set_ylabel("mean ΔnDCG")
    axes[1].axhline(0, color="k", lw=1)
    fig.tight_layout()
    fig.savefig(out / "fig4_reranker_delta.png", bbox_inches="tight")
    plt.close(fig)


def fig_headroom(df: pd.DataFrame, out: Path, eval_k: int = 10, pool_k: int = 100) -> None:
    """Pool recall@100 (reranker ceiling) vs realised recall@10."""
    datasets = sorted(df["dataset"].unique())
    x = np.arange(len(datasets))
    width = 0.25

    pool = [
        df[(df.dataset == d) & (df.config == "none")][f"pool_recall@{pool_k}"].mean()
        for d in datasets
    ]
    r10_none = [
        df[(df.dataset == d) & (df.config == "none")][f"recall@{eval_k}"].mean()
        for d in datasets
    ]
    r10_rerk = [
        df[(df.dataset == d) & (df.config == "cross_encoder")][f"recall@{eval_k}"].mean()
        for d in datasets
    ]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x - width, pool, width, label=f"pool Recall@{pool_k} (first-stage ceiling)", color="#8172b2")
    ax.bar(x, r10_none, width, label=f"Recall@{eval_k} dense only", color="#4c72b0")
    ax.bar(x + width, r10_rerk, width, label=f"Recall@{eval_k} + reranker", color="#c44e52")
    ax.set_xticks(x, datasets)
    ax.set_ylim(0, 1)
    ax.set_ylabel("recall")
    ax.set_title("Headroom: what the reranker could reach vs what it realised")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "fig5_headroom.png", bbox_inches="tight")
    plt.close(fig)


def failure_breakdown(df: pd.DataFrame, out: Path, eval_k: int = 10, pool_k: int = 100) -> None:
    """Text summary of where queries fail, written next to the figures."""
    lines = ["# Failure breakdown (per dataset, dense-only baseline)", ""]
    for d in sorted(df["dataset"].unique()):
        sub = df[(df.dataset == d) & (df.config == "none")]
        zero = sub[sub[f"hits@{eval_k}"] == 0]
        pool_miss = sub[sub[f"pool_recall@{pool_k}"] == 0.0]
        partial = sub[(sub[f"pool_recall@{pool_k}"] > 0) & (sub[f"recall@{eval_k}"] < sub[f"pool_recall@{pool_k}"])]
        lines += [
            f"## {d} — {len(sub)} evaluable queries",
            f"- zero-hit@10: {len(zero)} | relevant not even in top-{pool_k} pool: {len(pool_miss)} | in pool but ranked out of top-10: {len(partial)}",
            f"- mean nDCG@10: {sub[f'ndcg@{eval_k}'].mean():.3f} | mean pool recall@{pool_k}: {sub[f'pool_recall@{pool_k}'].mean():.3f}",
            "",
            "Worst 5 queries (dense, nDCG@10):",
        ]
        for _, r in sub.nsmallest(5, f"ndcg@{eval_k}").iterrows():
            lines.append(f"  - {r['query_id']}: nDCG={r[f'ndcg@{eval_k}']:.2f} :: {str(r['query_text'])[:160]}")
        lines.append("")
    (out / "failure_breakdown.md").write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-query", default="results/passage_retrieval/per_query.csv")
    parser.add_argument("--out-dir", default="reports/figures")
    parser.add_argument("--eval-k", type=int, default=10)
    parser.add_argument("--pool-k", type=int, default=100)
    args = parser.parse_args()

    df = load(args.per_query)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    fig_benchmark_bars(df, out, args.eval_k)
    fig_ndcg_distribution(df, out, args.eval_k)
    fig_first_relevant_rank(df, out, args.eval_k)
    fig_reranker_delta(df, out, args.eval_k)
    fig_headroom(df, out, args.eval_k, args.pool_k)
    failure_breakdown(df, out, args.eval_k, args.pool_k)
    print(f"Wrote 5 figures + failure_breakdown.md to {out}/")


if __name__ == "__main__":
    main()