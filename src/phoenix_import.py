"""Replay long-context benchmark results (from Colab/Drive) into local Phoenix.

The Colab run cannot reach a Phoenix server on your Mac, so it stays
Phoenix-free and writes plain artifacts. After downloading
``findex_runs/`` from Drive, this script imports them so you can browse what
worked and what did not:

  traces       one Phoenix project per dataset (``lc_<dataset>``); one RETRIEVER
               span per (config, query) with the query, top-10 documents + scores,
               relevant ids, length bucket and per-query metrics as annotations
               (ndcg@10, mrr@10, recall@10, hit@10, pool_recall@100). Filter on
               ``config`` / ``length_bucket`` and sort by an annotation to find
               regressions and rescues.
  experiments  a Phoenix Dataset per benchmark dataset (``lc_<dataset>`` for the
               dense configs on all labelled queries, ``lc_<dataset>__sample`` for
               R0@sample + the rerank configs on the sampled queries) and one
               Experiment per config, so the Experiments compare view shows
               D0 vs D1 vs D2 (and R0 vs R1..R4) side by side per query.

A config-vs-config diff CSV (rescues / regressions for D0->D2, D1->D2, R1->R4,
R3->R4) is written to ``<out-dir>/phoenix_diffs.csv`` regardless of mode.

Usage:
    uv run python -m src.phoenix_import --artifacts-root ~/Downloads/findex_runs \\
        --data-dir data --datasets finqabench tatqa
    # Phoenix already running elsewhere: --base-url http://host:6006
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import time
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

from src.data_reader import DATA_DIR, load_dataset
from src.evaluate import ndcg_at_k, recall_at_k

PHOENIX_DIR = str(Path(__file__).resolve().parents[1] / "phoenix_data")
os.environ.setdefault("PHOENIX_WORKING_DIR", PHOENIX_DIR)

K = 10
METRICS = ("ndcg@10", "mrr@10", "recall@10", "hits@10", "pool_recall@100")
DIFF_PAIRS = [("D0", "D2"), ("D0", "D1"), ("D1", "D2")]  # dense; rerank pairs added per parent
RERANK_DIFF_PAIRS = [("R1", "R4"), ("R3", "R4"), ("R0", "R4")]
TEXT_CHARS = 600


# --------------------------------------------------------------------------- #
# Pure helpers (unit-tested; no Phoenix / no server needed)
# --------------------------------------------------------------------------- #
def config_name(dense: str, rerank: str) -> str:
    """'D2' for first stage only, 'D2+R4' when reranked."""
    return dense if rerank == "R0" else f"{dense}+{rerank}"


def _none_if_nan(v):
    return None if v is None or (isinstance(v, float) and v != v) else v


def span_attributes(row: dict, query_text: str, documents: list[dict]) -> dict:
    """Phoenix/OpenInference attributes for one (config, query) RETRIEVER span.

    `documents` = [{"document.id", "document.score", "document.content"?}, ...].
    """
    attrs = {
        "openinference.span.kind": "RETRIEVER",
        "input.value": query_text,
        "query.id": str(row["query_id"]),
        "dataset": row["dataset"],
        "config": config_name(row["dense"], row["rerank"]),
        "dense": row["dense"],
        "rerank": row["rerank"],
        "n_relevant": int(row["n_relevant"]),
        "first_relevant_rank": _none_if_nan(row.get("first_relevant_rank")) or -1,
        "pool_rank": _none_if_nan(row.get("pool_rank")) or -1,  # -1 = first stage missed it
        "rel_tokens_max": _none_if_nan(row.get("rel_tokens_max")) or -1,
        "length_bucket": _none_if_nan(row.get("length_bucket")) or "unknown",
    }
    for i, doc in enumerate(documents):
        for key, value in doc.items():
            attrs[f"retrieval.documents.{i}.{key}"] = value
    return attrs


def metric_annotations(row: dict) -> dict[str, float]:
    """Per-query scores logged as span annotations (`hits@10` -> `hit@10` flag)."""
    out = {m: float(row[m]) for m in METRICS if m != "hits@10" and m in row}
    out["hit@10"] = float(row["hits@10"] > 0)
    return out


def compare_configs(pq: pd.DataFrame, base: tuple[str, str], new: tuple[str, str],
                    metric: str = "ndcg@10") -> pd.DataFrame:
    """Per-query delta of `metric` between two (dense, rerank) configs.

    status: 'rescue' (hit@10 0 -> 1), 'regression' (1 -> 0), else 'same-hit'.
    Only queries present in both configs are compared.
    """
    def pick(cfg):
        s = pq[(pq["dense"] == cfg[0]) & (pq["rerank"] == cfg[1])]
        return s.set_index("query_id")

    a, b = pick(base), pick(new)
    common = a.index.intersection(b.index)
    if common.empty:
        return pd.DataFrame()
    df = pd.DataFrame({
        "base": config_name(*base), "new": config_name(*new),
        f"{metric}_base": a.loc[common, metric], f"{metric}_new": b.loc[common, metric],
        "hit_base": a.loc[common, "hits@10"] > 0, "hit_new": b.loc[common, "hits@10"] > 0,
    })
    df["delta"] = df[f"{metric}_new"] - df[f"{metric}_base"]
    df["status"] = "same-hit"
    df.loc[~df["hit_base"] & df["hit_new"], "status"] = "rescue"
    df.loc[df["hit_base"] & ~df["hit_new"], "status"] = "regression"
    return df.reset_index()


def build_diffs(pq: pd.DataFrame) -> pd.DataFrame:
    """Stack the standard comparisons for every dataset into one frame."""
    frames = []
    for ds_name, sub in pq.groupby("dataset"):
        pairs = [((a, "R0"), (b, "R0")) for a, b in DIFF_PAIRS]
        for parent in sub[sub["rerank"] != "R0"]["dense"].unique():
            pairs += [((parent, a), (parent, b)) for a, b in RERANK_DIFF_PAIRS]
        for base, new in pairs:
            d = compare_configs(sub, base, new)
            if not d.empty:
                frames.append(d.assign(dataset=ds_name))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def experiment_metrics() -> dict:
    """Evaluators for Phoenix experiments: output['retrieved'] vs expected ids."""
    def rel(expected):
        return set(expected["relevant_ids"])

    return {
        "ndcg@10": lambda output, expected: ndcg_at_k(output["retrieved"], rel(expected), K),
        "recall@10": lambda output, expected: recall_at_k(output["retrieved"], rel(expected), K),
        "hit@10": lambda output, expected: float(any(c in rel(expected) for c in output["retrieved"][:K])),
        "mrr@10": lambda output, expected: next(
            (1.0 / r for r, c in enumerate(output["retrieved"][:K], 1) if c in rel(expected)), 0.0),
        "pool_recall@100": lambda output, expected: float(output["pool_recall@100"]),
    }


# --------------------------------------------------------------------------- #
# Data access
# --------------------------------------------------------------------------- #
class Artifacts:
    """Reads one long_context results dir (see run_long_context_benchmark)."""

    def __init__(self, root: Path, out_dir: str) -> None:
        self.root = root
        self.dir = Path(out_dir) if Path(out_dir).is_absolute() else root / out_dir
        self.pq = pd.read_csv(self.dir / "per_query.csv", dtype={"query_id": str})
        bench = json.loads((self.dir / "benchmark.json").read_text())
        self.cleaner = bench.get("args", {}).get("cleaner", "trim")
        self.relevant: dict[str, dict[str, list[str]]] = {}  # dataset -> query_id -> relevant ids
        self._raw: dict[tuple[str, str], dict] = {}
        self._caches: dict[str, object] = {}

    def pool_scores(self, dataset: str, dense: str) -> dict[str, dict[str, float]]:
        key = (dataset, dense)
        if key not in self._raw:
            raw = json.loads((self.dir / "raw_runs" / f"{dataset}__{dense}.json").read_text())
            self._raw[key] = {q: {c: s for c, s in hits} for q, hits in raw.items()}
        return self._raw[key]

    def rerank_score(self, dataset: str, rerank: str, qid: str, cid: str) -> float | None:
        from src.run_long_context_benchmark import RERANK_CONFIGS, ScoreCache

        if rerank not in self._caches:
            self._caches[rerank] = ScoreCache(self.root / "rerank_cache", RERANK_CONFIGS[rerank], self.cleaner)
        return self._caches[rerank].scores.get((dataset, qid, cid))

    def doc_scores(self, row: dict, ids: list[str]) -> list[float | None]:
        if row["rerank"] == "R0":
            pool = self.pool_scores(row["dataset"], row["dense"]).get(str(row["query_id"]), {})
            return [pool.get(c) for c in ids]
        return [self.rerank_score(row["dataset"], row["rerank"], str(row["query_id"]), c) for c in ids]


# --------------------------------------------------------------------------- #
# Phoenix side
# --------------------------------------------------------------------------- #
def ensure_server(base_url: str) -> None:
    """Use a running Phoenix; otherwise start `phoenix serve` on phoenix_data/."""
    u = urlparse(base_url)
    host, port = u.hostname or "127.0.0.1", u.port or 6006

    def up() -> bool:
        try:
            socket.create_connection((host, port), timeout=1).close()
            return True
        except OSError:
            return False

    if up():
        return
    if host not in ("127.0.0.1", "localhost"):
        raise RuntimeError(f"No Phoenix reachable at {base_url}")
    subprocess.Popen(["uv", "run", "phoenix", "serve"], env={**os.environ, "PHOENIX_WORKING_DIR": PHOENIX_DIR},
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    for _ in range(40):
        if up():
            print(f"Started Phoenix on {base_url} (left running; data in {PHOENIX_DIR})")
            return
        time.sleep(1)
    raise RuntimeError(f"Phoenix did not come up on {base_url}")


def import_traces(art: Artifacts, dataset: str, queries: dict[str, str], corpus: dict[str, str] | None,
                  base_url: str, configs: list[tuple[str, str]]) -> None:
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from phoenix.client import Client

    provider = TracerProvider(resource=Resource.create({"openinference.project.name": f"lc_{dataset}"}))
    provider.add_span_processor(SimpleSpanProcessor(OTLPSpanExporter(endpoint=f"{base_url}/v1/traces")))
    tracer = provider.get_tracer(__name__)
    client = Client(base_url=base_url)

    for dense, rerank in configs:
        sub = art.pq[(art.pq["dataset"] == dataset) & (art.pq["dense"] == dense) & (art.pq["rerank"] == rerank)]
        if sub.empty:
            continue
        ann_rows = []
        for row in sub.to_dict("records"):
            ids = str(row["retrieved@10"]).split()
            documents = []
            for cid, score in zip(ids, art.doc_scores(row, ids)):
                doc = {"document.id": cid, "document.score": float(score) if score is not None else 0.0}
                if corpus is not None:
                    doc["document.content"] = corpus.get(cid, "")[:TEXT_CHARS]
                documents.append(doc)
            qid = str(row["query_id"])
            name = f"{config_name(dense, rerank)} | {qid}"
            with tracer.start_as_current_span(name) as span:
                for k, v in span_attributes(row, queries.get(qid, ""), documents).items():
                    span.set_attribute(k, v)
                span_id = format(span.get_span_context().span_id, "016x")
            ann_rows.append({"context.span_id": span_id, **metric_annotations(row)})
        time.sleep(2)  # let ingestion land before annotations reference the span ids
        frame = pd.DataFrame(ann_rows).set_index("context.span_id")
        for col in frame.columns:
            client.spans.log_span_annotations_dataframe(
                dataframe=frame[[col]].rename(columns={col: "score"}),
                annotation_name=col, annotator_kind="CODE")
        print(f"[traces] lc_{dataset} {config_name(dense, rerank)}: {len(sub)} spans", flush=True)
    provider.shutdown()


def _dataset(client, name: str, examples: pd.DataFrame, queries: dict[str, str], relevant: dict[str, list[str]]):
    try:
        return client.datasets.get_dataset(dataset=name)
    except Exception:
        return client.datasets.create_dataset(
            name=name,
            inputs=[{"query_id": q, "query": queries.get(q, "")} for q in examples["query_id"]],
            outputs=[{"relevant_ids": relevant.get(q, [])} for q in examples["query_id"]],
            metadata=[{"length_bucket": b, "rel_tokens_max": int(t) if t == t else -1}
                      for b, t in zip(examples["length_bucket"].fillna("unknown"), examples["rel_tokens_max"])],
        )


def import_experiments(art: Artifacts, dataset: str, queries: dict[str, str], base_url: str,
                       configs: list[tuple[str, str]]) -> None:
    from phoenix.client import Client

    client = Client(base_url=base_url)
    sub_all = art.pq[art.pq["dataset"] == dataset]
    relevant_ids = art.relevant[dataset]  # from the qrels; not stored in per_query.csv

    sample_qids = set(sub_all[sub_all["rerank"] != "R0"]["query_id"])
    groups = {
        f"lc_{dataset}": ([c for c in configs if c[1] == "R0"], None),
        f"lc_{dataset}__sample": ([c for c in configs if c[1] != "R0"], sample_qids),
    }
    for ds_name, (cfgs, qids) in groups.items():
        if not cfgs:
            continue
        base = sub_all if qids is None else sub_all[sub_all["query_id"].isin(qids)]
        if qids is not None:  # paired first-stage baseline on the same sampled queries
            parents = {d for d, _ in cfgs}
            cfgs = [(d, "R0") for d in sorted(parents)] + cfgs
        examples = base.drop_duplicates("query_id")[["query_id", "length_bucket", "rel_tokens_max"]]
        dataset_obj = _dataset(client, ds_name, examples, queries, relevant_ids)
        for dense, rerank in cfgs:
            cfg_rows = base[(base["dense"] == dense) & (base["rerank"] == rerank)].set_index("query_id")
            if cfg_rows.empty:
                continue

            def task(example, _rows=cfg_rows):
                row = _rows.loc[example["input"]["query_id"]]
                return {"retrieved": str(row["retrieved@10"]).split(), "pool_recall@100": float(row["pool_recall@100"])}

            label = config_name(dense, rerank) + (" (R0@sample)" if qids is not None and rerank == "R0" else "")
            client.experiments.run_experiment(
                dataset=dataset_obj, task=task, evaluators=experiment_metrics(),
                experiment_name=label, experiment_metadata={"dense": dense, "rerank": rerank, "source": "colab"},
                print_summary=False)
            print(f"[experiments] {ds_name} {label}", flush=True)


# --------------------------------------------------------------------------- #
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--artifacts-root", required=True, help="downloaded findex_runs/ (or local repo root)")
    p.add_argument("--out-dir", default="results/long_context")
    p.add_argument("--data-dir", default=str(DATA_DIR), help="local data/ (query + document text)")
    p.add_argument("--datasets", nargs="+", default=None)
    p.add_argument("--mode", choices=["traces", "experiments", "both", "diffs"], default="both")
    p.add_argument("--with-text", action="store_true", help="attach document text (first 600 chars) to spans")
    p.add_argument("--base-url", default=os.environ.get("PHOENIX_BASE_URL", "http://127.0.0.1:6006"))
    p.add_argument("--force", action="store_true", help="re-import configs already imported (duplicates in UI)")
    args = p.parse_args()

    art = Artifacts(Path(args.artifacts_root).expanduser(), args.out_dir)
    diffs = build_diffs(art.pq)
    if not diffs.empty:
        diffs.to_csv(art.dir / "phoenix_diffs.csv", index=False)
        print(f"Wrote {art.dir / 'phoenix_diffs.csv'} ({len(diffs)} rows; "
              f"{(diffs.status == 'rescue').sum()} rescues, {(diffs.status == 'regression').sum()} regressions)")
    if args.mode == "diffs":
        return

    ensure_server(args.base_url)
    state_path = Path(PHOENIX_DIR) / "lc_import_state.json"
    state: dict = json.loads(state_path.read_text()) if state_path.exists() else {}
    datasets = args.datasets or sorted(art.pq["dataset"].unique())
    for name in datasets:
        ds = load_dataset(name, data_dir=args.data_dir)
        queries = {q.id_: q.text for q in ds.queries}
        corpus = {d.id_: d.text for d in ds.corpus} if args.with_text else None
        art.relevant[name] = (ds.qrels[ds.qrels["score"] >= 1].groupby("query_id")["corpus_id"]
                              .apply(lambda s: sorted(set(s))).to_dict())
        cfgs = sorted({(d, r) for d, r in art.pq[art.pq["dataset"] == name][["dense", "rerank"]]
                       .itertuples(index=False)})
        for mode in ("traces", "experiments"):
            if args.mode not in (mode, "both"):
                continue
            todo = [c for c in cfgs if args.force or f"{mode}|{name}|{config_name(*c)}" not in state]
            if not todo:
                print(f"[{mode}] {name}: already imported (use --force)")
                continue
            if mode == "traces":
                import_traces(art, name, queries, corpus, args.base_url, todo)
            else:
                import_experiments(art, name, queries, args.base_url, todo)
            for c in todo:
                state[f"{mode}|{name}|{config_name(*c)}"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            state_path.parent.mkdir(parents=True, exist_ok=True)
            state_path.write_text(json.dumps(state, indent=2))
    print(f"\nOpen {args.base_url}  (projects lc_<dataset>; Datasets/Experiments lc_<dataset>[__sample])")


if __name__ == "__main__":
    main()
