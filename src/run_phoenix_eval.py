"""Phoenix (Arize) tracing + per-query evaluation of the dense retrieval stage.

For every evaluable query, creates one RETRIEVER span carrying the query text
and the retrieved documents with scores, and computes per-query
nDCG@10 / recall@10 / recall@100 / hit directly from the released qrels (no LLM relevance
evals — we own ground truth for these queries). The metrics are logged back
as span annotations so the Phoenix UI shows them next to each query's docs.
LlamaIndex instrumentation stays on, so each query also gets its EMBEDDING
spans (model, latency, the embedded query text) nested under the retriever.

Everything is stored locally:
  - phoenix_data/         Phoenix session sqlite (reopen with the phoenix CLI)
  - results/phoenix_eval/<run>/per_query.csv   per-query metrics
  - results/phoenix_eval/<run>/retrieved_docs.csv  docs + scores per query

Each run gets its own Phoenix project named after dataset (+expander), so
runs can be inspected separately in the UI instead of merging into one
"default" project. Per-query detail: each query is one RETRIEVER span with
a `dataset` attribute, nested EMBEDDING spans, and nDCG/recall/hit@10
annotations visible next to the retrieved docs.

shortcut: only the dense stage is traced — BM25, CombSUM fusion and the
reranker are custom code with no spans; add manual OTel spans if
hybrid-stage tracing is ever needed.

Usage:
    uv run python -m src.run_phoenix_eval --dataset finqabench \
        --persist-dir indexes/finqabench
"""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import time
from pathlib import Path

# Must be set before the Phoenix app launches; keeps the session sqlite in the
# repo so results survive the script and can be reopened later.
PHOENIX_DIR = str(Path(__file__).resolve().parents[1] / "phoenix_data")
os.environ.setdefault("PHOENIX_WORKING_DIR", PHOENIX_DIR)

import pandas as pd
from openinference.instrumentation.llama_index import LlamaIndexInstrumentor
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from phoenix.client import Client

from src.data_reader import load_dataset
from src.diagnostics.retrieval_runs import relevant_by_query
from src.evaluate import ndcg_at_k, recall_at_k
from src.retrieval.cleaning import get_cleaner
from src.retrieval.indexing import DenseIndexer

K = 10


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="finqabench")
    parser.add_argument(
        "--persist-dir",
        help="dense index dir; reused if it exists (no re-embedding)",
    )
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument(
        "--expander",
        default="identity",
        help="query expansion: identity (none), deterministic, llm_keywords",
    )
    parser.add_argument(
        "--llm-model",
        default="openai/gpt-4o-mini",
        help="OpenRouter model for llm_keywords expansion",
    )
    parser.add_argument(
        "--expansion-cache",
        help="JSON cache for LLM expansion (per query id); reused if present",
    )
    args = parser.parse_args()

    # launch_app()'s in-process server never flushes spans to the sqlite DB,
    # so we run the real server as a child process against phoenix_data/.
    # If one is already listening (user-started), the child exits harmlessly
    # and we reuse it.
    server = subprocess.Popen(
        ["uv", "run", "phoenix", "serve"],
        env={**os.environ, "PHOENIX_WORKING_DIR": PHOENIX_DIR},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    for _ in range(30):
        try:
            socket.create_connection(("127.0.0.1", 6006), timeout=1).close()
            break
        except OSError:
            time.sleep(1)
    else:
        raise RuntimeError("Phoenix server did not come up on port 6006.")
    base_url = "http://127.0.0.1:6006"
    print(f"Phoenix UI: {base_url}")

    # Per-run project in the Phoenix UI, so runs are not merged into "default".
    # Same name as the results/ dir so CSVs and the UI run line up.
    # Phoenix names the project from this span resource attribute; the header
    # form (x-phoenix-project) is not supported by the installed version.
    PROJECT_ATTR = "openinference.project.name"
    run_name = args.dataset if args.expander == "identity" else f"{args.dataset}_{args.expander}"
    resource = Resource.create({PROJECT_ATTR: run_name})
    tracer_provider = TracerProvider(resource=resource)
    tracer_provider.add_span_processor(
        SimpleSpanProcessor(OTLPSpanExporter(endpoint=f"{base_url}/v1/traces"))
    )
    # Auto-traces the LlamaIndex embedding calls inside DenseIndexer.retrieve.
    LlamaIndexInstrumentor().instrument(tracer_provider=tracer_provider)
    # Our manual RETRIEVER spans go through the global provider too.
    trace.set_tracer_provider(tracer_provider)
    tracer = trace.get_tracer(__name__)

    ds = load_dataset(args.dataset)
    relevant = relevant_by_query(ds)
    cleaner = get_cleaner("trim")  # production cleaner

    expander = None
    if args.expander != "identity":
        from src.retrieval.query_expansion import get_expander

        if args.expander == "llm_keywords":
            from src.retrieval.hyde import build_openrouter_llm

            expander = get_expander(
                args.expander,
                cleaner=cleaner,
                llm=build_openrouter_llm(model=args.llm_model),
                cache_path=args.expansion_cache,
            )
        else:
            expander = get_expander(args.expander, cleaner=cleaner)

    indexer = DenseIndexer(cleaner=cleaner)
    if args.persist_dir and (Path(args.persist_dir) / "default__vector_store.json").exists():
        indexer.load(args.persist_dir)
    else:
        indexer.build(ds.corpus, persist_dir=args.persist_dir)

    rows: list[dict] = []
    doc_rows: list[dict] = []
    n_evaluable = 0
    for query in ds.queries:
        if query.id_ not in relevant:
            continue
        n_evaluable += 1
        text = (
            expander.expand(query.text, query_id=query.id_)
            if expander is not None
            else cleaner.clean(query.text)
        )
        rel = relevant[query.id_]
        with tracer.start_as_current_span(f"retrieve {query.id_}") as span:
            span.set_attribute("openinference.span.kind", "RETRIEVER")
            span.set_attribute("input.value", text)
            span.set_attribute("query.id", query.id_)
            span.set_attribute("dataset", args.dataset)
            # Distinguishes expansion configs when comparing runs in the UI.
            span.set_attribute("expander", args.expander)
            if args.expander == "llm_keywords":
                span.set_attribute("expansion.model", args.llm_model)
            hits = indexer.retrieve(text, top_k=args.top_k)
            span.set_attribute(
                "retrieval.documents",
                [
                    {"document.id": cid, "document.score": score}
                    for cid, score in hits[:K]
                ],
            )
            span_id = format(span.get_span_context().span_id, "016x")
        ids = [cid for cid, _ in hits]
        rows.append(
            {
                "context.span_id": span_id,
                "query_id": query.id_,
                "ndcg@10": ndcg_at_k(ids, rel, k=K),
                "recall@10": recall_at_k(ids, rel, k=K),
                f"recall@{args.top_k}": recall_at_k(ids, rel, k=args.top_k),
                "hit@10": int(any(d in rel for d in ids[:K])),
            }
        )
        doc_rows.extend(
            {"query_id": query.id_, "position": i, "corpus_id": cid, "dense_score": score}
            for i, (cid, score) in enumerate(hits[: args.top_k])
        )
    print(f"Traced {n_evaluable} evaluable queries (of {len(ds.queries)}).")

    # Give the exporter + ingest pipeline time to land the spans before
    # attaching annotations to them (annotations reference span ids).
    time.sleep(3)
    per_query = pd.DataFrame(rows).set_index("context.span_id")
    client = Client()
    metric_cols = ("ndcg@10", "recall@10", f"recall@{args.top_k}", "hit@10")
    for col in metric_cols:
        client.spans.log_span_annotations_dataframe(
            dataframe=per_query[[col]].rename(columns={col: "score"}),
            annotation_name=col,
            annotator_kind="CODE",
        )

    out = Path("results/phoenix_eval") / run_name
    out.mkdir(parents=True, exist_ok=True)
    per_query.to_csv(out / "per_query.csv")
    pd.DataFrame(doc_rows).to_csv(out / "retrieved_docs.csv", index=False)

    print(per_query.mean(numeric_only=True).to_string())
    print(f"Wrote {out}/per_query.csv and retrieved_docs.csv")
    server.terminate()
    print(
        "Spans are persisted in phoenix_data/phoenix.db — reopen the UI with:\n"
        f"  PHOENIX_WORKING_DIR={PHOENIX_DIR} uv run phoenix serve"
    )


if __name__ == "__main__":
    main()
