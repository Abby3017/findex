"""Generate LLM search keywords for the labelled queries of every dataset (one call per query).

    uv run python -m src.build_query_keywords --env ../financeRag/.env --data-dir ../financeRag/data

Same prompt and model as the FinDER run (doc 04, section 7). Output: {dataset: {query_id: keywords}},
read by `run_long_context_benchmark --unified`. Re-running only fills in missing queries.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

from dotenv import load_dotenv

from src.data_reader import DATA_DIR, DATASETS, load_dataset
from src.diagnostics.retrieval_runs import relevant_by_query
from src.retrieval.hyde import build_openrouter_llm
from src.retrieval.query_expansion import LLMKeywordExpander
from src.run_long_context_benchmark import UNI_KEYWORDS


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=sorted(DATASETS))
    p.add_argument("--model", default="openai/gpt-6-luna")
    p.add_argument("--data-dir", default=str(DATA_DIR))
    p.add_argument("--env", default=".env")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=None, help="at most N new calls per dataset")
    args = p.parse_args()
    load_dotenv(args.env)
    expander = LLMKeywordExpander(build_openrouter_llm(args.model))
    expander.llm.max_tokens = 2000  # the default 400 cut off about 1% of the replies

    def keywords(q) -> str:
        return expander._parse_keywords(expander.llm.complete(expander.prompt.format(query=q.text)))

    cache = json.loads(UNI_KEYWORDS.read_text()) if UNI_KEYWORDS.exists() else {}
    for name in args.datasets:
        ds = load_dataset(name, data_dir=args.data_dir)
        relevant, done = relevant_by_query(ds), cache.setdefault(name, {})
        todo = [q for q in ds.queries if q.id_ in relevant and not done.get(q.id_)][: args.limit]
        with ThreadPoolExecutor(args.workers) as pool:
            for i in range(0, len(todo), 50):  # save every 50 calls so an error loses little
                batch = todo[i : i + 50]
                done.update({q.id_: k for q, k in zip(batch, pool.map(keywords, batch)) if k})
                UNI_KEYWORDS.write_text(json.dumps(cache, indent=1, ensure_ascii=False))
        missing = sum(q.id_ in relevant and q.id_ not in done for q in ds.queries)
        print(f"{name}: {len(done)} cached, {missing} missing", flush=True)


if __name__ == "__main__":
    main()
