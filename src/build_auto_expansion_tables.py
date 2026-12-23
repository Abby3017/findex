"""Build the auto-expansion tables once (alias table via LLM, abbreviations by mining).

    uv run python -m src.build_auto_expansion_tables --model openai/gpt-6
"""

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv

from src.data_reader import load_dataset
from src.retrieval.auto_expansion import build_alias_table, corpus_tickers, mine_abbreviations

ART = Path("results/finder_analysis/auto_expansion")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/gpt-6")
    ap.add_argument("--fallback-model", default="openai/gpt-4o-mini")
    ap.add_argument("--min-count", type=int, default=3)
    args = ap.parse_args()
    load_dotenv()
    ds = load_dataset("finder")
    ART.mkdir(parents=True, exist_ok=True)
    from src.retrieval.hyde import build_openrouter_llm

    used = args.model
    try:
        llm = build_openrouter_llm(model=args.model)
        llm.max_tokens = 2000
        table = build_alias_table(corpus_tickers(ds.corpus), llm, ART / "alias_table.json")
    except Exception as e:  # unknown model id etc. (message never contains the key)
        print(f"{args.model} failed ({type(e).__name__}: {str(e)[:200]}); falling back")
        used = args.fallback_model
        llm = build_openrouter_llm(model=used)
        llm.max_tokens = 2000
        table = build_alias_table(corpus_tickers(ds.corpus), llm, ART / "alias_table.json")
    (ART / "alias_model.txt").write_text(used)
    ab = mine_abbreviations((d.text for d in ds.corpus), min_count=args.min_count)
    (ART / "abbreviations.json").write_text(json.dumps(dict(sorted(ab.items(), key=lambda kv: -kv[1]["count"])), indent=1))
    print(f"model={used} tickers={len(table)} abbreviations={len(ab)}")
