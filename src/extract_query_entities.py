"""Detect company names in queries with GLiNER2 and save {query_text: [entities]}.

GLiNER needs older torch/transformers than this project pins (torch 2.5.1,
transformers 4.57.6 worked on Python 3.12), so run it from a separate venv:
    python -m src.extract_query_entities --dataset finder --out results/finder_analysis/gliner2_base_v1_entities.json
The output feeds `run_finder_rerank --entities-json`.
"""

import argparse
import json

from src.data_reader import load_dataset

LABELS = ["company name", "stock ticker symbol"]  # zero-shot: GLiNER takes label names as input


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="finder")
    ap.add_argument("--model", default="fastino/gliner2-base-v1")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from gliner2 import GLiNER2  # imported late: only available in the separate venv

    model = GLiNER2.from_pretrained(args.model)
    out = {}
    for q in load_dataset(args.dataset).queries:
        found = model.extract_entities(q.text, LABELS)["entities"]  # {label: [str | {"text": ...}]}
        out[q.text] = [x if isinstance(x, str) else x["text"] for xs in found.values() for x in xs]
    json.dump(out, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
