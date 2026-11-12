"""
    from src.data_reader import load_dataset
    corpus, queries, qrels = load_dataset("finder")
"""

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from llama_index.core.schema import Document
from llama_index.readers.json import JSONReader

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

#each "<name>.jsonl" is a directory holding the real file.
DATASETS: dict[str, dict[str, str]] = {
    "finder":       {"corpus": "finder_corpus.jsonl/corpus.jsonl",       "queries": "finder_queries.jsonl/queries.jsonl",       "qrels": "FinDER_qrels.tsv"},
    "finqabench":   {"corpus": "finqabench_corpus.jsonl/corpus.jsonl",   "queries": "finqabench_queries.jsonl/queries.jsonl",   "qrels": "FinQABench_qrels.tsv"},
    "financebench": {"corpus": "financebench_corpus.jsonl/corpus.jsonl", "queries": "financebench_queries.jsonl/queries.jsonl", "qrels": "FinanceBench_qrels.tsv"},
    "tatqa":        {"corpus": "tatqa_corpus.jsonl/corpus.jsonl",        "queries": "tatqa_queries.jsonl/queries.jsonl",        "qrels": "TATQA_qrels.tsv"},
    "finqa":        {"corpus": "finqa_corpus.jsonl/corpus.jsonl",        "queries": "finqa_queries.jsonl/queries.jsonl",        "qrels": "FinQA_qrels.tsv"},
    "convfinqa":    {"corpus": "convfinqa_corpus.jsonl/corpus.jsonl",    "queries": "convfinqa_queries.jsonl/queries.jsonl",    "qrels": "ConvFinQA_qrels.tsv"},
    "multiheirtt":  {"corpus": "multiheirtt_corpus.jsonl/corpus.jsonl",  "queries": "multiheirtt_queries.jsonl/queries.jsonl",  "qrels": "MultiHeirtt_qrels.tsv"},
}

SUBMISSION_PATH = DATA_DIR / "sample_submission_.csv"

_READER = JSONReader(is_jsonl=True, clean_json=False)

def load_documents(path: str | Path, kind: str) -> list[Document]:
    raw = _READER.load_data(str(path), extra_info={"kind": kind})
    documents: list[Document] = []
    for doc in raw:
        obj = json.loads(doc.text)
        documents.append(
            Document(
                id_=str(obj.get("_id", doc.id_)),
                text=str(obj.get("text", "")),
                metadata={**doc.metadata, "title": str(obj.get("title", ""))},
            )
        )
    return documents


def load_qrels(path: str | Path) -> pd.DataFrame:
    """Load a *_qrels.tsv -> columns: query_id, corpus_id, score."""
    return pd.read_csv(path, sep="\t", dtype={"query_id": str, "corpus_id": str, "score": "Int64"})


def load_submission(path: str | Path = SUBMISSION_PATH) -> pd.DataFrame:
    """Load sample_submission_.csv -> columns: query_id, corpus_id."""
    return pd.read_csv(path, dtype={"query_id": str, "corpus_id": str})


@dataclass
class Dataset:
    name: str
    corpus: list[Document]
    queries: list[Document]
    qrels: pd.DataFrame


def load_dataset(name: str, data_dir: str | Path = DATA_DIR) -> Dataset:
    """Load corpus, queries and qrels for one of the 7 datasets."""
    name = name.lower()
    if name not in DATASETS:
        raise KeyError(f"Unknown dataset {name!r}. Available: {sorted(DATASETS)}")
    paths = DATASETS[name]
    data_dir = Path(data_dir)
    return Dataset(
        name=name,
        corpus=load_documents(data_dir / paths["corpus"], kind="corpus"),
        queries=load_documents(data_dir / paths["queries"], kind="queries"),
        qrels=load_qrels(data_dir / paths["qrels"]),
    )


def load_all_datasets(data_dir: str | Path = DATA_DIR) -> dict[str, Dataset]:
    """Load every dataset (corpus + queries + qrels) at once."""
    return {name: load_dataset(name, data_dir) for name in sorted(DATASETS)}

def _main(argv: list[str]) -> None:
    rows = []
    for name in (argv or sorted(DATASETS)):
        ds = load_dataset(name)
        rows.append({"dataset": name, "corpus": len(ds.corpus), "queries": len(ds.queries), "qrels": len(ds.qrels)})
    import pdb; pdb.set_trace()
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    _main(sys.argv[1:])
