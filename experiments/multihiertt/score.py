"""Fixed scoring for the MultiHiertt and ConvFinQA experiments. Do not change the split.

    from experiments.multihiertt.score import load, report
    corpus, queries, dev, test = load()   # or load("convfinqa"); test is for the final check only
    report("bm25", {qid: [corpus_id, ...]}, dev)

Check: uv run python -m experiments.multihiertt.score   [convfinqa]   (BM25 on the dev half)
"""
import hashlib
import math
import re
import sys

import numpy as np

from src.data_reader import load_dataset


def load(name="multiheirtt"):
    ds = load_dataset(name)
    corpus = {}
    for d in ds.corpus:
        corpus.setdefault(d.id_, d.text)
    queries = {d.id_: d.text for d in ds.queries}
    qid, cid = ds.qrels.columns[:2]
    rel = ds.qrels.groupby(qid)[cid].apply(set).to_dict()
    # Split by a hash of the question text: stable, and unrelated to the ids.
    order = sorted(rel, key=lambda q: hashlib.sha256(queries[q].encode()).hexdigest())
    half = len(order) // 2
    return corpus, queries, {q: rel[q] for q in order[:half]}, {q: rel[q] for q in order[half:]}


def scores(ranked, rel):
    """Per-query nDCG@10, recall@100 and 'any correct passage in the top 100'."""
    rows = []
    for q, gold in rel.items():
        got = ranked.get(q, [])
        assert len(got) == len(set(got)), f"duplicate passages for {q}"
        dcg = sum(1 / math.log2(i + 2) for i, c in enumerate(got[:10]) if c in gold)
        ideal = sum(1 / math.log2(i + 2) for i in range(min(10, len(gold))))
        hits = len(gold & set(got[:100]))
        rows.append((dcg / ideal, hits / len(gold), hits > 0))
    return np.array(rows, dtype=float)


def report(name, ranked, rel, baseline=None):
    s = scores(ranked, rel)
    line = f"{name}: n={len(rel)} nDCG@10={s[:, 0].mean():.3f} recall@100={s[:, 1].mean():.3f} any@100={s[:, 2].mean():.3f}"
    if baseline is not None:
        diff = s[:, 0] - scores(baseline, rel)[:, 0]
        boot = np.random.default_rng(0).choice(diff, (2000, len(diff))).mean(1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        line += f" | nDCG vs baseline {diff.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"
    print(line, flush=True)
    return s


if __name__ == "__main__":
    from rank_bm25 import BM25Okapi

    corpus, queries, dev, test = load(*sys.argv[1:2])
    assert not set(dev) & set(test)
    q = next(iter(dev))
    assert scores({q: list(dev[q])}, {q: dev[q]})[0].tolist() == [1, 1, 1]
    tok = lambda s: re.findall(r"[a-z0-9]+", s.lower())
    ids = list(corpus)
    bm25 = BM25Okapi([tok(corpus[i]) for i in ids])
    ranked = {q: [ids[j] for j in np.argsort(-bm25.get_scores(tok(queries[q])))[:100]] for q in dev}
    report("bm25 raw query", ranked, dev)
