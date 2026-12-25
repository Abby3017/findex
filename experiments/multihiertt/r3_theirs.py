"""Re-creation of shivam1423/Financial-RAG-System on our dev questions, without its LLM query variants (no key here).
python -m ...r3_theirs <dataset>
Dense (FinLang finance embeddings) and BM25 (rank_bm25, plain split) over 1,024-character chunks, RRF with k=60 as they do it
(a passage counts once per chunk), then bge-reranker-v2-m3 on the best chunk. Scored the standard way and with their formula."""
import os
import sys
import time

import numpy as np
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer
from sklearn.metrics import ndcg_score

from experiments.multihiertt.r2_data import get
from experiments.multihiertt.r2_embed import SCRATCH
from experiments.multihiertt.r3_rerank import NAME, chunks
from experiments.multihiertt.score import scores

SETTINGS = {"convfinqa": (50, 25), "multiheirtt": (40, 20)}      # chunks fetched per search, passages reranked
BF16 = {"dtype": torch.bfloat16}


def their_ndcg(ranked, rel):
    """Their formula: only the 10 returned passages count as possible, and questions with no hit are left out."""
    out = []
    for q, got in ranked.items():
        hit = [int(c in rel[q]) for c in got[:10]]
        if sum(hit):
            out.append(ndcg_score([hit], [list(range(len(hit), 0, -1))], k=10))
    return np.mean(out), len(out) / len(ranked)


if __name__ == "__main__":
    name = sys.argv[1]
    fetch, rerank_n = SETTINGS[name]
    d, _ = get(name)
    groups = [chunks(t) for t in d.raw]
    flat, owner = [x for g in groups for x in g], np.repeat(np.arange(len(groups)), [len(g) for g in groups])
    path = f"{SCRATCH}/finlang_{name}.npy"
    model = SentenceTransformer("FinLang/finance-embeddings-investopedia", device="cpu", trust_remote_code=False, model_kwargs=BF16)
    enc = lambda x: model.encode(x, batch_size=32, normalize_embeddings=True, convert_to_tensor=True, show_progress_bar=False).float().numpy()
    if not os.path.exists(path):
        t = time.time()
        np.save(path, enc(flat))
        print(f"{len(flat)} chunks embedded in {time.time() - t:.0f}s", flush=True)
    dense = enc(d.q) @ np.load(path).T
    bm, okapi = BM25Okapi([t.split() for t in flat]), BM25Okapi([t.lower().split() for t in flat])
    model, first, final = CrossEncoder(NAME, device="cpu", max_length=512, trust_remote_code=False, model_kwargs=BF16), {}, {}
    for i, q in enumerate(d.q):
        rrf = {}
        for s in (dense[i], bm.get_scores(q.split())):
            for r, c in enumerate(np.argsort(-s, kind="stable")[:fetch], 1):
                rrf[owner[c]] = rrf.get(owner[c], 0) + 1 / (60 + r)
        cand = sorted(rrf, key=lambda j: -rrf[j])[:rerank_n]
        s = okapi.get_scores(q.lower().split())
        best = [max(np.flatnonzero(owner == j), key=lambda c: s[c]) for j in cand]
        r = model.predict([(q, flat[c]) for c in best], batch_size=8, show_progress_bar=False)
        first[d.qids[i]] = [d.ids[j] for j in cand]
        final[d.qids[i]] = [d.ids[cand[k]] for k in np.argsort(-r, kind="stable")]
    for n, x in (("before reranking", first), ("full pipeline", final)):
        t, kept = their_ndcg(x, d.rel)
        print(f"{name} | their pipeline, {n} | standard {scores(x, d.rel)[:, 0].mean():.3f} | their formula {t:.3f} | questions kept {kept:.0%}", flush=True)
