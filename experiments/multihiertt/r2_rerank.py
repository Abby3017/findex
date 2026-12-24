"""Cross-encoder over the top 50 of the combined setup (pairs + year rule), best 256-word window per passage. Dev only.
python -m ...r2_rerank <dataset> <cross-encoder> [depth]     scores are saved per question, so a stopped run resumes"""
import os
import re
import sys
import time

import numpy as np

from experiments.multihiertt.engine import norm
from experiments.multihiertt.r2_combine import year_rule
from experiments.multihiertt.r2_data import get
from experiments.multihiertt.r2_data_best import best_scores
from experiments.multihiertt.r2_embed import SCRATCH
from experiments.multihiertt.text import windows


def rerank_scores(d, dataset, C, name, depth=50):
    """questions x passages: the model's score on the listed passages, nan elsewhere."""
    folder = f"{SCRATCH}/rerank/{re.sub('[^A-Za-z0-9]+', '_', name + ' ' + dataset)}.{depth}"
    os.makedirs(folder, exist_ok=True)
    top = np.argsort(-C, 1, kind="stable")[:, :depth]
    out, model, t0 = np.full(C.shape, np.nan), None, time.time()
    for i, q in enumerate(d.q):
        f = f"{folder}/{i:04d}.npy"
        if not os.path.exists(f):
            if model is None:
                from sentence_transformers import CrossEncoder
                model = CrossEncoder(name, device="cpu", trust_remote_code=False, max_length=512)
            ws = [windows(d.text[j], 256) for j in top[i]]
            s = model.predict([(q, w) for x in ws for w in x], batch_size=16, show_progress_bar=False)
            np.save(f, np.maximum.reduceat(s, np.cumsum([0] + [len(x) for x in ws])[:-1]))
            if i % 10 == 9:
                print(f"{i + 1}/{len(d.q)} questions, {time.time() - t0:.0f}s", flush=True)
        out[i, top[i]] = np.load(f)
    return out


def blend(C, R, weight=1.0):
    """Search and reranker, each scaled to 0..1 on the listed passages; the others keep their order below."""
    seen = ~np.isnan(R)
    scale = lambda x: (x - np.nanmin(np.where(seen, x, np.nan), 1, keepdims=True)) / np.maximum(
        np.nanmax(np.where(seen, x, np.nan), 1, keepdims=True) - np.nanmin(np.where(seen, x, np.nan), 1, keepdims=True), 1e-9)
    search = 0 if weight == "only" else scale(C)
    return np.where(seen, 2 + search + (1 if weight == "only" else weight) * np.nan_to_num(scale(R)), norm(C))


if __name__ == "__main__":
    dataset, name = sys.argv[1:3]
    d, _ = get(dataset)
    C = year_rule(d, best_scores(d))
    R = rerank_scores(d, dataset, C, name, int((sys.argv[3:] or [50])[0]))
    d.eval("combined (search)", C)
    d.eval(f"{name}, reranker only", blend(C, R, "only"))
    d.eval(f"{name}, search + reranker", blend(C, R))
