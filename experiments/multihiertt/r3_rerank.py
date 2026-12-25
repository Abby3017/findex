"""A strong reranker that reads one chunk per passage, an idea from shivam1423/Financial-RAG-System. Dev only.
python -m ...r3_rerank <dataset> [depth]    resumable: scores are saved per question
The chunk is the 1,024-character window (128 overlap, cut at line ends) that shares most with the question by BM25."""
import os
import sys
import time

import numpy as np

from experiments.multihiertt.fast import Fast
from experiments.multihiertt.r2_combine import year_rule
from experiments.multihiertt.r2_data import get
from experiments.multihiertt.r2_data_best import best_scores
from experiments.multihiertt.r2_embed import SCRATCH
from experiments.multihiertt.r2_rerank import blend

NAME = "BAAI/bge-reranker-v2-m3"


def chunks(t, size=1024, overlap=128):
    """Whole lines up to `size` characters; the next chunk repeats the last `overlap` characters' worth of lines."""
    lines = [x[i:i + size] for x in t.split("\n") for i in range(0, max(1, len(x)), size)]
    out, cur = [], []
    for x in lines:
        if cur and sum(map(len, cur)) + len(cur) + len(x) > size:
            out.append("\n".join(cur))
            keep = []
            while cur and sum(map(len, keep)) + len(cur[-1]) <= overlap:
                keep.insert(0, cur.pop())
            cur = keep
        cur.append(x)
    return out + ["\n".join(cur)]


def rerank_scores(d, dataset, C, depth):
    folder = f"{SCRATCH}/rerank/v2m3_{dataset.replace('+', '_')}"
    os.makedirs(folder, exist_ok=True)
    pieces = [chunks(t) for t in d.text]
    f = Fast(pieces, "wx")
    S = f.score(d.q, 1, best=False) + f.score(d.q, 2, best=False)
    end = np.append(f.start[1:], len(f.owner))
    flat = [x for p in pieces for x in p]
    top = np.argsort(-C, 1, kind="stable")[:, :depth]
    out, model, t0, n = np.full(C.shape, np.nan), None, time.time(), 0
    for i, q in enumerate(d.q):
        path = f"{folder}/{i:04d}.npz"
        have = dict(zip(*np.load(path).values())) if os.path.exists(path) else {}      # passage position -> score
        new = [j for j in top[i] if j not in have]
        if new:
            if model is None:
                import torch
                from sentence_transformers import CrossEncoder
                model = CrossEncoder(NAME, device="cpu", trust_remote_code=False, max_length=512,
                                     model_kwargs={"dtype": torch.bfloat16})   # 4x faster on this CPU, scores differ by < 0.004
            best = [flat[f.start[j] + S[i, f.start[j]:end[j]].argmax()] for j in new]
            have |= dict(zip(new, model.predict([(q, b) for b in best], batch_size=8, show_progress_bar=False).tolist()))
            np.savez(path, j=np.array(list(have)), s=np.array(list(have.values())))
            n += len(new)
            if i % 5 == 0:
                print(f"{i + 1}/{len(d.q)} questions, {(time.time() - t0) / n:.2f}s per passage", flush=True)
        out[i, top[i]] = [have[j] for j in top[i]]
    return out


if __name__ == "__main__":
    dataset, depth = sys.argv[1], int((sys.argv[2:] or [20])[0])
    d, _ = get(dataset)
    C = year_rule(d, best_scores(d))
    R = rerank_scores(d, dataset, C, depth)
    d.eval("combined (search)", C)
    d.eval(f"{NAME} only, top {depth}", blend(C, R, "only"))
    d.eval(f"combined + {NAME}, equal weight, top {depth}", blend(C, R))
