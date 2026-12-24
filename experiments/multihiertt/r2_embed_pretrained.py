"""Pretrained models on the dev questions. Run with bge-small (views full, win256/0); see RESULTS.md. maxsim and cross were not run.

M=experiments.multihiertt.r2_embed_pretrained;  D=multiheirtt  (then D=convfinqa+tables)
python -m $M speed  $D BAAI/bge-small-en-v1.5 rowgroups+win    seconds per passage on 128 pieces, and the time for all
python -m $M encode $D BAAI/bge-small-en-v1.5 full             resumable: vectors saved in parts of 2,048
python -m $M score  $D BAAI/bge-small-en-v1.5 full             alone, BM25 alone, 80/20 mix, added to setup A, overlap
python -m $M maxsim $D <late-interaction model>                best window of A's top 1,000   (reranking)
python -m $M cross  $D <cross-encoder>                         best window of A's top 100     (reranking)

Views: full (cut at the model's limit), win128/64, rowgroups+win (five table rows with their headers, plus text windows).
A model folder on disk works as a name. Set HF_HOME to a scratch folder. No remote code. Dev only: open_data never loads the test half.
"""
import hashlib
import os
import re
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "3")
import numpy as np
import torch

from experiments.multihiertt.r2_embed import SCRATCH, best, cached, clue, flat, open_data, show
from experiments.multihiertt.text import blocks, table_views, windows

torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
PART = 2048
# Question prefix, as each model card asks. Passages need none for these models. Check the card before adding a model.
QUERY = {"BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: ",
         "BAAI/bge-base-en-v1.5": "Represent this sentence for searching relevant passages: "}


def pieces(d, view):
    if view != "rowgroups+win":
        return flat(d, view)
    p = [[w for k, b in blocks(t) if k == "text" for w in windows(" ".join(b), 128, 64)]
         + ["\n".join(r[i:i + 5]) for _, _, r in table_views(t) for i in range(0, max(1, len(r)), 5) if r] or [t] for t in d.text]
    return [x for g in p for x in g], np.cumsum([0] + [len(g) for g in p])[:-1]


def dense(name):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(name, device="cpu", trust_remote_code=False)


def encode(d, name, view, model=None):
    """One unit vector per piece. Finished parts are kept, so a stopped run continues where it was."""
    texts, start = pieces(d, view)
    key = hashlib.sha256("\0".join([name, view, *texts]).encode()).hexdigest()[:12]   # new text or model: new files
    folder = f"{SCRATCH}/vectors/{re.sub('[^A-Za-z0-9]+', '_', name)}.{key}"
    os.makedirs(folder, exist_ok=True)
    order = np.argsort([-len(t) for t in texts], kind="stable")          # equal lengths together: less padding
    out, t0, done = None, time.time(), 0
    for a in range(0, len(texts), PART):
        f, idx = f"{folder}/{a:07d}.npy", order[a:a + PART]
        if not os.path.exists(f):
            model = model or dense(name)
            v = model.encode([texts[i] for i in idx], batch_size=32, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
            np.save(f + ".tmp.npy", v.astype(np.float16))
            os.replace(f + ".tmp.npy", f)                                # a part is whole or absent
            done += len(idx)
            print(f"{a + len(idx)}/{len(texts)} pieces, {(time.time() - t0) / done:.3f}s each", flush=True)
        v = np.load(f)
        out = np.zeros((len(texts), v.shape[1]), np.float32) if out is None else out
        out[idx] = v
    return out, start


def questions(d, name, model=None):
    model = model or dense(name)
    return model.encode([QUERY.get(name, "") + q for q in d.q], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)


def score_matrix(d, name, view):
    """questions x passages, best piece per passage."""
    def make():
        P, start = encode(d, name, view)
        return best(questions(d, name), P, start)
    return cached(d, f"pre {name} {view}", make)


def speed(d, name, view):
    texts, _ = pieces(d, view)
    model = dense(name)
    pick = [texts[i] for i in np.random.default_rng(0).choice(len(texts), min(128, len(texts)), replace=False)]
    model.encode(pick[:8], show_progress_bar=False)
    t = time.time()
    model.encode(pick, batch_size=32, show_progress_bar=False)
    each = (time.time() - t) / len(pick)
    print(f"{name} {view}: {each:.3f}s per piece, {len(texts)} pieces, about {each * len(texts) / 60:.0f} minutes")


def candidates(d, k):
    texts, start = flat(d, "win128/64")
    end = np.append(start[1:], len(texts))
    return texts, start, end, np.argsort(-d.A, axis=1, kind="stable")[:, :k]


def rerank(d, name, k, scorer, kind):
    """Scores for A's top k only, saved per question; passages outside the list keep A's order below it."""
    texts, start, end, cand = candidates(d, k)
    folder = f"{SCRATCH}/vectors/{kind}.{re.sub('[^A-Za-z0-9]+', '_', name)}.{d.name.replace('+', '_')}.{k}"
    os.makedirs(folder, exist_ok=True)
    out = np.full(d.A.shape, np.nan, np.float32)
    for i, q in enumerate(d.q):
        f = f"{folder}/{i:04d}.npy"
        if not os.path.exists(f):
            ps = [p for j in cand[i] for p in range(start[j], end[j])]
            s = np.asarray(scorer(q, ps, texts), np.float32)
            at = np.cumsum([0] + [end[j] - start[j] for j in cand[i]])[:-1]
            np.save(f + ".tmp.npy", np.maximum.reduceat(s, at))
            os.replace(f + ".tmp.npy", f)
        out[i, cand[i]] = np.load(f)
    lo, hi = np.nanmin(out, 1, keepdims=True), np.nanmax(out, 1, keepdims=True)
    inside = np.nan_to_num((out - lo) / np.maximum(hi - lo, 1e-9))       # 0..1 on the list, 0 elsewhere
    listed = ~np.isnan(out)
    d.eval("setup A", d.A)
    d.eval(f"{name}: reorders A's top {k} (reranking)", np.where(listed, 10 + inside, d.A / d.A.max()))
    d.eval(f"A + {name} on A's top {k} (reranking)", d.A + inside)


def late(name):
    """MaxSim. Token vectors of a window are kept, since questions share candidates."""
    from sentence_transformers import MultiVectorEncoder
    model, seen = MultiVectorEncoder(name, device="cpu", trust_remote_code=False), {}

    def scorer(q, ps, texts):
        new = [p for p in ps if p not in seen]
        if new:
            for p, v in zip(new, model.encode_document([texts[p] for p in new], batch_size=32, show_progress_bar=False)):
                seen[p] = np.asarray(torch.as_tensor(v).cpu(), np.float16)
        Q = np.asarray(torch.as_tensor(model.encode_query([q], show_progress_bar=False)[0]).cpu(), np.float32)
        return [(Q @ seen[p].T.astype(np.float32)).max(1).sum() for p in ps]
    return scorer


def cross(name):
    from sentence_transformers import CrossEncoder
    model = CrossEncoder(name, device="cpu", trust_remote_code=False)
    return lambda q, ps, texts: model.predict([(q, texts[p]) for p in ps], batch_size=32, show_progress_bar=False)


if __name__ == "__main__":
    what, name = sys.argv[1], sys.argv[3]
    d = open_data(sys.argv[2])
    if what == "speed":
        speed(d, name, sys.argv[4])
    if what == "encode":
        encode(d, name, sys.argv[4])
    if what == "score":
        x = score_matrix(d, name, sys.argv[4])
        clue(d, [(f"{name} {sys.argv[4]}", x)])
        show(d, f"{name} {sys.argv[4]}", x, alone=False)
    if what == "maxsim":
        rerank(d, name, 1000, late(name), "maxsim")
    if what == "cross":
        rerank(d, name, 100, cross(name), "cross")
