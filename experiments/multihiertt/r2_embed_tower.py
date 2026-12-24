"""Small encoders trained from scratch on pseudo-questions made from the passages of both corpora.

python -m experiments.multihiertt.r2_embed_tower train <bag|attn|late> <minutes>
python -m experiments.multihiertt.r2_embed_tower score <dataset> <bag|attn|late> ...
No dev or test question or label is used in training; the step count is fixed by time, not chosen on dev.
"""
import os
import pickle
import random
import re
import sys
import time
from collections import Counter

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
import torch
import torch.nn.functional as F

from experiments.multihiertt.fast import Fast
from experiments.multihiertt.r2_embed import SCRATCH, best, cached, open_data, show
from experiments.multihiertt.text import FUNCTION_WORDS, blocks, table_views, windows, words

torch.set_num_threads(2)
SETS = ("multiheirtt", "convfinqa+tables")
YEAR = re.compile(r"\b(?:19|20)\d\d\b")
CHARS, DIM, LEN = 2 ** 15, 256, 160


def pieces(t):
    """Text windows and groups of five table rows."""
    out = [("text", w, "") for k, b in blocks(t) if k == "text" for w in windows(" ".join(b), 128, 64)]
    for cap, _, rows in table_views(t):
        out += [("table", "\n".join(rows[i:i + 5]), cap) for i in range(0, max(1, len(rows)), 3)]
    return [p for p in out if p[1].strip()] or [("text", t, "")]


def pseudo(kind, s, cap, rng):
    """One made-up question for a piece, or None. Plain sentence frames written before looking at any score."""
    if kind == "text":
        sents = [x for x in re.split(r"(?<=[.;]) +", s) if 6 <= len(x.split()) <= 60]
        if not sents:
            return None
        x = rng.choice(sents)
        return x, s.replace(x, " ")                      # the sentence is cut out of its passage
    if cap and rng.random() < 0.2:
        return cap, s
    rows = [r.split(", ", 1) for r in s.split("\n") if ", " in r]
    names = [r[0].strip() for r in rows if len(r[0].split()) and not r[0].strip().isdigit()]
    if not names:
        return None
    pick = rng.sample(names, min(len(names), rng.choice((1, 1, 2, 3))))
    pick = [" ".join(n.split()[-8:]) for n in pick]
    ys = sorted(set(YEAR.findall(s)))
    heads = [h.strip() for h in re.findall(r"(?:, |; )([^:;]{3,60}):", s) if not YEAR.search(h)]
    when = f" in {rng.choice(ys)}" if ys and rng.random() < 0.8 else ""
    if len(ys) > 1 and rng.random() < 0.25:
        when = f" from {ys[0]} to {ys[-1]}"
    if heads and rng.random() < 0.3:
        when = f" for {rng.choice(heads)}" + when
    x = rng.choice(("what is the {}{}?", "what was {}{}?", "{}{}", "change in {}{}", "total {}{}")).format(" and ".join(pick), when)
    if rng.random() < 0.5:                               # half the time hide some of the labels' words in the piece
        hide = {w for w in words(" ".join(pick)) if rng.random() < 0.4 and w not in FUNCTION_WORDS}
        s = re.sub(r"[A-Za-z]+", lambda m: " " if m[0].lower() in hide else m[0], s)
    return x, s


def prepare():
    f = f"{SCRATCH}/tower.pkl"
    if os.path.exists(f):
        return pickle.load(open(f, "rb"))
    rng, data = random.Random(0), {}
    df, P = Counter(), []
    for n in SETS:
        d = open_data(n)
        ps = [pieces(t) for t in d.text]
        data[n] = ps
        P += [(j + 10 ** 6 * SETS.index(n), *p) for j, g in enumerate(ps) for p in g]
    for _, _, s, _ in P:
        df.update(set(words(s)))
    vocab = {w: i + 1 for i, w in enumerate(sorted(w for w, c in df.items() if c >= 3 and w not in FUNCTION_WORDS))}
    idf = np.array([0] + [np.log(len(P) / df[w]) for w in vocab], np.float32)
    # training triples: pseudo-question, its piece, one BM25 hard negative from another passage
    trip = []
    for i in rng.sample(range(len(P)), min(len(P), 60000)):
        x = pseudo(*P[i][1:], rng)
        if x:
            trip.append((x[0], x[1], i))
    print(len(P), "pieces", len(vocab), "words", len(trip), "pairs", flush=True)
    own, neg = np.array([p[0] for p in P]), np.full(len(trip), -1)
    bm = Fast([[p[2]] for p in P], "wx")
    t = time.time()
    for a in range(0, len(trip), 400):
        if time.time() - t > 240:
            break
        s = bm.score([x[0] for x in trip[a:a + 400]], 1)
        s[own[None] == own[[x[2] for x in trip[a:a + 400]]][:, None]] = -1
        cand = np.argpartition(-s, 20, axis=1)[:, :20]
        neg[a:a + 400] = cand[np.arange(len(cand)), [rng.randrange(20) for _ in cand]]
    print("hard negatives for", (neg >= 0).sum(), f"in {time.time() - t:.0f}s", flush=True)
    out = dict(data=data, vocab=vocab, idf=idf, trip=[(q, s, P[n][2] if n >= 0 else None) for (q, s, _), n in zip(trip, neg)])
    pickle.dump(out, open(f, "wb"))
    return out


class Encoder(torch.nn.Module):
    """Word vector + its character n-grams; pooled by a learned weight per word ('bag'), after one attention layer ('attn'),
    or left as single words for MaxSim ('late')."""

    def __init__(self, vocab, idf, kind):
        super().__init__()
        self.vocab, self.kind = vocab, kind
        self.word = torch.nn.Embedding(len(vocab) + 1, DIM, padding_idx=0)
        self.char = torch.nn.EmbeddingBag(CHARS, DIM, mode="mean")
        torch.nn.init.normal_(self.word.weight, std=DIM ** -0.5)
        torch.nn.init.normal_(self.char.weight, std=DIM ** -0.5)
        with torch.no_grad():
            self.word.weight[0] = 0
        grams = [[0]]
        for w in vocab:
            b = f"<{w}>"
            grams.append([hash_(b[i:i + n]) for n in (3, 4, 5) for i in range(len(b) - n + 1)])
        self.register_buffer("flat", torch.tensor([g for x in grams for g in x]))
        self.register_buffer("off", torch.tensor(np.cumsum([0] + [len(x) for x in grams])[:-1]))
        self.weight = torch.nn.Parameter(torch.tensor(idf / idf.max()))
        self.scale = torch.nn.Parameter(torch.tensor(3.0))
        if kind == "attn":
            self.layer = torch.nn.TransformerEncoderLayer(DIM, 4, 512, 0.0, batch_first=True, norm_first=True)
            self.pos = torch.nn.Embedding(LEN, DIM)
            torch.nn.init.normal_(self.pos.weight, std=0.01)

    def table(self, used=None):
        """Vectors of all words, or of the used ones only (rows elsewhere stay zero): most of the time goes here."""
        used = torch.arange(len(self.off)) if used is None else used
        size = torch.diff(self.off, append=torch.tensor([len(self.flat)]))[used]
        off = torch.cumsum(size, 0) - size
        at = torch.repeat_interleave(self.off[used] - off, size) + torch.arange(int(size.sum()))
        v = self.word(used) + self.char(self.flat[at], off)
        return torch.zeros(len(self.off), DIM).index_copy(0, used, v)

    def ids(self, texts):
        x = [[self.vocab[w] for w in words(t) if w in self.vocab][:LEN] or [0] for t in texts]
        out = torch.zeros(len(x), max(map(len, x)), dtype=torch.long)
        for i, r in enumerate(x):
            out[i, :len(r)] = torch.tensor(r)
        return out

    def forward(self, x, T):
        v, w = T[x], F.softplus(4 * self.weight[x]) * (x > 0)
        if self.kind == "attn":
            h = v * DIM ** 0.5
            v = v + self.layer(h + self.pos.weight[:x.shape[1]], src_key_padding_mask=(x == 0) & (x.sum(1, keepdim=True) > 0)) / DIM ** 0.5
        return F.normalize((v * w[..., None]).sum(1), dim=1)

    def late(self, q, p, T):
        N = F.normalize(T, dim=1)
        w = F.softplus(4 * self.weight[q]) * (q > 0)
        s = torch.einsum("qad,pbd->qpab", N[q], N[p]).masked_fill((p == 0)[None, :, None], -1).amax(3)
        return (s * w[:, None]).sum(2) / w.sum(1).clamp(min=1e-6)[:, None]


def hash_(s):
    h = 2166136261
    for c in s.encode():
        h = (h ^ c) * 16777619 & 0xFFFFFFFF
    return h % CHARS


def train(kind, minutes):
    torch.manual_seed(0)
    rng, z = random.Random(1), prepare()
    trip = z["trip"]
    hard = [t for t in trip if t[2]]
    held, hard = hard[:512], hard[512:]
    m = Encoder(z["vocab"], z["idf"], kind)
    B = {"bag": 384, "attn": 96, "late": 64}[kind]
    opt = torch.optim.Adam(m.parameters(), lr=1e-3 if kind != "attn" else 5e-4)

    def logits(b):
        q, p = m.ids([x[0] for x in b])[:, :40], m.ids([x[1] for x in b] + [x[2] for x in b])
        T = m.table(torch.unique(torch.cat([q.ravel(), p.ravel()])))
        s = m.late(q, p, T) if kind == "late" else m(q, T) @ m(p, T).T
        return s * m.scale.exp()

    def check():
        with torch.no_grad():
            return np.mean([(logits(held[i:i + 64]).argmax(1) == torch.arange(64)).float().mean() for i in range(0, 512, 64)])

    print(kind, len(hard), "training triples; held-out accuracy (1 of 128) before", check(), flush=True)
    t, n, run, log = time.time(), 0, [], 60
    while time.time() - t < 60 * minutes:
        L = F.cross_entropy(logits(rng.sample(hard, B)), torch.arange(B))
        opt.zero_grad()
        L.backward()
        opt.step()
        n += 1
        run.append(L.item())
        if time.time() - t > log:
            log += 60
            print(f"step {n} loss {np.mean(run[-50:]):.3f} held-out {check():.3f} scale {m.scale.exp().item():.1f}", flush=True)
    print("steps", n, "epochs", round(n * B / len(hard), 1), "held-out", check())
    torch.save(m.state_dict(), f"{SCRATCH}/tower_{kind}.pt")


@torch.no_grad()
def tower_scores(d, kind):
    """questions x passages; needs a trained model in scratch. 'late0' and 'bag0' are the same models before any training,
    with random word vectors: the control that shows what training added over plain idf-weighted word matching."""
    z = prepare()
    torch.manual_seed(0)
    fresh, kind = kind.endswith("0"), kind.rstrip("0")
    m = Encoder(z["vocab"], z["idf"], kind)
    if not fresh:
        m.load_state_dict(torch.load(f"{SCRATCH}/tower_{kind}.pt"))
    T, groups = m.table(), z["data"][d.name]
    flat = [p[1] for g in groups for p in g]
    start = np.cumsum([0] + [len(g) for g in groups])[:-1]
    q = m.ids(d.q)
    if kind != "late":
        P = np.vstack([m(m.ids(flat[i:i + 256]), T).numpy() for i in range(0, len(flat), 256)])
        return best(m(q, T).numpy(), P, start)
    N = F.normalize(T, dim=1).numpy()
    w = (F.softplus(4 * m.weight[q]) * (q > 0)).numpy()
    X = [m.ids(flat[i:i + 256]).numpy() for i in range(0, len(flat), 256)]
    out = []
    for a in range(len(q)):
        k = q[a].numpy() > 0
        sim = N[q[a].numpy()[k]] @ N.T
        sim[:, 0] = -1
        s = np.concatenate([w[a][k] @ sim[:, x].max(2) for x in X])
        out.append(np.maximum.reduceat(s, start))
    return np.array(out)


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(sys.argv[2], float(sys.argv[3]))
    else:
        d = open_data(sys.argv[2])
        for kind in sys.argv[3:]:
            show(d, f"tower {kind}", cached(d, f"tower {kind}", lambda: tower_scores(d, kind)))
