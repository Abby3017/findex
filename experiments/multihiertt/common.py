"""Load once, evaluate on dev: overall, one-hop, multi-hop, and how often every fact is covered."""
import json

import numpy as np

from experiments.multihiertt.engine import order_of, rank, terms
from experiments.multihiertt.hops import facts, label_joins
from experiments.multihiertt.score import load, scores
from experiments.multihiertt.text import aligned_to_pipes, clean, labels


class Data:
    def __init__(self, name="multiheirtt", split="dev"):
        name, _, option = name.partition("+")   # "convfinqa+tables" also reads aligned-column tables
        corpus, self.queries, dev, test = load(name)
        self.rel = dev if split == "dev" else test
        self.qids = list(self.rel)
        self.ids = order_of(corpus)
        self.raw = [corpus[i] for i in self.ids]
        self.text = [clean(t) for t in self.raw]
        if option == "tables":
            self.text = [aligned_to_pipes(t) for t in self.text]
        self.labels = [labels(t) for t in self.text]
        self.q = [self.queries[q] for q in self.qids]
        self.keep = label_joins([x for ls in self.labels for x in ls])
        self.facts = [facts(q, self.keep) or [q] for q in self.q]
        self.multi = np.array([len(f) >= 2 for f in self.facts])
        kw = json.load(open("analysis/artifacts/unified/query_keywords.json"))[name]
        self.kw = [kw[q] for q in self.qids]
        self.base = None
        # Which correct passages hold each fact best (share of its words); used for reporting only.
        pos = {i: n for n, i in enumerate(self.ids)}
        self.need = []
        for q, fs in zip(self.qids, self.facts):
            gold = {i: set(terms(self.text[pos[i]])) for i in self.rel[q]}
            need = []
            for f in fs:
                w = set(terms(f))
                share = {i: len(w & g) / max(1, len(w)) for i, g in gold.items()}
                need.append({i for i, x in share.items() if x and x == max(share.values())})
            self.need.append([n for n in need if n])

    def covered(self, ranked, k):
        return np.array([all(n & set(ranked[q][:k]) for n in need) for q, need in zip(self.qids, self.need)])

    def eval(self, name, s):
        ranked = s if isinstance(s, dict) else rank(s, self.ids, self.qids)
        r = scores(ranked, self.rel)
        if self.base is None:
            self.base = r
        d = r[:, 0] - self.base[:, 0]
        lo, hi = np.percentile(np.random.default_rng(0).choice(d, (2000, len(d))).mean(1), [2.5, 97.5])
        m = self.multi
        first = np.mean([ranked[q][0] in self.rel[q] for q in self.qids])
        print(f"| {name} | {r[:, 0].mean():.3f} | {r[:, 1].mean():.3f} | {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] | "
              f"{r[~m, 0].mean():.3f} / {r[m, 0].mean():.3f} | "
              f"{self.covered(ranked, 10)[m].mean():.2f} / {self.covered(ranked, 100)[m].mean():.2f} | {first:.2f} |", flush=True)
        return ranked


HEADER = ("| setup | nDCG@10 | recall@100 | nDCG vs baseline [95%] | one / multi-hop nDCG | multi-hop: all facts @10 / @100 | P@1 |\n"
          "|---|---:|---:|---|---|---|---:|")
