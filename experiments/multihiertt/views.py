"""Named passage views: for each passage, the list of pieces it is searched by."""
import re

from experiments.multihiertt.text import blocks, table_text, table_views, windows


def text_of(t):
    return [" ".join(b) for k, b in blocks(t) if k == "text"]


def view(name, d):
    if name == "full":
        return [[t] for t in d.text]
    if name == "blocks":
        return [table_text(t) for t in d.text]
    if name.startswith("win"):
        size, over = map(int, name[3:].split("/"))
        return [windows(t, size, over) for t in d.text]
    if name == "labels":
        return [[" . ".join(ls)] if ls else [t] for ls, t in zip(d.labels, d.text)]
    if name == "rows":
        return [text_of(t) + [r for _, _, ls in table_views(t) for r in ls] for t in d.text]
    if name == "rows+textwin":
        return [[w for x in text_of(t) for w in windows(x, 128, 64)] + [r for _, _, ls in table_views(t) for r in ls]
                for t in d.text]
    if name == "rows+caption":
        return [text_of(t) + [f"{c} {r}" for c, _, ls in table_views(t) for r in ls] for t in d.text]
    if name == "rows no numbers":
        return [text_of(t) + [re.sub(r"\S*\d\S*", lambda m: m[0] if re.search(r"(19|20)\d\d", m[0]) else " ", r)
                              for _, _, ls in table_views(t) for r in ls] for t in d.text]
    if name == "row windows":  # five rows at a time, so neighbouring line items share a piece
        return [text_of(t) + ["\n".join(ls[i:i + 5]) for _, _, ls in table_views(t) for i in range(0, max(1, len(ls)), 3)]
                for t in d.text]
    raise ValueError(name)


def bm25(f, queries, **k):
    """Words plus word pairs, summed before taking the best piece."""
    import numpy as np
    s = f.score(queries, 1, best=False, **k) + f.score(queries, 2, best=False, **k)
    return np.maximum.reduceat(s, f.start, axis=1)
