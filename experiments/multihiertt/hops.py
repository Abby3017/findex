"""Split a question into facts, using sentence structure only. Fixed before any score was looked at.

A question is multi-hop when it splits into two or more facts:
  - a condition ("in the year with ...", "in the sections where ...") is a fact of its own
  - items joined by commas or "and" are separate facts
"""
import re

from experiments.multihiertt.text import FUNCTION_WORDS, words

COND = re.compile(
    r"\b(?:in|of|for|on|at|during)?\s*(?:the\s+)?(?:\w+\s+)?(?:year|years|section|sections|period|periods|quarter|quarters|table|tables)"
    r"\s+(?:with|where|when|in which|that|which)\b", re.I)
JOIN = re.compile(r"\s*,\s*(?!\d)(?:and\s+)?|\s+and\s+|\s+(?:excluding|without|except|compared to|relative to|divided by)\s+", re.I)


def label_joins(label_list):
    """Word pairs around "," or "and" inside table labels: "Cash and cash equivalents" is one item."""
    pairs = set()
    for lab in label_list:
        for m in JOIN.finditer(lab):
            left, right = words(lab[:m.start()]), words(lab[m.end():])
            if left and right:
                pairs.add((left[-1], right[0]))
    return pairs


def split_items(part, keep):
    out, last = [], 0
    for m in JOIN.finditer(part):
        left, right = words(part[last:m.start()]), words(part[m.end():])
        if not left or not right or (left[-1], right[0]) in keep:
            continue
        out.append(part[last:m.start()])
        last = m.end()
    return out + [part[last:]]


def facts(question, keep=frozenset()):
    q = re.sub(r"\((?:in|as)\b[^)]*\)|,?\s+in (?:thousand|million|billion)s?\b", " ", question).strip(" ?")
    parts, last = [], 0
    for m in COND.finditer(q):
        parts.append(q[last:m.start()])
        last = m.end()
    parts.append(q[last:])
    out, seen = [], set()
    for part in parts:
        for piece in split_items(part, keep):
            key = tuple(w for w in words(piece) if w not in FUNCTION_WORDS and not w.isdigit())
            if key and key not in seen:
                seen.add(key)
                out.append(piece.strip(" ,"))
    return out


def is_multi(question, keep=frozenset()):
    return len(facts(question, keep)) >= 2
