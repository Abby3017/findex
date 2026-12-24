"""Cleaning, tokens and passage views. No function here ever sees an id."""
import re

from nltk.stem import PorterStemmer

# Closed-class English words only (standard stop words), nothing taken from the questions.
FUNCTION_WORDS = set(
    "a an the of in on at for to from by with and or is are was were be been do does did what which "
    "when where how who that this those these it its as if than there will would can s much many".split())
_stem, _cache = PorterStemmer(), {}


def words(s):
    return re.findall(r"[a-z0-9]+", s.lower())


def stem(w):
    if w not in _cache:
        _cache[w] = w if w.isdigit() else _stem.stem(w)
    return _cache[w]


def clean(s):
    s = re.sub("\x80\x99", "'", s)
    s = re.sub("[\x80-\x9f]+", " ", s)
    s = re.sub(r"\b(\d{1,2})((?:19|20)\d\d)\b", r"\1 \2", s)       # "December 312012"
    s = re.sub(r"(?<=[a-z)])(?=(?:19|20)\d\d\b)", " ", s)            # "December2012"
    return re.sub(r"(?<=[a-z])(?=[A-Z][a-z])", " ", s)                # "RentableSquare"


def aligned_to_pipes(s):
    """ConvFinQA draws tables as aligned columns ("sales | $ 2455 | $ 2245" over a dashed rule)."""
    lines = [ln for ln in s.split("\n") if not re.fullmatch(r"[-\s|]*-[-\s|]*", ln)]
    return "\n".join(f"| {ln.strip()} |" if " | " in ln and not ln.startswith("|") else ln for ln in lines)


def blocks(s):
    """[('table', [row, ...]) or ('text', [line, ...])] in reading order; a row is a list of cells."""
    out = []
    for line in s.split("\n"):
        kind = "table" if line.startswith("|") else "text"
        item = [c.strip() for c in line.strip().strip("|").split("|")] if kind == "table" else line
        if not out or out[-1][0] != kind:
            out.append((kind, []))
        out[-1][1].append(item)
    return out


def is_num(c):
    return bool(re.search(r"\d", c)) and not re.search(r"[A-Za-z]{3}", c)


def is_year(c):
    return bool(re.fullmatch(r"\D*(?:19|20)\d\d\D*", c))


def header_rows(rows):
    """Leading rows without data cells: years and words are headers, amounts are not."""
    n = 0
    for r in rows[:4]:
        cells = [c for c in r[1:] if c]
        if (cells and all(is_year(c) or not is_num(c) for c in cells)) or n == 0:
            n += 1
        else:
            break
    return n


def labels(s):
    """Row labels and column headers of every table."""
    out = []
    for kind, rows in blocks(s):
        if kind == "table":
            h = header_rows(rows)
            out += [c for r in rows[:h] for c in r if c] + [r[0] for r in rows[h:] if r[0]]
    return out


def table_views(s):
    """Per table: (caption line before it, header text, section-labelled rows as text)."""
    out, before = [], ""
    for kind, rows in blocks(s):
        if kind == "text":
            before = " ".join(rows[-1].split()[-40:])
            continue
        h = header_rows(rows)
        width = max(map(len, rows))
        cols = [" ".join(dict.fromkeys(r[j] for r in rows[:h] if j < len(r) and r[j])) for j in range(width)]
        section, lines = "", []
        for r in rows[h:]:
            if not any(r[1:]):
                section = r[0]
                continue
            vals = "; ".join(f"{cols[j]}: {c}" for j, c in enumerate(r) if j and c)
            lines.append(f"{section} {r[0]}, {vals}")
        out.append((before, " ".join(cols), lines))
        before = ""
    return out


def windows(s, size, overlap=0):
    w = s.split()
    step = size - overlap
    return [" ".join(w[i:i + size]) for i in range(0, max(1, len(w) - overlap), step)]


def table_text(s):
    return [("\n".join(" | ".join(r) for r in b)) if k == "table" else " ".join(b) for k, b in blocks(s)]
