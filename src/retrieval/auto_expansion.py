"""Automated (non-hand-written) FinDER query expansion.

1. Alias table: ticker -> company names/aliases. Tickers come from the corpus
   (corpus_id prefixes); names are generated ONCE by an LLM for those tickers
   and cached as JSON (`build_alias_table`). Queries are matched exact + fuzzy
   (typos like "APPL" -> AAPL).
2. Abbreviation table: Schwartz-Hearst-style "long form (ABBR)" mining over the
   corpus text, with counts (`mine_abbreviations`).

Both only ADD terms; the original query is kept (same contract as
DeterministicExpander).
"""

from __future__ import annotations

import difflib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from src.retrieval.cleaning import TextCleaner
from src.retrieval.query_expansion import QueryExpander

_LEGAL_SUFFIXES = {"inc", "incorporated", "corporation", "corp", "co", "plc", "ltd", "llc", "the"}
_TICKER_RE = re.compile(r"^([A-Z]+(?:\.[A-Z])?)\d")
_ALIAS_PROMPT = (
    "For each US stock ticker below, give the company's common names and "
    "aliases as used in news and SEC filings (legal name, short name, former "
    "or alternate names such as Google for GOOGL, Facebook for META). Return "
    "ONLY a JSON object mapping ticker -> list of strings.\nTickers: {tickers}"
)


def corpus_tickers(corpus) -> list[str]:
    """Distinct ticker prefixes of FinDER corpus ids (e.g. MSFT20230014 -> MSFT)."""
    return sorted({m.group(1) for d in corpus if (m := _TICKER_RE.match(d.id_))})


def build_alias_table(tickers: list[str], llm, cache_path: str | Path) -> dict[str, list[str]]:
    """ticker -> aliases; generated once by `llm.complete`, then read from cache."""
    cache_path = Path(cache_path)
    if cache_path.exists():
        return json.loads(cache_path.read_text())
    raw = llm.complete(_ALIAS_PROMPT.format(tickers=", ".join(tickers)))
    table = json.loads(raw[raw.index("{") : raw.rindex("}") + 1])
    table = {t: [str(a) for a in table.get(t, [])] for t in tickers}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(table, indent=2, ensure_ascii=False))
    return table


_WIKIDATA_SPARQL = (
    "SELECT DISTINCT ?name WHERE {{ ?item p:P414 ?s. ?s ps:P414 ?ex; pq:P249 \"{ticker}\". "
    "VALUES ?ex {{ wd:Q13677 wd:Q82059 }} "  # NYSE, Nasdaq: ticker symbols repeat across exchanges
    "{{ ?item rdfs:label|skos:altLabel|wdt:P1813 ?name }} "
    # subsidiaries (P355) and brands (P1716): label, alternate names and short name (AWS is a P1813/altLabel)
    "UNION {{ ?item wdt:P355|wdt:P1716 ?o. ?o rdfs:label|skos:altLabel|wdt:P1813 ?name }} "
    "FILTER(!isLiteral(?name) || lang(?name) IN (\"en\", \"mul\", \"\")) }}"  # P1813 values may carry other tags
)


def fetch_wikidata_aliases(ticker: str) -> list[str]:
    """Names, aliases, subsidiaries and brands of the company listed under `ticker`."""
    import time
    import urllib.parse
    import urllib.request

    url = "https://query.wikidata.org/sparql?format=json&query=" + urllib.parse.quote(
        _WIKIDATA_SPARQL.format(ticker=ticker)
    )
    req = urllib.request.Request(url, headers={"User-Agent": "finance-rag-research/0.1"})
    with urllib.request.urlopen(req, timeout=60) as r:
        rows = json.load(r)["results"]["bindings"]
    time.sleep(1)  # shortcut: fixed politeness delay, no retry/backoff; swap for the local table later
    return sorted({b["name"]["value"] for b in rows})


def build_wikidata_alias_table(tickers: list[str], cache_path: str | Path, fetch=fetch_wikidata_aliases):
    """ticker -> Wikidata aliases, one API call per ticker, cached locally. Only
    tickers missing from the cache are fetched, so a rerun resumes."""
    cache_path = Path(cache_path)
    table = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    for t in tickers:
        if t not in table:
            table[t] = fetch(t)
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(table, indent=1, ensure_ascii=False))
    return table


class AliasMatcher:
    """Match query mentions (exact, then fuzzy) to tickers."""

    def __init__(self, table: dict[str, list[str]], fuzzy_cutoff: float = 0.8) -> None:
        self.table = table
        self.cutoff = fuzzy_cutoff
        # lowercase surface form -> ticker; tickers of <=2 chars (V, HD, PG) are
        # matched case-sensitively below to avoid hitting the word "v"/"hd".
        self.forms: dict[str, str] = {}
        for t, names in table.items():
            for s in [t, *names]:
                self.forms.setdefault(s.lower(), t)
        self.short = {t for t in table if len(t) <= 2}
        # shortcut: fuzzy only on single tokens of >=4 chars, not multiword names.
        self.fuzzy_forms = [f for f in self.forms if len(f) >= 4 and " " not in f]

    def match(self, query: str, fuzzy: bool = True) -> list[str]:
        found: list[str] = []
        low = query.lower()
        for form in sorted(self.forms, key=len, reverse=True):
            t = self.forms[form]
            if t in found or (form == t.lower() and t in self.short):
                continue
            if re.search(rf"(?<!\w){re.escape(form)}(?!\w)", low):
                found.append(t)
        for t in self.short:  # exact-case standalone short tickers
            if t not in found and re.search(rf"(?<![\w.]){t}(?![\w.])", query):
                found.append(t)
        for tok in re.findall(r"[A-Za-z][A-Za-z.&]{3,}", query) if fuzzy else []:
            if tok.lower() in self.forms:
                continue
            close = difflib.get_close_matches(tok.lower(), self.fuzzy_forms, n=1, cutoff=self.cutoff)
            if close and self.forms[close[0]] not in found:
                found.append(self.forms[close[0]])
        return found

    def terms(self, ticker: str) -> list[str]:
        # Strip legal suffixes (Inc., Corporation, ...) and dedupe: those words
        # occur in every company's filings and add cross-company BM25 noise.
        out: dict[str, str] = {}
        for a in [ticker, *self.table[ticker]]:
            a = " ".join(w for w in a.replace(",", " ").split() if w.lower().strip(".") not in _LEGAL_SUFFIXES)
            if a:
                out.setdefault(a.lower(), a)
        return list(out.values())


# ---- Schwartz-Hearst abbreviation mining -------------------------------------

_PAREN_RE = re.compile(r"\(([A-Za-z][A-Za-z0-9&.\-]{1,9})\)")


def _best_long_form(short: str, window: str) -> str | None:
    """Schwartz-Hearst backward match: each short-form char must appear in the
    window going right-to-left; the first char must start a word."""
    s, ls = short.lower(), window.lower()
    si, li = len(s) - 1, len(ls) - 1
    while si >= 0:
        c = s[si]
        if not c.isalnum():
            si -= 1
            continue
        while li >= 0 and (ls[li] != c or (si == 0 and li > 0 and ls[li - 1].isalnum())):
            li -= 1
        if li < 0:
            return None
        si, li = si - 1, li - 1
    return window[li + 1 :].strip()


def extract_pairs(text: str) -> list[tuple[str, str]]:
    """All (abbr, long form) pairs from 'long form (ABBR)' patterns in `text`."""
    pairs = []
    for m in _PAREN_RE.finditer(text):
        short = m.group(1)
        letters = sum(c.isalpha() for c in short)
        if letters < 2 or not (short.isupper() or short[1:].isupper() or short.lower() == "capex"):
            continue  # require an acronym-looking token (ABBR, CapEx, eCPM-style)
        words = text[: m.start()].split()
        max_words = min(len(short) + 5, len(short) * 2)
        window = " ".join(words[-max_words:])
        long = _best_long_form(short, window)
        if long and len(long.split()) >= 2 and len(long) > len(short) and long.split()[0].lower() != "the":
            pairs.append((short, long))
    return pairs


def mine_abbreviations(texts, min_count: int = 3) -> dict[str, dict]:
    """abbr -> {long_form (most frequent), count, variants}, keeping count >= min_count."""
    forms: dict[str, Counter] = defaultdict(Counter)
    for text in texts:
        for short, long in extract_pairs(text):
            forms[short.lower()][long.lower().strip(" ,;:")] += 1
    out = {}
    for abbr, c in forms.items():
        total = sum(c.values())
        if total >= min_count:
            out[abbr] = {"long_form": c.most_common(1)[0][0], "count": total, "variants": dict(c.most_common(3))}
    return out


# ---- Expander ----------------------------------------------------------------

class AutoExpander(QueryExpander):
    """Alias expansion and/or abbreviation expansion (flags select 1 / 2 / both)."""

    def __init__(self, matcher: AliasMatcher | None, abbrevs: dict[str, dict] | None,
                 cleaner: TextCleaner | None = None, name: str = "auto") -> None:
        self.matcher, self.abbrevs, self.cleaner, self.name = matcher, abbrevs, cleaner, name

    def expand(self, query_text: str, query_id: str | None = None) -> str:
        add: list[str] = []
        if self.matcher:
            for t in self.matcher.match(query_text):
                add += self.matcher.terms(t)
        if self.abbrevs:
            for tok in re.findall(r"[A-Za-z][A-Za-z&]*", query_text):
                # uppercase-as-written only: lowercase "it"/"ai" are ordinary words
                if tok.isupper() and (e := self.abbrevs.get(tok.lower())):
                    add.append(e["long_form"])
        out = f"{query_text} {' '.join(add)}" if add else query_text
        return self.cleaner.clean(out) if self.cleaner else out


def load_auto_expander(variant: str, cleaner: TextCleaner | None = None,
                       art_dir: str | Path = "results/finder_analysis/auto_expansion") -> AutoExpander:
    """variant: auto (alias+abbr) | auto_alias | auto_abbr. Reads cached tables."""
    art = Path(art_dir)
    matcher = abbrevs = None
    if variant in ("auto", "auto_alias"):
        matcher = AliasMatcher(json.loads((art / "alias_table.json").read_text()))
    if variant in ("auto", "auto_abbr"):
        abbrevs = json.loads((art / "abbreviations.json").read_text())
    return AutoExpander(matcher, abbrevs, cleaner, name=variant)
