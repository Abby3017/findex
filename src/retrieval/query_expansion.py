"""Query expansion for FinDER retrieval.

Financial queries use abbreviations, ticker symbols, and informal jargon
("Capex", "Mgmt", "headcount", "who runs", "APPL" / "JnJ") that do not
exactly match the formal 10-K language in the corpus. This module enriches
the raw query with synonyms and related SEC terms so that:

- BM25 gets more exact-match terms to work with.
- Dense retrieval gets a richer query embedding that lies closer to the
  filing-style passages.

Two expansion strategies are provided:

1. Deterministic: a hand-curated map of FinDER entity aliases and financial
   jargon. Zero cost, zero hallucination, fully inspectable.
2. LLM-based: an OpenRouter LLM emits 8-12 concise keywords / line-item
   names per query, cached to disk. This catches query-specific concepts
   that the deterministic map misses.

Both strategies ADD terms to the original query; the original wording is
never replaced, so a misleading expansion cannot erase the user's intent.

Usage:
    from src.retrieval.query_expansion import get_expander
    expander = get_expander("deterministic", cleaner)
    expanded = expander.expand("CPNG free cash flow")
    # -> "cpng free cash flow coupang operating cash flow less capital ..."
"""

from __future__ import annotations

import json
import os
import re
from abc import ABC, abstractmethod
from pathlib import Path

from src.retrieval.cleaning import TextCleaner

# All 20 companies present in the FinDER corpus, with common aliases and
# likely typos encountered in the query set (e.g. "APPL" for "AAPL",
# "JnJ" / "JnJ" for "JNJ" / "Johnson & Johnson").
ENTITY_ALIASES: dict[str, str] = {
    "APPL": "AAPL Apple Inc.",
    "AAPL": "Apple Inc.",
    "ADBE": "Adobe",
    "AMZN": "Amazon Amazon.com",
    "BRK": "BRK.A BRK.B Berkshire Hathaway",
    "BRK.A": "Berkshire Hathaway",
    "BRK.B": "Berkshire Hathaway",
    "CPNG": "Coupang",
    "DAL": "Delta Air Lines",
    "GOOGL": "Alphabet Google",
    "HD": "Home Depot",
    "JNJ": "Johnson & Johnson JnJ",
    "JnJ": "Johnson & Johnson JNJ",
    "JPM": "JPMorgan Chase",
    "LIN": "Linde plc",
    "META": "Meta Platforms Facebook",
    "MSFT": "Microsoft",
    "NFLX": "Netflix",
    "NVDA": "NVIDIA",
    "ORCL": "Oracle",
    "PG": "Procter Gamble P&G",
    "TSLA": "Tesla",
    "UNH": "UnitedHealth Group",
    "V": "Visa",
}

# Financial / SEC 10-K jargon that appears in queries but may not appear in
# the target passage with the same wording.
FINANCIAL_JARGON: dict[str, str] = {
    "capex": "capital expenditures purchases of property and equipment",
    "mgmt": "management executive officers of the registrant",
    "management": "executive officers of the registrant",
    "headcount": "workforce employees full-time employees",
    "workforce": "employees headcount full-time employees",
    "earning": "net income earnings revenues results of operations",
    "earnings": "net income revenues results of operations",
    "revenue": "net sales revenues",
    "revenues": "net sales revenue",
    "rpo": "remaining performance obligations",
    "share repurchase": "stock repurchase buyback treasury stock",
    "stock buyback": "share repurchase treasury stock",
    "buyback": "share repurchase treasury stock",
    "free cash flow": "operating cash flow less capital expenditures net cash provided by operating activities",
    "fcff": "free cash flow operating cash flow",
    "m&a": "mergers acquisitions business combinations",
    "acquisition": "acquisitions business combinations definitive agreement",
    "acquisitions": "business combinations definitive agreement",
    "divestitures": "sale of business divested dispositions",
    "divested": "divestitures sale of business dispositions",
    "who runs": "executive officers of the registrant chairman chief executive officer ceo",
    "ceo": "chief executive officer executive officers",
    "cfo": "chief financial officer executive officers",
    "kpi": "key performance indicators metrics",
    "segment": "operating segments reportable segments",
    "cogs": "cost of revenues cost of sales",
    "operating margin": "operating income loss revenues",
    "gross margin": "gross profit revenues",
    "roa": "return on assets net income total assets",
    "roe": "return on equity net income shareholders equity",
    "eps": "earnings per share diluted basic",
    "ebitda": "earnings before interest taxes depreciation amortization",
}


_TICKER = re.compile(r"^[A-Z]{1,5}(?:\.[A-Z])?$")
# Generic words inside ENTITY_ALIASES names that must not trigger a ticker alone.
_NAME_STOPWORDS = {"inc.", "plc", "group", "air", "lines", "home", "platforms", "chase"}


def reverse_aliases(aliases: dict[str, str]) -> dict[str, str]:
    """Company-name word -> ticker(s), derived from ENTITY_ALIASES.

    "Coupang" -> "CPNG", "Google" -> "GOOGL", "Berkshire" -> "BRK.A BRK.B",
    "Apple" -> "AAPL" (the APPL typo entry points at its real ticker).
    shortcut: single name words only ("Depot" stands in for "Home Depot"),
    switch to phrase matching if a generic word starts firing on other companies.
    """
    out: dict[str, str] = {}
    for key, value in aliases.items():
        tokens = value.split()
        tickers = " ".join(t for t in tokens if _TICKER.match(t)) or key
        for tok in tokens:
            if (_TICKER.match(tok) or len(tok) < 3 or tok.lower() in _NAME_STOPWORDS
                    or tok.lower() == key.lower()):
                continue
            out.setdefault(tok, tickers)
    return out


def _make_pattern(term: str) -> re.Pattern:
    """Build a case-insensitive regex that matches `term` as a word.

    Single-letter tickers (e.g. "V") must be standalone tokens; longer
    aliases can use word boundaries safely.
    """
    if len(term) <= 1:
        return re.compile(rf"(?:^|(?<=\s)){re.escape(term)}(?:$|(?=\s))", re.IGNORECASE)
    return re.compile(rf"\b{re.escape(term)}\b", re.IGNORECASE)


class QueryExpander(ABC):
    """Base class: expand a query string into an enriched query string."""

    name = "base"

    @abstractmethod
    def expand(self, query_text: str, query_id: str | None = None) -> str:
        """Return the expanded query (cleaned and ready for retrieval)."""
        ...


class DeterministicExpander(QueryExpander):
    """Hand-curated expansion for FinDER entities and financial jargon.

    Matches whole words / standalone tokens in the query and appends the
    associated synonyms. The original query text always comes first so that
    exact user intent is preserved.
    """

    name = "deterministic"

    def __init__(
        self,
        cleaner: TextCleaner | None = None,
        entity_aliases: dict[str, str] | None = None,
        jargon: dict[str, str] | None = None,
        reverse_tickers: bool = False,
    ) -> None:
        self.cleaner = cleaner
        self.entity_aliases = entity_aliases or ENTITY_ALIASES
        self.jargon = jargon or FINANCIAL_JARGON
        self._entity_patterns = {
            k: _make_pattern(k) for k in self.entity_aliases
        }
        self._jargon_patterns = {k: _make_pattern(k) for k in self.jargon}
        # Name -> ticker direction (off by default so earlier runs reproduce).
        self._reverse = (
            {name: (_make_pattern(name), t) for name, t in reverse_aliases(self.entity_aliases).items()}
            if reverse_tickers else {}
        )

    def expand(self, query_text: str, query_id: str | None = None) -> str:
        additions: list[str] = []
        for term, pattern in self._entity_patterns.items():
            if pattern.search(query_text):
                additions.append(self.entity_aliases[term])
        for term, pattern in self._jargon_patterns.items():
            if pattern.search(query_text):
                additions.append(self.jargon[term])
        for pattern, tickers in self._reverse.values():
            if pattern.search(query_text):
                present = f"{query_text} {' '.join(additions)}"
                new = [t for t in tickers.split() if not _make_pattern(t).search(present)]
                if new:
                    additions.append(" ".join(new))
        expanded = query_text
        if additions:
            expanded = f"{query_text} {' '.join(additions)}"
        if self.cleaner is not None:
            expanded = self.cleaner.clean(expanded)
        return expanded


class LLMKeywordExpander(QueryExpander):
    """LLM-based keyword expansion, cached per query id.

    The LLM is asked to produce a short JSON array of 10-K search terms
    (line-item names, section headers, ticker/company aliases) for the
    question. The expanded query is the original question plus those terms.
    This is deliberately concise (not a full HyDE paragraph) so it helps
    BM25 exact matching without hallucinating fake numbers or biasing
    multi-relevant-doc queries.

    Args:
        llm: any object exposing `complete(prompt) -> str` (e.g.
            `OpenRouterClient` from `src.retrieval.hyde`).
        cleaner: cleaner applied to the final expanded query.
        prompt: prompt template with `{query}` and `{query_id}` placeholders.
        cache_path: JSON file mapping query_id -> expanded query string.
            Existing entries are reused; new entries are written immediately.
    """

    name = "llm_keywords"

    DEFAULT_PROMPT = (
        "You are helping retrieve relevant passages from SEC 10-K annual "
        "reports for the following financial question.\n\n"
        "Return ONLY a JSON array of 5-8 concise search terms that would "
        "help find the answer. Follow these rules strictly:\n"
        "1. Use formal SEC / 10-K language (line-item names, section headers).\n"
        "2. Include synonyms for the EXACT concept in the question.\n"
        "3. ONLY include a company name or ticker if it is directly related "
        "to the question; never invent a different company.\n"
        "4. Do not add generic section names (e.g. 'Risk Factors', 'Business') "
        "unless the question specifically asks about them.\n"
        "5. Output ONLY the JSON array, no explanations.\n\n"
        "Question: {query}\n\n"
        "JSON array:"
    )

    def __init__(
        self,
        llm,
        cleaner: TextCleaner | None = None,
        prompt: str = DEFAULT_PROMPT,
        cache_path: str | Path | None = None,
    ) -> None:
        self.llm = llm
        self.cleaner = cleaner
        self.prompt = prompt
        self.cache_path = Path(cache_path) if cache_path else None
        self._cache: dict[str, str] = {}
        if self.cache_path and self.cache_path.exists():
            self._cache = json.loads(self.cache_path.read_text())

    def expand(self, query_text: str, query_id: str | None = None) -> str:
        """Return original query + LLM keywords (cached)."""
        if query_id is None:
            raise ValueError("LLMKeywordExpander requires query_id for caching")
        if query_id not in self._cache:
            raw = self.llm.complete(self.prompt.format(query=query_text))
            keywords = self._parse_keywords(raw)
            self._cache[query_id] = keywords
            self._save()
        expanded = f"{query_text} {self._cache[query_id]}"
        if self.cleaner is not None:
            expanded = self.cleaner.clean(expanded)
        return expanded

    def _parse_keywords(self, raw: str) -> str:
        """Extract keywords from LLM output; fall back to the raw text."""
        text = (raw or "").strip()
        if not text:
            return ""
        # Try to pull out a JSON array.
        if "[" in text and "]" in text:
            start, end = text.index("["), text.rindex("]") + 1
            try:
                arr = json.loads(text[start:end])
                if isinstance(arr, list):
                    return " ".join(str(x).strip() for x in arr if str(x).strip())
            except json.JSONDecodeError:
                pass
        # If JSON parsing fails, just use the raw text stripped of markdown.
        text = re.sub(r"^```json?|```$", "", text, flags=re.MULTILINE).strip()
        return text

    def _save(self) -> None:
        if self.cache_path is None:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(
            json.dumps(self._cache, indent=2, ensure_ascii=False)
        )


class HybridExpander(QueryExpander):
    """Deterministic expansion followed by LLM keyword expansion.

    This combines the reliability of the hand-curated map with the
    flexibility of LLM-generated synonyms. Both term sets are appended to
    the original query.
    """

    name = "hybrid"

    def __init__(
        self,
        deterministic: DeterministicExpander,
        llm: LLMKeywordExpander,
    ) -> None:
        self.deterministic = deterministic
        self.llm = llm

    def expand(self, query_text: str, query_id: str | None = None) -> str:
        # Start with deterministic expansion (cleans internally).
        det = self.deterministic.expand(query_text)
        # Then append LLM keywords; the LLM sees the *original* question so
        # it is not confused by our injected synonyms.
        llm_part = self.llm.expand(query_text, query_id=query_id)
        # det already contains the original query; llm_part also contains it.
        # Avoid duplicating the original query text.
        det_original = self.deterministic.cleaner.clean(query_text) if self.deterministic.cleaner else query_text
        llm_keywords = llm_part.replace(det_original, "", 1).strip()
        if llm_keywords:
            return f"{det} {llm_keywords}"
        return det


EXPANDERS: dict[str, type[QueryExpander]] = {
    "deterministic": DeterministicExpander,
    "llm_keywords": LLMKeywordExpander,
    "hybrid": HybridExpander,
}


def get_expander(
    name: str,
    cleaner: TextCleaner | None = None,
    llm=None,
    cache_path: str | Path | None = None,
    reverse_tickers: bool = False,
) -> QueryExpander:
    """Factory for query expanders.

    Args:
        name: "deterministic", "llm_keywords", or "hybrid".
            ("identity" is not an expander class — callers skip expansion
            entirely when the expander name is "identity".)
        cleaner: cleaner applied to expanded queries.
        llm: required for "llm_keywords" and "hybrid".
        cache_path: optional cache path for the LLM expander.
        reverse_tickers: deterministic only; also add the ticker for company names.
    """
    if name == "deterministic":
        return DeterministicExpander(cleaner=cleaner, reverse_tickers=reverse_tickers)
    if name in ("auto", "auto_alias", "auto_abbr"):
        from src.retrieval.auto_expansion import load_auto_expander

        return load_auto_expander(name, cleaner)
    if name == "llm_keywords":
        if llm is None:
            raise ValueError("llm is required for llm_keywords expander")
        return LLMKeywordExpander(llm=llm, cleaner=cleaner, cache_path=cache_path)
    if name == "hybrid":
        if llm is None:
            raise ValueError("llm is required for hybrid expander")
        det = DeterministicExpander(cleaner=cleaner)
        llm_exp = LLMKeywordExpander(llm=llm, cleaner=cleaner, cache_path=cache_path)
        return HybridExpander(deterministic=det, llm=llm_exp)
    raise ValueError(f"Unknown expander '{name}'. Choose from {list(EXPANDERS)}")
