"""HyDE (Hypothetical Document Embeddings) query transformation.

An LLM writes a hypothetical 10-K passage for each query; we embed that
passage (alongside the raw query) so the query embedding lands near real
filing text. This bridges the vocabulary gap seen in the FinDER diagnostics
("free cash flow" vs "net cash provided by operating activities less
purchases of property and equipment") — a semantic gap that token-level
cleaning experiments could not close.

Why not LlamaIndex's `HyDEQueryTransform`:
- it returns a `QueryBundle` consumed by LlamaIndex's own retriever, while
  our `DenseIndexer.retrieve()` takes a plain string;
- its default prompt is essay-style; FinDER needs filing-style passages.
The core idea (generate -> embed -> retrieve) is re-implemented here in ~30
lines that reuse our infrastructure. Fusion with the original-query ranking
(mitigating hallucination-driven misses, cf. the LlamaIndex HyDE notebook's
failure cases) is done by the caller via `src.diagnostics.fusion.rrf_fuse`.

Contract:
- hypothetical docs are used ONLY to produce a dense ranking for retrieval;
- BM25, the cross-encoder reranker and any downstream LLM always see the
  ORIGINAL query — never the hypothetical text;
- every LLM call is cached to disk keyed by query id, so re-runs (and future
  experiments) are free.

Usage:
    from src.retrieval.hyde import HyDEGenerator
    gen = HyDEGenerator(llm, cleaner, cache_path="results/.../hyde_docs.json")
    passage = gen.generate("q00022", "CPNG free cash flow")
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from src.retrieval.cleaning import TextCleaner

# FinDER-specific prompt (issue 1 of the HyDE plan): steer the LLM toward
# 10-K filing language with financial statement line items, not essays.
DEFAULT_FINDE_HYDE_PROMPT = (
    "Write a short excerpt from a company's 10-K annual report that would "
    "contain the answer to the following financial question. Include the "
    "relevant financial statement line items, figures, and company context. "
    "Use formal SEC filing language.\n\n"
    "Question: {query}\n\n"
    "Passage:"
)


class HyDEGenerator:
    """Generates and caches hypothetical 10-K passages for queries.

    Args:
        llm: any callable-style client exposing `complete(prompt) -> str`
            (see `OpenRouterClient` below). LlamaIndex's OpenAI LLM is NOT
            used: it hard-validates model names against OpenAI's catalog,
            which rejects OpenRouter ids like "openai/gpt-4o-mini".
        cleaner: the same cleaner used for the corpus, applied to the
            hypothetical passage before embedding.
        prompt: prompt template with a `{query}` placeholder.
        cache_path: JSON file mapping query_id -> hypothetical passage.
            Existing entries are reused (no LLM call); new entries are
            written after every generation.
    """

    def __init__(
        self,
        llm,
        cleaner: TextCleaner,
        prompt: str = DEFAULT_FINDE_HYDE_PROMPT,
        cache_path: str | Path | None = None,
    ) -> None:
        self.llm = llm
        self.cleaner = cleaner
        self.prompt = prompt
        self.cache_path = Path(cache_path) if cache_path else None
        self._cache: dict[str, str] = {}
        if self.cache_path and self.cache_path.exists():
            self._cache = json.loads(self.cache_path.read_text())

    def generate(self, query_id: str, query_text: str) -> str:
        """Return the hypothetical passage for a query (cached, cleaned)."""
        if query_id not in self._cache:
            passage = self.llm.complete(self.prompt.format(query=query_text))
            self._cache[query_id] = (passage or "").strip()
            self._save()
        return self.cleaner.clean(self._cache[query_id])

    def _save(self) -> None:
        if self.cache_path is None:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(
            json.dumps(self._cache, indent=2, ensure_ascii=False)
        )


class OpenRouterClient:
    """Minimal OpenAI-compatible chat client for OpenRouter.

    Uses the raw `openai` SDK (installed) instead of LlamaIndex's OpenAI LLM:
    the latter validates model names against OpenAI's catalog and rejects
    OpenRouter ids like "openai/gpt-4o-mini". The raw SDK passes the model
    string through untouched.

    Args:
        model: OpenRouter model id (e.g. "openai/gpt-4o-mini").
        api_base: OpenRouter's OpenAI-compatible endpoint.
        api_key: the API key.
        timeout: per-request timeout in seconds.
        temperature: 0 for deterministic hypothetical passages.
        max_tokens: cap passage length (FinDER chunks are short; ~400 tokens
            matches BGE's 512-token window comfortably).
    """

    def __init__(
        self,
        model: str = "openai/gpt-4o-mini",
        api_base: str = "https://openrouter.ai/api/v1",
        api_key: str | None = None,
        timeout: float = 60,
        temperature: float = 0.0,
        max_tokens: int = 400,
    ) -> None:
        from openai import OpenAI

        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = OpenAI(base_url=api_base, api_key=api_key, timeout=timeout)

    def complete(self, prompt: str) -> str:
        """Single completion for a prompt; returns the text or raises."""
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return response.choices[0].message.content or ""


def build_openrouter_llm(
    model: str = "openai/gpt-4o-mini",
    api_base: str = "https://openrouter.ai/api/v1",
    env_var: str = "OPEROUTER_API_KEY",
) -> OpenRouterClient:
    """OpenRouter chat client, key loaded from the environment.

    The key lives in `.env` as `OPEROUTER_API_KEY` and is loaded by the CLI
    via python-dotenv before this is called.
    """
    api_key = os.environ.get(env_var)
    if not api_key:
        raise RuntimeError(
            f"{env_var} not set — add it to .env (see the HyDE plan docs)."
        )
    return OpenRouterClient(model=model, api_base=api_base, api_key=api_key)
