"""Converts provider-specific responses into SearchResult objects."""
from typing import Any, Literal

from config import MAX_SNIPPET_CHARS
from schemas import SearchResult
from urls import is_web_url


def _build(title: Any, url: Any, snippet: Any, provider: Literal["tavily", "exa"]) -> SearchResult | None:
    if not isinstance(url, str) or not is_web_url(url):
        return None
    return SearchResult(
        title=title or "Untitled",
        url=url,
        snippet=(snippet or "")[:MAX_SNIPPET_CHARS],
        provider=provider,
    )


def normalize_tavily_results(response: dict) -> list[SearchResult]:
    results = (
        _build(item.get("title"), item.get("url"), item.get("content"), "tavily")
        for item in response.get("results", [])
    )
    return [r for r in results if r]


def normalize_exa_results(items: list[Any]) -> list[SearchResult]:
    """Accepts exa_py Result objects (attributes, not dictionaries)."""
    results = (
        _build(
            item.title,
            item.url,
            getattr(item, "text", None) or getattr(item, "summary", None),
            "exa",
        )
        for item in items
    )
    return [r for r in results if r]
