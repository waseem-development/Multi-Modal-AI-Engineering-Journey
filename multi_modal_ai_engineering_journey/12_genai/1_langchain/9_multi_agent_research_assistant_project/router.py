"""Runs the searches named in a ResearchPlan."""
import logging
from collections.abc import Callable

from schemas import ResearchPlan, SearchOutcome, SearchResult
from tools import search_exa, search_tavily
from urls import url_key

logger = logging.getLogger(__name__)

SearchFunction = Callable[[str], list[SearchResult]]

PROVIDERS: dict[str, SearchFunction] = {"tavily": search_tavily, "exa": search_exa}


def execute_search(
    plan: ResearchPlan,
    query: str,
    providers: dict[str, SearchFunction] | None = None,
) -> SearchOutcome:
    """One provider failing does not discard the other's results."""
    providers = providers or PROVIDERS
    if not plan.requires_research or plan.search_provider == "none":
        return SearchOutcome()

    names = ["tavily", "exa"] if plan.search_provider == "both" else [plan.search_provider]
    unique: dict[str, SearchResult] = {}
    errors: list[str] = []

    for name in names:
        try:
            for result in providers[name](query):
                unique.setdefault(url_key(result.url), result)
        except Exception as exc:  # SDKs raise many unrelated exception types
            logger.warning("%s search failed: %s", name, exc)
            errors.append(f"{name} search failed: {exc}")

    return SearchOutcome(results=list(unique.values()), errors=errors)
