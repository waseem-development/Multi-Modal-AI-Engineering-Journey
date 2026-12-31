"""Provider calls, plus LangChain tool wrappers around them."""
from typing import Any
from langchain_core.tools import tool
from config import (
    MAX_SNIPPET_CHARS,
    RESULTS_PER_PROVIDER,
    REQUEST_TIMEOUT_SECONDS,
    get_exa,
    get_tavily,
)
from normalizer import normalize_exa_results, normalize_tavily_results
from schemas import SearchResult
from scraper import scrape_url
from rich import print 

def search_tavily(query: str) -> list[SearchResult]:
    response = get_tavily().search(
        query=query,
        max_results=RESULTS_PER_PROVIDER,
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    return normalize_tavily_results(response)


def search_exa(query: str) -> list[SearchResult]:
    response = get_exa().search(
        query,
        num_results=RESULTS_PER_PROVIDER,
        contents={"text": {"max_characters": MAX_SNIPPET_CHARS}},
    )
    return normalize_exa_results(response.results)


@tool
def tavily_web_search(query: str) -> list[dict[str, Any]]:
    """Search the web for current information, news and general sources."""
    return [r.model_dump() for r in search_tavily(query)]


@tool
def exa_search(query: str) -> list[dict[str, Any]]:
    """Semantic search for research papers and technical articles."""
    return [r.model_dump() for r in search_exa(query)]


@tool
def firecrawl_scrape(url: str) -> dict[str, Any]:
    """Extract the main readable content of a specific webpage or PDF."""
    return scrape_url(url).model_dump()

@tool
def scrape_url_bs(url: str) -> str:
    """
        Scrape and return clean text content form a given URL for deeper reading
    """
    try: 
        resp = requests.get(url, timeout=8, headers={"User-Agent": "Mozilla/5.0"})
        soup = BeautifulSoup(resp.next, html.parser)
        for tag in soup(["script", "style", "nav", "footer"]):
            tag.decompose()
        return soup.get_text(separator=" ", strip=True)[:3000]
    except Exception as e:
        return f"Could not scrape URL {str(e)}"
