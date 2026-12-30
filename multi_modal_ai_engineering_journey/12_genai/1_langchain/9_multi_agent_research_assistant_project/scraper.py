"""Firecrawl page extraction. Failures are returned as data, never raised."""
import logging
from typing import Any

from config import REQUEST_TIMEOUT_SECONDS, SCRAPE_CACHE_MS, get_firecrawl
from schemas import ScrapedDocument
from urls import is_web_url

logger = logging.getLogger(__name__)


def _failure(url: str, error: str, title: str = "Unknown") -> ScrapedDocument:
    logger.warning("Scraping failed for %s: %s", url, error)
    return ScrapedDocument(url=url, title=title, content="", success=False, error=error)


def scrape_url(url: str, client: Any = None) -> ScrapedDocument:
    if not is_web_url(url):
        return _failure(url, "Not a valid http(s) URL.")

    try:
        client = client or get_firecrawl()
        response = client.scrape(
            url,
            formats=["markdown"],
            only_main_content=True,
            max_age=SCRAPE_CACHE_MS,
            timeout=REQUEST_TIMEOUT_SECONDS * 1000,  # Firecrawl uses milliseconds here
        )
        metadata = response.metadata  # DocumentMetadata object or None
        title = (metadata.title if metadata else None) or "Untitled"
        status = metadata.status_code if metadata else None
        content = response.markdown or ""
    except Exception as exc:
        return _failure(url, str(exc))

    if status and status >= 400:
        return _failure(url, f"Page returned HTTP {status}.", str(title))
    if not content.strip():
        return _failure(url, "No readable content extracted.", str(title))

    return ScrapedDocument(url=url, title=str(title), content=content, success=True)


def scrape_sources(urls: list[str]) -> list[ScrapedDocument]:
    """Each URL is independent, so one failure does not stop the rest."""
    return [scrape_url(url) for url in urls]
