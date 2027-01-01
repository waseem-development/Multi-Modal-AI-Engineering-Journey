import os
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from langchain.tools import tool
from tavily import TavilyClient

load_dotenv()

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; ResearchAssistant/1.0)"}
ALLOWED_TYPES = ("text/html", "text/plain", "application/xhtml+xml")
NOISE_TAGS = ["script", "style", "nav", "footer", "header", "aside", "form", "noscript", "svg"]


@tool
def web_search(query: str) -> str:
    """Search the web for recent and reliable information using a short query."""
    query = query.strip()
    if not query:
        return "Search error: empty query."

    api_key = os.getenv("TAVILY_API_KEY", "").strip()
    if not api_key:
        return "Search error: TAVILY_API_KEY is not set."

    try:
        results = TavilyClient(api_key=api_key).search(
            query=query, max_results=5, time_range="year", search_depth="advanced"
        )
    except Exception as e:
        return f"Search error for '{query}': {e}"

    out, seen = [], set()
    for r in results.get("results", []):
        url = (r.get("url") or "").strip()
        if not url or url in seen:
            continue
        seen.add(url)
        title = " ".join((r.get("title") or "Untitled").split())
        snippet = " ".join((r.get("content") or "").split())[:600]
        published = (r.get("published_date") or "").strip()
        line = f"Title: {title}\nURL: {url}"
        if published:
            line += f"\nPublished: {published}"
        out.append(f"{line}\nSnippet: {snippet or 'No snippet available.'}")

    return "\n----\n".join(out) if out else f"No results found for: {query}"


@tool
def scrape_url(url: str) -> str:
    """Scrape clean text from an HTTP/HTTPS URL for deeper reading."""
    url = url.strip()
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return f"Could not scrape URL ({url}): invalid URL."

    try:
        response = requests.get(url, timeout=12, headers=HEADERS)
        response.raise_for_status()
        content_type = response.headers.get("Content-Type", "").lower()
        if content_type and not any(t in content_type for t in ALLOWED_TYPES):
            return f"Could not scrape URL ({url}): unsupported content type ({content_type.split(';')[0]})."

        if "text/plain" in content_type:
            text = " ".join(response.text.split())
        else:
            soup = BeautifulSoup(response.text, "html.parser")
            for tag in soup(NOISE_TAGS):
                tag.decompose()
            main = soup.find("article") or soup.find("main") or soup
            text = main.get_text(separator=" ", strip=True)

        if not text:
            return f"Could not scrape URL ({url}): no readable text."
        return f"Source URL: {url}\nContent:\n{text[:4000]}"
    except Exception as e:
        return f"Could not scrape URL ({url}): {e}"
