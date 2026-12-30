"""URL helpers. Pure functions, no network access."""
import re
from urllib.parse import urlsplit, urlunsplit

_URL_PATTERN = re.compile(r"https?://[^\s<>\"'`]+", re.IGNORECASE)


def is_web_url(url: str) -> bool:
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    return parts.scheme in ("http", "https") and bool(parts.netloc)


def url_key(url: str) -> str:
    """Comparison key for duplicates. The original URL is never altered."""
    parts = urlsplit(url)
    return urlunsplit(
        (parts.scheme.lower(), parts.netloc.lower(), parts.path.rstrip("/"), parts.query, "")
    )


def extract_urls(text: str) -> list[str]:
    """Return the unique URLs the user typed, in order."""
    found: dict[str, str] = {}
    for match in _URL_PATTERN.findall(text):
        url = match.rstrip(".,;:!?]}")
        # Drop a closing bracket only if it is unbalanced (keeps Wikipedia links).
        while url.endswith(")") and url.count(")") > url.count("("):
            url = url[:-1].rstrip(".,;:!?")
        if is_web_url(url):
            found.setdefault(url_key(url), url)
    return list(found.values())
