"""Environment variables, limits and API clients, all in one place.

Clients are built on first use, so importing a module never needs API keys.
"""
import os
from functools import lru_cache

from dotenv import load_dotenv
from exa_py import Exa
from firecrawl import Firecrawl
from langchain_google_genai import ChatGoogleGenerativeAI
from tavily import TavilyClient

load_dotenv()

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
RESULTS_PER_PROVIDER = 5
MAX_SELECTED_SOURCES = 5
MAX_SNIPPET_CHARS = 1000
MAX_USER_URLS = 5
REQUEST_TIMEOUT_SECONDS = 60
SCRAPE_CACHE_MS = 172_800_000  # 2 days


def require_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing environment variable: {name}")
    return value


@lru_cache
def get_llm() -> ChatGoogleGenerativeAI:
    if not os.getenv("GEMINI_API_KEY"):
        require_env("GOOGLE_API_KEY")
    return ChatGoogleGenerativeAI(
        model=GEMINI_MODEL, timeout=REQUEST_TIMEOUT_SECONDS, max_retries=2
    )


@lru_cache
def get_tavily() -> TavilyClient:
    return TavilyClient(api_key=require_env("TAVILY_API_KEY"))


@lru_cache
def get_exa() -> Exa:
    return Exa(api_key=require_env("EXA_API_KEY"), timeout=REQUEST_TIMEOUT_SECONDS)


@lru_cache
def get_firecrawl() -> Firecrawl:
    return Firecrawl(
        api_key=require_env("FIRECRAWL_API_KEY"), timeout=REQUEST_TIMEOUT_SECONDS
    )
