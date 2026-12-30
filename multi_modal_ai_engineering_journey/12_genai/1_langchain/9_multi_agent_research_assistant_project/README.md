# Multi-Agent Research Assistant

> Work in progress. So far: research planning and source collection.
> Analysis and report generation are not built yet.

```
query -> planner (Gemini) -> router (Tavily / Exa) -> normalize + dedupe
      -> source selector (Gemini, only if scraping) -> scraper (Firecrawl)
      -> ResearchMaterial
```

User-provided URLs are scraped directly.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env           # add your keys
python pipeline.py "What are the latest developments in AI agents?"
pytest                         # offline, no keys needed
```

## Files

| File | Responsibility |
|---|---|
| `config.py` | Environment, limits, API clients |
| `schemas.py` | Data contracts |
| `urls.py` | URL validation and extraction |
| `planner.py` | Research plan |
| `tools.py` | Tavily and Exa calls, LangChain tools |
| `normalizer.py` | Common result format |
| `router.py` | Conditional search |
| `source_selector.py` | Source choice and validation |
| `scraper.py` | Page extraction |
| `pipeline.py` | Orchestration and command line |

## Known limits

- Searches and scrapes run one after another.
- The raw user query is used as the search query.
- Scraped text is untrusted; a later LLM stage should treat it as data.
