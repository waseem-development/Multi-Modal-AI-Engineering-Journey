"""Decides whether research is needed and which tools to use."""
from datetime import date

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from schemas import ResearchPlan

PLANNER_INSTRUCTIONS = """
You are a research planning component. Decide what external research
the user's query needs.

Search providers:
- tavily: current information, news, general web search, recent developments.
- exa: semantic search, academic research, technical articles and papers.
- both: only when each adds genuinely different, useful coverage.
- none: no search needed.

Firecrawl extracts the full content of specific pages. Set
requires_scraping=True only when search snippets would not be enough.

Rules:
- Stable general knowledge needs no research (requires_research=False).
- Anything that may have changed recently needs research.
- If the user only asks about URLs they provided, use research_type
  "specific_url", search_provider "none" and requires_scraping=True.
- If they also need outside information, choose a search provider too.
- Never invent URLs.
"""


def create_research_plan(llm: BaseChatModel, user_query: str) -> ResearchPlan:
    planner = llm.with_structured_output(ResearchPlan)

    plan = planner.invoke([
        SystemMessage(content=f"{PLANNER_INSTRUCTIONS}\nToday's date: {date.today()}"),
        HumanMessage(content=user_query),
    ])

    if not isinstance(plan, ResearchPlan):
        raise RuntimeError("The planner returned no valid research plan.")
    return plan
