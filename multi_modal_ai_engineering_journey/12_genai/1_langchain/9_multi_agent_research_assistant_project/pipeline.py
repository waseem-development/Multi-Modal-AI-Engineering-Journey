"""Orchestrates this section: plan -> search -> select -> scrape."""
import argparse
import logging

from langchain_core.language_models import BaseChatModel

from config import MAX_USER_URLS, get_llm
from planner import create_research_plan
from router import execute_search
from schemas import ResearchMaterial
from scraper import scrape_sources
from source_selector import select_sources
from urls import extract_urls, url_key


def collect_research(query: str, llm: BaseChatModel | None = None) -> ResearchMaterial:
    query = query.strip()
    if not query:
        raise ValueError("Query must not be empty.")

    llm = llm or get_llm()
    plan = create_research_plan(llm, query)
    material = ResearchMaterial(query=query, plan=plan)

    # URLs the user typed are scraped even if the planner skipped research.
    user_urls = extract_urls(query)
    if len(user_urls) > MAX_USER_URLS:
        material.errors.append(f"Only the first {MAX_USER_URLS} URLs were processed.")
        user_urls = user_urls[:MAX_USER_URLS]

    outcome = execute_search(plan, query)
    material.search_results = outcome.results
    material.errors.extend(outcome.errors)

    urls_to_scrape = list(user_urls)

    # The selector call is only paid for when pages will actually be scraped.
    if plan.requires_scraping and material.search_results:
        seen = {url_key(u) for u in user_urls}
        candidates = [r for r in material.search_results if url_key(r.url) not in seen]
        try:
            material.selected_sources = select_sources(llm, query, candidates).selected_sources
            urls_to_scrape += [s.url for s in material.selected_sources]
        except Exception as exc:
            material.errors.append(f"Source selection failed: {exc}")

    if plan.research_type == "specific_url" and not user_urls:
        material.errors.append("No full URL (http:// or https://) was found in the query.")

    material.documents = scrape_sources(urls_to_scrape)
    material.errors.extend(
        f"Could not scrape {d.url}: {d.error}" for d in material.documents if not d.success
    )
    return material


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect research material for a query.")
    parser.add_argument("query")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")

    try:
        material = collect_research(args.query)
    except Exception as exc:
        raise SystemExit(f"Error: {exc}")

    print(material.model_dump_json(
        indent=2, exclude={"documents": {"__all__": {"content"}}}
    ))
    for doc in material.documents:
        if doc.success:
            print(f"\n--- {doc.title} ({len(doc.content)} chars) ---\n{doc.content[:300]}")


if __name__ == "__main__":
    main()
