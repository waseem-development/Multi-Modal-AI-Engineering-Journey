"""Offline tests: LLM and APIs are replaced with fakes."""
from types import SimpleNamespace

import pytest

import pipeline
import router
from normalizer import normalize_exa_results, normalize_tavily_results
from schemas import (ResearchPlan, ScrapedDocument, SearchOutcome, SearchResult,
                     SelectedSource, SourceSelection)
from scraper import scrape_url
from source_selector import select_sources, validate_selection
from urls import extract_urls


def plan(**kw):
    values = dict(requires_research=True, research_type="general_research",
                  search_provider="both", requires_scraping=True, reasoning="test")
    return ResearchPlan(**{**values, **kw})


def result(url, provider="tavily"):
    return SearchResult(title="t", url=url, snippet="s", provider=provider)


def source(url, score=0.5):
    return SelectedSource(url=url, relevance_score=score, reason="r")


class FakeLLM:
    """Returns the queued objects in order and counts calls."""
    def __init__(self, *outputs):
        self.outputs, self.calls = list(outputs), 0

    def with_structured_output(self, schema):
        return self

    def invoke(self, messages):
        self.calls += 1
        return self.outputs.pop(0)


def test_contradictory_plans_are_repaired():
    p = plan(requires_research=False)
    assert (p.search_provider, p.requires_scraping) == ("none", False)
    assert plan(search_provider="none").search_provider == "tavily"


def test_extract_urls():
    text = "See https://a.com/x, (https://b.com) and https://en.wikipedia.org/wiki/A_(b)."
    assert extract_urls(text) == ["https://a.com/x", "https://b.com",
                                  "https://en.wikipedia.org/wiki/A_(b)"]


def test_normalizers_skip_bad_urls():
    assert len(normalize_tavily_results(
        {"results": [{"url": "https://a.com"}, {"url": "ftp://x"}, {}]})) == 1
    item = SimpleNamespace(title=None, url="https://a.com", text="x" * 5000)
    [r] = normalize_exa_results([item])
    assert r.title == "Untitled" and len(r.snippet) == 1000


def test_router_dedupes():
    out = router.execute_search(plan(), "q", {
        "tavily": lambda q: [result("https://a.com/")],
        "exa": lambda q: [result("https://a.com", "exa")],
    })
    assert len(out.results) == 1


def test_router_survives_one_failure():
    def boom(q):
        raise TimeoutError("slow")
    out = router.execute_search(plan(), "q", {
        "tavily": boom, "exa": lambda q: [result("https://a.com", "exa")]})
    assert len(out.results) == 1 and "tavily" in out.errors[0]


def test_selection_rejects_invented_and_duplicate_urls():
    results = [result(f"https://{i}.com") for i in range(7)]
    chosen = [source("https://invented.com", 1.0), source("https://0.com", 0.1),
              source("https://0.com", 0.2)] + [source(r.url, 0.9) for r in results[1:]]
    urls = [s.url for s in validate_selection(chosen, results)]
    assert urls == [r.url for r in results[1:6]]


def test_selector_skips_llm_without_results():
    llm = FakeLLM()
    assert select_sources(llm, "q", []).selected_sources == []
    assert llm.calls == 0


def fake_client(**response):
    return SimpleNamespace(scrape=lambda url, **kw: SimpleNamespace(**response))


@pytest.mark.parametrize("metadata, markdown, ok", [
    (SimpleNamespace(title="T", status_code=200), "text", True),
    (None, "text", True),
    (SimpleNamespace(title="T", status_code=404), "Not found", False),
    (None, "  ", False),
])
def test_scraper(metadata, markdown, ok):
    doc = scrape_url("https://a.com", fake_client(metadata=metadata, markdown=markdown))
    assert doc.success is ok


def fake_scrape(urls):
    return [ScrapedDocument(url=u, title="t", content="c", success=True) for u in urls]


def test_pipeline_general_knowledge(monkeypatch):
    monkeypatch.setattr(pipeline, "scrape_sources", fake_scrape)
    llm = FakeLLM(plan(requires_research=False))
    material = pipeline.collect_research("What is 2+2?", llm)
    assert material.documents == [] and llm.calls == 1


def test_pipeline_user_url(monkeypatch):
    monkeypatch.setattr(pipeline, "scrape_sources", fake_scrape)
    llm = FakeLLM(plan(research_type="specific_url", search_provider="none"))
    material = pipeline.collect_research("Read https://a.com", llm)
    assert [d.url for d in material.documents] == ["https://a.com"] and llm.calls == 1


def test_pipeline_search_select_scrape(monkeypatch):
    monkeypatch.setattr(pipeline, "scrape_sources", fake_scrape)
    monkeypatch.setattr(pipeline, "execute_search",
                        lambda p, q: SearchOutcome(results=[result("https://b.com")]))
    llm = FakeLLM(plan(), SourceSelection(
        selected_sources=[source("https://b.com")], selection_summary="ok"))
    material = pipeline.collect_research("agents", llm)
    assert [d.url for d in material.documents] == ["https://b.com"] and llm.calls == 2
