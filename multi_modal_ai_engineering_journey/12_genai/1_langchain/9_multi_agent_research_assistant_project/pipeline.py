import re

from rich.console import Console
from rich.markdown import Markdown

from agents import (
    build_critic_chain,
    build_reviser_chain,
    build_search_agent,
    build_search_reader_agent,
    build_writer_chain,
)

console = Console()
URL_RE = re.compile(r"https?://[^\s\)\]>\"']+")


def tool_messages(result: dict) -> list[str]:
    outputs = []
    for m in result.get("messages", []):
        if getattr(m, "type", None) == "tool":
            content = m.content if isinstance(m.content, str) else str(m.content)
            if content.strip():
                outputs.append(content.strip())
    return outputs


def dedupe_search(chunks: list[str]) -> tuple[str, list[str]]:
    entries, urls, seen = [], [], set()
    for chunk in chunks:
        if chunk.startswith(("Search error", "No results found")):
            continue
        for block in chunk.split("\n----\n"):
            match = re.search(r"^URL:\s*(https?://\S+)", block, re.MULTILINE)
            if not match:
                continue
            url = match.group(1).strip().rstrip(".,;")
            if url not in seen:
                seen.add(url)
                urls.append(url)
                entries.append(block.strip())
    return "\n----\n".join(entries), urls


def extract_urls(text: str) -> list[str]:
    return list(dict.fromkeys(u.rstrip(".,;:!?") for u in URL_RE.findall(text)))


def check_citations(report: str, allowed_urls: list[str]) -> tuple[list[str], list[str], list[str]]:
    allowed = set(allowed_urls)
    bad = [u for u in extract_urls(report) if u not in allowed]
    parts = re.split(r"^##\s+Sources\s*$", report, maxsplit=1, flags=re.MULTILINE)
    if len(parts) != 2:
        return bad, extract_urls(report), []
    body, sources = set(extract_urls(parts[0])), set(extract_urls(parts[1]))
    return bad, sorted(body - sources), sorted(sources - body)


def format_issues(bad: list[str], missing: list[str], extra: list[str]) -> str:
    lines = []
    if bad:
        lines.append("URLs not in research: " + ", ".join(bad))
    if missing:
        lines.append("In body but missing from ## Sources: " + ", ".join(missing))
    if extra:
        lines.append("In ## Sources but NOT cited in body (remove): " + ", ".join(extra))
    return "\n".join(lines) or "None."


def evaluate(critic_chain, topic, research, allowed_urls, report):
    bad, missing, extra = check_citations(report, allowed_urls)
    issues = format_issues(bad, missing, extra)
    fb = critic_chain.invoke({
        "topic": topic,
        "allowed_urls": "\n".join(f"- {u}" for u in allowed_urls),
        "citation_issues": issues,
        "research": research,
        "report": report,
    })
    for u in bad:
        note = f"URL not in research: {u}"
        if note not in fb.hallucinations_or_bad_urls:
            fb.hallucinations_or_bad_urls.append(note)
    if missing or extra:
        fb.citations_score = 0
        fb.areas_to_improve.append("Make ## Sources match inline body URLs 1-for-1.")
    return fb, issues, len(bad) + len(missing) + len(extra)


def run_research_pipeline(topic: str, max_revisions: int = 1, target_score: int = 9) -> dict:
    topic = topic.strip()
    if not topic:
        raise ValueError("Research topic cannot be empty.")

    # Step 1: Search
    console.print("\n[Step 1] Search agent working...", style="bold cyan", markup=False)
    search_raw = build_search_agent().invoke(
        {"messages": [("user", f"Research recent, reliable, balanced info about: {topic}")]},
        config={"recursion_limit": 14},
    )
    search_chunks = tool_messages(search_raw)
    search_result, allowed_urls = dedupe_search(search_chunks)
    if not allowed_urls:
        console.print("No usable search results returned.", style="bold red", markup=False)
        return {"topic": topic, "search_result": "", "scraped_content": "", "report": "", "feedback": ""}
    console.print(f"Found {len(allowed_urls)} unique URLs from {len(search_chunks)} search call(s).", style="green", markup=False)

    # Step 2: Scrape up to 2 primary sources
    console.print("\n[Step 2] Reader agent scraping sources...", style="bold cyan", markup=False)
    reader_raw = build_search_reader_agent().invoke(
        {"messages": [("user", f'Pick up to 2 best URLs (exact match) for "{topic}":\n\n{search_result}')]},
        config={"recursion_limit": 10},
    )
    scrapes = tool_messages(reader_raw)
    ok = [s for s in scrapes if not s.startswith("Could not scrape")][:2]
    failed = [s for s in scrapes if s.startswith("Could not scrape")]
    scraped_content = "\n\n---\n\n".join(ok) if ok else "No page could be scraped. Snippets only."
    console.print(f"Scraped {len(ok)} OK, {len(failed)} failed.", style="green" if ok else "yellow", markup=False)

    # Step 3: Draft report
    console.print("\n[Step 3] Writer drafting report...", style="bold cyan", markup=False)
    research = f"SEARCH SNIPPETS:\n{search_result}\n\nSCRAPED PAGES:\n{scraped_content}"
    allowed_block = "\n".join(f"- {u}" for u in allowed_urls)
    report = build_writer_chain().invoke({
        "topic": topic,
        "research": research,
        "allowed_urls": allowed_block,
    }).strip()

    # Step 4: Critique + optional 1-pass revision
    console.print("\n[Step 4] Critic reviewing report...", style="bold cyan", markup=False)
    critic = build_critic_chain()
    fb, issues, issue_count = evaluate(critic, topic, research, allowed_urls, report)

    for step in range(max_revisions):
        if fb.score >= target_score and issue_count == 0:
            break
        console.print(f"\n[Step 5.{step + 1}] Revising (score {fb.score}/10)...", style="bold cyan", markup=False)
        revised = build_reviser_chain().invoke({
            "topic": topic,
            "allowed_urls": allowed_block,
            "citation_issues": issues,
            "research": research,
            "report": report,
            "feedback": fb.format_text(),
        }).strip()
        rev_fb, rev_issues, rev_count = evaluate(critic, topic, research, allowed_urls, revised)
        if (rev_fb.score, -rev_count) >= (fb.score, -issue_count):
            report, fb, issues, issue_count = revised, rev_fb, rev_issues, rev_count

    console.print("\n=== Final Report ===", style="bold", markup=False)
    console.print(Markdown(report))
    console.print("\n=== Critic Feedback ===", style="bold", markup=False)
    console.print(fb.format_text(), markup=False)

    return {
        "topic": topic,
        "search_result": search_result,
        "scraped_content": scraped_content,
        "report": report,
        "feedback": fb.format_text(),
        "score": fb.score,
    }


if __name__ == "__main__":
    run_research_pipeline(input("Enter a research topic: "))
