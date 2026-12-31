from agents import build_search_agent, build_search_reader_agent, writer_chain, critic_chain
from rich import print
 
def tool_output(result) -> str:
    return "\n\n".join(m.content for m in result["messages"] if m.type == "tool")
 
def run_research_pipeline(topic: str) -> dict:
    state = {}
 
    # Step 1: Search Agent Working
    print("[bold] ++++++++++++++++======++++++++++++++++++ [/bold]")
    print("[green]Step 1 -[/green] [blue]Search Agent is Working[/blue]")
 
    search_agent = build_search_agent()
 
    search_result = search_agent.invoke({
        "messages": [("user", f"Find recent, reliable and detailed information about: {topic}")]
    })
 
    print("[green]Search Agent completed![/green]")
 
    state["search_result"] = tool_output(search_result)
    print(f"[green] Search Results: {state['search_result']} [/green]\n\n\n\n")
 
    # Step 2 Reader Agent
    print("[bold] ++++++++++++++++======++++++++++++++++++ [/bold]")
    print("[green]Step 2 -[/green] [blue]Reader Agent is Working[/blue]")
 
    reader_agent = build_search_reader_agent()
    reader_result = reader_agent.invoke({
        "messages": [(
            "user",
            f"Based on the following search results about \"{topic}\", "
            f"pick the most relevant URL and scrape it for deeper content.\n\n"
            f"Search Results: \n {state['search_result']}"
        )]
    })
 
    state["scraped_content"] = tool_output(reader_result)
 
    content = state["scraped_content"]
    if not content or content.startswith("Could not scrape"):
        print(f"[red]Scraping failed: {content}[/red]")
        state["scraped_content"] = "No page could be scraped. Only snippets are available."
 
    print(f"[green] Scraped Content: {state['scraped_content']} [/green]\n\n\n\n")
 
    # Step 3: Writer chain
    print("[bold] ++++++++++++++++======++++++++++++++++++ [/bold]")
    print("[green]Step 3 -[/green] [blue]Writer chain is writing the report...[/blue]")
 
    research_combined = (
        f"SEARCH RESULTS: \n {state['search_result']}\n\n"
        f"DETAILED SCRAPED CONTENT: \n {state['scraped_content']}"
    )
 
    state["report"] = writer_chain.invoke({
        "topic": topic,
        "research": research_combined
    })
    print(f"[green] Report: {state['report']} [/green]\n\n\n\n")
 
    # Step 4 Critic Report
    print("[bold] ++++++++++++++++======++++++++++++++++++ [/bold]")
    print("[green]Step 4 -[/green] [blue]Reviewing the report critically...[/blue]")
 
    state["feedback"] = critic_chain.invoke({
        "topic": topic,
        "research": research_combined,
        "report": state["report"]
    })
 
    print(f"[green] Feedback: {state['feedback']} [/green]\n\n\n\n")
 
    return state
 
if __name__ == "__main__":  
    topic = input("Enter a research topic: ")
    run_research_pipeline(topic)