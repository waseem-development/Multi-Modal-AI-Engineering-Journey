import os
import requests

from dotenv import load_dotenv
from rich import print

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools import tool
from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
    ToolMessage
)
from langchain.agents import create_agent
from langchain.agents.middleware import wrap_tool_call
from tavily import TavilyClient


# ============================================================
# INITIALIZATION
# ============================================================

load_dotenv()

# Initialize Tavily client
tavily_client = TavilyClient(
    api_key=os.getenv("TAVILY_API_KEY")
)


# ============================================================
# TOOL 1: WEATHER
# ============================================================

@tool
def get_weather(city: str) -> str:
    """
    Gets the current weather information for a specified city.
    Returns the temperature and weather description.
    """

    try:
        url = os.getenv("OPENWEATHER_API_URL")
        api_key = os.getenv("OPENWEATHER_API_KEY")

        response = requests.get(
            f"{url}{city}&appid={api_key}",
            timeout=10
        )

        response.raise_for_status()

        data = response.json()

        # Check API response code
        if str(data.get("cod")) != "200":
            return f"Weather information unavailable for {city}."

        temperature = data["main"]["temp"]
        description = data["weather"][0]["description"]

        return (
            f"Weather in {city}:\n"
            f"Temperature: {temperature}°C\n"
            f"Conditions: {description}"
        )

    except requests.RequestException as e:
        return f"Weather API request failed: {e}"

    except (KeyError, IndexError, TypeError, ValueError) as e:
        return f"Unable to process weather data: {e}"


# ============================================================
# TOOL 2: NEWS
# ============================================================

@tool
def get_news(city: str) -> str:
    """
    Searches for the latest news related to a specified city.
    Returns the top five news articles with their titles,
    publication dates, descriptions, and URLs.
    """

    try:
        response = tavily_client.search(
            query=f"Latest news in {city}",
            topic="news",
            max_results=5
        )

        results = response.get("results", [])

        if not results:
            return f"No recent news found for {city}."

        news_articles = []

        for i, article in enumerate(results, start=1):

            title = article.get("title", "Untitled")
            content = article.get(
                "content",
                "No description available."
            )
            url = article.get("url", "No URL available.")
            published_date = article.get(
                "published_date",
                "Date unavailable"
            )

            news_articles.append(
                f"""
Article {i}:
Title: {title}
Published: {published_date}
Description: {content}
URL: {url}
"""
            )

        return "\n".join(news_articles)

    except Exception as e:
        return f"News search failed: {e}"

# Human in the loop
@wrap_tool_call
def human_in_the_loop(request, handler):
    """
    Ask the human for approval before executing a tool.
    """

    # Get the requested tool name
    tool_name = request.tool_call["name"]

    # Get the tool arguments
    tool_args = request.tool_call["args"]

    print(
        f"\n[bold yellow]HUMAN APPROVAL REQUIRED[/bold yellow]"
        f"\nAgent wants to execute: [cyan]{tool_name}[/cyan]"
        f"\nArguments: {tool_args}"
    )

    # Ask for confirmation
    confirmation = input(
        "\nApprove this tool call? (Yes/No or Y/N): "
    ).strip().lower()

    if confirmation in ["yes", "y"]:

        print("[bold green]Tool call approved![/bold green]")

        # Execute the original tool
        return handler(request)

    else:

        print("[bold red]Tool call rejected![/bold red]")

        # Return a rejection message
        return ToolMessage(
            content=f"Human rejected the execution of tool '{tool_name}'. Do not execute this tool call.",
            tool_call_id=request.tool_call["id"]
        )

# ============================================================
# LLM CONFIGURATION
# ============================================================

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)

# ============================================================
# SYSTEM PROMPT
# ============================================================

system_message = SystemMessage(
    content="""
You are a City Intelligence System.

You help users get information about cities.

You have access to two tools:

1. get_weather:
   Use this tool to retrieve current weather information.

2. get_news:
   Use this tool to retrieve the latest news about a city.

Instructions:
- Understand the user's request carefully.
- Use tools whenever current weather or news information is needed.
- Do not invent weather or news information.
- Present results clearly and professionally.
- If the user asks a general question, answer normally.
"""
)


# ============================================================
# AGENT EXECUTION LOOP
# ============================================================

messages = [system_message]

agent = create_agent(
    llm,
    tools = [get_weather, get_news], # tool bind
    system_prompt = system_message,
    middleware = [human_in_the_loop]
)

print("City Agent")

while True:
    user_input = input("\nEnter your message. Enter \"exit / bye\" to exit the program.\nYou: ").strip()
    print("\n")
    
    if not user_input:
        continue

    # --------------------------------------------------------
    # EXIT CONFIRMATION
    # --------------------------------------------------------

    if user_input.lower() in ["exit", "bye"]:

        while True:

            confirmation = input(
                "\nAre you sure you want to exit? (Y/N): "
            ).strip().lower()

            if confirmation in ["yes", "y"]:

                print(
                    "[bold green]Thank you for using City Intelligence System![/bold green]\n"
                    "Goodbye!"
                )

                raise SystemExit

            elif confirmation in ["no", "n"]:

                print(
                    "[bold cyan]Continuing the conversation...[/bold cyan]"
                )

                break

            else:

                print(
                    "[bold red]Please enter either Y/N or Yes/No.[/bold red]"
                )

        continue

    # Add user message to conversation history
    messages.append(
        HumanMessage(content=user_input)
    )

    result = agent.invoke({
    "messages": messages
    })
    
    print("bot: ",result['messages'][-1].content)