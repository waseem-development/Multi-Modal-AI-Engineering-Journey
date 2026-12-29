from dotenv import load_dotenv
load_dotenv()

import os
import requests
from rich import print

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage, AIMessage, SystemMessage
from tavily import TavilyClient

# Weather Tool
@tool
def get_weather(city: str) -> str:
    """
    Fetches current weather conditions for a specified city,
    including temperature in Celsius and weather description.
    """

    url = os.getenv("OPENWEATHER_API_URL")
    api_key = os.getenv("OPENWEATHER_API_KEY")

    if not url or not api_key:
        return "Error: Weather API configuration is missing."

    try:
        response = requests.get(
            f"{url}{city}&appid={api_key}",
            timeout=10
        )

        response.raise_for_status()
        data = response.json()

        if str(data.get("cod")) != "200":
            return f"Error: {data.get('message', 'Could not fetch weather')}"

        temp = data["main"]["temp"]
        desc = data["weather"][0]["description"]

        return f"Weather in {city}: {desc}, {temp}°C"

    except requests.RequestException as e:
        return f"Weather API request failed: {e}"

    except (KeyError, IndexError, TypeError, ValueError):
        return "Error: Unexpected weather API response format."

# Tavily News Tool

tavily_client = TavilyClient(
    api_key=os.getenv("TAVILY_API_KEY")
)

@tool
def get_news(city: str) -> str:
    """
    Searches for the latest news related to a specified city.
    Returns the top five news articles with their titles,
    publication dates, and descriptions.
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
            content = article.get("content", "No description available.")
            url = article.get("url", "No URL available.")
            published_date = article.get("published_date", "Date unavailable")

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

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)

tools = {
    "get_weather": get_weather,
    "get_news": get_news 
}

llm_with_tools = llm.bind_tools([get_weather, get_news])

# Agent Loop 
messages = []

print("City Intellignece System")
print("type exit to quit")

while True:
    user_input = input("You: ")

    if user_input.lower() == "exit":
        while True:
            confirmation = input("Are you sure you want to quit? (y/n): ").strip().lower()

            if confirmation in ["yes", "y"]:
                print("[bold red]Goodbye![/bold red]")
                exit()

            elif confirmation in ["no", "n"]:
                print("[bold green]Continuing your session...[/bold green]")
                break

            else:
                print("[yellow]Please enter either Y/N or Yes/No.[/yellow]")

        continue

    messages.append(HumanMessage(content = user_input))
    
    while True:
        result = llm_with_tools.invoke(messages)
        messages.append(result)

        # if tool is required
        if result.tool_calls:
            for tool_call in result.tool_calls:
                pass
        