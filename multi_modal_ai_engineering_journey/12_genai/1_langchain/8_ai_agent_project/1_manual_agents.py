
import os
import requests

from dotenv import load_dotenv
from rich import print

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools import tool
from langchain_core.messages import (
    HumanMessage,
    ToolMessage,
    AIMessage,
    SystemMessage
)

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


# ============================================================
# LLM CONFIGURATION
# ============================================================

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)

# Register available tools
tools = {
    "get_weather": get_weather,
    "get_news": get_news
}

# Bind tools to the LLM
llm_with_tools = llm.bind_tools(
    [get_weather, get_news]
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

while True:

    # Get user input
    user_input = input(
        "\nYou: "
    ).strip()

    if not user_input:
        continue

    # --------------------------------------------------------
    # EXIT CONFIRMATION
    # --------------------------------------------------------

    if user_input.lower() == "exit":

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

    # --------------------------------------------------------
    # LLM + TOOL EXECUTION LOOP
    # --------------------------------------------------------

    while True:

        # Get response from Gemini
        result = llm_with_tools.invoke(messages)

        # Store AI response
        messages.append(result)

        # ----------------------------------------------------
        # CHECK WHETHER THE LLM WANTS TO USE TOOLS
        # ----------------------------------------------------

        if result.tool_calls:

            for tool_call in result.tool_calls:

                tool_name = tool_call["name"]
                tool_args = tool_call["args"]
                tool_id = tool_call["id"]

                # Display tool request
                print(
                    f"\n[bold cyan]Tool:[/bold cyan] {tool_name}\n"
                    f"[bold cyan]Arguments:[/bold cyan] {tool_args}"
                )

                # ------------------------------------------------
                # Human in the Loop (HUMAN APPROVAL)
                # ------------------------------------------------

                while True:

                    confirm = input(
                        "\nAllow this tool to execute? (Y/N): "
                    ).strip().lower()

                    if confirm in ["yes", "y"]:
                        approved = True
                        break

                    elif confirm in ["no", "n"]:
                        approved = False
                        break

                    else:
                        print(
                            "[bold red]Please enter Y/N or Yes/No.[/bold red]"
                        )

                # ------------------------------------------------
                # EXECUTE APPROVED TOOL
                # ------------------------------------------------

                if approved:

                    try:

                        selected_tool = tools[tool_name]

                        tool_result = selected_tool.invoke(
                            tool_args
                        )

                    except Exception as e:

                        tool_result = f"Tool execution failed: {e}"

                    print(
                        f"\n[bold green]{tool_name.upper()} RESULT[/bold green]\n"
                        f"{tool_result}"
                    )

                else:

                    tool_result = (
                        f"The user denied permission to execute "
                        f"the tool '{tool_name}'. Do not attempt "
                        f"to execute it again unless the user "
                        f"explicitly requests it."
                    )

                    print(
                        "[bold red]Tool execution denied by user.[/bold red]"
                    )

                # Append tool response to conversation history
                messages.append(
                    ToolMessage(
                        content=str(tool_result),
                        tool_call_id=tool_id
                    )
                )

            # Ask Gemini again after receiving tool responses
            continue

        # ----------------------------------------------------
        # FINAL AI RESPONSE
        # ----------------------------------------------------

        else:

            print(
                "\n[bold cyan]AI ASSISTANT[/bold cyan]\n"
                f"{result.content}"
            )

            # Return to the outer loop for the next user input
            break
        