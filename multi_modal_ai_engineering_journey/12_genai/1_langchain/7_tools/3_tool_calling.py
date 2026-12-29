# Step 1: Load environment variables
from dotenv import load_dotenv
load_dotenv()


# Step 2: Import required libraries
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools import tool

# Import message types
from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    ToolMessage,
    SystemMessage
)

# Import in-memory chat history
from langchain_core.chat_history import InMemoryChatMessageHistory

from rich import print


# Step 3: Create a custom tool
@tool
def get_text_length(text: str) -> int:
    """
    Returns the number of characters in a given text.
    """
    return len(text)


# Step 4: Initialize Gemini
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)


# Step 5: Bind tools to the LLM
llm_with_tool = llm.bind_tools([get_text_length])


# Step 6: Create a tool registry
# This allows us to execute tools dynamically by their names.
tools = {
    "get_text_length": get_text_length
}


# Step 7: Initialize chat history
chat_history = InMemoryChatMessageHistory()


# Step 8: Add system instructions
chat_history.add_message(
    SystemMessage(
        content=(
            "You are a helpful AI assistant. "
            "Answer user questions clearly and accurately. "
            "Use available tools whenever necessary."
        )
    )
)


# Step 9: Create an interactive conversation loop
print("\n[bold green]AI Assistant Started![/bold green]")
print("Ask anything. Type 'exit' to quit.\n")


while True:

    # Step 10: Get user input
    user_input = input("You: ")

    # Step 11: Exit the conversation if requested
    if user_input.lower().strip() in ["exit", "quit", "bye"]:
        print("\n[bold yellow]Goodbye![/bold yellow]")
        break

    # Ignore empty messages
    if not user_input.strip():
        continue

    # Step 12: Add the user's message to chat history
    chat_history.add_message(
        HumanMessage(content=user_input)
    )

    # Step 13: Send conversation history to Gemini
    result = llm_with_tool.invoke(
        chat_history.messages
    )

    # Step 14: Handle tool calls
    while result.tool_calls:

        # Add Gemini's tool-call request to chat history
        chat_history.add_message(result)

        # Execute every requested tool
        for tool_call in result.tool_calls:

            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            tool_call_id = tool_call["id"]

            print(f"\n[cyan]Tool Called:[/cyan] {tool_name}")
            print(f"[cyan]Tool Arguments:[/cyan] {tool_args}")

            # Find the requested tool in the registry
            selected_tool = tools.get(tool_name)

            if selected_tool:

                # Execute the tool with the provided arguments
                tool_result = selected_tool.invoke(tool_args)

            else:
                tool_result = f"Error: Tool '{tool_name}' not found."

            print(f"[green]Tool Result:[/green] {tool_result}")

            # Add the tool execution result to chat history
            chat_history.add_message(
                ToolMessage(
                    content=str(tool_result),
                    tool_call_id=tool_call_id,
                    name=tool_name
                )
            )

        # Step 15: Send updated history back to Gemini
        # Gemini can now use the tool results to generate an answer.
        result = llm_with_tool.invoke(
            chat_history.messages
        )

    # Step 16: Store Gemini's final response
    chat_history.add_message(result)

    # Step 17: Display the final answer
    print(f"\n[bold blue]AI:[/bold blue] {result.content}\n")


# Step 18: Display complete conversation history
print("\n========== CHAT HISTORY ==========")

for message in chat_history.messages:

    print(f"\n[bold cyan]{message.__class__.__name__}:[/bold cyan]")

    print(message.content)

    if isinstance(message, AIMessage) and message.tool_calls:
        print("Tool Calls:", message.tool_calls)
