
# Step 1: Load environment variables from the .env file
from dotenv import load_dotenv
load_dotenv()

# Step 2: Import required libraries
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools import tool
from rich import print


# Step 3: Create a custom tool using the @tool decorator
# This converts a normal Python function into a LangChain tool.
@tool
def get_text_length(text: str) -> int:
    """
    Returns the number of characters in a given text.
    """
    return len(text)


# Step 4: Initialize the Gemini LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)


# Step 5: Bind the custom tool to the LLM
# This makes the tool available to Gemini.
# Gemini can now decide when to call this tool.
llm_with_tool = llm.bind_tools([get_text_length])


# Step 6: Send a request to the LLM
# We explicitly ask Gemini to use our custom tool.
result = llm_with_tool.invoke(
    "Use the get_text_length tool to calculate the number of characters in 'Hello'."
)


# Step 7: Check whether the LLM requested a tool call
if result.tool_calls:

    # Step 8: Extract the first tool call
    tool_call = result.tool_calls[0]

    # Step 9: Extract the tool name and its arguments
    tool_name = tool_call["name"]
    tool_args = tool_call["args"]

    print("Tool Name:", tool_name)
    print("Tool Arguments:", tool_args)

    # Step 10: Execute the requested tool manually
    # This actually runs our Python function with the supplied arguments.
    tool_result = get_text_length.invoke(tool_args)

    print("Tool Result:", tool_result)

    # Step 11: Send the tool result back to Gemini
    # Gemini can now use the tool's output to formulate a response.
    final_response = llm_with_tool.invoke(
        f"The tool {tool_name} returned {tool_result}. "
        "Now provide the final answer to the user."
    )

    # Step 12: Display Gemini's final response
    print("Final Response:", final_response.content)

else:
    # Handle the situation where Gemini doesn't request a tool call.
    print("No tool call was generated.")
    print("LLM Response:", result.content)
