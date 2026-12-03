
# Import required libraries
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser

# Load environment variables (Gemini API key) from .env file
load_dotenv()

# Initialize the Gemini model with configuration parameters
model = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite",  # Specify the Gemini model
    thinking_budget=0,              # Set thinking token budget to zero (if supported)
    max_output_tokens=200,          # Limit the generated response to 200 tokens
    max_retries=0,                  # Disable automatic retries on failure
    timeout=20,                     # Set API request timeout to 20 seconds
)

# Send a prompt to Gemini and receive an AIMessage object
response = model.invoke(
    "Explain Python Variables in one sentence"
)

# Create a parser to extract plain text from AIMessage objects
parser = StrOutputParser()

# Convert the AIMessage response into a regular Python string
answer = parser.invoke(response)

# Display the generated answer
print(answer)

# Display the data type of the parsed output (str)
print(type(answer))
