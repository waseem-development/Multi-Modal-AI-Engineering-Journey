
# Import RunnableLambda to convert a Python function into a LangChain Runnable
from langchain_core.runnables import RunnableLambda

# Import load_dotenv to load environment variables from the .env file
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Define a normal Python function to clean a question
def clean_quest(question):
    return question.strip().lower()

# Wrap the Python function inside RunnableLambda
cleaner = RunnableLambda(clean_quest)

# Execute the function using LangChain's invoke() method
result = cleaner.invoke("      CAN I LEARN PYTHON                     ?              ")

# Print the cleaned question
print(result)
