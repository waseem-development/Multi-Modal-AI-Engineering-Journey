from langchain_core.runnables import RunnableLambda
from dotenv import load_dotenv

# Load environment variables from the .env file
load_dotenv()

# Define a function to remove extra whitespace and convert text to lowercase
def clean_quest(question):
    return question.strip().lower()

# Define a function to add a prefix to the question
def add_prefix(question):
    return "Student Asked: " + question

# Convert both Python functions into LangChain Runnables
step1 = RunnableLambda(clean_quest)
step2 = RunnableLambda(add_prefix)

# Connect both Runnables into a sequential chain using the pipe operator
chain = step1 | step2

# Execute the chain with the input question
result = chain.invoke("              What is Python?              ")

# Print the final result
print(result)
