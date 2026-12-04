from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv

load_dotenv()

# Connect to a Hugging Face hosted model
llm = HuggingFaceEndpoint(
    repo_id="deepseek-ai/DeepSeek-R1-0528",
    temperature=0.7,
    max_new_tokens=1024
)

# Wrap the LLM in a chat model
model = ChatHuggingFace(llm=llm)

# Send a message
response = model.invoke("Who are you?")

print(response.content)