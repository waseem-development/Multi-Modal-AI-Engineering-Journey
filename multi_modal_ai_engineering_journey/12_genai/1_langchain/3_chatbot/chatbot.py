from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()

model = ChatGroq(
    model="openai/gpt-oss-20b", 
) 

messages = [] # but this is short term memory
print("************** Welcome to My First ChatBot **************")
while True:
    prompt = input("You: ")
    messages.append(prompt)
    if prompt == "exit".lower():
        print("System: Bye Bye")
        break
    response = model.invoke(messages)
    messages.append(response.content)
    print(f"Bot: {response.content}")
print(messages)