from dotenv import load_dotenv
load_dotenv()
# from langchain_openai import ChatOpenAI
# from langchain.chat_models import init_chat_model
# from langchain.chat_models import init_chat_model
# from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
# from langchain_mistralai import ChatMistralAI

# model = init_chat_model("gpt-4.1")
# model = ChatOpenAI(model="gpt-4.1")
# model = init_chat_model("google_genai:gemini-3.1-flash-lite")
# model = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite")
# print(model)

# model = init_chat_model(
#     "groq:openai/gpt-oss-20b"
# )

# model = ChatMistralAI(
#     model="mistral-small-latest",
#     temperature=0
# )

model = ChatGroq(
    model="openai/gpt-oss-20b", 
    temperature=0.9, # For Creativity etc use High Temperature like 1, 0.8 etc but for mathematics & logic etc keep temperature 0
    max_tokens=90,
) 
response = model.invoke(
    "Write a short Poem on AI"
)
print(response.content)