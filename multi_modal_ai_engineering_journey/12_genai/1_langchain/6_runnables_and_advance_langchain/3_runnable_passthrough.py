
from dotenv import load_dotenv
load_dotenv()

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough

# Components
model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)
parser = StrOutputParser()

# Prompts
code_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a code Generator"),
        ("human", "{topic}")
    ]
)

explain_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant who explains code in simple terms"),
        ("human", "Explain the following code in simple words: \n{code}")
    ]
)

sequence_1 = code_prompt | model | parser

sequence_2 = RunnableParallel({
    "code": RunnablePassthrough(),
    "explanation": explain_prompt | model | parser
})

chain = sequence_1 | sequence_2

result = chain.invoke({
    "topic":"Write a code of Palindrome in C++ without \"using namespace std;\"."
})

print(result["code"])
print(result["explanation"])