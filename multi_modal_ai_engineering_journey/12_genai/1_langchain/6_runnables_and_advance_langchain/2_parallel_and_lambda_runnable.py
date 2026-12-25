from dotenv import load_dotenv
load_dotenv()

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnableLambda

# Components
model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)
parser = StrOutputParser()

# Prompts
short_prompt = ChatPromptTemplate.from_template(
    "Explain {topic} in 1-2 lines"
)

detailed_prompt = ChatPromptTemplate.from_template(
    "Explain {topic} in detail"
)

topic1 = "Forward Deployed Engineering"
topic2 = "AI Engineering"

# Parallel chains with separate topics
chains = RunnableParallel({
    "short": RunnableLambda(lambda x: {"topic": x["topic1"]})
             | short_prompt | model | parser,

    "detailed": RunnableLambda(lambda x: {"topic": x["topic2"]})
                | detailed_prompt | model | parser
})

# Execute both chains
result = chains.invoke({
    "topic1": topic1,
    "topic2": topic2
})

# Save outputs
with open("2_output_parallels.txt", "w", encoding="utf-8") as file:
    file.write("SHORT EXPLANATION\n")
    file.write("=================\n")
    file.write(result["short"])

    file.write("\n\nDETAILED EXPLANATION\n")
    file.write("====================\n")
    file.write(result["detailed"])

print("Output saved to 2_output_parallels.txt")
