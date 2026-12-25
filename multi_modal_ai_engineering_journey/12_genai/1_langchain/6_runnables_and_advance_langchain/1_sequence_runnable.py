from dotenv import load_dotenv
load_dotenv()

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 1. Prompt Template
prompt = ChatPromptTemplate.from_template(
    "Explain {topic} in simple words"
)

# 2. Model
model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)

# 3. Output Parser
parser = StrOutputParser()

# # step-by-step manual flow

# formatted_prompt = prompt.format_messages(topic="Forward Deployed Engineering")

# # Call the model Manually
# response = model.invoke(formatted_prompt)

# # Parse the output manually
# final_output = parser.parse(response.content)

# print(final_output)



chain = prompt | model | parser
result = chain.invoke("Forward deployed Engineer")

print(result)
