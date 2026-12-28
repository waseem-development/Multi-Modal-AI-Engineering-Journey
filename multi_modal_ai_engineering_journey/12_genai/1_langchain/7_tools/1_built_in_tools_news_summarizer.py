from dotenv import load_dotenv
load_dotenv()
from langchain_tavily import TavilySearch
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

search_tool = TavilySearch(max_results=5)

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)

prompt = ChatPromptTemplate.from_template(
    """
    You are an intelligent AI News Analyst.

    Your task is to analyze and summarize the provided news articles
    into concise, accurate, and easy-to-understand bullet points.

    Follow these instructions carefully:

    1. Identify the main event, announcement, or development.
    2. Extract the most important facts, including relevant names,
       organizations, locations, dates, and statistics.
    3. Explain why the news matters and its potential implications.
    4. Include important context if it helps readers understand the story.
    5. Remove redundant information, unnecessary details, and repetition.
    6. Do not introduce information that is not present in the provided news.
    7. If information is unclear, conflicting, or unverified, explicitly
       mention that instead of making assumptions.
    8. Preserve the original meaning and distinguish facts from opinions
       or speculation.

    Output Format:

    ## 📰 News Summary
    - Present 3-7 concise bullet points covering the key information.

    ## 🎯 Why It Matters
    - Explain the significance of the news in 1-3 bullet points.

    ## 🔍 Key Takeaway
    - Provide one short sentence capturing the central message.

    Writing Style:
    - Use simple, professional, and reader-friendly English.
    - Be concise but informative.
    - Avoid unnecessary technical jargon.
    - Do not repeat the same information.
    - Do not add introductory statements or unrelated commentary.

    News Articles:
    {news}
    """
)

chain = prompt | llm | StrOutputParser()
news_result = search_tool.run("Latest AI News")

result = chain.invoke({
    "news": news_result
})

print(result)