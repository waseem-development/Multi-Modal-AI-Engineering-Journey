from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pathlib import Path

load_dotenv()

prompt_path = Path("./prompts/prompt.txt")
prompt_template = prompt_path.read_text(encoding="utf-8")

data = PyPDFLoader("./files/Lane H., Dyshel M. Natural Language Processing in Action 2ed 2025.pdf")
docs = data.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=2000,
    chunk_overlap=200
)

template = ChatPromptTemplate.from_messages(
    [
        ("system", prompt_template),
        ("human", "{data}")
    ]
)


model = ChatGroq(model="openai/gpt-oss-20b")
prompt = template.format_messages(data=docs)

result = model.invoke(prompt)
print(result.content)