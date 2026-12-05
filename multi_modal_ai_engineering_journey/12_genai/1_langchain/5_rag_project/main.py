from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader, PyPDFLoader, UnstructuredMarkdownLoader
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from pathlib import Path


load_dotenv()

prompt_path = Path("./prompts/prompt.txt")
prompt_template = prompt_path.read_text(encoding="utf-8")

# Load TXT file
data_txt = TextLoader("./notes/ann.txt")
docs_txt = data_txt.load()

# Load PDF file
data_pdf = PyPDFLoader("./notes/attention.pdf")
docs_pdf = data_pdf.load()

# Load Markdown file
data_md = UnstructuredMarkdownLoader("./notes/notes.md")
docs_md = data_md.load()

# Create prompt template
template = ChatPromptTemplate.from_messages([
    ("system", prompt_template),
    ("human", "{data}")
])

# Initialize model
model = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite")

# Process TXT
prompt_txt = template.format_messages(
    data=docs_txt[0].page_content
)

response_txt = model.invoke(prompt_txt)

print("===== TXT SUMMARY =====")
print(response_txt.content)

# Process PDF
prompt_pdf = template.format_messages(
    data="\n".join(doc.page_content for doc in docs_pdf)
)

response_pdf = model.invoke(prompt_pdf)

print("\n===== PDF SUMMARY =====")
print(response_pdf.content)

prompt_md = template.format_messages(
    data=docs_md[0].page_content
)

response_md = model.invoke(prompt_md)
print("\n===== Markdown SUMMARY =====")
print(response_md.content)