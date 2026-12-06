from langchain_core.documents import Document
from langchain_text_splitters import CharacterTextSplitter, TokenTextSplitter, RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

from dotenv import load_dotenv

load_dotenv()

loader = PyPDFLoader(
    "./files/Lane H., Dyshel M. Natural Language Processing in Action 2ed 2025.pdf"
)

docs = loader.load()

# with open("./text_files/splitter_text_example.txt", encoding="utf-8") as f:
#     docs = [Document(page_content=f.read())]

# splitter = CharacterTextSplitter(
#     separator="",
#     chunk_size=10,
#     chunk_overlap=1
# )

# splitter = TokenTextSplitter(
#     chunk_size=100,
#     chunk_overlap=10
# )

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150
)


chunks = splitter.split_documents(docs)

print(len(chunks))

for i in chunks:
    print(f"{i.page_content}\n\n")