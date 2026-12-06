from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


BASE_DIR = Path(__file__).resolve().parent

# Load PDF file
loader = PyPDFLoader(
    str(
        BASE_DIR
        / "files"
        / "Lane H., Dyshel M. Natural Language Processing in Action 2ed 2025.pdf"
    )
)
docs = loader.load()

# Alternative TXT loading experiment from the original splitter.py:
# from langchain_core.documents import Document
#
# with open("./text_files/splitter_text_example.txt", encoding="utf-8") as f:
#     docs = [Document(page_content=f.read())]

# Recursive text splitting
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150
)

chunks = splitter.split_documents(docs)

print(len(chunks))

for i, chunk in enumerate(chunks, start=1):
    print(f"\n===== CHUNK {i} =====")
    print(chunk.page_content)
