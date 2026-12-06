from pathlib import Path

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter


BASE_DIR = Path(__file__).resolve().parent

# Load text file
loader = TextLoader(
    str(BASE_DIR / "text_files" / "splitter_text_example.txt"),
    encoding="utf-8",
)
docs = loader.load()

# Original experiment from splitter.py:
# splitter = CharacterTextSplitter(
#     separator="",
#     chunk_size=10,
#     chunk_overlap=1
# )

# Active version to experiment with:
splitter = CharacterTextSplitter(
    separator="\n\n",
    chunk_size=100,
    chunk_overlap=10,
)

chunks = splitter.split_documents(docs)

print(len(chunks))

for i, chunk in enumerate(chunks, start=1):
    print(f"\n===== CHUNK {i} =====")
    print(chunk.page_content)
