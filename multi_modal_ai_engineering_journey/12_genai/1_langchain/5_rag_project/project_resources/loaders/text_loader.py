from pathlib import Path

from langchain_community.document_loaders import TextLoader


BASE_DIR = Path(__file__).resolve().parent

# Load TXT file
data = TextLoader(
    str(BASE_DIR / "notes" / "ann.txt"),
    encoding="utf-8",
)
docs = data.load()

print(len(docs))
print(docs[0].page_content)
