from pathlib import Path

from langchain_community.document_loaders import UnstructuredMarkdownLoader


BASE_DIR = Path(__file__).resolve().parent

# Load Markdown file
data = UnstructuredMarkdownLoader(str(BASE_DIR / "notes" / "notes.md"))
docs = data.load()

print(len(docs))

for i, doc in enumerate(docs, start=1):
    print(f"\n===== DOCUMENT {i} =====")
    print(doc.page_content)
