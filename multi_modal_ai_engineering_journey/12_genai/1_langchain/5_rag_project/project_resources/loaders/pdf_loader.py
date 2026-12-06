from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader


BASE_DIR = Path(__file__).resolve().parent

# Load PDF file
data = PyPDFLoader(str(BASE_DIR / "notes" / "attention.pdf"))
docs = data.load()

print(len(docs))  # 11, means for every page it will create a separate document object

for i, doc in enumerate(docs, start=1):
    print(f"\n===== PAGE {i} =====")
    print(doc.page_content)
