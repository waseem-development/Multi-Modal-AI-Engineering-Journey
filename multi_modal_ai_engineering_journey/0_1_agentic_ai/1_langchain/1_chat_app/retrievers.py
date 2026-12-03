from langchain_community.document_loaders import TextLoader
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

docs = TextLoader(
    "./questions.txt",
    encoding="utf-8"
).load()

chunks = [
    Document(page_content = text)
    for text in docs[0].page_content.split("\n\n")
    if text.strip()
]

retriever = BM25Retriever.from_documents(chunks, k=1)

result = retriever.invoke("How much time?")
print(result[0].page_content)