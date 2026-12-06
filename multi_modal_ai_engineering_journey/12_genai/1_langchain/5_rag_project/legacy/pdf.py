from langchain_community.document_loaders import PyPDFLoader

data = PyPDFLoader("./notes/attention.pdf")
docs = data.load()

print(len(docs)) # 11, means for every page it will create a separate document object