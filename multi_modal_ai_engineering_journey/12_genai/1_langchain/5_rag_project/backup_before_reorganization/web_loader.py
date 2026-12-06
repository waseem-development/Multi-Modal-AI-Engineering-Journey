from langchain_community.document_loaders import WebBaseLoader
from dotenv import load_dotenv

load_dotenv()

url = "https://www.apple.com/macbook-pro/proled-xdr-display/"

data = WebBaseLoader(url)
docs = data.load()

# print(len(docs))

print(docs[0].page_content)