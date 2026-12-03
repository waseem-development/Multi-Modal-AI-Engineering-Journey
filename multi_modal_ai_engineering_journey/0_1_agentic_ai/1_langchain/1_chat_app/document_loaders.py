from langchain_community.document_loaders import TextLoader

# Create a TextLoader instance to read the text file
loader = TextLoader(
    "./questions.txt",
    encoding="utf-8"
)

# Load the file into LangChain Document objects
documents = loader.load()

# Print the actual text content of the first document
print(documents[0].page_content) # (page_content or metadata)