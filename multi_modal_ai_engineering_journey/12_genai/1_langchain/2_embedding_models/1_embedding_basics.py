from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-large",
    dimensions=64
)

# vector = embeddings.embed_query("You are going to learn Generative AI") # for one sentence we use query, for more than one we use documents

texts = [
    "Machine Learning enables computers to learn patterns from data.",
    "Deep Learning uses neural networks to solve complex problems.",
    "Python is widely used for Artificial Intelligence development."
]

vector = embeddings.embed_documents(texts)

print(vector)   