from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv

load_dotenv()

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
)

# vector = embeddings.embed_query("You are going to learn Generative AI") # for one sentence we use query, for more than one we use documents

texts = [
    "Machine Learning enables computers to learn patterns from data.",
    "Deep Learning uses neural networks to solve complex problems.",
    "Python is widely used for Artificial Intelligence development."
]

vector = embeddings.embed_documents(texts)

print(vector)   