from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
from langchain_core.documents import Document

load_dotenv()

docs = [
    Document(
        page_content="""
        Machine Learning is a branch of Artificial Intelligence
        that enables computers to learn patterns from data and
        make predictions or decisions without being explicitly
        programmed for every task.
        """,
        metadata={"source": "Machine Learning Book"}
    ),

    Document(
        page_content="""
        Deep Learning is a subset of Machine Learning that uses
        artificial neural networks with multiple layers to learn
        complex patterns from large amounts of data. It is commonly
        used in image recognition, speech recognition, and NLP.
        """,
        metadata={"source": "Deep Learning book"}
    ),

    Document(
        page_content="""
        Natural Language Processing (NLP) is a field of Artificial
        Intelligence that focuses on enabling computers to understand,
        interpret, and generate human language. Applications include
        chatbots, machine translation, and sentiment analysis.
        """,
        metadata={"source": "NLP book"}
    )
]

embedding_model = OpenAIEmbeddings()

vectorstore = Chroma.from_documents(
    documents=docs,
    embedding=embedding_model,
    persist_directory="chroma-db"
)


result = vectorstore.similarity_search(
    "What is the field of AI that lets computers to understand,interpret, and generate human language is called?", 
    k=1
)

for r in result:
    print(r.page_content)
    print(r.metadata)

retriever = vectorstore.as_retriever()

docs = retriever.invoke(
    """
    Explain Natural Language Processing
    """
)