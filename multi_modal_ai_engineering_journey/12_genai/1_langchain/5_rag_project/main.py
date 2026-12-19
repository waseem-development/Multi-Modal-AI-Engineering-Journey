from __future__ import annotations

from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI

import config
from ingest import get_vectorstore


BROAD_QUERY_WORDS = {
    "summary", "summarize", "overview", "quiz", "flashcard",
    "flashcards", "key points", "main points", "explain the document",
}


def _read_prompt(filename: str, fallback: str) -> str:
    prompt_path = config.PROMPTS_DIR / filename
    if prompt_path.exists():
        return prompt_path.read_text(encoding="utf-8").strip()
    return fallback


def build_chains():
    """Build the Gemini answer chain and query-rewriting chain."""
    llm = ChatGoogleGenerativeAI(
        model=config.LLM_MODEL,
        temperature=config.TEMPERATURE,
    )

    system_prompt = _read_prompt(
        "system_prompt.txt",
        "You are StudyBuddy, a helpful study assistant. "
        "Answer using the supplied context. If the context does not contain "
        "the answer, say so clearly. Do not invent facts.",
    )
    rewrite_prompt = _read_prompt(
        "rewrite_prompt.txt",
        "Rewrite the latest user question as a standalone search query. "
        "Use the conversation history to resolve references. Return only the query.",
    )

    answer_prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt + "\n\nRetrieved context:\n{context}"),
        MessagesPlaceholder("history"),
        ("human", "{question}"),
    ])
    rewrite_template = ChatPromptTemplate.from_messages([
        ("system", rewrite_prompt),
        MessagesPlaceholder("history"),
        ("human", "{question}"),
    ])

    return (
        answer_prompt | llm | StrOutputParser(),
        rewrite_template | llm | StrOutputParser(),
    )


def rewrite_query(rewrite_chain, question: str, history=None) -> str:
    history = history or []
    try:
        rewritten = rewrite_chain.invoke({
            "history": history[-(config.HISTORY_TURNS * 2):],
            "question": question,
        })
        return rewritten.strip() or question
    except Exception:
        return question


def retrieve(vectorstore, query: str, active_doc: str | None = None):
    """Retrieve relevant chunks, optionally restricting search to one document."""
    broad = any(term in query.lower() for term in BROAD_QUERY_WORDS)
    k = config.K_BROAD if broad else config.K_NORMAL

    search_kwargs = {
        "k": k,
        "fetch_k": max(k * 3, 15),
        "lambda_mult": config.LAMBDA_MULT,
    }
    if active_doc and active_doc != "All documents":
        search_kwargs["filter"] = {"source": active_doc}

    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs=search_kwargs,
    )
    return retriever.invoke(query)


def format_context(documents) -> str:
    if not documents:
        return "No relevant passages were found."
    sections = []
    for index, doc in enumerate(documents, start=1):
        source = doc.metadata.get("source", "Unknown source")
        page = doc.metadata.get("page")
        location = f", page {page}" if page is not None else ""
        sections.append(f"[Source {index}: {source}{location}]\n{doc.page_content}")
    return "\n\n---\n\n".join(sections)


def format_sources(documents) -> str:
    if not documents:
        return "No source passages retrieved."
    lines = []
    seen = set()
    for doc in documents:
        source = doc.metadata.get("source", "Unknown source")
        page = doc.metadata.get("page")
        label = f"- **{source}**" + (f", page {page}" if page is not None else "")
        if label not in seen:
            lines.append(label)
            seen.add(label)
    return "\n".join(lines)


def answer_question(
    question: str,
    history=None,
    active_doc: str | None = None,
    vectorstore=None,
    chains=None,
):
    """Reusable RAG function for the UI or command line."""
    history = history or []
    vectorstore = vectorstore or get_vectorstore()
    answer_chain, rewrite_chain = chains or build_chains()

    search_query = rewrite_query(rewrite_chain, question, history)
    docs = retrieve(vectorstore, search_query, active_doc)
    context = format_context(docs)

    answer = answer_chain.invoke({
        "context": context,
        "history": history[-(config.HISTORY_TURNS * 2):],
        "question": question,
    })
    return answer, docs


def main():
    print("StudyBuddy CLI. Type /exit to quit.")
    vectorstore = get_vectorstore()
    chains = build_chains()
    history = []

    while True:
        question = input("\nYou: ").strip()
        if question.lower() in {"/exit", "exit", "quit"}:
            break
        if not question:
            continue

        try:
            answer, docs = answer_question(
                question,
                history=history,
                vectorstore=vectorstore,
                chains=chains,
            )
            print(f"\nStudyBuddy: {answer}")
            print("\nSources:\n" + format_sources(docs))
            history.extend([
                HumanMessage(content=question),
                AIMessage(content=answer),
            ])
        except Exception as exc:
            print(f"\nError: {exc}")


if __name__ == "__main__":
    main()
