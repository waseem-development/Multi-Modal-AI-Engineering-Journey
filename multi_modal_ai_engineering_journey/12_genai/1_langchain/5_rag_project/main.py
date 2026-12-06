from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI

import config
from ingest import delete_document, get_vectorstore, ingest_path, list_documents

load_dotenv()

# Words that tell us the student wants a wide view of the material
BROAD_WORDS = (
    "summarize", "summarise", "summary", "overview", "outline",
    "quiz", "flashcard", "revision", "key points", "chapter",
)

HELP_TEXT = """
Commands:
  /add <path>     add a file or a folder (pdf, txt, md, docx)
  /docs           show all documents in the system
  /use <name>     only answer from one document
  /use all        answer from all documents again
  /remove <name>  remove a document
  /clear          forget the current chat history
  /help           show this help
  /exit           quit  (0 or exit also work)
"""


def build_chains():
    llm = ChatGoogleGenerativeAI(
        model=config.LLM_MODEL,
        temperature=config.TEMPERATURE,
    )
    parser = StrOutputParser()

    system_text = (config.PROMPTS_DIR / "system_prompt.txt").read_text(encoding="utf-8")
    rewrite_text = (config.PROMPTS_DIR / "rewrite_prompt.txt").read_text(encoding="utf-8")

    answer_prompt = ChatPromptTemplate.from_messages([
        SystemMessage(content=system_text),
        MessagesPlaceholder("history"),
        ("human", "Study material:\n{context}\n\nStudent request: {question}"),
    ])

    rewrite_prompt = ChatPromptTemplate.from_messages([
        SystemMessage(content=rewrite_text),
        MessagesPlaceholder("history"),
        ("human", "{question}"),
    ])

    return answer_prompt | llm | parser, rewrite_prompt | llm | parser


def retrieve(vectorstore, query, active_doc=None):
    is_broad = any(word in query.lower() for word in BROAD_WORDS)
    k = config.K_BROAD if is_broad else config.K_NORMAL

    search_kwargs = {
        "k": k,
        "fetch_k": k * 3,
        "lambda_mult": config.LAMBDA_MULT,
    }
    if active_doc:
        search_kwargs["filter"] = {"source": active_doc}

    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs=search_kwargs,
    )
    return retriever.invoke(query)


def format_context(docs):
    parts = []
    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page")
        label = f"{source}, page {page}" if page else source
        parts.append(f"[Source {i}: {label}]\n{doc.page_content.strip()}")
    return "\n\n".join(parts)


def format_sources(docs):
    seen = []
    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page")
        label = f"{source} (p. {page})" if page else source
        if label not in seen:
            seen.append(label)
    return seen


def handle_command(line, vectorstore, state):
    """Handle a /command. Returns False if the program should quit."""
    command, _, arg = line.partition(" ")
    arg = arg.strip().strip("\"'")

    if command in ("/exit", "/quit"):
        return False

    if command == "/help":
        print(HELP_TEXT)

    elif command == "/add":
        if not arg:
            print("Usage: /add <file or folder path>")
        else:
            for message in ingest_path(arg, vectorstore):
                print(" ", message)

    elif command == "/docs":
        docs = list_documents(vectorstore)
        if not docs:
            print("No documents yet. Use /add <path> or run: python ingest.py")
        for name, count in docs.items():
            marker = "  <- active" if name == state["active_doc"] else ""
            print(f"  {name} ({count} chunks){marker}")

    elif command == "/use":
        if arg.lower() in ("", "all"):
            state["active_doc"] = None
            print("Now using all documents.")
        elif arg in list_documents(vectorstore):
            state["active_doc"] = arg
            print(f"Now using only: {arg}")
        else:
            print("Document not found. Use /docs to see exact names.")

    elif command == "/remove":
        print(" ", delete_document(arg, vectorstore))
        if state["active_doc"] == arg:
            state["active_doc"] = None

    elif command == "/clear":
        state["history"].clear()
        print("Chat history cleared.")

    else:
        print("Unknown command. Type /help to see all commands.")

    return True


def main():
    vectorstore = get_vectorstore()
    answer_chain, rewrite_chain = build_chains()
    state = {"history": [], "active_doc": None}

    print("=============== StudyBuddy RAG System ===============")
    docs = list_documents(vectorstore)
    print(f"{len(docs)} document(s) loaded. Type /help for commands, 0 to exit.")
    if not docs:
        print("Tip: put files in ./files and run `python ingest.py`, or use /add <path>.")

    while True:
        line = input("\nYou: ").strip()
        if not line:
            continue
        if line in ("0", "exit", "quit"):
            break
        if line.startswith("/"):
            if not handle_command(line, vectorstore, state):
                break
            continue

        if not list_documents(vectorstore):
            print("\nAI: There are no study documents yet. Add one with /add <path>.")
            continue

        try:
            # Turn follow-up questions into full questions so retrieval works well
            search_query = line
            if state["history"]:
                rewritten = rewrite_chain.invoke(
                    {"history": state["history"], "question": line}
                ).strip()
                search_query = rewritten or line

            docs = retrieve(vectorstore, search_query, state["active_doc"])
            if not docs:
                print("\nAI: I could not find anything in your documents for that.")
                continue

            answer = answer_chain.invoke({
                "history": state["history"],
                "context": format_context(docs),
                "question": line,
            })
        except Exception as error:
            print(f"\nSomething went wrong: {error}")
            continue

        print(f"\nAI: {answer}")
        print("\nSources: " + "; ".join(format_sources(docs)))

        state["history"].append(HumanMessage(content=line))
        state["history"].append(AIMessage(content=answer))
        state["history"] = state["history"][-2 * config.HISTORY_TURNS :]


if __name__ == "__main__":
    main()