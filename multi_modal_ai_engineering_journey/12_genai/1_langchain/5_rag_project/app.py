"""
StudyBuddy AI: Gradio UI
========================
A web interface for the RAG project. It reuses your existing code, so
`ingest.py`, `main.py`, `config.py` and the prompts stay exactly as they are.

Run (from the 5_rag_project folder):
    pip install -r requirements-ui.txt
    python app.py

Needs a .env file with:  OPENAI_API_KEY=...  and  GOOGLE_API_KEY=...
"""

import shutil
import threading
from pathlib import Path

import gradio as gr
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage

import config
from ingest import delete_document, file_hash, get_vectorstore, ingest_file, list_documents
from main import build_chains, format_sources, retrieve, format_context

load_dotenv()

ALL_DOCS = "📚 All documents"

# Ready-made requests for the quick-action buttons. The wording contains the
# BROAD_WORDS from main.py ("summary", "quiz", "flashcard", "key points"),
# so retrieval automatically fetches more passages (K_BROAD).
QUICK_ACTIONS = {
    "📝 Summary": "Give me a structured summary of this material.",
    "🧠 Quiz me": "Quiz me with 5 questions on this material.",
    "🗂️ Flashcards": "Make flashcards for the most important ideas.",
    "🎯 Key points": "List the key points I should revise.",
}


# ---------------------------------------------------------------------------
# Shared resources (created on first use, so the page still opens if a key is
# missing and can show a helpful message instead of crashing at start-up)
# ---------------------------------------------------------------------------
_lock = threading.Lock()
_store = {}


def get_store():
    """The vector store (needs OPENAI_API_KEY for embeddings)."""
    with _lock:
        if "vs" not in _store:
            _store["vs"] = get_vectorstore()
        return _store["vs"]


def get_chains():
    """The answer chain and the question-rewrite chain (needs GOOGLE_API_KEY)."""
    with _lock:
        if "chains" not in _store:
            _store["chains"] = build_chains()
        return _store["chains"]


def friendly_error(error: Exception) -> str:
    text = str(error)
    hint = ""
    low = text.lower()
    if "api key" in low or "api_key" in low or "credentials" in low:
        hint = ("\n\n**Tip:** check that your `.env` file contains `OPENAI_API_KEY` "
                "(embeddings) and `GOOGLE_API_KEY` (answers), then restart the app.")
    return f"⚠️ **Something went wrong:** {text}{hint}"


# ---------------------------------------------------------------------------
# Library: upload, list, remove
# ---------------------------------------------------------------------------
def save_upload(source: Path) -> Path:
    """Copy an uploaded file into ./files (same place `python ingest.py` reads).

    If a *different* file with the same name is already there, the new one gets
    a suffix (_2, _3 ...) so two documents never share one name.
    """
    config.FILES_DIR.mkdir(parents=True, exist_ok=True)
    digest = file_hash(source)
    dest = config.FILES_DIR / source.name
    n = 2
    while dest.exists() and file_hash(dest) != digest:
        dest = config.FILES_DIR / f"{source.stem}_{n}{source.suffix}"
        n += 1
    if not dest.exists():
        shutil.copy2(source, dest)
    return dest


def library_state(current_scope=ALL_DOCS):
    """Everything on the left panel that depends on what is in the store."""
    try:
        docs = list_documents(get_store())
    except Exception as error:  # e.g. missing OPENAI_API_KEY
        return (
            [],
            gr.update(choices=[ALL_DOCS], value=ALL_DOCS),
            gr.update(choices=[], value=None),
            friendly_error(error),
        )

    names = list(docs)
    rows = [[name, count] for name, count in docs.items()]
    scope = current_scope if current_scope in names else ALL_DOCS
    if names:
        summary = f"**{len(names)} document{'s' if len(names) != 1 else ''}** · {sum(docs.values())} chunks"
    else:
        summary = "Your library is empty. Upload a file below to get started."
    return (
        rows,
        gr.update(choices=[ALL_DOCS] + names, value=scope),
        gr.update(choices=names, value=None),
        summary,
    )


def add_files(files, current_scope, progress=gr.Progress()):
    if not files:
        return (*library_state(current_scope), "Choose one or more files first.", None)

    paths = [Path(getattr(f, "name", f)) for f in files]
    lines = []
    try:
        vectorstore = get_store()
        for i, path in enumerate(paths):
            progress(i / len(paths), desc=f"Adding {path.name} ...")
            try:
                message = ingest_file(save_upload(path), vectorstore)
            except Exception as error:
                lines.append(f"- ❌ **{path.name}**: {error}")
                continue
            icon = "✅" if message.startswith("Added") else "⏭️" if message.startswith("Skipped") else "⚠️"
            lines.append(f"- {icon} {message}")
    except Exception as error:
        lines.append(friendly_error(error))

    return (*library_state(current_scope), "\n".join(lines), None)


def remove_document(name, current_scope):
    if not name:
        return (*library_state(current_scope), "Pick a document to remove first.")
    try:
        message = delete_document(name, get_store())
    except Exception as error:
        message = friendly_error(error)
    if current_scope == name:
        current_scope = ALL_DOCS
    return (*library_state(current_scope), f"🗑️ {message}")


# ---------------------------------------------------------------------------
# Chat
# ---------------------------------------------------------------------------
def format_passages(docs) -> str:
    """The retrieved chunks, so the student can check where an answer came from."""
    parts = []
    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page")
        label = f"{source}, page {page}" if page else source
        text = doc.page_content.strip().replace("\n", " ")
        if len(text) > 450:
            text = text[:450].rstrip() + " ..."
        parts.append(f"**{i}. {label}**\n\n> {text}")
    return "\n\n".join(parts)


NO_PASSAGES = "_Ask a question and the passages used to answer it will appear here._"


def respond(message, chat, history, scope):
    """Answer one question. A generator, so the answer streams in word by word."""
    message = (message or "").strip()
    if not message:
        yield "", chat, history, gr.skip()
        return

    chat = list(chat or []) + [{"role": "user", "content": message}]
    chat.append({"role": "assistant", "content": "🔎 Searching your documents ..."})
    yield "", chat, history, gr.skip()

    try:
        vectorstore = get_store()
        if not list_documents(vectorstore):
            chat[-1]["content"] = "There are no study documents yet. Upload one in the panel on the left."
            yield "", chat, history, gr.skip()
            return

        answer_chain, rewrite_chain = get_chains()
        active_doc = None if scope in (None, ALL_DOCS) else scope

        # Turn a follow-up ("explain that again") into a full standalone question
        search_query = message
        if history:
            rewritten = rewrite_chain.invoke({"history": history, "question": message}).strip()
            search_query = rewritten or message

        docs = retrieve(vectorstore, search_query, active_doc)
        if not docs:
            chat[-1]["content"] = "I could not find anything in your documents for that."
            yield "", chat, history, gr.skip()
            return

        passages = format_passages(docs)
        inputs = {"history": history, "context": format_context(docs), "question": message}

        answer = ""
        for piece in answer_chain.stream(inputs):
            answer += piece
            chat[-1]["content"] = answer
            yield "", chat, history, gr.skip()

        sources = "; ".join(format_sources(docs))
        chat[-1]["content"] = f"{answer}\n\n---\n\n📚 **Sources:** {sources}"

        history = (history + [HumanMessage(content=message), AIMessage(content=answer)])
        history = history[-2 * config.HISTORY_TURNS:]
        yield "", chat, history, passages

    except Exception as error:
        chat[-1]["content"] = friendly_error(error)
        yield "", chat, history, gr.skip()


def clear_chat():
    return [], [], NO_PASSAGES


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------
THEME = gr.themes.Soft(primary_hue="indigo", neutral_hue="slate")

CSS = """
.app-title {margin-bottom: 0;}
.app-sub {color: var(--body-text-color-subdued); margin-top: 2px;}
.quick-row button {min-width: 0;}
.message hr {margin: 6px 0 !important;}
footer {visibility: hidden;}
"""

with gr.Blocks(title="StudyBuddy AI") as demo:
    history_state = gr.State([])   # LangChain messages (the memory the model sees)

    # ---------------- Left panel: the document library ----------------
    with gr.Sidebar(width=380, open=True):
        gr.Markdown("## 📂 My documents")
        library_summary = gr.Markdown("Loading ...")

        library_table = gr.Dataframe(
            headers=["Document", "Chunks"],
            datatype=["str", "number"],
            value=[],
            interactive=False,
            wrap=True,
            max_height=240,
            label=None,
        )

        scope = gr.Dropdown(
            choices=[ALL_DOCS],
            value=ALL_DOCS,
            label="Answer from",
            info="Search everything, or focus on a single document.",
        )

        gr.Markdown("### ➕ Add documents")
        uploader = gr.File(
            file_count="multiple",
            file_types=sorted(config.SUPPORTED_EXTENSIONS),
            type="filepath",
            label="Drop files here",
        )
        add_btn = gr.Button("Add to library", variant="primary")
        status = gr.Markdown()

        with gr.Accordion("🗑️ Remove a document", open=False):
            remove_dd = gr.Dropdown(choices=[], value=None, label="Document")
            remove_btn = gr.Button("Remove", variant="stop")

        gr.Markdown(
            f"<small>Model: `{config.LLM_MODEL}` · Embeddings: `{config.EMBEDDING_MODEL}`<br>"
            f"Supported: {', '.join(sorted(config.SUPPORTED_EXTENSIONS))}</small>"
        )

    # ---------------- Main area: the chat ----------------
    gr.Markdown("# 📚 StudyBuddy AI", elem_classes="app-title")
    gr.Markdown("Ask questions about **your own** notes, books and slides. Answers come with sources.",
                elem_classes="app-sub")

    chatbot = gr.Chatbot(
        height=520,
        placeholder=("### Ask me anything about your documents\n"
                     "Try *“Explain the main idea of chapter 2”* or use a quick action below."),
        buttons=["copy_all"],
        show_label=False,
        line_breaks=False,   # normal Markdown line handling: no stray blank gaps in answers
    )

    with gr.Row(elem_classes="quick-row"):
        quick_buttons = {label: gr.Button(label, size="sm") for label in QUICK_ACTIONS}
        clear_btn = gr.Button("🧹 New chat", size="sm", variant="secondary")

    msg = gr.Textbox(
        placeholder="Ask a question, or ask for a summary, quiz or flashcards ...",
        show_label=False,
        lines=1,
        max_lines=6,
        submit_btn=True,
        autofocus=True,
    )

    with gr.Accordion("🔎 Passages used for the last answer", open=False):
        passages_md = gr.Markdown(NO_PASSAGES)

    # ---------------- Wiring ----------------
    chat_inputs = [msg, chatbot, history_state, scope]
    chat_outputs = [msg, chatbot, history_state, passages_md]
    library_outputs = [library_table, scope, remove_dd, library_summary]

    msg.submit(respond, chat_inputs, chat_outputs, api_name="chat")

    for label, prompt in QUICK_ACTIONS.items():
        quick_buttons[label].click(
            respond,
            [gr.State(prompt), chatbot, history_state, scope],
            chat_outputs,
            show_progress="hidden",
            api_name=False,
        )

    clear_btn.click(clear_chat, None, [chatbot, history_state, passages_md], api_name="clear")

    add_btn.click(add_files, [uploader, scope], library_outputs + [status, uploader], api_name="add_files")
    remove_btn.click(remove_document, [remove_dd, scope], library_outputs + [status], api_name="remove")

    demo.load(library_state, [scope], library_outputs, api_name=False)


if __name__ == "__main__":
    demo.launch(inbrowser=True, theme=THEME, css=CSS)