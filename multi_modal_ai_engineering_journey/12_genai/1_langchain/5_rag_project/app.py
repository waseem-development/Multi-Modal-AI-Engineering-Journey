
from __future__ import annotations

import gradio as gr
from langchain_core.messages import AIMessage, HumanMessage

import config

from ingest import (
    get_vectorstore,
    ingest_file,
    list_documents,
    delete_document,
)

from main import (
    build_chains,
    answer_question,
    format_sources,
)


# ==================================================
# UI CONFIGURATION
# ==================================================

THEME = gr.themes.Soft(
    primary_hue="indigo",
    secondary_hue="slate",
    neutral_hue="slate",
)

CSS = """
.gradio-container {
    max-width: 1400px !important;
    margin: auto !important;
}

#title {
    text-align: center;
    margin-bottom: 0.25rem;
}

#subtitle {
    text-align: center;
    opacity: 0.75;
    margin-bottom: 1rem;
}
"""


# ==================================================
# CACHED RESOURCES
# ==================================================

_store = None
_chains = None


def get_store():
    global _store

    if _store is None:
        _store = get_vectorstore()

    return _store


def get_chains():
    global _chains

    if _chains is None:
        _chains = build_chains()

    return _chains


# ==================================================
# DOCUMENT LIBRARY
# ==================================================

def library_state(selected="All documents"):
    try:
        docs = list_documents(get_store())

        names = [item["name"] for item in docs]

        choices = ["All documents"] + names

        selected_value = (
            selected
            if selected in choices
            else "All documents"
        )

        table = [
            [item["name"], item["chunks"]]
            for item in docs
        ]

        dropdown_update = gr.update(
            choices=choices,
            value=selected_value,
        )

        remove_update = gr.update(
            choices=names,
            value=names[0] if names else None,
        )

        summary = f"**{len(docs)} document(s)** indexed"

        return (
            table,
            dropdown_update,
            remove_update,
            summary,
        )

    except Exception as exc:
        return (
            [],
            gr.update(
                choices=["All documents"],
                value="All documents",
            ),
            gr.update(
                choices=[],
                value=None,
            ),
            f"Library error: {exc}",
        )


def add_files(files, selected_scope):
    if not files:
        state = library_state(selected_scope)

        return (
            *state,
            "Choose at least one file.",
            None,
        )

    messages = []

    for file_path in files:
        try:
            _, message = ingest_file(
                file_path,
                get_store(),
            )

        except Exception as exc:
            message = (
                f"Failed to ingest {file_path}: {exc}"
            )

        messages.append(message)

    state = library_state(selected_scope)

    return (
        *state,
        "\n".join(messages),
        None,
    )


def remove_document(filename, selected_scope):
    if not filename:
        state = library_state(selected_scope)

        return (
            *state,
            "Select a document to remove.",
        )

    try:
        deleted = delete_document(
            filename,
            get_store(),
        )

        message = (
            f"Removed {filename}. "
            f"{deleted} chunks deleted."
        )

    except Exception as exc:
        message = f"Could not remove {filename}: {exc}"

    state = library_state(selected_scope)

    return (
        *state,
        message,
    )


# ==================================================
# RAG PIPELINE
# ==================================================

def generate_answer(question, history, selected_scope):
    """
    Connect the Gradio interface to the reusable
    RAG pipeline defined in main.py.
    """

    active_doc = (
        None
        if selected_scope == "All documents"
        else selected_scope
    )

    answer, docs = answer_question(
        question=question,
        history=history,
        active_doc=active_doc,
        vectorstore=get_store(),
        chains=get_chains(),
    )

    return answer, docs


# ==================================================
# CHAT UTILITIES
# ==================================================

def clear_chat():
    return (
        [],
        [],
        "No source passages yet.",
    )


def respond(
    message,
    chat_history,
    memory_history,
    selected_scope,
):
    """
    Handle user questions and stream the UI updates.

    chat_history:
        Gradio display history.

    memory_history:
        LangChain HumanMessage and AIMessage objects.
    """

    if not message or not message.strip():
        yield (
            chat_history or [],
            memory_history or [],
            "",
            "No source passages yet.",
        )
        return

    chat_history = list(chat_history or [])
    memory_history = list(memory_history or [])

    # Display the user message.
    chat_history.append({
        "role": "user",
        "content": message,
    })

    # Display a temporary assistant response.
    chat_history.append({
        "role": "assistant",
        "content": "Thinking...",
    })

    yield (
        chat_history,
        memory_history,
        "",
        "Retrieving relevant passages...",
    )

    try:
        answer, docs = generate_answer(
            question=message,
            history=memory_history,
            selected_scope=selected_scope,
        )

        # Update the assistant response.
        chat_history[-1] = {
            "role": "assistant",
            "content": answer,
        }

        # Update conversation memory.
        memory_history.extend([
            HumanMessage(content=message),
            AIMessage(content=answer),
        ])

        # Keep only the configured number of turns.
        memory_history = memory_history[
            -(config.HISTORY_TURNS * 2):
        ]

        # Format retrieved sources.
        sources = format_sources(docs)

        yield (
            chat_history,
            memory_history,
            "",
            sources,
        )

    except Exception as exc:
        chat_history[-1] = {
            "role": "assistant",
            "content": (
                f"**Something went wrong:**\n\n{exc}"
            ),
        }

        yield (
            chat_history,
            memory_history,
            "",
            "No source passages available.",
        )


def quick_prompt(
    prompt,
    chat_history,
    memory_history,
    selected_scope,
):
    """
    Reuse the normal chat pipeline for quick actions.
    """

    yield from respond(
        prompt,
        chat_history,
        memory_history,
        selected_scope,
    )


# ==================================================
# GRADIO INTERFACE
# ==================================================

with gr.Blocks(title="StudyBuddy AI") as demo:

    # ----------------------------------------------
    # HEADER
    # ----------------------------------------------

    gr.Markdown(
        "# StudyBuddy AI",
        elem_id="title",
    )

    gr.Markdown(
        "Chat with your study materials using "
        "retrieval-augmented generation.",
        elem_id="subtitle",
    )

    # Persistent conversation memory.
    chat_memory = gr.State([])

    with gr.Row():

        # ==========================================
        # LEFT SIDEBAR
        # ==========================================

        with gr.Column(
            scale=1,
            min_width=280,
        ):

            gr.Markdown("### Document library")

            upload = gr.File(
                label="Upload documents",
                file_count="multiple",
                type="filepath",
                file_types=[
                    ".pdf",
                    ".txt",
                    ".md",
                    ".docx",
                    ".pptx",
                    ".html",
                    ".csv",
                    ".epub",
                    ".xlsx",
                ],
            )

            add_button = gr.Button(
                "Add to knowledge base",
                variant="primary",
            )

            upload_status = gr.Textbox(
                label="Ingestion status",
                lines=4,
                interactive=False,
            )

            library_table = gr.Dataframe(
                headers=[
                    "Document",
                    "Chunks",
                ],
                datatype=[
                    "str",
                    "number",
                ],
                label="Indexed documents",
                interactive=False,
            )

            library_summary = gr.Markdown(
                "Loading library..."
            )

            scope = gr.Dropdown(
                choices=["All documents"],
                value="All documents",
                label="Search scope",
                interactive=True,
            )

            remove_choice = gr.Dropdown(
                choices=[],
                label="Document to remove",
                interactive=True,
            )

            remove_button = gr.Button(
                "Remove selected document",
                variant="stop",
            )

            refresh_button = gr.Button(
                "Refresh library",
            )

        # ==========================================
        # RIGHT CHAT AREA
        # ==========================================

        with gr.Column(
            scale=3,
            min_width=500,
        ):

            chatbot = gr.Chatbot(
                label="StudyBuddy conversation",
                height=520,
            )

            question = gr.Textbox(
                label="Ask a question",
                placeholder=(
                    "Ask something about your "
                    "uploaded documents..."
                ),
                lines=2,
            )

            with gr.Row():

                send_button = gr.Button(
                    "Send",
                    variant="primary",
                )

                clear_button = gr.Button(
                    "Clear chat",
                )

            gr.Markdown("### Quick actions")

            with gr.Row():

                summary_button = gr.Button(
                    "Summarize",
                )

                quiz_button = gr.Button(
                    "Create a quiz",
                )

                flashcards_button = gr.Button(
                    "Create flashcards",
                )

                keypoints_button = gr.Button(
                    "Key points",
                )

            sources = gr.Markdown(
                "No source passages yet."
            )


    # ==================================================
    # COMPONENT OUTPUTS
    # ==================================================

    library_outputs = [
        library_table,
        scope,
        remove_choice,
        library_summary,
    ]

    chat_outputs = [
        chatbot,
        chat_memory,
        question,
        sources,
    ]


    # ==================================================
    # DOCUMENT EVENTS
    # ==================================================

    demo.load(
        library_state,
        inputs=[scope],
        outputs=library_outputs,
    )

    refresh_button.click(
        library_state,
        inputs=[scope],
        outputs=library_outputs,
    )

    add_button.click(
        add_files,
        inputs=[
            upload,
            scope,
        ],
        outputs=library_outputs + [
            upload_status,
            upload,
        ],
    )

    remove_button.click(
        remove_document,
        inputs=[
            remove_choice,
            scope,
        ],
        outputs=library_outputs + [
            upload_status,
        ],
    )


    # ==================================================
    # CHAT EVENTS
    # ==================================================

    send_button.click(
        respond,
        inputs=[
            question,
            chatbot,
            chat_memory,
            scope,
        ],
        outputs=chat_outputs,
    )

    question.submit(
        respond,
        inputs=[
            question,
            chatbot,
            chat_memory,
            scope,
        ],
        outputs=chat_outputs,
    )

    clear_button.click(
        clear_chat,
        outputs=[
            chatbot,
            chat_memory,
            sources,
        ],
    )


    # ==================================================
    # QUICK ACTIONS
    # ==================================================

    summary_button.click(
        quick_prompt,
        inputs=[
            gr.State(
                "Give me a comprehensive summary of "
                "the selected document(s), organized "
                "by topic."
            ),
            chatbot,
            chat_memory,
            scope,
        ],
        outputs=chat_outputs,
    )

    quiz_button.click(
        quick_prompt,
        inputs=[
            gr.State(
                "Create a useful quiz from the selected "
                "document(s). Include questions and "
                "an answer key."
            ),
            chatbot,
            chat_memory,
            scope,
        ],
        outputs=chat_outputs,
    )

    flashcards_button.click(
        quick_prompt,
        inputs=[
            gr.State(
                "Create study flashcards from the "
                "selected document(s), with a question "
                "on the front and answer on the back."
            ),
            chatbot,
            chat_memory,
            scope,
        ],
        outputs=chat_outputs,
    )

    keypoints_button.click(
        quick_prompt,
        inputs=[
            gr.State(
                "Extract and explain the most important "
                "key points from the selected documents."
            ),
            chatbot,
            chat_memory,
            scope,
        ],
        outputs=chat_outputs,
    )


# ==================================================
# APPLICATION ENTRY POINT
# ==================================================

if __name__ == "__main__":

    demo.queue().launch(
        inbrowser=True,
        theme=THEME,
        css=CSS,
    )
