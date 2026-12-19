# StudyBuddy RAG

A Gradio RAG application built with LangChain, ChromaDB, OpenAI embeddings, and Gemini chat.

## 1. Environment

Activate your Conda environment, then from this directory run:

```bash
pip install -r reqs.txt
```

Copy `.env.example` to `.env` and add:
- `OPENAI_API_KEY` for embeddings
- `GOOGLE_API_KEY` for Gemini responses

## 2. Preserve your existing Chroma database

This project uses:

```text
vector_stores/Chroma_DB/
```

The directory capitalization is intentional for Linux. If you already have a database at this exact path, keep it. Do not delete it.

If your existing database is elsewhere, change `DB_DIR` in `config.py` to its exact path.

## 3. Run the UI

```bash
python app.py
```

Gradio will print a local URL, usually `http://127.0.0.1:7860`.

## 4. Add documents

Upload supported documents in the left panel and click **Add to knowledge base**. Then ask questions in the chat panel.

Supported formats: PDF, TXT, Markdown, DOCX, PPTX, HTML, CSV, EPUB, XLSX.

## 5. Important API note

The app uses OpenAI only for embeddings and Gemini for answer generation. Both API keys are required with this configuration.
