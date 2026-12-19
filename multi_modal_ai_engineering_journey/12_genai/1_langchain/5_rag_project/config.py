from pathlib import Path
import os
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

FILES_DIR = BASE_DIR / "files"
PROMPTS_DIR = BASE_DIR / "prompts"

# Keep this exact capitalization if your existing folder is Chroma_DB.
DB_DIR = BASE_DIR / "vector_stores" / "Chroma_DB"

COLLECTION_NAME = "study_notes"

# Embeddings use OpenAI. Chat generation uses Gemini.
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.2"))

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200
EMBED_BATCH_SIZE = 100

K_NORMAL = 5
K_BROAD = 12
LAMBDA_MULT = 0.5
HISTORY_TURNS = 3

SUPPORTED_EXTENSIONS = {
    ".pdf", ".txt", ".md", ".docx", ".pptx",
    ".html", ".csv", ".epub", ".xlsx"
}

FILES_DIR.mkdir(parents=True, exist_ok=True)
DB_DIR.parent.mkdir(parents=True, exist_ok=True)
