from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Folders
FILES_DIR = BASE_DIR / "files"
PROMPTS_DIR = BASE_DIR / "prompts"
DB_DIR = BASE_DIR / "vector_stores" / "chroma_db"

# Models
EMBEDDING_MODEL = "text-embedding-3-small"
LLM_MODEL = "gemini-3.1-flash-lite"
TEMPERATURE = 0.2

# Vector store
COLLECTION_NAME = "study_notes"

# Chunking
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200
EMBED_BATCH_SIZE = 100

# Retrieval
K_NORMAL = 5          # normal questions
K_BROAD = 12          # summaries, quizzes, overviews
LAMBDA_MULT = 0.5     # MMR: 0 = max variety, 1 = max similarity

# Chat memory (number of past question/answer pairs to remember)
HISTORY_TURNS = 3

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".docx", ".pptx", ".html", ".csv", ".epub", ".xlsx"}