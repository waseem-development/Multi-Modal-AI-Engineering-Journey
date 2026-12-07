import hashlib
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import (
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
    UnstructuredPowerPointLoader,
    BSHTMLLoader,
    CSVLoader,
    UnstructuredExcelLoader,
    UnstructuredEPubLoader
)
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config

load_dotenv()


def get_vectorstore():
    """Open (or create) the one shared vector store used by the whole project."""
    config.DB_DIR.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=config.COLLECTION_NAME,
        persist_directory=str(config.DB_DIR),
        embedding_function=OpenAIEmbeddings(model=config.EMBEDDING_MODEL),
    )


def file_hash(path: Path) -> str: # The -> is called a return type annotation. 
    # (path: Path) The parameter path is expected to be a Path object
    
    """Hash of the file content. Used to avoid adding the same file twice."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_file(path: Path):
    ext = path.suffix.lower()
    if ext == ".pdf":
        loader = PyPDFLoader(str(path))
    elif ext in (".txt", ".md"):
        loader = TextLoader(
            str(path), 
            encoding="utf-8"
        )
    elif ext == ".docx":
        loader = Docx2txtLoader(str(path))
    elif ext in (".ppt", ".pptx"):
        loader = UnstructuredPowerPointLoader(
            str(path),
            mode="paged"
        )
    elif ext in (".html", ".htm"):
        loader = BSHTMLLoader(
            str(path), 
            open_encoding="utf-8"
        )
    elif ext == ".csv":
        loader = CSVLoader(
            str(path), 
            encoding="utf-8-sig"
        )
    elif ext == ".epub":
        loader = UnstructuredEPubLoader(
            str(path),
            mode="single"
        )
    elif ext in (".xlsx", ".xls"):
        loader = UnstructuredExcelLoader(
            str(path),
            mode="elements"
        )
    else:
        raise ValueError(f"Unsupported file type: {ext}")
    return loader.load()

def ingest_file(path: Path, vectorstore=None) -> str:
    """Add one file to the vector store. Returns a short status message."""
    path = Path(path)
    # Reuse the provided vector store, or create/open one if none was provided.
    vectorstore = vectorstore or get_vectorstore()

    if not path.exists():
        return f"Not found: {path}"
    if path.suffix.lower() not in config.SUPPORTED_EXTENSIONS:
        return f"Skipped (unsupported type): {path.name}"

    digest = file_hash(path)
    existing = vectorstore.get(
        where={"file_hash": digest}, 
        limit=1
    )

    if existing["ids"]:
        return f"Skipped (already added): {path.name}"

    docs = [d for d in load_file(path) if d.page_content.strip()]
    if not docs:
        return f"Skipped (no text found, maybe a scanned PDF): {path.name}"

    for d in docs:
        d.metadata["source"] = path.name
        d.metadata["file_hash"] = digest
        if "page" in d.metadata:
            d.metadata["page"] = int(d.metadata["page"]) + 1  # start pages at 1

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(docs)
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i

    # Add in batches so big books do not hit API limits
    for start in range(0, len(chunks), config.EMBED_BATCH_SIZE):
        vectorstore.add_documents(chunks[start : start + config.EMBED_BATCH_SIZE])

    return f"Added: {path.name} ({len(chunks)} chunks)"

def ingest_path(path, vectorstore=None):
    """Add a single file, or every supported file inside a folder."""
    path = Path(path).expanduser()
    vectorstore = vectorstore or get_vectorstore()

    if path.is_dir():
        files = sorted(
            p
            for p in path.rglob("*")
            if p.is_file() and p.suffix.lower() in config.SUPPORTED_EXTENSIONS
        )
        if not files:
            return ["No supported files found in that folder."]
        return [ingest_file(p, vectorstore) for p in files]

    return [ingest_file(path, vectorstore)]


def list_documents(vectorstore=None) -> dict:
    """Return {file name: number of chunks} for everything in the store."""
    vectorstore = vectorstore or get_vectorstore()
    metadatas = vectorstore.get(include=["metadatas"])["metadatas"]
    counts = {}
    for m in metadatas:
        name = (m or {}).get("source", "unknown")
        counts[name] = counts.get(name, 0) + 1
    return dict(sorted(counts.items()))


def delete_document(name: str, vectorstore=None) -> str:
    vectorstore = vectorstore or get_vectorstore()
    ids = vectorstore.get(where={"source": name})["ids"]
    if not ids:
        return f"No document named: {name}"
    vectorstore.delete(ids=ids)
    return f"Removed: {name} ({len(ids)} chunks)"


if __name__ == "__main__":
    # python ingest.py            -> add everything in ./files
    # python ingest.py some/path  -> add one file or one folder
    target = sys.argv[1] if len(sys.argv) > 1 else config.FILES_DIR
    config.FILES_DIR.mkdir(exist_ok=True)
    for message in ingest_path(target):
        print(message)