from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config


def get_embeddings() -> OpenAIEmbeddings:
    """Create the embedding model. Requires OPENAI_API_KEY in .env."""
    return OpenAIEmbeddings(model=config.EMBEDDING_MODEL)


def get_vectorstore() -> Chroma:
    """Open or create the persistent Chroma collection."""
    return Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=str(config.DB_DIR),
    )


def _load_documents(path: Path):
    """Load a supported file. Imports optional loaders only when needed."""
    ext = path.suffix.lower()

    if ext == ".pdf":
        from langchain_community.document_loaders import PyPDFLoader
        return PyPDFLoader(str(path)).load()

    if ext in {".txt", ".md"}:
        from langchain_community.document_loaders import TextLoader
        return TextLoader(str(path), encoding="utf-8", autodetect_encoding=True).load()

    if ext == ".docx":
        from langchain_community.document_loaders import Docx2txtLoader
        return Docx2txtLoader(str(path)).load()

    if ext == ".pptx":
        from langchain_community.document_loaders import UnstructuredPowerPointLoader
        return UnstructuredPowerPointLoader(str(path)).load()

    if ext == ".html":
        from langchain_community.document_loaders import BSHTMLLoader
        return BSHTMLLoader(str(path), open_encoding="utf-8").load()

    if ext == ".csv":
        from langchain_community.document_loaders import CSVLoader
        return CSVLoader(str(path), encoding="utf-8").load()

    if ext == ".xlsx":
        from langchain_community.document_loaders import UnstructuredExcelLoader
        return UnstructuredExcelLoader(str(path), mode="elements").load()

    if ext == ".epub":
        from langchain_community.document_loaders import UnstructuredEPubLoader
        return UnstructuredEPubLoader(str(path)).load()

    raise ValueError(f"Unsupported file type: {ext}")


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ingest_file(file_path: str | Path, vectorstore=None) -> tuple[int, str]:
    """Ingest one file. Returns (number_of_chunks_added, status_message)."""
    path = Path(file_path).expanduser().resolve()

    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    if path.suffix.lower() not in config.SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {path.suffix}")

    vectorstore = vectorstore or get_vectorstore()
    file_hash = _file_hash(path)

    # Prevent duplicate ingestion of identical file contents.
    existing = vectorstore.get(where={"file_hash": file_hash}, include=["metadatas"])
    if existing.get("ids"):
        return 0, f"Already indexed: {path.name}"

    documents = _load_documents(path)
    if not documents:
        return 0, f"No readable text found in: {path.name}"

    for document in documents:
        document.metadata["source"] = path.name
        document.metadata["file_hash"] = file_hash
        if "page" in document.metadata:
            document.metadata["page"] = int(document.metadata["page"]) + 1

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        add_start_index=True,
    )
    chunks = splitter.split_documents(documents)

    if not chunks:
        return 0, f"No text chunks generated for: {path.name}"

    for start in range(0, len(chunks), config.EMBED_BATCH_SIZE):
        vectorstore.add_documents(chunks[start:start + config.EMBED_BATCH_SIZE])

    return len(chunks), f"Indexed {path.name}: {len(chunks)} chunks"


def ingest_path(path: str | Path, vectorstore=None) -> list[str]:
    path = Path(path).expanduser()
    if path.is_file():
        targets = [path]
    elif path.is_dir():
        targets = sorted(
            item for item in path.rglob("*")
            if item.is_file() and item.suffix.lower() in config.SUPPORTED_EXTENSIONS
        )
    else:
        raise FileNotFoundError(path)

    results = []
    for target in targets:
        try:
            _, message = ingest_file(target, vectorstore)
        except Exception as exc:
            message = f"Failed {target.name}: {exc}"
        results.append(message)
    return results


def list_documents(vectorstore=None) -> list[dict]:
    vectorstore = vectorstore or get_vectorstore()
    data = vectorstore.get(include=["metadatas"])
    grouped = {}

    for metadata in data.get("metadatas", []):
        if not metadata:
            continue
        name = metadata.get("source", "Unknown")
        entry = grouped.setdefault(name, {"name": name, "chunks": 0})
        entry["chunks"] += 1

    return sorted(grouped.values(), key=lambda item: item["name"].lower())


def delete_document(filename: str, vectorstore=None) -> int:
    vectorstore = vectorstore or get_vectorstore()
    matches = vectorstore.get(
        where={"source": filename},
        include=["metadatas"],
    )
    ids = matches.get("ids", [])
    if ids:
        vectorstore.delete(ids=ids)
    return len(ids)
