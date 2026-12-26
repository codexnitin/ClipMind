"""Chroma vector store management with isolated per-video collections and timestamps."""

import os
import threading

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from core.errors import ValidationError
from core.logging_config import get_logger
from core.timestamps import chunk_segments

logger = get_logger("vector_store")

DEFAULT_COLLECTION = "video_transcript"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

_embeddings_cache = None
_embeddings_lock = threading.Lock()


def get_chroma_dir() -> str:
    return os.getenv("CHROMA_DIR", "vector_db")


def get_embeddings() -> HuggingFaceEmbeddings:
    """Return a cached local HuggingFaceEmbeddings instance (saves RAM on cloud hosts)."""
    global _embeddings_cache
    with _embeddings_lock:
        if _embeddings_cache is None:
            _embeddings_cache = HuggingFaceEmbeddings(
                model_name=EMBEDDING_MODEL,
                model_kwargs={"device": "cpu"},
            )
    return _embeddings_cache


def _get_client(persist_directory: str | None = None):
    path = persist_directory or get_chroma_dir()
    os.makedirs(path, exist_ok=True)
    return chromadb.PersistentClient(path=path)


def collection_exists(
    collection_name: str,
    persist_directory: str | None = None,
) -> bool:
    """Return True if the named Chroma collection exists on disk."""
    client = _get_client(persist_directory)
    existing = {col.name for col in client.list_collections()}
    return collection_name in existing


def delete_collection(
    collection_name: str,
    persist_directory: str | None = None,
) -> bool:
    """Drop a Chroma collection without loading the embedding model."""
    client = _get_client(persist_directory)
    try:
        client.delete_collection(name=collection_name)
        logger.info("Deleted Chroma collection '%s'", collection_name)
        return True
    except Exception as exc:
        logger.warning(
            "Could not delete Chroma collection '%s' (may already be missing): %s",
            collection_name,
            exc,
        )
        return False


def _build_documents(transcript: str, segments: list[dict] | None = None) -> list[Document]:
    """Build Chroma Documents, preserving segment start/end timestamps when available."""
    if segments:
        grouped = chunk_segments(segments, max_chars=500, overlap_segments=1)
        if grouped:
            return [
                Document(
                    page_content=item["text"],
                    metadata={
                        "chunk_index": item["chunk_index"],
                        "start_seconds": item["start"],
                        "end_seconds": item["end"],
                    },
                )
                for item in grouped
            ]

    cleaned = (transcript or "").strip()
    if not cleaned:
        raise ValidationError("Transcript is empty — cannot build vector store.")

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_text(cleaned)
    if not chunks:
        raise ValidationError("No text chunks could be created from the transcript.")

    return [
        Document(page_content=chunk, metadata={"chunk_index": index})
        for index, chunk in enumerate(chunks)
    ]


def build_vector_store(
    transcript: str,
    collection_name: str = DEFAULT_COLLECTION,
    segments: list[dict] | None = None,
    persist_directory: str | None = None,
) -> Chroma:
    """Chunk a transcript (with optional timestamps) and index it into its own Chroma collection."""
    docs = _build_documents(transcript, segments=segments)

    chroma_dir = persist_directory or get_chroma_dir()
    os.makedirs(chroma_dir, exist_ok=True)

    logger.info("Indexing %d chunk(s) into Chroma collection '%s'", len(docs), collection_name)
    embeddings = get_embeddings()
    vector_store = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=chroma_dir,
    )
    # If rebuilding the exact same collection name, replace its vectors cleanly.
    existing = vector_store.get()
    if existing.get("ids"):
        vector_store.delete(ids=existing["ids"])

    vector_store.add_documents(docs)
    return vector_store


def load_vector_store(
    collection_name: str = DEFAULT_COLLECTION,
    persist_directory: str | None = None,
) -> Chroma:
    """Reopen an existing local Chroma collection."""
    chroma_dir = persist_directory or get_chroma_dir()
    return Chroma(
        collection_name=collection_name,
        embedding_function=get_embeddings(),
        persist_directory=chroma_dir,
    )


def get_retriever(vector_store: Chroma, k: int = 4):
    """Return a top-k similarity retriever for a Chroma vector store."""
    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )
