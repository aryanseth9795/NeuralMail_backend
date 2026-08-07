"""Shared ChromaDB vector store service — profile RAG + job deduplication."""

from datetime import datetime, timedelta
from typing import List, Optional

import chromadb
from chromadb.utils.embedding_functions import GoogleGenerativeAiEmbeddingFunction

from shared.config import get_shared_settings

# Module-level client (initialized on first use)
_client: Optional[chromadb.PersistentClient] = None
_profile_collection = None
_jobs_collection = None


def _get_embedding_function():
    settings = get_shared_settings()
    model_name = settings.gemini_embedding_model
    if not model_name.startswith("models/"):
        model_name = f"models/{model_name}"
    return GoogleGenerativeAiEmbeddingFunction(
        api_key=settings.gemini_api_key,
        model_name=model_name,
    )


def _init():
    """Initialize ChromaDB client and collections."""
    global _client, _profile_collection, _jobs_collection

    if _client is not None:
        return

    settings = get_shared_settings()
    _client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
    ef = _get_embedding_function()

    _profile_collection = _client.get_or_create_collection(
        name="user_profile",
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )

    _jobs_collection = _client.get_or_create_collection(
        name="applied_jobs",
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )


def ingest_profile(chunks: List[dict]) -> int:
    """Embed and store profile document chunks.

    Args:
        chunks: List of {"text": ..., "metadata": {...}}

    Returns:
        Number of chunks ingested
    """
    global _profile_collection
    _init()

    if not chunks:
        return 0

    # FULL REFRESH: Delete and re-create the entire collection to force
    # ChromaDB to rebuild its in-memory HNSW index from scratch.
    # A simple delete-by-ids + add can leave stale embeddings in the
    # cached index, causing query_profile to return old resume data.
    ef = _get_embedding_function()
    _client.delete_collection(name="user_profile")
    _profile_collection = _client.create_collection(
        name="user_profile",
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )

    ids = [f"profile_{i}" for i in range(len(chunks))]
    documents = [c["text"] for c in chunks]
    metadatas = [c["metadata"] for c in chunks]

    _profile_collection.add(ids=ids, documents=documents, metadatas=metadatas)
    return len(chunks)


def query_profile(query_text: str, k: int = 5) -> List[str]:
    """Retrieve most relevant profile chunks for a query.

    Returns: List of text chunks
    """
    _init()

    if _profile_collection.count() == 0:
        return []

    results = _profile_collection.query(
        query_texts=[query_text],
        n_results=min(k, _profile_collection.count()),
    )
    return results["documents"][0] if results["documents"] else []


def check_duplicate(job_text: str, days: int = 20, threshold: float = 0.93) -> Optional[dict]:
    """Check if a similar job was applied to within the given window.

    Returns: None if no duplicate, or {"matched_job": ..., "applied_on": ..., ...}
    """
    _init()

    if _jobs_collection.count() == 0:
        return None

    results = _jobs_collection.query(
        query_texts=[job_text],
        n_results=1,
        include=["documents", "metadatas", "distances"],
    )

    if not results["ids"][0]:
        return None

    distance = results["distances"][0][0]
    similarity = 1 - (distance / 2)

    if similarity < threshold:
        return None

    metadata = results["metadatas"][0][0]
    applied_on = metadata.get("applied_on", "")

    if applied_on:
        try:
            applied_date = datetime.fromisoformat(applied_on)
            cutoff = datetime.utcnow() - timedelta(days=days)
            if applied_date < cutoff:
                return None
        except ValueError:
            pass

    return {
        "matched_job": results["documents"][0][0][:200],
        "applied_on": applied_on,
        "metadata": metadata,
        "similarity_score": round(similarity, 3),
    }


def log_application(job_info: dict, draft_id: str) -> None:
    """Store a job application in the applied_jobs collection for dedup."""
    _init()

    job_text = (
        f"{job_info.get('company_name', '')} "
        f"{job_info.get('role', '')} "
        f"{job_info.get('description', '')}"
    )

    _jobs_collection.add(
        ids=[draft_id],
        documents=[job_text],
        metadatas=[
            {
                "company": job_info.get("company_name", ""),
                "role": job_info.get("role", ""),
                "hr_email": job_info.get("hr_email", ""),
                "applied_on": datetime.utcnow().isoformat(),
            }
        ],
    )


def get_profile_status() -> dict:
    """Return current profile status: chunk count and sources."""
    _init()
    count = _profile_collection.count()
    if count == 0:
        return {"status": "empty", "chunks": 0, "sources": []}
    result = _profile_collection.get(include=["metadatas"])
    sources = list({m.get("source", "unknown") for m in result["metadatas"]})
    return {"status": "ready", "chunks": count, "sources": sources}
