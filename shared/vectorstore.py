"""Shared ChromaDB vector store service — profile RAG + job deduplication.

**Per-user collections (Task 1.5d).** Collection names carry their owner:
`user_profile_{user_id}` and `applied_jobs_{user_id}`. Every public function
below takes a required keyword-only `user_id`, which comes from the
authenticated token and nowhere else.

Before this change there were two collections, `user_profile` and
`applied_jobs`, shared by every user of the process and held in module
globals. That was three problems, one of them destructive:

* **`ingest_profile` destroyed everyone's profile.** It does a deliberate full
  refresh — delete the collection and recreate it — and the collection it
  deleted was the *shared* one. With one user that is a refresh. With two,
  user B uploading a résumé permanently erased user A's profile chunks,
  silently, with no error, and the next cover letter A generated was written
  against no profile at all. It activated exactly when multi-tenancy started
  working.
* **`query_profile` leaked.** One user's résumé could be retrieved as LLM
  context for another user's cover letter or Google Form answer.
* **`check_duplicate` was a cross-tenant oracle** — it answered "somebody, not
  necessarily you, already applied to this job", and suppressed the caller's
  application on the strength of it.

**Embedded or server (deployment, 2026-08-21).** `_get_client()` opens either
an in-process `PersistentClient` over `chroma_persist_dir` or an `HttpClient`
against a ChromaDB *server*, decided by whether `chroma_host` is set. That one
branch is the whole difference; everything below is transport-independent and
tests/test_vectorstore_http.py exists to prove that rather than assume it.
Embedded remains the default, so local development and this repo's test suite
need no container.

This supersedes what an earlier version of this docstring promised. Phase 1.4
was going to replace this module wholesale with an async Motor/Atlas Vector
Search implementation; that task is **cancelled**, not deferred —
Chroma-as-a-service is the destination, and no Atlas cluster will be created.
The full-refresh semantics of `ingest_profile` are still preserved exactly as
they were (see the comment there).

Chunks written before Task 1.5d stay in the old, unowned `user_profile` /
`applied_jobs` collections, orphaned and unreachable. That is expected, and
production starts from an empty store regardless.
"""

from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import chromadb
from chromadb.api import ClientAPI
from chromadb.utils.embedding_functions import GoogleGenerativeAiEmbeddingFunction

from shared.config import get_shared_settings
from shared.storage import validate_user_id

# Collection name prefixes. The full name is `{prefix}_{user_id}`; with a
# 24-char hex id that is well inside ChromaDB's naming rules.
PROFILE_COLLECTION_PREFIX = "user_profile"
JOBS_COLLECTION_PREFIX = "applied_jobs"

# Module-level client, opened on first use. The client is genuinely
# process-wide — it is the connection to the store, not a view of one user's
# data — so caching it here is fine and is all `_init()` ever usefully did.
#
# `ClientAPI` rather than a concrete class: `chromadb.PersistentClient` and
# `chromadb.HttpClient` are factory *functions*, and this is what both return.
_client: Optional[ClientAPI] = None

# Resolved collection handles, keyed by *full collection name*. This replaces
# the `_profile_collection` / `_jobs_collection` module globals, which were
# the actual mechanism of the bug above: whoever initialised the module first
# decided which collection every later caller read from, forever. Keying by
# name means a handle can only ever be handed back to the user it was
# resolved for.
_collections: Dict[str, Any] = {}


def _get_embedding_function():
    settings = get_shared_settings()
    model_name = settings.gemini_embedding_model
    if not model_name.startswith("models/"):
        model_name = f"models/{model_name}"
    return GoogleGenerativeAiEmbeddingFunction(
        api_key=settings.gemini_api_key,
        model_name=model_name,
    )


def _get_client() -> ClientAPI:
    """The ChromaDB client, opened once per process.

    Embedded or server, decided by `chroma_host`. This branch is the entire
    difference between running Chroma as a file inside this process and
    running it as its own container: per-user collection names, the deliberate
    full refresh in `ingest_profile`, `query_profile` and `check_duplicate`
    are all identical either way, and tests/test_vectorstore_http.py is what
    proves that claim rather than assuming it.

    Embedded stays the default so local development and the test suite need
    nothing running.
    """
    global _client

    if _client is None:
        settings = get_shared_settings()
        if settings.chroma_host:
            _client = chromadb.HttpClient(
                host=settings.chroma_host,
                port=settings.chroma_port,
            )
        else:
            _client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
    return _client


def _collection_name(prefix: str, user_id: str) -> str:
    """`{prefix}_{user_id}`, with the id checked before it becomes a name.

    `validate_user_id` is shared with `shared/storage.py` — a user id names a
    directory there and a collection here, and both need the same thing from
    it: that it is the 24-char hex ObjectId the token carried, and so cannot
    be crafted to name a namespace belonging to somebody else.
    """
    return f"{prefix}_{validate_user_id(user_id)}"


def _get_collection(prefix: str, user_id: str):
    """Resolve (and memoise) one user's collection, by name, at call time."""
    name = _collection_name(prefix, user_id)

    collection = _collections.get(name)
    if collection is None:
        collection = _get_client().get_or_create_collection(
            name=name,
            embedding_function=_get_embedding_function(),
            metadata={"hnsw:space": "cosine"},
        )
        _collections[name] = collection
    return collection


def ingest_profile(chunks: List[dict], *, user_id: str) -> int:
    """Embed and store one user's profile document chunks.

    Args:
        chunks: List of {"text": ..., "metadata": {...}}
        user_id: The authenticated caller. Only this user's collection is
            touched — before Task 1.5d this wiped the shared collection and
            with it every other user's profile.

    Returns:
        Number of chunks ingested
    """
    if not chunks:
        return 0

    # FULL REFRESH: Delete and re-create the entire collection to force
    # ChromaDB to rebuild its in-memory HNSW index from scratch.
    # A simple delete-by-ids + add can leave stale embeddings in the
    # cached index, causing query_profile to return old resume data.
    #
    # Unchanged from before Task 1.5d except in *which* collection is
    # refreshed: this user's, named after them, rather than the one shared by
    # everyone. Resolving it first (get-or-create) both keeps the pre-1.5d
    # ordering — `_init()` created the collection, then the delete removed it
    # — and means the delete always has a target on a user's very first
    # upload, where the collection does not exist yet and ChromaDB would
    # otherwise raise NotFoundError.
    _get_collection(PROFILE_COLLECTION_PREFIX, user_id)

    name = _collection_name(PROFILE_COLLECTION_PREFIX, user_id)
    client = _get_client()
    client.delete_collection(name=name)
    # Drop the memoised handle before recreating: it points at a collection
    # that no longer exists.
    _collections.pop(name, None)

    collection = client.create_collection(
        name=name,
        embedding_function=_get_embedding_function(),
        metadata={"hnsw:space": "cosine"},
    )
    _collections[name] = collection

    ids = [f"profile_{i}" for i in range(len(chunks))]
    documents = [c["text"] for c in chunks]
    metadatas = [c["metadata"] for c in chunks]

    collection.add(ids=ids, documents=documents, metadatas=metadatas)
    return len(chunks)


def query_profile(query_text: str, k: int = 5, *, user_id: str) -> List[str]:
    """Retrieve the caller's most relevant profile chunks for a query.

    Returns: List of text chunks
    """
    collection = _get_collection(PROFILE_COLLECTION_PREFIX, user_id)

    count = collection.count()
    if count == 0:
        return []

    results = collection.query(
        query_texts=[query_text],
        n_results=min(k, count),
    )
    return results["documents"][0] if results["documents"] else []


def check_duplicate(
    job_text: str, days: int = 20, threshold: float = 0.93, *, user_id: str
) -> Optional[dict]:
    """Check if *this caller* applied to a similar job within the given window.

    Returns: None if no duplicate, or {"matched_job": ..., "applied_on": ..., ...}
    """
    collection = _get_collection(JOBS_COLLECTION_PREFIX, user_id)

    if collection.count() == 0:
        return None

    results = collection.query(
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


def log_application(job_info: dict, draft_id: str, *, user_id: str) -> None:
    """Store a job application in the caller's applied_jobs collection for dedup."""
    collection = _get_collection(JOBS_COLLECTION_PREFIX, user_id)

    job_text = (
        f"{job_info.get('company_name', '')} "
        f"{job_info.get('role', '')} "
        f"{job_info.get('description', '')}"
    )

    collection.add(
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


def get_profile_status(*, user_id: str) -> dict:
    """Return the caller's profile status: chunk count and sources."""
    collection = _get_collection(PROFILE_COLLECTION_PREFIX, user_id)

    count = collection.count()
    if count == 0:
        return {"status": "empty", "chunks": 0, "sources": []}
    result = collection.get(include=["metadatas"])
    sources = list({m.get("source", "unknown") for m in result["metadatas"]})
    return {"status": "ready", "chunks": count, "sources": sources}
