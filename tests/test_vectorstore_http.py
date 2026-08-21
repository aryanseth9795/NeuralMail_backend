"""Does ChromaDB behave the same over HTTP as it does embedded?

`shared/vectorstore.py` has always opened the store in-process with
`PersistentClient`. Deployment turns Chroma into its own container and the
backend into an `HttpClient`, and two things about that were genuinely unknown
before this file existed:

* **Does a local embedding function still compute client-side?** Chroma stores
  an embedding function's config in collection metadata. If a 1.x *server*
  tries to rebuild the function from that config it cannot — neither
  `StubEmbeddingFunction` nor `GoogleGenerativeAiEmbeddingFunction` is
  registered there — and the whole RAG path breaks the first time a resume is
  uploaded.
* **Does the delete-then-recreate full refresh in `ingest_profile` survive the
  HTTP boundary?** Embedded, "the collection" is a local object. Over HTTP it
  is a proxy to a remote one, and the handle memoised in `_collections` after
  a `delete_collection` is stale in a different way.

Neither question can be answered by reading the source, and production is the
wrong place to find out.

Skipped unless `CHROMA_TEST_HOST` names a running server, so the default suite
still needs no container::

    docker run -d --rm -p 8010:8000 --name chroma-test chromadb/chroma:1.5.6
    CHROMA_TEST_HOST=localhost CHROMA_TEST_PORT=8010 pytest tests/test_vectorstore_http.py -v
    docker rm -f chroma-test

The image tag must match the pinned `chromadb` client in requirements.txt —
client and server versions have to agree.

Gemini is never called: `_get_embedding_function` is replaced with the same
deterministic local stub tests/test_vectorstore_isolation.py uses. That is not
a compromise, it is the point — a stub embedder is *exactly* the kind Chroma
cannot rebuild server-side, so if client-side embedding is broken over HTTP
these tests are what fails.
"""

import os
import uuid

import pytest

from shared import vectorstore
from tests.test_vectorstore_isolation import StubEmbeddingFunction

CHROMA_TEST_HOST = os.environ.get("CHROMA_TEST_HOST", "")
CHROMA_TEST_PORT = int(os.environ.get("CHROMA_TEST_PORT", "8010"))

pytestmark = pytest.mark.skipif(
    not CHROMA_TEST_HOST,
    reason="needs a running ChromaDB server; set CHROMA_TEST_HOST (see module docstring)",
)


class _HttpSettings:
    """Only the fields `shared/vectorstore.py` reads from settings."""

    def __init__(self, host: str, port: int, persist_dir: str):
        self.chroma_host = host
        self.chroma_port = port
        self.chroma_persist_dir = persist_dir


def _user() -> str:
    """A fresh 24-char hex id, the shape `validate_user_id` demands.

    Fresh per test because the server under test is persistent and shared
    between them — reusing an id would let one test read another's leftovers.
    """
    return uuid.uuid4().hex[:24]


@pytest.fixture
def chroma_dir(tmp_path):
    """Where a *local* store would land if the HTTP branch were not taken."""
    return tmp_path / "chroma-should-never-exist"


@pytest.fixture
def store(chroma_dir, monkeypatch):
    """`shared.vectorstore`, pointed at the live server and a stub embedder."""
    monkeypatch.setattr(
        vectorstore,
        "get_shared_settings",
        lambda: _HttpSettings(CHROMA_TEST_HOST, CHROMA_TEST_PORT, str(chroma_dir)),
    )
    monkeypatch.setattr(vectorstore, "_get_embedding_function", StubEmbeddingFunction)
    monkeypatch.setattr(vectorstore, "_client", None)
    monkeypatch.setattr(vectorstore, "_collections", {})
    return vectorstore


@pytest.fixture
def cleanup(store):
    """Delete every collection these tests create, on a server that keeps them."""
    created = []
    yield created
    client = store._get_client()
    for name in created:
        try:
            client.delete_collection(name=name)
        except Exception:  # already gone, or never created
            pass


def _track(cleanup, user_id):
    """Register both of a user's collections for teardown, and return the id."""
    cleanup.append(f"{vectorstore.PROFILE_COLLECTION_PREFIX}_{user_id}")
    cleanup.append(f"{vectorstore.JOBS_COLLECTION_PREFIX}_{user_id}")
    return user_id


ALICE_CHUNKS = [
    {"text": "Alice: staff python engineer, distributed systems", "metadata": {"source": "alice_resume.pdf"}},
    {"text": "Alice: led the migration of the billing pipeline", "metadata": {"source": "alice_resume.pdf"}},
    {"text": "Alice: postgres, kafka, terraform", "metadata": {"source": "alice_resume.pdf"}},
]

ALICE_JOB = {
    "company_name": "Acme",
    "role": "Backend Engineer",
    "description": "Own the billing pipeline. Python, Kafka, Postgres.",
    "hr_email": "hr@acme.example",
}


def test_no_local_store_is_opened(store, chroma_dir, cleanup):
    """The load-bearing assertion: `_get_client()` took the HTTP branch.

    If it silently fell back to `PersistentClient` every other test in this
    file would pass anyway, against a local directory, proving nothing.
    """
    user_id = _track(cleanup, _user())
    store.get_profile_status(user_id=user_id)

    assert not chroma_dir.exists(), (
        "a local ChromaDB directory appeared: _get_client() fell back to "
        "PersistentClient instead of taking the chroma_host branch"
    )


def test_ingest_then_query_round_trips_over_http(store, cleanup):
    """Client-side embedding works against a server. Question one."""
    user_id = _track(cleanup, _user())

    assert store.ingest_profile(ALICE_CHUNKS, user_id=user_id) == 3

    results = store.query_profile("kafka and postgres experience", k=2, user_id=user_id)
    assert len(results) == 2
    assert any("postgres" in chunk for chunk in results)


def test_ingest_twice_replaces_rather_than_appends(store, cleanup):
    """The delete-then-recreate full refresh survives the HTTP boundary.

    Question two. Three chunks in, one chunk in, one chunk total — not four.
    A stale memoised handle in `_collections` would show up here as either an
    exception or a count of 4.
    """
    user_id = _track(cleanup, _user())

    store.ingest_profile(ALICE_CHUNKS, user_id=user_id)
    store.ingest_profile(
        [{"text": "Alice: now a rust engineer", "metadata": {"source": "v2.pdf"}}],
        user_id=user_id,
    )

    status = store.get_profile_status(user_id=user_id)
    assert status == {"status": "ready", "chunks": 1, "sources": ["v2.pdf"]}


def test_check_duplicate_finds_the_callers_own_application(store, cleanup):
    """Distance arithmetic is identical over HTTP.

    `check_duplicate` computes `1 - distance / 2` and compares against a
    threshold, so a server that returned squared or unnormalised distances
    would silently stop detecting duplicates rather than error.
    """
    user_id = _track(cleanup, _user())
    job_text = "{} {} {}".format(
        ALICE_JOB["company_name"], ALICE_JOB["role"], ALICE_JOB["description"]
    )

    assert store.check_duplicate(job_text, user_id=user_id) is None

    store.log_application(ALICE_JOB, "draft-1", user_id=user_id)

    match = store.check_duplicate(job_text, user_id=user_id)
    assert match is not None
    assert match["metadata"]["company"] == "Acme"
    assert match["similarity_score"] >= 0.93


def test_two_users_get_separate_collections_over_http(store, cleanup):
    """Per-user isolation (Task 1.5d) is a property of the collection *name*,
    so it should be transport-independent. Asserted rather than assumed — this
    is the invariant the whole multi-tenant deploy rests on."""
    alice = _track(cleanup, _user())
    bob = _track(cleanup, _user())

    store.ingest_profile(ALICE_CHUNKS, user_id=alice)
    store.ingest_profile(
        [{"text": "Bob: junior frontend developer, react", "metadata": {"source": "bob.pdf"}}],
        user_id=bob,
    )

    assert store.get_profile_status(user_id=alice)["chunks"] == 3
    assert store.get_profile_status(user_id=bob)["chunks"] == 1

    for chunk in store.query_profile("engineer", k=3, user_id=bob):
        assert "Alice" not in chunk
