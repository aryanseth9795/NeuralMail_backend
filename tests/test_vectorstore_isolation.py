"""The bug Task 1.5d's second half exists for: `ingest_profile` used to delete
the *shared* `user_profile` collection on every upload.

With one user that is a deliberate full refresh — the comment in
`shared/vectorstore.py` explains why delete-and-recreate rather than
delete-by-ids (ChromaDB's cached HNSW index keeps stale embeddings otherwise).
With two users it means the second person to upload a résumé permanently
destroys the first person's profile chunks. No exception, no warning, no way
back: the collection is gone and the next cover letter the victim generates is
written against an empty profile.

`test_ingesting_for_one_user_does_not_destroy_anothers_chunks` is the
load-bearing test here. It was verified to genuinely fail against the old
behaviour by temporarily reverting the collection names to the shared ones —
Alice's three chunks went to zero the instant Bob uploaded. The task report
records that run.

The other tests cover the two read-side leaks the same module globals caused:
`query_profile` handing one user's résumé to another user's LLM prompt, and
`check_duplicate` answering "somebody already applied to this job" across
tenants — an oracle that also *suppressed* the caller's own application on the
strength of a stranger's.

No network and no real data. ChromaDB runs against `tmp_path` and the Gemini
embedding function is replaced with a deterministic local stub, both installed
by monkeypatching module attributes of `shared.vectorstore` — the same
technique tests/test_auth_router.py established. tests/conftest.py's
`real_data_directories_stay_untouched` fixture independently asserts that
./chroma_data is byte-identical after every test in the suite, so a fixture
that stopped working would fail rather than eat the developer's embeddings.
"""

import hashlib
import inspect
import math
import re

import pytest
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from fastapi.testclient import TestClient

from modules.mail.graph import nodes
from shared import vectorstore

ALICE = "6a76db085601ae5c18e7143d"
BOB = "6a76db085601ae5c18e7143e"

ALICE_CHUNKS = [
    {"text": "Alice: staff python engineer, distributed systems", "metadata": {"source": "alice_resume.pdf"}},
    {"text": "Alice: led the migration of the billing pipeline", "metadata": {"source": "alice_resume.pdf"}},
    {"text": "Alice: postgres, kafka, terraform", "metadata": {"source": "alice_resume.pdf"}},
]

BOB_CHUNKS = [
    {"text": "Bob: junior frontend developer, react and typescript", "metadata": {"source": "bob_resume.pdf"}},
]

ALICE_JOB = {
    "company_name": "Acme",
    "role": "Backend Engineer",
    "description": "Own the billing pipeline. Python, Kafka, Postgres.",
    "hr_email": "hr@acme.example",
}


_EMBEDDING_DIMENSIONS = 64
_TOKEN = re.compile(r"[a-z0-9]+")


class StubEmbeddingFunction(EmbeddingFunction[Documents]):
    """A hashed bag-of-words embedder, standing in for Gemini.

    Deterministic, offline, and — the part that matters for `check_duplicate`
    — actually similarity-preserving: identical text embeds identically
    (cosine distance 0), unrelated text lands on different hash buckets. So
    the duplicate-detection tests below exercise the real threshold arithmetic
    in `check_duplicate` rather than asserting against a mock.
    """

    def __init__(self) -> None:
        pass

    def __call__(self, input: Documents) -> Embeddings:
        return [self._embed(text) for text in input]

    @staticmethod
    def _embed(text: str) -> list:
        vector = [0.0] * _EMBEDDING_DIMENSIONS
        for token in _TOKEN.findall(text.lower()):
            bucket = int(hashlib.sha256(token.encode()).hexdigest(), 16) % _EMBEDDING_DIMENSIONS
            vector[bucket] += 1.0

        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            # An all-zero vector has no cosine distance to anything; give
            # empty/tokenless documents a home rather than a NaN.
            vector[0] = 1.0
            return vector
        return [value / norm for value in vector]

    @staticmethod
    def name() -> str:
        return "jobberai-test-stub"

    def get_config(self) -> dict:
        return {}

    @staticmethod
    def build_from_config(config: dict) -> "StubEmbeddingFunction":
        return StubEmbeddingFunction()


class _Settings:
    """Only the fields `shared/vectorstore.py` reads from settings.

    `chroma_host` is empty on purpose and is load-bearing: it is what keeps
    this suite on the embedded `PersistentClient` and off the network.
    tests/test_vectorstore_http.py is the file that sets it.
    """

    chroma_host = ""
    chroma_port = 8000

    def __init__(self, chroma_persist_dir: str):
        self.chroma_persist_dir = chroma_persist_dir


@pytest.fixture
def chroma_dir(tmp_path):
    return tmp_path / "chroma"


@pytest.fixture
def store(chroma_dir, monkeypatch):
    """`shared.vectorstore`, pointed at a throwaway ChromaDB and a stub embedder.

    Both module globals it caches (`_client`, `_collections`) are reset here
    and restored by monkeypatch afterwards, so one test cannot leak a client —
    or a collection handle — into the next.
    """
    monkeypatch.setattr(vectorstore, "get_shared_settings", lambda: _Settings(str(chroma_dir)))
    monkeypatch.setattr(vectorstore, "_get_embedding_function", StubEmbeddingFunction)
    monkeypatch.setattr(vectorstore, "_client", None)
    monkeypatch.setattr(vectorstore, "_collections", {})
    return vectorstore


def test_the_default_chroma_directory_is_disposable():
    """Prevention rather than detection, and the reason this assertion exists
    as a test rather than a comment: a future test that forgets the `store`
    fixture altogether still cannot reach ./chroma_data, because
    tests/conftest.py points the session default at a temp directory. That one
    line is easy to delete by accident; this fails when it is."""
    from pathlib import Path

    from shared.config import get_shared_settings

    default = Path(get_shared_settings().chroma_persist_dir).resolve()
    real = (Path(__file__).resolve().parent.parent / "chroma_data").resolve()

    assert default != real, "the suite's default ChromaDB directory is the real one"
    assert "jobberai-tests-chroma-" in str(default)


def test_the_fixture_really_redirects_chromadb(store, chroma_dir):
    """Guards the guard. Every other test in this file is only as isolated as
    this fixture, and a fixture that silently stopped redirecting would leave
    them all passing while rewriting the developer's own embeddings — through
    `ingest_profile`, which deletes a collection outright. Assert the temp
    directory actually filled up.

    tests/conftest.py's `real_data_directories_stay_untouched` closes the same
    hole from the other side: this proves the writes went *here*, that proves
    they did not go *there*."""
    store.ingest_profile(ALICE_CHUNKS, user_id=ALICE)

    assert chroma_dir.exists(), "ChromaDB was never pointed at tmp_path"
    assert any(chroma_dir.rglob("*.sqlite3")), "ChromaDB wrote nothing to tmp_path"


# ── The destructive bug ──


def test_ingesting_for_one_user_does_not_destroy_anothers_chunks(store):
    """The reason `shared/vectorstore.py` was unfrozen.

    Before Task 1.5d this failed on the last assertion with `chunks == 0`:
    `ingest_profile` deleted the collection named `user_profile`, which was
    everyone's.
    """
    store.ingest_profile(ALICE_CHUNKS, user_id=ALICE)
    assert store.get_profile_status(user_id=ALICE)["chunks"] == 3

    store.ingest_profile(BOB_CHUNKS, user_id=BOB)

    alice_status = store.get_profile_status(user_id=ALICE)
    assert alice_status["chunks"] == 3, "Bob's upload destroyed Alice's profile"
    assert alice_status["sources"] == ["alice_resume.pdf"]
    assert store.get_profile_status(user_id=BOB)["chunks"] == 1


def test_repeated_ingests_by_other_users_never_touch_the_first(store):
    """The single-victim version above understates it: the old code deleted
    the whole collection, so *every* upload by *anyone* reset *everyone*."""
    store.ingest_profile(ALICE_CHUNKS, user_id=ALICE)

    for i in range(5):
        other = f"6a76db085601ae5c18e714{i}0"
        store.ingest_profile([{"text": f"user {i}", "metadata": {"source": f"{i}.pdf"}}], user_id=other)

    assert store.get_profile_status(user_id=ALICE)["chunks"] == 3


def test_ingest_still_fully_refreshes_the_callers_own_collection(store):
    """The delete-and-recreate is deliberate and must survive the scoping: a
    user's second upload replaces their first outright, so `query_profile`
    cannot return chunks from a résumé they already deleted. Scoping this to
    a per-user collection must not have quietly turned it into an append."""
    store.ingest_profile(ALICE_CHUNKS, user_id=ALICE)
    assert store.get_profile_status(user_id=ALICE)["chunks"] == 3

    store.ingest_profile(
        [{"text": "Alice: new resume, now a manager", "metadata": {"source": "alice_v2.pdf"}}],
        user_id=ALICE,
    )

    status = store.get_profile_status(user_id=ALICE)
    assert status["chunks"] == 1, "the full refresh became an append"
    assert status["sources"] == ["alice_v2.pdf"]
    assert "staff python engineer" not in " ".join(
        store.query_profile("python", k=5, user_id=ALICE)
    )


def test_ingest_works_on_a_users_very_first_upload(store):
    """The scoped delete has a case the shared one never had: on a user's
    first ever upload the collection does not exist yet, and ChromaDB's
    `delete_collection` raises NotFoundError for a name it has never seen."""
    assert store.ingest_profile(BOB_CHUNKS, user_id=BOB) == 1
    assert store.get_profile_status(user_id=BOB)["chunks"] == 1


# ── The read-side leak ──


def test_query_profile_never_returns_another_users_chunks(store):
    store.ingest_profile(ALICE_CHUNKS, user_id=ALICE)
    store.ingest_profile(BOB_CHUNKS, user_id=BOB)

    alice_hits = store.query_profile("engineer", k=5, user_id=ALICE)
    bob_hits = store.query_profile("engineer", k=5, user_id=BOB)

    assert alice_hits, "the control: Alice must still find her own profile"
    assert all("Alice" in chunk for chunk in alice_hits)
    assert all("Bob" in chunk for chunk in bob_hits)


def test_a_user_with_no_profile_sees_an_empty_one(store):
    """Not merely "Bob gets fewer results": with a shared collection Bob, who
    never uploaded anything, got Alice's résumé as the context for his cover
    letter."""
    store.ingest_profile(ALICE_CHUNKS, user_id=ALICE)

    assert store.query_profile("python engineer", k=5, user_id=BOB) == []
    assert store.get_profile_status(user_id=BOB) == {"status": "empty", "chunks": 0, "sources": []}


# ── The dedup oracle ──


def test_check_duplicate_does_not_see_another_users_applications(store):
    """`check_duplicate` told the caller whether *anyone* had applied to a job,
    and suppressed their application if so — both a disclosure and a denial of
    service against a stranger."""
    store.log_application(ALICE_JOB, "draft-alice-1", user_id=ALICE)

    job_text = f"{ALICE_JOB['company_name']} {ALICE_JOB['role']} {ALICE_JOB['description']}"

    assert store.check_duplicate(job_text, user_id=BOB) is None
    # The control: Alice's own dedup still works, so isolation has not simply
    # switched duplicate detection off for everybody.
    own = store.check_duplicate(job_text, user_id=ALICE)
    assert own is not None
    assert own["metadata"]["company"] == "Acme"


def test_log_application_writes_only_to_the_callers_collection(store):
    store.log_application(ALICE_JOB, "draft-alice-1", user_id=ALICE)
    store.log_application({**ALICE_JOB, "company_name": "Globex"}, "draft-bob-1", user_id=BOB)

    alice_jobs = store._get_collection(store.JOBS_COLLECTION_PREFIX, ALICE)
    bob_jobs = store._get_collection(store.JOBS_COLLECTION_PREFIX, BOB)

    assert alice_jobs.count() == 1
    assert bob_jobs.count() == 1
    assert alice_jobs.get(include=["metadatas"])["metadatas"][0]["company"] == "Acme"
    assert bob_jobs.get(include=["metadatas"])["metadatas"][0]["company"] == "Globex"


# ── The mechanism: names, not globals ──


def test_collections_are_named_after_their_owner(store):
    store.ingest_profile(ALICE_CHUNKS, user_id=ALICE)
    store.log_application(ALICE_JOB, "draft-alice-1", user_id=ALICE)

    names = {getattr(c, "name", c) for c in store._get_client().list_collections()}

    assert names == {f"user_profile_{ALICE}", f"applied_jobs_{ALICE}"}
    # Neither of the pre-1.5d shared names is created any more, so nothing can
    # fall back onto the collection everyone used to share.
    assert "user_profile" not in names
    assert "applied_jobs" not in names


def test_the_shared_collection_globals_are_gone():
    """`_profile_collection` and `_jobs_collection` were not incidental — they
    *were* the bug. Whichever user's request happened to run `_init()` first
    fixed the collection every later caller in the process would read from.
    Resolving by name per call is what removes that, so their absence is worth
    pinning."""
    assert not hasattr(vectorstore, "_profile_collection")
    assert not hasattr(vectorstore, "_jobs_collection")
    assert not hasattr(vectorstore, "_init")


def test_cached_collection_handles_are_keyed_by_owner(store):
    """The cache replaced the globals, so it is the obvious place to
    reintroduce them by accident — one shared handle under a fixed key would
    restore the original bug with a dictionary in front of it."""
    store.query_profile("anything", user_id=ALICE)
    store.query_profile("anything", user_id=BOB)

    assert set(vectorstore._collections) == {
        f"user_profile_{ALICE}",
        f"user_profile_{BOB}",
    }


# ── The graph carries the caller to the two nodes that need it ──
#
# `DraftState` gains `user_id` alongside `gemini_api_key`, pinned at the single
# `draft_graph.ainvoke` in modules/mail/routers/apply.py. These two nodes are
# the only vector-store call sites that do not receive the id as an argument,
# which makes them the ones where it could silently go missing.


def _draft_state(**overrides) -> dict:
    state = {
        "images_b64": [],
        "job_text": None,
        "gemini_api_key": "not-a-real-key",
        "user_id": ALICE,
        "job_info": {"company_name": "Acme", "role": "Engineer", "description": "d", "requirements": "r"},
        "is_duplicate": False,
        "duplicate_details": None,
        "profile_context": None,
        "cover_email": None,
        "error": None,
        "draft_status": "processing",
    }
    state.update(overrides)
    return state


async def test_the_graph_nodes_query_the_callers_collections(monkeypatch):
    seen = []
    monkeypatch.setattr(
        vectorstore, "check_duplicate", lambda *a, user_id, **k: seen.append(("check", user_id))
    )
    monkeypatch.setattr(
        vectorstore, "query_profile", lambda *a, user_id, **k: seen.append(("query", user_id)) or []
    )

    await nodes.check_duplicate(_draft_state())
    await nodes.fetch_profile_context(_draft_state())

    assert seen == [("check", ALICE), ("query", ALICE)]


@pytest.mark.parametrize("node", ["check_duplicate", "fetch_profile_context"])
async def test_a_graph_run_without_a_user_fails_loudly(monkeypatch, node):
    """Both nodes swallow exceptions by design — one degrades to "no
    duplicate", the other to an empty profile context. Reading `user_id`
    *outside* those `except` blocks is what keeps a state that lost it from
    turning into silently-disabled deduplication and a bland cover letter
    instead of an error anyone would see."""
    monkeypatch.setattr(vectorstore, "check_duplicate", lambda *a, **k: None)
    monkeypatch.setattr(vectorstore, "query_profile", lambda *a, **k: [])

    state = _draft_state()
    del state["user_id"]

    with pytest.raises(KeyError):
        await getattr(nodes, node)(state)


def test_apply_unified_pins_the_caller_into_the_graph_state(monkeypatch, bypass_onboarding_gate):
    """The single place `DraftState["user_id"]` is populated, driven through
    the real route so the population site itself is pinned and not just the
    nodes that read it. Everything below the route is real except the graph,
    which is replaced by a recorder — a real run would reach Gemini.

    `bypass_onboarding_gate` (tests/conftest.py): /apply/unified sits behind
    the onboarding gate, which this test's user does not satisfy and which is
    not what this test is about. See tests/test_onboarding.py for the gate.
    """
    import asyncio

    import main
    from modules.auth import service
    from modules.auth import store as auth_store
    from modules.mail.routers import apply as apply_router
    from tests.fake_mongo import install_fake_db

    install_fake_db(monkeypatch, auth_store)
    user = asyncio.run(auth_store.create_user("alice@example.com", b"$2b$12$not-a-real-hash"))
    user_id = str(user["_id"])
    # Task 1.5g: drafting refuses outright for a user with no saved name, so
    # without this the route would 400 before it ever built a graph state.
    asyncio.run(auth_store.update_user_settings(user_id, {"full_name": "Alice Example"}))
    headers = {"Authorization": f"Bearer {service.create_access_token(user_id)}"}

    invoked = []

    class _Recorder:
        async def ainvoke(self, state):
            invoked.append(state)
            return {"job_info": {}, "cover_email": None, "draft_status": "error"}

    monkeypatch.setattr(apply_router, "draft_graph", _Recorder())

    response = TestClient(main.app).post(
        "/api/mail/apply/unified", data={"text": "a job posting"}, headers=headers
    )

    assert response.status_code == 200
    assert [state["user_id"] for state in invoked] == [user_id]


# ── The calling convention ──


def _public_functions() -> dict:
    """Every public function defined in shared.vectorstore itself — imported
    names (`datetime`, `validate_user_id`) are excluded by module check, so a
    sixth public function added later is discovered here automatically rather
    than needing to be remembered."""
    return {
        name: obj
        for name, obj in inspect.getmembers(vectorstore, inspect.isfunction)
        if not name.startswith("_") and obj.__module__ == vectorstore.__name__
    }


def test_the_public_surface_is_the_five_documented_functions():
    assert set(_public_functions()) == {
        "ingest_profile",
        "query_profile",
        "check_duplicate",
        "log_application",
        "get_profile_status",
    }


@pytest.mark.parametrize("name", sorted(_public_functions()))
def test_user_id_is_a_required_keyword_only_argument(name):
    """Keyword-only and required, exactly as shared/mongodb.py's functions are
    (tests/test_mongodb_scoping.py pins the same property there). Positional
    would let another argument slide into the owner slot on a reorder;
    a default would let a caller forget it and silently read collection
    `user_profile_None`."""
    parameters = inspect.signature(_public_functions()[name]).parameters
    assert "user_id" in parameters, f"{name} takes no user_id — it cannot be scoped"

    user_id = parameters["user_id"]
    assert user_id.kind is inspect.Parameter.KEYWORD_ONLY, (
        f"{name}'s user_id must be keyword-only (declare it after a bare `*`)"
    )
    assert user_id.default is inspect.Parameter.empty, (
        f"{name}'s user_id must be required — a default makes forgetting it silent"
    )


@pytest.mark.parametrize("name", sorted(_public_functions()))
def test_every_public_function_rejects_a_malformed_owner(store, name):
    """A user id becomes part of a collection *name* here, so a value that is
    not the 24-char hex the token carries must not reach ChromaDB at all."""
    arguments = {
        "ingest_profile": ([ALICE_CHUNKS],),
        "query_profile": ("engineer",),
        "check_duplicate": ("some job text",),
        "log_application": (ALICE_JOB, "draft-1"),
        "get_profile_status": (),
    }[name]

    with pytest.raises(ValueError):
        _public_functions()[name](*arguments, user_id="../user_profile")
