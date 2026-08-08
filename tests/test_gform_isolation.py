"""Two-user isolation for the gform module, driven through the real HTTP
routes.

Companion to tests/test_jobs_isolation.py, same shape and same reasoning: the
real `modules.auth.deps.get_current_user`, the real `modules.auth.store`
lookups, and the real query construction in `shared/mongodb.py` are all
exercised. Only the Motor database is replaced (tests/fake_mongo.py, which
*evaluates* filters rather than merely recording them) — that is what makes
this file bite: delete `"user_id": user_id` from list_form_sessions'
query in shared/mongodb.py and these assertions fail, because the fake will
then hand Alice back Bob's session too. The task report records the
deliberate-break run.

Companion to tests/test_mongodb_scoping.py: that file proves the query is
*shaped* correctly, this one proves the shape has the effect it is supposed
to have, from the outside, over HTTP.

No MongoDB, no network. TestClient is constructed without `with`, so
main.py's lifespan (which would call ensure_indexes against a real Mongo)
never runs — the same arrangement tests/test_auth_router.py documents.
"""

import asyncio

import pytest
from fastapi.testclient import TestClient

import main
from modules.auth import service
from modules.auth import store as auth_store
from shared import mongodb
from tests.fake_mongo import install_fake_db

HISTORY_URL = "/api/gform/fill-form/history"
FILL_URL = "/api/gform/fill-form"


@pytest.fixture
def db(monkeypatch):
    # modules/auth/store.py does `from shared.mongodb import get_db`, which
    # binds the function object into that module at import time — patching
    # shared.mongodb.get_db alone would leave the user lookups talking to a
    # real Motor client. Both namespaces have to be redirected.
    return install_fake_db(monkeypatch, auth_store)


@pytest.fixture
def client(db):
    return TestClient(main.app)  # no `with`: lifespan (Mongo) never runs


class User:
    """A registered user plus the Authorization header for its access token."""

    def __init__(self, user_id: str, token: str):
        self.id = user_id
        self.headers = {"Authorization": f"Bearer {token}"}


def _make_user(email: str) -> User:
    # Straight through the real store (so get_current_user's own lookup is
    # exercised) rather than through POST /api/auth/register, which would pay
    # bcrypt for a property test_auth_router.py already covers.
    user = asyncio.run(auth_store.create_user(email, b"$2b$12$not-a-real-hash"))
    user_id = str(user["_id"])
    return User(user_id, service.create_access_token(user_id))


def _seed_session(user: User, preview_id: str, **fields) -> str:
    """Insert one form session through the real writer, so the row is
    stamped exactly the way production stamps it."""
    record = {
        "form_url": "https://forms.example.com/apply",
        "form_title": "Job Application",
        "company": "Acme",
        "role": "Engineer",
        "questions_count": 0,
        "questions": [],
        "answers": [],
        "status": "filled",
    }
    record.update(fields)
    asyncio.run(mongodb.save_form_session(preview_id, record, user_id=user.id))
    return preview_id


@pytest.fixture
def users(db):
    alice = _make_user("alice@example.com")
    bob = _make_user("bob@example.com")
    return alice, bob


# ── The history endpoint ──


def test_history_returns_only_the_callers_sessions(client, users):
    alice, bob = users
    _seed_session(alice, "alice-session-1", company="AliceCo")
    _seed_session(alice, "alice-session-2", company="AliceCo Two")
    _seed_session(bob, "bob-session-1", company="BobCo")

    alice_body = client.get(HISTORY_URL, headers=alice.headers).json()
    bob_body = client.get(HISTORY_URL, headers=bob.headers).json()

    assert alice_body["total"] == 2
    assert {s["company"] for s in alice_body["sessions"]} == {"AliceCo", "AliceCo Two"}
    assert bob_body["total"] == 1
    assert {s["company"] for s in bob_body["sessions"]} == {"BobCo"}


def test_history_response_shape_is_unchanged(client, users):
    """Task 1.6 builds a frontend against these contracts: auth is the only
    thing this task was allowed to change about them.

    Includes the per-session keys, not just the envelope: rows now carry a
    stored `user_id`, and returning raw documents would have leaked that
    storage detail into the payload as a new field.
    """
    alice, _ = users
    _seed_session(alice, "alice-session-1")

    body = client.get(HISTORY_URL, headers=alice.headers).json()

    assert set(body) == {"total", "sessions"}
    assert "user_id" not in body["sessions"][0]
    assert body["sessions"][0]["preview_id"] == "alice-session-1"
    assert body["sessions"][0]["company"] == "Acme"


def test_a_client_supplied_user_id_cannot_widen_the_scope(client, users):
    """`user_id` comes from the token and nowhere else: naming someone else's
    in the query string must change nothing. Query string only — this is a
    GET, so there is no body to test."""
    alice, bob = users
    _seed_session(bob, "bob-session-1", company="BobCo")
    _seed_session(alice, "alice-session-1", company="AliceCo")

    by_query = client.get(f"{HISTORY_URL}?user_id={bob.id}", headers=alice.headers).json()

    assert by_query["total"] == 1
    assert by_query["sessions"][0]["company"] == "AliceCo"


def test_owner_can_still_read_their_own_history(client, users):
    """The control. Without this, the isolation assertions above would also
    pass if scoping had simply broken the endpoint for everyone."""
    alice, _ = users
    _seed_session(alice, "alice-session-1", company="AliceCo")

    response = client.get(HISTORY_URL, headers=alice.headers)

    assert response.status_code == 200
    assert response.json()["total"] == 1


# ── Auth is actually required ──


def test_history_requires_a_token(client, users):
    anonymous = client.get(HISTORY_URL)
    garbage = client.get(HISTORY_URL, headers={"Authorization": "Bearer not-a-jwt"})

    assert anonymous.status_code == 401, f"GET {HISTORY_URL} is reachable without a token"
    assert garbage.status_code == 401


def test_fill_form_requires_a_token(client, users):
    payload = {"questions": []}

    anonymous = client.post(FILL_URL, json=payload)
    garbage = client.post(FILL_URL, json=payload, headers={"Authorization": "Bearer not-a-jwt"})

    assert anonymous.status_code == 401, f"POST {FILL_URL} is reachable without a token"
    assert garbage.status_code == 401
