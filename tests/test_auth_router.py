"""Integration tests for modules.auth.router, via fastapi.testclient.TestClient.

modules.auth.store is monkeypatched with an in-memory fake, so these tests
never touch MongoDB.

Note on the app's lifespan: main.py's lifespan handler calls
store.ensure_indexes() (a real Mongo call) on startup. Starlette's
TestClient only runs lifespan startup/shutdown when used as a context
manager (`with TestClient(app) as client:`). These tests construct the
client directly — `TestClient(app)`, no `with` — so lifespan never fires and
no Mongo connection is attempted, while requests are still routed and
handled normally.
"""

from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

import main
from modules.auth import store

REGISTER_URL = "/api/auth/register"
LOGIN_URL = "/api/auth/login"
REFRESH_URL = "/api/auth/refresh"
ME_URL = "/api/auth/me"

DEFAULT_EMAIL = "user@example.com"
DEFAULT_PASSWORD = "correct-horse-battery-staple"


class FakeUserStore:
    """In-memory stand-in for modules.auth.store's Mongo-backed functions.
    Same call signatures and return shapes (plain dicts with `_id`,
    `email`, `password_hash`, `created_at`, `settings`) as the real store,
    just backed by a dict instead of a Motor collection."""

    def __init__(self):
        self._users: dict = {}
        self._next_id = 1

    async def get_user_by_email(self, email: str):
        email = email.lower()
        for user in self._users.values():
            if user["email"] == email:
                return user
        return None

    async def get_user_by_id(self, user_id: str):
        return self._users.get(user_id)

    async def create_user(self, email: str, password_hash: bytes):
        user_id = str(self._next_id)
        self._next_id += 1
        doc = {
            "_id": user_id,
            "email": email.lower(),
            "password_hash": password_hash,
            "created_at": datetime.now(timezone.utc),
            "settings": {
                "gemini_api_key": None,
                "resend_api_key": None,
                "sender_email": None,
                "reply_to_email": None,
                "llm_provider": "gemini",
            },
        }
        self._users[user_id] = doc
        return doc


@pytest.fixture
def fake_store(monkeypatch):
    """The in-memory fake, exposed on its own so a test that needs to poke
    at storage directly (e.g. simulating a user deleted out from under a
    still-valid token) can reach it without re-wiring the monkeypatches."""
    fake = FakeUserStore()
    monkeypatch.setattr(store, "get_user_by_email", fake.get_user_by_email)
    monkeypatch.setattr(store, "get_user_by_id", fake.get_user_by_id)
    monkeypatch.setattr(store, "create_user", fake.create_user)
    return fake


@pytest.fixture
def client(fake_store):
    return TestClient(main.app)  # no `with`: lifespan (Mongo) never runs


def _register(client, email=DEFAULT_EMAIL, password=DEFAULT_PASSWORD):
    return client.post(REGISTER_URL, json={"email": email, "password": password})


def _auth_header(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


# ── Happy path ──


def test_register_login_me_happy_path(client):
    r = _register(client)
    assert r.status_code == 200, r.text
    tokens = r.json()
    assert set(tokens.keys()) == {"access_token", "refresh_token", "token_type"}
    assert tokens["token_type"] == "bearer"

    r = client.post(LOGIN_URL, json={"email": DEFAULT_EMAIL, "password": DEFAULT_PASSWORD})
    assert r.status_code == 200
    login_tokens = r.json()

    r = client.get(ME_URL, headers=_auth_header(login_tokens["access_token"]))
    assert r.status_code == 200
    me = r.json()
    assert me["email"] == DEFAULT_EMAIL
    assert "id" in me and "created_at" in me


# ── Registration ──


def test_duplicate_register_returns_409(client):
    first = _register(client)
    assert first.status_code == 200

    second = _register(client)
    assert second.status_code == 409


def test_register_email_is_matched_case_insensitively(client):
    r = _register(client, email="MixedCase@Example.COM")
    assert r.status_code == 200

    r = client.post(LOGIN_URL, json={"email": "mixedcase@example.com", "password": DEFAULT_PASSWORD})
    assert r.status_code == 200

    dup = _register(client, email="mixedcase@EXAMPLE.com")
    assert dup.status_code == 409


# ── Login: no leaking which half was wrong ──


def test_login_wrong_password_401(client):
    _register(client)
    r = client.post(LOGIN_URL, json={"email": DEFAULT_EMAIL, "password": "totally-wrong-password"})
    assert r.status_code == 401


def test_login_unknown_email_401(client):
    r = client.post(LOGIN_URL, json={"email": "nobody@example.com", "password": "whatever-password"})
    assert r.status_code == 401


def test_login_unknown_email_and_wrong_password_return_identical_body(client):
    _register(client)

    wrong_password = client.post(LOGIN_URL, json={"email": DEFAULT_EMAIL, "password": "nope-not-it"})
    unknown_email = client.post(LOGIN_URL, json={"email": "nobody@example.com", "password": "nope-not-it"})

    assert wrong_password.status_code == 401
    assert unknown_email.status_code == 401
    assert wrong_password.json() == unknown_email.json()


# ── /me auth failures ──


def test_me_no_token_401(client):
    r = client.get(ME_URL)
    assert r.status_code == 401


def test_me_malformed_token_401(client):
    r = client.get(ME_URL, headers=_auth_header("this-is-not-a-jwt"))
    assert r.status_code == 401


def test_me_refresh_token_rejected_401(client):
    reg = _register(client)
    refresh_token = reg.json()["refresh_token"]

    r = client.get(ME_URL, headers=_auth_header(refresh_token))
    assert r.status_code == 401


# ── Refresh ──


def test_refresh_returns_working_new_access_token(client):
    reg = _register(client)
    refresh_token = reg.json()["refresh_token"]

    r = client.post(REFRESH_URL, json={"refresh_token": refresh_token})
    assert r.status_code == 200
    new_tokens = r.json()
    assert set(new_tokens.keys()) == {"access_token", "refresh_token", "token_type"}

    r = client.get(ME_URL, headers=_auth_header(new_tokens["access_token"]))
    assert r.status_code == 200
    assert r.json()["email"] == DEFAULT_EMAIL


def test_refresh_with_access_token_rejected_401(client):
    reg = _register(client)
    access_token = reg.json()["access_token"]

    r = client.post(REFRESH_URL, json={"refresh_token": access_token})
    assert r.status_code == 401


def test_refresh_with_garbage_token_401(client):
    r = client.post(REFRESH_URL, json={"refresh_token": "garbage"})
    assert r.status_code == 401


# ── /me must not leak password_hash or settings ──


def test_me_response_exact_key_set_excludes_password_hash_and_settings(client):
    reg = _register(client)
    r = client.get(ME_URL, headers=_auth_header(reg.json()["access_token"]))
    assert r.status_code == 200

    body = r.json()
    assert set(body.keys()) == {"id", "email", "created_at"}


# ── Brief-specified behaviours that need their own coverage ──


def test_me_401_when_users_record_was_deleted_after_token_issued(client, fake_store):
    """A structurally valid, unexpired access token whose user has since
    been deleted must still be rejected — get_current_user() looks the
    user up on every request, it doesn't just trust the token."""
    reg = _register(client)
    access_token = reg.json()["access_token"]

    # Confirm the token works before the user disappears.
    r = client.get(ME_URL, headers=_auth_header(access_token))
    assert r.status_code == 200
    user_id = r.json()["id"]

    # Simulate the row vanishing from Mongo out from under a still-valid
    # token (deletion isn't implemented anywhere in this task's scope —
    # this reaches into the fake's storage directly to simulate "gone").
    del fake_store._users[user_id]

    r = client.get(ME_URL, headers=_auth_header(access_token))
    assert r.status_code == 401


def test_register_returns_409_when_create_user_hits_the_race_window(client, monkeypatch):
    """router.py pre-checks get_user_by_email() before calling
    create_user(), but store.create_user() can still raise
    EmailAlreadyExistsError if another registration for the same email
    lands in the window between that check and the insert (the real
    store.py translates Mongo's unique-index DuplicateKeyError into this
    exception for exactly that race). This exercises that second,
    otherwise-dead 409 branch in router.py directly, independent of
    FakeUserStore's own (non-racy) duplicate handling."""

    async def _raise_duplicate(email, password_hash):
        raise store.EmailAlreadyExistsError(email)

    monkeypatch.setattr(store, "create_user", _raise_duplicate)

    r = _register(client, email="race-window@example.com")
    assert r.status_code == 409
