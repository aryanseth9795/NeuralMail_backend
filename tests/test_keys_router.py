"""Integration tests for PUT/GET /api/auth/me/keys, via
fastapi.testclient.TestClient.

modules.auth.store and modules.auth.keys_service are both monkeypatched
with test doubles — no MongoDB, no real HTTP calls to Gemini or Resend.

This follows the exact module-attribute monkeypatching technique
established in tests/test_auth_router.py: router.py calls
`store.update_user_settings(...)` and `keys_service.validate_gemini_key(...)`
through the *module object* (see its `from modules.auth import keys_service,
service, store` — never `from modules.auth.store import update_user_settings`),
so `monkeypatch.setattr(store, "update_user_settings", fake)` /
`monkeypatch.setattr(keys_service, "validate_gemini_key", fake)` are seen by
the router at call time. Importing the bound function into this test module
instead would silently defeat the patch — the router would still be
calling the original, unpatched function.

Same note on lifespan as test_auth_router.py: the `client` fixture
constructs `TestClient(main.app)` without `with`, so lifespan (which calls
the real store.ensure_indexes(), a Mongo call) never runs.
"""

from datetime import datetime, timezone

import httpx
import pytest
from fastapi.testclient import TestClient

import main
from modules.auth import keys_service, service, store
from shared import crypto

ME_KEYS_URL = "/api/auth/me/keys"

USER_ID = "1"
GEMINI_KEY = "gemini-test-key-not-a-real-credential"
RESEND_KEY = "resend-test-key-not-a-real-credential"
SHORT_KEY = "abc123"  # 6 chars — well under the 12-char masking threshold


def _default_settings(**overrides) -> dict:
    settings = {
        "gemini_api_key": None,
        "resend_api_key": None,
        "sender_email": None,
        "reply_to_email": None,
        "llm_provider": "gemini",
    }
    settings.update(overrides)
    return settings


class FakeUserStore:
    """In-memory stand-in for the two store functions this code path uses:
    get_user_by_id() (via get_current_user, for auth on every request) and
    update_user_settings() (the PUT handler's write path).

    update_user_settings() intentionally mirrors the real store's
    per-field `$set` semantics — merging `updates` into the existing
    settings dict rather than replacing it — so a test asserting the
    partial-update guarantee is exercising the same contract the real
    Mongo `$set` provides, not a coincidentally-similar fake."""

    def __init__(self):
        self._users: dict = {}

    def seed(self, user_id: str, **settings_overrides) -> dict:
        doc = {
            "_id": user_id,
            "email": "user@example.com",
            "password_hash": b"unused-in-these-tests",
            "created_at": datetime.now(timezone.utc),
            "settings": _default_settings(**settings_overrides),
        }
        self._users[user_id] = doc
        return doc

    async def get_user_by_id(self, user_id: str):
        return self._users.get(user_id)

    async def update_user_settings(self, user_id: str, updates: dict):
        user = self._users.get(user_id)
        if user is None:
            return
        user["settings"].update(updates)


@pytest.fixture
def fake_store(monkeypatch):
    fake = FakeUserStore()
    fake.seed(USER_ID)
    monkeypatch.setattr(store, "get_user_by_id", fake.get_user_by_id)
    monkeypatch.setattr(store, "update_user_settings", fake.update_user_settings)
    return fake


@pytest.fixture
def client(fake_store):
    return TestClient(main.app)  # no `with`: lifespan (Mongo) never runs


def _auth_header(user_id: str = USER_ID) -> dict:
    token = service.create_access_token(user_id)
    return {"Authorization": f"Bearer {token}"}


def _ok_validator():
    async def _v(key: str) -> None:
        return None

    return _v


def _rejecting_validator(message: str):
    async def _v(key: str) -> None:
        raise keys_service.InvalidProviderKey(message)

    return _v


def _unavailable_validator(message: str):
    async def _v(key: str) -> None:
        raise keys_service.ProviderUnavailableError(message)

    return _v


# ── PUT: happy path ──


def test_put_valid_gemini_key_returns_200_masked(client, monkeypatch):
    monkeypatch.setattr(keys_service, "validate_gemini_key", _ok_validator())

    r = client.put(ME_KEYS_URL, json={"gemini_api_key": GEMINI_KEY}, headers=_auth_header())

    assert r.status_code == 200, r.text
    body = r.json()
    assert body["gemini_configured"] is True
    assert body["gemini_api_key"] == keys_service.mask_key(GEMINI_KEY)
    assert GEMINI_KEY not in r.text


def test_put_valid_key_persists_ciphertext_to_the_store(client, monkeypatch, fake_store):
    monkeypatch.setattr(keys_service, "validate_gemini_key", _ok_validator())

    r = client.put(ME_KEYS_URL, json={"gemini_api_key": GEMINI_KEY}, headers=_auth_header())

    assert r.status_code == 200, r.text
    stored = fake_store._users[USER_ID]["settings"]["gemini_api_key"]
    assert stored is not None
    assert stored != GEMINI_KEY  # ciphertext, not plaintext
    assert crypto.decrypt(stored) == GEMINI_KEY


def test_put_sender_and_reply_to_email_stored_and_returned_in_full(client, fake_store):
    r = client.put(
        ME_KEYS_URL,
        json={"sender_email": "me@example.com", "reply_to_email": "replies@example.com"},
        headers=_auth_header(),
    )

    assert r.status_code == 200, r.text
    body = r.json()
    assert body["sender_email"] == "me@example.com"
    assert body["reply_to_email"] == "replies@example.com"
    assert fake_store._users[USER_ID]["settings"]["sender_email"] == "me@example.com"


# ── PUT: rejected key -> 400, store untouched ──


def test_put_rejected_gemini_key_returns_400_and_store_untouched(client, monkeypatch, fake_store):
    monkeypatch.setattr(
        keys_service, "validate_gemini_key", _rejecting_validator("API key not valid")
    )

    r = client.put(ME_KEYS_URL, json={"gemini_api_key": GEMINI_KEY}, headers=_auth_header())

    assert r.status_code == 400
    assert "API key not valid" in r.json()["detail"]
    assert GEMINI_KEY not in r.text
    assert fake_store._users[USER_ID]["settings"]["gemini_api_key"] is None


def test_put_rejected_resend_key_returns_400_and_store_untouched(client, monkeypatch, fake_store):
    monkeypatch.setattr(
        keys_service, "validate_resend_key", _rejecting_validator("Unauthorized")
    )

    r = client.put(ME_KEYS_URL, json={"resend_api_key": RESEND_KEY}, headers=_auth_header())

    assert r.status_code == 400
    assert RESEND_KEY not in r.text
    assert fake_store._users[USER_ID]["settings"]["resend_api_key"] is None


def test_put_second_key_rejected_leaves_first_key_unwritten_too(client, monkeypatch, fake_store):
    """Both keys are validated before either is written — if the second
    validation fails, the first (already-valid) key must not have been
    persisted either. Nothing is written unless the whole request passes."""
    monkeypatch.setattr(keys_service, "validate_gemini_key", _ok_validator())
    monkeypatch.setattr(
        keys_service, "validate_resend_key", _rejecting_validator("Unauthorized")
    )

    r = client.put(
        ME_KEYS_URL,
        json={"gemini_api_key": GEMINI_KEY, "resend_api_key": RESEND_KEY},
        headers=_auth_header(),
    )

    assert r.status_code == 400
    settings = fake_store._users[USER_ID]["settings"]
    assert settings["gemini_api_key"] is None
    assert settings["resend_api_key"] is None


# ── PUT: provider unreachable -> 503, distinct from 400 ──


def test_put_gemini_provider_unreachable_returns_503_not_400(client, monkeypatch, fake_store):
    monkeypatch.setattr(
        keys_service, "validate_gemini_key", _unavailable_validator("timed out")
    )

    r = client.put(ME_KEYS_URL, json={"gemini_api_key": GEMINI_KEY}, headers=_auth_header())

    assert r.status_code == 503
    assert fake_store._users[USER_ID]["settings"]["gemini_api_key"] is None


def test_put_resend_provider_unreachable_returns_503_not_400(client, monkeypatch, fake_store):
    monkeypatch.setattr(
        keys_service, "validate_resend_key", _unavailable_validator("connection refused")
    )

    r = client.put(ME_KEYS_URL, json={"resend_api_key": RESEND_KEY}, headers=_auth_header())

    assert r.status_code == 503
    assert fake_store._users[USER_ID]["settings"]["resend_api_key"] is None


# ── PUT: partial update guarantee ──


def test_put_only_resend_key_leaves_stored_gemini_key_unchanged(client, monkeypatch, fake_store):
    existing_ciphertext = crypto.encrypt(GEMINI_KEY)
    fake_store._users[USER_ID]["settings"]["gemini_api_key"] = existing_ciphertext
    monkeypatch.setattr(keys_service, "validate_resend_key", _ok_validator())

    r = client.put(ME_KEYS_URL, json={"resend_api_key": RESEND_KEY}, headers=_auth_header())

    assert r.status_code == 200, r.text
    body = r.json()
    assert body["resend_configured"] is True
    assert body["gemini_configured"] is True
    assert body["gemini_api_key"] == keys_service.mask_key(GEMINI_KEY)

    # Store-level assertion, not just the response: the ciphertext bytes
    # are byte-for-byte identical to what was there before — a whole
    # subdocument replace would have wiped this to None instead.
    assert fake_store._users[USER_ID]["settings"]["gemini_api_key"] == existing_ciphertext


def test_put_empty_body_changes_nothing(client, fake_store):
    existing_ciphertext = crypto.encrypt(GEMINI_KEY)
    fake_store._users[USER_ID]["settings"]["gemini_api_key"] = existing_ciphertext

    r = client.put(ME_KEYS_URL, json={}, headers=_auth_header())

    assert r.status_code == 200, r.text
    assert fake_store._users[USER_ID]["settings"]["gemini_api_key"] == existing_ciphertext


# ── Masking rule ──


def test_short_key_is_fully_masked_never_partially_revealed(client, monkeypatch):
    assert len(SHORT_KEY) < 12
    monkeypatch.setattr(keys_service, "validate_resend_key", _ok_validator())

    r = client.put(ME_KEYS_URL, json={"resend_api_key": SHORT_KEY}, headers=_auth_header())

    assert r.status_code == 200, r.text
    masked = r.json()["resend_api_key"]
    assert SHORT_KEY not in masked
    assert not any(masked.startswith(SHORT_KEY[:n]) for n in range(1, len(SHORT_KEY) + 1))
    assert set(masked) == {"•"}  # nothing but bullets — no chars, no length leak


def test_long_key_mask_shows_only_first_and_last_four_chars(client, monkeypatch):
    assert len(GEMINI_KEY) >= 12
    monkeypatch.setattr(keys_service, "validate_gemini_key", _ok_validator())

    r = client.put(ME_KEYS_URL, json={"gemini_api_key": GEMINI_KEY}, headers=_auth_header())

    assert r.status_code == 200, r.text
    masked = r.json()["gemini_api_key"]
    assert masked == f"{GEMINI_KEY[:4]}••••{GEMINI_KEY[-4:]}"
    assert GEMINI_KEY[4:-4] not in masked


# ── GET ──


def test_get_keys_defaults_to_not_configured(client):
    r = client.get(ME_KEYS_URL, headers=_auth_header())

    assert r.status_code == 200
    body = r.json()
    assert body == {
        "gemini_api_key": None,
        "gemini_configured": False,
        "resend_api_key": None,
        "resend_configured": False,
        "sender_email": None,
        "reply_to_email": None,
    }


def test_get_keys_returns_masked_values_and_never_plaintext(client, fake_store):
    fake_store._users[USER_ID]["settings"]["gemini_api_key"] = crypto.encrypt(GEMINI_KEY)
    fake_store._users[USER_ID]["settings"]["resend_api_key"] = crypto.encrypt(RESEND_KEY)
    fake_store._users[USER_ID]["settings"]["sender_email"] = "me@example.com"

    r = client.get(ME_KEYS_URL, headers=_auth_header())

    assert r.status_code == 200
    body = r.json()
    assert body["gemini_api_key"] == keys_service.mask_key(GEMINI_KEY)
    assert body["gemini_configured"] is True
    assert body["resend_api_key"] == keys_service.mask_key(RESEND_KEY)
    assert body["resend_configured"] is True
    assert body["sender_email"] == "me@example.com"

    # Belt-and-suspenders: neither plaintext key appears *anywhere* in the
    # raw serialized response body, not just in the fields we asserted on.
    assert GEMINI_KEY not in r.text
    assert RESEND_KEY not in r.text


def test_stored_key_round_trips_through_encrypt_decrypt_mask(client, fake_store):
    ciphertext = crypto.encrypt(GEMINI_KEY)
    assert ciphertext != GEMINI_KEY
    fake_store._users[USER_ID]["settings"]["gemini_api_key"] = ciphertext

    r = client.get(ME_KEYS_URL, headers=_auth_header())

    assert r.status_code == 200
    assert crypto.decrypt(ciphertext) == GEMINI_KEY  # the round trip itself
    assert r.json()["gemini_api_key"] == keys_service.mask_key(GEMINI_KEY)


# ── Auth required ──


def test_put_keys_without_token_401(client):
    r = client.put(ME_KEYS_URL, json={"gemini_api_key": GEMINI_KEY})
    assert r.status_code == 401


def test_get_keys_without_token_401(client):
    r = client.get(ME_KEYS_URL)
    assert r.status_code == 401


# ── keys_service.py's real validation logic, exercised directly ──
#
# The tests above monkeypatch keys_service.validate_* entirely, which
# proves the router wires 400/503/masking correctly but never runs the
# actual httpx calls or the key-redaction logic. These tests call the real
# validate_gemini_key()/validate_resend_key() against a fake httpx
# transport (no network) to prove that logic itself: 200 passes, a
# non-200 response raises InvalidProviderKey with the submitted key
# stripped out of the provider's message even when the provider echoes it
# back, and a transport-level failure raises ProviderUnavailableError
# (not InvalidProviderKey).


class _FakeAsyncClient:
    """Stand-in for httpx.AsyncClient: implements only what
    keys_service.py actually uses (async context manager + .get()) and
    returns a canned httpx.Response — or raises a canned exception —
    instead of making a real network call."""

    def __init__(self, response=None, raises=None, **_ignored_kwargs):
        self._response = response
        self._raises = raises

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        return False

    async def get(self, url, params=None, headers=None):
        if self._raises is not None:
            raise self._raises
        return self._response


def _client_returning(response: httpx.Response):
    def _factory(*args, **kwargs):
        return _FakeAsyncClient(response=response)

    return _factory


def _client_raising(exc: Exception):
    def _factory(*args, **kwargs):
        return _FakeAsyncClient(raises=exc)

    return _factory


async def test_validate_gemini_key_accepts_200(monkeypatch):
    monkeypatch.setattr(httpx, "AsyncClient", _client_returning(httpx.Response(200, json={})))
    await keys_service.validate_gemini_key(GEMINI_KEY)  # must not raise


async def test_validate_gemini_key_400_raises_invalid_with_echoed_key_redacted(monkeypatch):
    # Simulates a provider that echoes the submitted key back in its own
    # error text — the scenario the task brief specifically calls out.
    leaking_body = {"error": {"message": f"API key not valid: {GEMINI_KEY}"}}
    monkeypatch.setattr(
        httpx, "AsyncClient", _client_returning(httpx.Response(400, json=leaking_body))
    )

    with pytest.raises(keys_service.InvalidProviderKey) as exc_info:
        await keys_service.validate_gemini_key(GEMINI_KEY)

    assert GEMINI_KEY not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)


async def test_validate_gemini_key_network_failure_raises_unavailable_not_invalid(monkeypatch):
    monkeypatch.setattr(
        httpx, "AsyncClient", _client_raising(httpx.ConnectTimeout("connect timed out"))
    )

    with pytest.raises(keys_service.ProviderUnavailableError):
        await keys_service.validate_gemini_key(GEMINI_KEY)


async def test_validate_resend_key_401_raises_invalid(monkeypatch):
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        _client_returning(httpx.Response(401, json={"message": "Unauthorized"})),
    )

    with pytest.raises(keys_service.InvalidProviderKey) as exc_info:
        await keys_service.validate_resend_key(RESEND_KEY)

    assert RESEND_KEY not in str(exc_info.value)


async def test_validate_resend_key_accepts_200(monkeypatch):
    monkeypatch.setattr(httpx, "AsyncClient", _client_returning(httpx.Response(200, json={})))
    await keys_service.validate_resend_key(RESEND_KEY)  # must not raise
