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
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient

import main
from modules.auth import keys_service, service, store
from modules.auth.models import (
    PLAIN_SETTINGS_FIELDS,
    WRITING_NOTES_MAX_WORDS,
    UserSettings,
)
from shared import crypto

ME_KEYS_URL = "/api/auth/me/keys"

USER_ID = "1"
OTHER_USER_ID = "2"
# Deliberately NOT shaped like a provider key. Both of these were once live
# credentials copied out of .env, on a branch headed for a public repository.
#
# The shape matters as much as the value: GitHub's push protection matches
# Resend's `re_` + 8 + `_` + 24 format and Google's `AIza…` format, and it
# cannot tell a placeholder in that shape from a real key — two obviously-fake
# `re_AAAA…` constants in tests/test_email_isolation.py blocked a push on
# exactly that. Nothing here validates a key against a provider
# (validate_gemini_key is monkeypatched) and mask_key() only needs 12+
# characters, so realistic shape buys nothing.
GEMINI_KEY = "gemini-test-key-not-a-real-credential"
RESEND_KEY = "resend-test-key-not-a-real-credential"
SHORT_KEY = "abc123"  # 6 chars — well under the 12-char masking threshold


def _undecryptable_ciphertext() -> str:
    """A syntactically valid Fernet token, but encrypted under a key that
    isn't the one tests/conftest.py configured for this test session — so
    crypto.decrypt() (which always reads the *currently configured*
    ENCRYPTION_KEY) will raise InvalidToken on it, the same way it would
    for a value left over from a key rotation or an env mixup."""
    return Fernet(Fernet.generate_key()).encrypt(b"unreachable-plaintext").decode("ascii")


def _default_settings(**overrides) -> dict:
    """The `settings` subdocument a freshly registered user gets. Built from
    UserSettings itself rather than restated literally, so a field added there
    (Task 1.5g added eight) cannot leave this fake describing a user shape the
    application no longer creates."""
    settings = UserSettings().model_dump()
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

    async def update_user_settings(self, user_id: str, updates: dict) -> bool:
        """Mirrors the real store's return contract: True if the write
        matched an existing user (or there was nothing to write), False if
        the user is gone — the fake's stand-in for the real
        `result.matched_count > 0` check."""
        if not updates:
            return True
        user = self._users.get(user_id)
        if user is None:
            return False
        user["settings"].update(updates)
        return True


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


# ── PUT: user deleted mid-write -> 404, not a silent 200 ──


async def _matches_nothing(user_id: str, updates: dict) -> bool:
    """Stands in for the real store when the update_one() it wraps
    matched zero documents — the user was deleted between
    get_current_user() resolving it and this write reaching Mongo."""
    return False


def test_put_returns_404_when_user_deleted_out_from_under_the_write(client, monkeypatch):
    monkeypatch.setattr(keys_service, "validate_gemini_key", _ok_validator())
    monkeypatch.setattr(store, "update_user_settings", _matches_nothing)

    r = client.put(ME_KEYS_URL, json={"gemini_api_key": GEMINI_KEY}, headers=_auth_header())

    assert r.status_code == 404


# ── PUT: input normalization (empty/whitespace keys rejected before any
#    validation or store call happens) ──


def test_put_empty_string_gemini_key_rejected_as_422_not_sent_to_provider(client, monkeypatch):
    calls = []

    async def _tracking_validator(key: str) -> None:
        calls.append(key)

    monkeypatch.setattr(keys_service, "validate_gemini_key", _tracking_validator)

    r = client.put(ME_KEYS_URL, json={"gemini_api_key": ""}, headers=_auth_header())

    assert r.status_code == 422
    assert calls == []  # never reached the validator — rejected at the schema


def test_put_whitespace_only_resend_key_rejected_as_422(client, monkeypatch):
    calls = []

    async def _tracking_validator(key: str) -> None:
        calls.append(key)

    monkeypatch.setattr(keys_service, "validate_resend_key", _tracking_validator)

    r = client.put(ME_KEYS_URL, json={"resend_api_key": "   "}, headers=_auth_header())

    assert r.status_code == 422
    assert calls == []


def test_put_gemini_key_with_surrounding_whitespace_is_stripped_before_validation(
    client, monkeypatch, fake_store
):
    seen = []

    async def _capturing_validator(key: str) -> None:
        seen.append(key)

    monkeypatch.setattr(keys_service, "validate_gemini_key", _capturing_validator)

    r = client.put(
        ME_KEYS_URL, json={"gemini_api_key": f"  {GEMINI_KEY}\n"}, headers=_auth_header()
    )

    assert r.status_code == 200, r.text
    assert seen == [GEMINI_KEY]  # whitespace stripped before it ever reached the validator
    assert crypto.decrypt(fake_store._users[USER_ID]["settings"]["gemini_api_key"]) == GEMINI_KEY


# ── Cross-user isolation ──


def test_put_for_one_user_never_touches_another_users_stored_settings(client, monkeypatch, fake_store):
    fake_store.seed(OTHER_USER_ID)
    monkeypatch.setattr(keys_service, "validate_gemini_key", _ok_validator())

    r = client.put(ME_KEYS_URL, json={"gemini_api_key": GEMINI_KEY}, headers=_auth_header(USER_ID))
    assert r.status_code == 200, r.text

    # The other user's stored settings are untouched at the store level...
    assert fake_store._users[OTHER_USER_ID]["settings"]["gemini_api_key"] is None

    # ...and their own GET reflects that — not user 1's key.
    other_response = client.get(ME_KEYS_URL, headers=_auth_header(OTHER_USER_ID))
    assert other_response.status_code == 200
    other_body = other_response.json()
    assert other_body["gemini_configured"] is False
    assert other_body["gemini_api_key"] is None
    assert GEMINI_KEY not in other_response.text


def test_get_keys_is_scoped_to_the_bearer_tokens_own_user(client, fake_store):
    fake_store.seed(OTHER_USER_ID, gemini_api_key=crypto.encrypt(GEMINI_KEY))

    # USER_ID has nothing configured; OTHER_USER_ID does. Each token must
    # only ever see its own user's settings.
    mine = client.get(ME_KEYS_URL, headers=_auth_header(USER_ID))
    theirs = client.get(ME_KEYS_URL, headers=_auth_header(OTHER_USER_ID))

    assert mine.status_code == 200
    assert mine.json()["gemini_configured"] is False

    assert theirs.status_code == 200
    assert theirs.json()["gemini_configured"] is True
    assert theirs.json()["gemini_api_key"] == keys_service.mask_key(GEMINI_KEY)


# ── Undecryptable stored value: recoverable, never a 500 ──


def test_get_keys_undecryptable_stored_value_renders_sentinel_not_500(client, fake_store):
    fake_store._users[USER_ID]["settings"]["gemini_api_key"] = _undecryptable_ciphertext()

    r = client.get(ME_KEYS_URL, headers=_auth_header())

    assert r.status_code == 200, r.text
    body = r.json()
    # An undecryptable key is NOT usable — `configured` must be False even
    # though there's a (sentinel, human-readable) display string. Before
    # this fix, `*_configured` was computed as `*_masked is not None`, which
    # made an unusable key report as configured; `gemini_status` is the
    # tri-state that keeps "never set" and "set but broken" distinguishable
    # for a caller (e.g. a settings-page badge) that needs both.
    assert body["gemini_configured"] is False
    assert body["gemini_status"] == "unreadable"
    assert body["gemini_api_key"] == keys_service.UNDECRYPTABLE_DISPLAY_VALUE


def test_put_partial_update_succeeds_even_when_sibling_stored_key_is_undecryptable(
    client, monkeypatch, fake_store
):
    """The bug this guards against: writing resend_api_key must not 500
    just because building the *response* tries to mask an unrelated,
    already-broken gemini_api_key. A write that succeeded must be reported
    as succeeding."""
    fake_store._users[USER_ID]["settings"]["gemini_api_key"] = _undecryptable_ciphertext()
    monkeypatch.setattr(keys_service, "validate_resend_key", _ok_validator())

    r = client.put(ME_KEYS_URL, json={"resend_api_key": RESEND_KEY}, headers=_auth_header())

    assert r.status_code == 200, r.text
    body = r.json()
    assert body["resend_configured"] is True
    assert body["resend_status"] == "ok"
    # The sibling gemini key is stored but undecryptable — not usable, so
    # `gemini_configured` must be False even though the write to
    # resend_api_key succeeded and the sentinel display string is present.
    assert body["gemini_configured"] is False
    assert body["gemini_status"] == "unreadable"
    assert body["gemini_api_key"] == keys_service.UNDECRYPTABLE_DISPLAY_VALUE

    # The write that *did* succeed is actually persisted, not swallowed by
    # the sibling field's decrypt failure.
    stored_resend = fake_store._users[USER_ID]["settings"]["resend_api_key"]
    assert stored_resend is not None
    assert crypto.decrypt(stored_resend) == RESEND_KEY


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
        "gemini_status": "unset",
        "resend_api_key": None,
        "resend_configured": False,
        "resend_status": "unset",
        # Every non-secret field, unset. Spelled out rather than generated
        # from PLAIN_SETTINGS_FIELDS on purpose: this assertion is the one
        # place the wire contract Task 1.6 builds against is written down
        # literally, and deriving it from the same constant the response is
        # built from would make it agree with any change automatically.
        "sender_email": None,
        "reply_to_email": None,
        "full_name": None,
        "headline": None,
        "phone": None,
        "portfolio_url": None,
        "github_url": None,
        "linkedin_url": None,
        "contact_email": None,
        "writing_notes": None,
    }


# ── Candidate identity (Task 1.5g): non-secret, stored and returned in full ──

_IDENTITY_BODY = {
    "full_name": "Alice Aurora Nakamura",
    "headline": "MSc Distributed Systems, ETH Zurich (2024)",
    "phone": "+41-79-555-0101",
    "portfolio_url": "https://alice-nakamura.example",
    "github_url": "https://github.com/alice-nakamura",
    "linkedin_url": "https://linkedin.com/in/alice-nakamura",
    "contact_email": "alice.work@alice-nakamura.example",
    "writing_notes": "Lead with the Kafka migration.",
}


def test_identity_fields_round_trip_through_put_and_get(client, fake_store):
    put = client.put(ME_KEYS_URL, json=_IDENTITY_BODY, headers=_auth_header())
    assert put.status_code == 200, put.text

    get = client.get(ME_KEYS_URL, headers=_auth_header())
    assert get.status_code == 200, get.text

    for field, value in _IDENTITY_BODY.items():
        assert put.json()[field] == value, f"{field} came back wrong from PUT"
        assert get.json()[field] == value, f"{field} came back wrong from GET"
        # Stored as plain text: not Fernet ciphertext, not masked. These are
        # not secrets and are handled exactly like `sender_email` next to them.
        assert fake_store._users[USER_ID]["settings"][field] == value


def test_identity_fields_are_never_masked_or_encrypted(client, fake_store):
    """The failure this rules out is a well-meaning future change treating
    anything in `settings` as a credential: a masked `full_name` signs every
    email "Alic••••mura", and an encrypted one signs them with ciphertext."""
    client.put(ME_KEYS_URL, json=_IDENTITY_BODY, headers=_auth_header())

    stored = fake_store._users[USER_ID]["settings"]
    for field, value in _IDENTITY_BODY.items():
        assert stored[field] == value
        assert "•" not in stored[field]
        assert crypto.encrypt(value) != stored[field]


def test_saving_a_name_leaves_the_stored_keys_untouched(client, fake_store):
    """The partial-update guarantee, extended to the new fields: eight more
    optional fields in one request body must not clear the two credentials
    sitting beside them."""
    existing = crypto.encrypt(GEMINI_KEY)
    fake_store._users[USER_ID]["settings"]["gemini_api_key"] = existing

    r = client.put(ME_KEYS_URL, json={"full_name": "Alice"}, headers=_auth_header())

    assert r.status_code == 200, r.text
    assert fake_store._users[USER_ID]["settings"]["gemini_api_key"] == existing
    assert r.json()["gemini_configured"] is True


def test_an_identity_field_can_be_cleared_with_a_blank(client, fake_store):
    """Unlike an API key (422 for a blank — see `_strip_and_reject_blank`), a
    blank identity field means "remove this". A user who no longer wants their
    phone number on outgoing mail needs a way to take it off."""
    client.put(ME_KEYS_URL, json={"phone": "+41-79-555-0101"}, headers=_auth_header())

    r = client.put(ME_KEYS_URL, json={"phone": "   "}, headers=_auth_header())

    assert r.status_code == 200, r.text
    assert r.json()["phone"] == ""
    assert fake_store._users[USER_ID]["settings"]["phone"] == ""


def test_every_plain_settings_field_actually_round_trips(client, fake_store):
    """PLAIN_SETTINGS_FIELDS drives both the write and the response. This is
    the guard that a field added to that tuple — and therefore advertised in
    KeysResponse — is genuinely reachable through the request schema too,
    rather than silently never persisting."""
    body = {
        field: (f"someone-{i}@example.com" if field.endswith("email") else f"value-{i}")
        for i, field in enumerate(PLAIN_SETTINGS_FIELDS)
    }

    r = client.put(ME_KEYS_URL, json=body, headers=_auth_header())

    assert r.status_code == 200, r.text
    for field, value in body.items():
        assert r.json()[field] == value, f"{field} is in PLAIN_SETTINGS_FIELDS but did not persist"


def test_writing_notes_longer_than_the_cap_is_a_422(client, fake_store):
    """Injected verbatim into an LLM prompt on every draft, so it is bounded.
    Rejected at the schema boundary rather than truncated silently.

    The cap counts words, not characters — see WRITING_NOTES_MAX_WORDS. The
    counting rule itself is covered by tests/test_writing_notes.py; what this
    one pins is that the rejection happens over HTTP and that nothing is
    written on the way out.
    """
    over = " ".join(["word"] * (WRITING_NOTES_MAX_WORDS + 1))

    r = client.put(ME_KEYS_URL, json={"writing_notes": over}, headers=_auth_header())

    assert r.status_code == 422
    assert fake_store._users[USER_ID]["settings"]["writing_notes"] is None


def test_writing_notes_are_no_longer_capped_by_character_count(client, fake_store):
    """The previous rule was `max_length=2000`. A long single-paragraph note is
    now well within the cap at 1,000 words, and this is the case that used to
    be rejected."""
    long_note = " ".join(["word"] * 1000)
    assert len(long_note) > 2000

    r = client.put(ME_KEYS_URL, json={"writing_notes": long_note}, headers=_auth_header())

    assert r.status_code == 200, r.text
    assert fake_store._users[USER_ID]["settings"]["writing_notes"] == long_note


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


async def test_validate_gemini_key_403_raises_invalid(monkeypatch):
    monkeypatch.setattr(
        httpx, "AsyncClient", _client_returning(httpx.Response(403, json={"error": {"message": "Forbidden"}}))
    )
    with pytest.raises(keys_service.InvalidProviderKey):
        await keys_service.validate_gemini_key(GEMINI_KEY)


async def test_validate_resend_key_403_raises_invalid(monkeypatch):
    monkeypatch.setattr(
        httpx, "AsyncClient", _client_returning(httpx.Response(403, json={"message": "Forbidden"}))
    )
    with pytest.raises(keys_service.InvalidProviderKey):
        await keys_service.validate_resend_key(RESEND_KEY)


# ── Status-code classification: a provider outage must not be reported as
#    an invalid key just because it happened to arrive as an HTTP response
#    instead of a socket error. 5xx, 429, and any status this module
#    doesn't specifically recognize all map to ProviderUnavailableError. ──


async def test_validate_gemini_key_500_maps_to_503_not_400(monkeypatch):
    monkeypatch.setattr(
        httpx, "AsyncClient", _client_returning(httpx.Response(500, text="Internal Server Error"))
    )
    with pytest.raises(keys_service.ProviderUnavailableError):
        await keys_service.validate_gemini_key(GEMINI_KEY)


async def test_validate_gemini_key_429_maps_to_503_not_400(monkeypatch):
    monkeypatch.setattr(
        httpx, "AsyncClient", _client_returning(httpx.Response(429, text="Too Many Requests"))
    )
    with pytest.raises(keys_service.ProviderUnavailableError):
        await keys_service.validate_gemini_key(GEMINI_KEY)


async def test_validate_gemini_key_unrecognized_status_maps_to_503_not_400(monkeypatch):
    """A status this module has no specific opinion about (simulating,
    e.g., a CDN/WAF page in front of the real API) must not be treated as
    proof the key is bad — see keys_service._check_response's
    asymmetric-risk comment: when unsure, don't accuse the key."""
    monkeypatch.setattr(
        httpx, "AsyncClient", _client_returning(httpx.Response(418, text="I'm a teapot"))
    )
    with pytest.raises(keys_service.ProviderUnavailableError):
        await keys_service.validate_gemini_key(GEMINI_KEY)


async def test_validate_resend_key_500_maps_to_503_not_400(monkeypatch):
    monkeypatch.setattr(
        httpx, "AsyncClient", _client_returning(httpx.Response(500, text="Internal Server Error"))
    )
    with pytest.raises(keys_service.ProviderUnavailableError):
        await keys_service.validate_resend_key(RESEND_KEY)


async def test_validate_resend_key_429_maps_to_503_not_400(monkeypatch):
    monkeypatch.setattr(
        httpx, "AsyncClient", _client_returning(httpx.Response(429, text="Too Many Requests"))
    )
    with pytest.raises(keys_service.ProviderUnavailableError):
        await keys_service.validate_resend_key(RESEND_KEY)


# ── redact_key against escaped renderings ──
#
# `redact_key` is a literal `text.replace(key, ...)`, which is blind to the
# way an error formatter renders a key containing a control character. h11
# reports a bad Authorization header as
# `Illegal header value b'Bearer re_ABCD\nEFGH_secret'`, where the newline is
# the two characters `\` and `n` — so the raw key is not a substring and the
# redaction silently misses. That is reachable here: a stored key with an
# internal newline produces exactly this inside validate_resend_key's
# ProviderUnavailableError, which router.py hands back as a 503 detail, i.e.
# the user's own key echoed to them in an error. redact_key now strips the
# `unicode_escape` rendering as well.

_CONTROL_CHAR_KEY = "re_ABCD\nEFGH_secretbody"


def test_redact_key_strips_an_escaped_rendering_of_the_key():
    escaped = _CONTROL_CHAR_KEY.encode("unicode_escape").decode("ascii")
    text = f"Illegal header value b'Bearer {escaped}'"
    assert _CONTROL_CHAR_KEY not in text  # a plain replace would miss entirely

    redacted = keys_service.redact_key(text, _CONTROL_CHAR_KEY)

    assert "secretbody" not in redacted
    assert "[REDACTED]" in redacted


def test_redact_key_is_unchanged_for_an_ordinary_key():
    assert keys_service.redact_key(f"invalid key: {RESEND_KEY}", RESEND_KEY) == (
        "invalid key: [REDACTED]"
    )


def test_redact_key_leaves_text_alone_when_the_key_is_absent():
    assert keys_service.redact_key("nothing to see", RESEND_KEY) == "nothing to see"


async def test_a_control_char_key_does_not_echo_back_in_the_503_detail(monkeypatch):
    """The reachable end of the above: httpx refuses to build the header and
    raises LocalProtocolError (an httpx.HTTPError), which
    validate_resend_key turns into a ProviderUnavailableError the router
    returns as a 503 detail."""
    escaped = _CONTROL_CHAR_KEY.encode("unicode_escape").decode("ascii")
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        _client_raising(httpx.LocalProtocolError(f"Illegal header value b'Bearer {escaped}'")),
    )

    with pytest.raises(keys_service.ProviderUnavailableError) as exc_info:
        await keys_service.validate_resend_key(_CONTROL_CHAR_KEY)

    assert "secretbody" not in str(exc_info.value)


async def test_validate_resend_key_502_html_page_maps_to_503_and_is_truncated(monkeypatch):
    """Simulates a WAF/CDN 502 page in front of Resend: a large HTML body,
    not JSON. Must map to 503 (not 400 — this says nothing about the key)
    and must not paste the entire page into the exception message."""
    huge_html_page = "<html><body>" + ("Bad Gateway. " * 500) + "</body></html>"
    assert len(huge_html_page) > 1000
    monkeypatch.setattr(
        httpx, "AsyncClient", _client_returning(httpx.Response(502, text=huge_html_page))
    )

    with pytest.raises(keys_service.ProviderUnavailableError) as exc_info:
        await keys_service.validate_resend_key(RESEND_KEY)

    # The message carries some context (truncated provider text) but is
    # nowhere near the size of the original page.
    assert len(str(exc_info.value)) < 400


# ── keys_service.get_user_key(): the single fetch-and-decrypt-with-guard
#    accessor. router.py's _masked_field uses it; Task 1.3 is expected to
#    reuse this exact function for real per-user LLM/email calls. ──


def test_get_user_key_raises_not_configured_when_field_is_none():
    user = {"settings": {"gemini_api_key": None}}
    with pytest.raises(keys_service.KeyNotConfigured):
        keys_service.get_user_key(user, "gemini_api_key")


def test_get_user_key_raises_not_configured_when_settings_missing_entirely():
    user = {}
    with pytest.raises(keys_service.KeyNotConfigured):
        keys_service.get_user_key(user, "gemini_api_key")


def test_get_user_key_returns_decrypted_plaintext_for_a_valid_stored_key():
    user = {"settings": {"gemini_api_key": crypto.encrypt(GEMINI_KEY)}}
    assert keys_service.get_user_key(user, "gemini_api_key") == GEMINI_KEY


def test_get_user_key_raises_undecryptable_for_a_key_from_a_different_encryption_key():
    user = {"settings": {"gemini_api_key": _undecryptable_ciphertext()}}
    with pytest.raises(keys_service.KeyUndecryptable):
        keys_service.get_user_key(user, "gemini_api_key")
