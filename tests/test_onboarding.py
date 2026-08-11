"""The onboarding gate — `modules/auth/onboarding.py`.

Two halves, tested separately because they fail in different ways:

* `compute_onboarding_state` is a pure-ish function over a user document. Its
  failure mode is answering "complete" for an account that is not, which sends
  a user into an app that will refuse their first action.
* `require_onboarded` is the route dependency. Its failure modes are letting an
  unfinished account through, and — the one that would be much harder to
  notice — gating a route the wizard itself needs, which makes onboarding
  impossible to *finish*.

No MongoDB and no network: the store is monkeypatched with the same
in-memory double technique tests/test_keys_router.py establishes, and the
upload directory is redirected by conftest's autouse fixture.
"""

import os
from datetime import datetime, timezone

import pytest
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient

import main
from modules.auth import onboarding, service, store
from modules.auth.models import UserSettings
from shared import crypto, storage

USER_ID = "aaaaaaaaaaaaaaaaaaaaaaaa"

COMPLETE_IDENTITY = {
    "full_name": "Alice Nakamura",
    "headline": "MSc Distributed Systems, ETH Zurich (2024)",
    "phone": "+41-79-555-0101",
    "contact_email": "alice@example.com",
}


def _settings(**overrides) -> dict:
    """A freshly registered user's `settings`, built from UserSettings itself
    so a field added there cannot leave this fake describing a shape the
    application no longer creates."""
    settings = UserSettings().model_dump()
    settings.update(overrides)
    return settings


def _user(**settings_overrides) -> dict:
    return {
        "_id": USER_ID,
        "email": "alice@example.com",
        "password_hash": b"unused",
        "created_at": datetime.now(timezone.utc),
        "settings": _settings(**settings_overrides),
    }


def _fully_configured_settings() -> dict:
    return {
        **COMPLETE_IDENTITY,
        "sender_email": "alice@alice.example",
        "gemini_api_key": crypto.encrypt("gemini-test-key-not-a-real-credential"),
        "resend_api_key": crypto.encrypt("resend-test-key-not-a-real-credential"),
    }


def _write_resume(user_id: str = USER_ID) -> None:
    """Put a résumé where `storage` expects one. Goes through storage's own
    path builder rather than a literal filename, for the reason
    tests/test_uploads_isolation.py sweeps the tree for."""
    storage.ensure_user_uploads_dir(user_id=user_id)
    path = storage.user_file_path(storage.CANONICAL_FILENAMES["resume"], user_id=user_id)
    with open(path, "wb") as handle:
        handle.write(b"%PDF-1.4 not a real pdf, only its presence is checked")


def _undecryptable() -> str:
    """A valid Fernet token encrypted under a key that is not this session's —
    the shape a stored key takes after an ENCRYPTION_KEY rotation."""
    return Fernet(Fernet.generate_key()).encrypt(b"unreachable").decode("ascii")


# ── compute_onboarding_state ──


def test_a_brand_new_account_owes_every_step():
    state = onboarding.compute_onboarding_state(_user())

    assert state["complete"] is False
    assert state["incomplete_steps"] == ["identity", "gemini", "email", "resume"]
    assert state["steps"]["identity"]["missing"] == list(onboarding.IDENTITY_REQUIRED_FIELDS)


def test_a_fully_configured_account_is_complete():
    _write_resume()

    state = onboarding.compute_onboarding_state(_user(**_fully_configured_settings()))

    assert state["complete"] is True
    assert state["incomplete_steps"] == []


def test_identity_names_only_the_fields_still_missing():
    state = onboarding.compute_onboarding_state(
        _user(full_name="Alice Nakamura", headline="Engineer")
    )

    assert state["steps"]["identity"]["missing"] == ["phone", "contact_email"]


@pytest.mark.parametrize("blank", ["", "   ", "\t\n", None])
def test_whitespace_is_not_a_name(blank):
    """`UpdateKeysRequest` strips identity text and lets an empty result stand
    — that is how a field gets cleared — so a blank must read as unset here.
    A name of three spaces signs a cover email with nothing."""
    settings = {**COMPLETE_IDENTITY, "full_name": blank}

    state = onboarding.compute_onboarding_state(_user(**settings))

    assert state["steps"]["identity"]["complete"] is False
    assert "full_name" in state["steps"]["identity"]["missing"]


def test_an_undecryptable_key_is_incomplete_not_configured():
    """The whole point of keys_service's three-state model. A ciphertext that
    no longer decrypts is a non-empty string — truthy, and useless. Waving it
    through would send the user to a draft that cannot run."""
    state = onboarding.compute_onboarding_state(
        _user(**{**_fully_configured_settings(), "gemini_api_key": _undecryptable()})
    )

    assert state["steps"]["gemini"]["complete"] is False
    assert "gemini" in state["incomplete_steps"]


def test_the_email_step_needs_both_the_key_and_the_sender():
    settings = _fully_configured_settings()
    settings.pop("sender_email")

    state = onboarding.compute_onboarding_state(_user(**settings))

    assert state["steps"]["email"]["complete"] is False
    assert state["steps"]["email"]["missing"] == ["sender_email"]


def test_the_resume_step_follows_the_file_on_disk():
    user = _user(**_fully_configured_settings())
    assert onboarding.compute_onboarding_state(user)["steps"]["resume"]["complete"] is False

    _write_resume()
    assert onboarding.compute_onboarding_state(user)["steps"]["resume"]["complete"] is True


def test_deleting_the_resume_takes_the_account_back_out_of_complete():
    """The reason this state is derived and not stored: a flag written when
    the wizard finished would still say "onboarded" here."""
    _write_resume()
    user = _user(**_fully_configured_settings())
    assert onboarding.compute_onboarding_state(user)["complete"] is True

    os.remove(storage.user_file_path(storage.CANONICAL_FILENAMES["resume"], user_id=USER_ID))

    assert onboarding.compute_onboarding_state(user)["complete"] is False


def test_a_malformed_user_id_fails_closed():
    """`storage` rejects an id that is not an ObjectId. Reporting "résumé
    present" on that error would wave the account through; reporting "missing"
    sends it to a step it can complete."""
    user = {**_user(**_fully_configured_settings()), "_id": "not-an-object-id"}

    state = onboarding.compute_onboarding_state(user)

    assert state["steps"]["resume"]["complete"] is False


# ── require_onboarded, through the real app ──


@pytest.fixture
def seeded(monkeypatch):
    """Installs a single user whose settings the test can rewrite in place."""
    users = {USER_ID: _user()}

    async def get_user_by_id(user_id: str):
        return users.get(user_id)

    monkeypatch.setattr(store, "get_user_by_id", get_user_by_id)
    return users[USER_ID]


@pytest.fixture
def client(seeded):
    return TestClient(main.app)  # no `with`: lifespan (Mongo) never runs


def _auth() -> dict:
    return {"Authorization": f"Bearer {service.create_access_token(USER_ID)}"}


# Routes that perform an action, which an unfinished account must not reach.
GATED = [
    ("post", "/api/mail/apply/unified"),
    ("post", "/api/mail/apply/regenerate"),
    ("post", "/api/mail/apply/confirm"),
    ("post", "/api/mail/reapply/draft"),
    ("post", "/api/mail/reapply/confirm"),
    ("post", "/api/gform/fill-form"),
    ("post", "/api/scraper/scrape"),
]

# Routes the wizard itself calls. Gating any of these would make onboarding
# impossible to complete — the failure this list exists to prevent.
WIZARD_NEEDS = [
    ("get", "/api/auth/me"),
    ("get", "/api/auth/me/keys"),
    ("get", "/api/auth/me/onboarding"),
    ("get", "/api/shared/profile/uploads"),
]


@pytest.mark.parametrize("method,path", GATED)
def test_an_unfinished_account_is_refused_with_403(client, method, path):
    response = getattr(client, method)(path, json={}, headers=_auth())

    assert response.status_code == 403, f"{path} let an un-onboarded account through"
    detail = response.json()["detail"]
    assert detail["code"] == onboarding.ONBOARDING_INCOMPLETE_CODE
    assert detail["incomplete_steps"] == ["identity", "gemini", "email", "resume"]


@pytest.mark.parametrize("method,path", WIZARD_NEEDS)
def test_the_wizards_own_routes_are_never_gated(client, seeded, method, path):
    response = getattr(client, method)(path, headers=_auth())

    assert response.status_code != 403, (
        f"{path} is gated, so an un-onboarded user cannot finish onboarding"
    )


def test_the_403_carries_only_the_steps_still_outstanding(client, seeded):
    seeded["settings"].update(COMPLETE_IDENTITY)

    response = client.post("/api/scraper/scrape", json={}, headers=_auth())

    assert response.json()["detail"]["incomplete_steps"] == ["gemini", "email", "resume"]


def test_missing_credentials_still_beat_the_gate_to_401(client):
    """The gate must not turn an anonymous request into a 403 — that would
    tell an unauthenticated caller that the account exists but is unfinished,
    and would send the frontend to the wizard instead of to login."""
    assert client.post("/api/scraper/scrape", json={}).status_code == 401


def test_the_onboarding_endpoint_reports_the_same_state(client, seeded):
    seeded["settings"].update(COMPLETE_IDENTITY)

    body = client.get("/api/auth/me/onboarding", headers=_auth()).json()

    assert body["complete"] is False
    assert body["steps"]["identity"]["complete"] is True
    assert body["incomplete_steps"] == ["gemini", "email", "resume"]
    assert "profile_chunks" in body
