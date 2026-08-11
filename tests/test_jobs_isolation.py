"""Two-user isolation, driven through the real HTTP routes.

Everything below the route signature is real: the real
`modules.auth.deps.get_current_user`, the real `modules.auth.store` lookups,
the real query construction in `shared/mongodb.py`. Only the two I/O edges are
replaced — the Motor database (tests/fake_mongo.py, which *evaluates* filters
rather than merely recording them) and, in the two tests that would otherwise
reach a model, the LLM/vector-store calls.

That the fake genuinely evaluates filters is what makes this file bite: delete
`"user_id": user_id` from a query in shared/mongodb.py and these assertions
fail, because the fake will then hand back the other user's document. The task
report records the deliberate-break run.

Companion to tests/test_mongodb_scoping.py: that file proves every query is
*shaped* correctly, this one proves the shape has the effect it is supposed to
have, from the outside, over HTTP.

No MongoDB, no network. TestClient is constructed without `with`, so main.py's
lifespan (which would call ensure_indexes against a real Mongo) never runs —
the same arrangement tests/test_auth_router.py documents.
"""

import asyncio
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

import main
from modules.auth import service
from modules.auth import store as auth_store
from modules.mail.routers import apply as apply_router
from modules.mail.routers import reapply as reapply_router
from shared import mongodb
from tests.fake_mongo import install_fake_db

JOBS_URL = "/api/shared/jobs"
STATS_URL = "/api/shared/jobs/stats"


@pytest.fixture
def db(monkeypatch):
    # modules/auth/store.py does `from shared.mongodb import get_db`, which
    # binds the function object into that module at import time — patching
    # shared.mongodb.get_db alone would leave the user lookups talking to a
    # real Motor client. Both namespaces have to be redirected.
    return install_fake_db(monkeypatch, auth_store)


@pytest.fixture
def client(db, bypass_onboarding_gate):
    # `bypass_onboarding_gate` (tests/conftest.py): every route driven from
    # this file sits behind the onboarding gate, and this file is about what
    # happens past it. The gate's own behaviour is tests/test_onboarding.py.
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
    # A saved name, because since Task 1.5g the drafting routes refuse to write
    # a letter for a user who has none (see
    # modules.mail.services.identity.resolve_identity). That refusal is a 400
    # and it is tested for its own sake in tests/test_cover_identity.py; here
    # it would only mask the ownership 404s this file exists to pin.
    asyncio.run(auth_store.update_user_settings(user_id, {"full_name": f"Owner of {email}"}))
    return User(user_id, service.create_access_token(user_id))


def _seed_application(user: User, **fields) -> str:
    """Insert one application through the real writer, so the row is stamped
    exactly the way production stamps it."""
    record = {
        "batch_id": "seed-batch",
        "draft_id": "seed-draft",
        "company_name": "Acme",
        "role": "Engineer",
        "hr_email": "hr@acme.example",
        "job_description": "",
        "cover_email_subject": "Application",
        "cover_email_body": "Hello",
        "status": "applied",
    }
    record.update(fields)
    return asyncio.run(mongodb.save_application(record, user_id=user.id))


def _seed_batch(user: User, batch_id: str, drafts=None) -> str:
    asyncio.run(mongodb.save_batch(batch_id, drafts or [], user_id=user.id))
    return batch_id


@pytest.fixture
def users(db):
    alice = _make_user("alice@example.com")
    bob = _make_user("bob@example.com")
    return alice, bob


# ── The list endpoint ──


def test_list_jobs_returns_only_the_callers_applications(client, users):
    alice, bob = users
    _seed_application(alice, company_name="AliceCo")
    _seed_application(alice, company_name="AliceCo Two")
    _seed_application(bob, company_name="BobCo")

    alice_body = client.get(JOBS_URL, headers=alice.headers).json()
    bob_body = client.get(JOBS_URL, headers=bob.headers).json()

    assert alice_body["total"] == 2
    assert {a["company_name"] for a in alice_body["applications"]} == {"AliceCo", "AliceCo Two"}
    assert bob_body["total"] == 1
    assert {a["company_name"] for a in bob_body["applications"]} == {"BobCo"}


def test_list_jobs_response_shape_is_unchanged(client, users):
    """Task 1.6 builds a frontend against these contracts: auth is the only
    thing this task was allowed to change about them.

    Includes the per-application keys, not just the envelope: rows now carry a
    stored `user_id`, and returning raw documents would have leaked that
    storage detail into the payload as a new field.
    """
    alice, _ = users
    app_id = _seed_application(alice)

    body = client.get(JOBS_URL, headers=alice.headers).json()
    single = client.get(f"{JOBS_URL}/{app_id}", headers=alice.headers).json()

    assert set(body) == {"total", "applications"}
    assert "user_id" not in body["applications"][0]
    assert "user_id" not in single
    # The rest of the record still comes back, so the strip is narrow.
    assert body["applications"][0]["company_name"] == "Acme"
    assert single["_id"] == app_id


def test_a_client_supplied_user_id_cannot_widen_the_scope(client, users):
    """`user_id` comes from the token and nowhere else: naming someone else's
    in the query string must change nothing.

    Query string only — this is a GET, so there is no body to test. The body
    direction is closed structurally rather than here: no schema in
    modules/mail/models/ has a `user_id` field, so there is nothing for a
    request body to bind to.
    """
    alice, bob = users
    _seed_application(bob, company_name="BobCo")
    _seed_application(alice, company_name="AliceCo")

    by_query = client.get(f"{JOBS_URL}?user_id={bob.id}", headers=alice.headers).json()
    by_search = client.get(f"{JOBS_URL}?search=BobCo", headers=alice.headers).json()

    assert by_query["total"] == 1
    assert by_query["applications"][0]["company_name"] == "AliceCo"
    assert by_search["total"] == 0


# ── The by-id endpoints: 404, never 403 ──


def test_get_another_users_job_is_404(client, users):
    alice, bob = users
    bob_app_id = _seed_application(bob)

    response = client.get(f"{JOBS_URL}/{bob_app_id}", headers=alice.headers)

    assert response.status_code == 404, "must not be 403 — that would confirm the row exists"
    # Byte-identical to the answer for an id that never existed, so a prober
    # cannot tell the two apart.
    fabricated = client.get(f"{JOBS_URL}/6a76db085601ae5c18e7ffff", headers=alice.headers)
    assert fabricated.status_code == 404
    assert response.json() == fabricated.json()


def test_patch_another_users_job_is_404_and_leaves_it_untouched(client, users):
    alice, bob = users
    bob_app_id = _seed_application(bob, status="applied")

    response = client.patch(
        f"{JOBS_URL}/{bob_app_id}/status?status=rejected", headers=alice.headers
    )

    assert response.status_code == 404
    still_bobs = client.get(f"{JOBS_URL}/{bob_app_id}", headers=bob.headers)
    assert still_bobs.status_code == 200
    assert still_bobs.json()["status"] == "applied"


def test_delete_another_users_job_is_404_and_the_row_survives(client, users):
    alice, bob = users
    bob_app_id = _seed_application(bob)

    response = client.delete(f"{JOBS_URL}/{bob_app_id}", headers=alice.headers)

    assert response.status_code == 404
    assert client.get(f"{JOBS_URL}/{bob_app_id}", headers=bob.headers).status_code == 200


def test_owner_can_still_read_update_and_delete_their_own_job(client, users):
    """The control. Without this, every assertion above would also pass if
    scoping had simply broken the endpoints for everyone."""
    alice, _ = users
    app_id = _seed_application(alice)

    assert client.get(f"{JOBS_URL}/{app_id}", headers=alice.headers).status_code == 200
    assert client.patch(
        f"{JOBS_URL}/{app_id}/status?status=rejected", headers=alice.headers
    ).status_code == 200
    assert client.get(f"{JOBS_URL}/{app_id}", headers=alice.headers).json()["status"] == "rejected"
    assert client.delete(f"{JOBS_URL}/{app_id}", headers=alice.headers).status_code == 200
    assert client.get(f"{JOBS_URL}/{app_id}", headers=alice.headers).status_code == 404


# ── Dashboard stats ──


def test_stats_count_only_the_callers_applications(client, users):
    alice, bob = users
    _seed_application(alice, status="applied")
    _seed_application(alice, status="failed")
    _seed_application(bob, status="applied")
    _seed_application(bob, status="applied")
    _seed_application(bob, status="rejected")

    alice_stats = client.get(STATS_URL, headers=alice.headers).json()
    bob_stats = client.get(STATS_URL, headers=bob.headers).json()

    assert alice_stats["total"] == 2
    assert alice_stats["sent"] == 1
    assert alice_stats["by_status"] == {"applied": 1, "failed": 1}
    assert bob_stats["total"] == 3
    assert bob_stats["sent"] == 2
    assert bob_stats["by_status"] == {"applied": 2, "rejected": 1}


# ── The batch endpoints: the hole that could send mail as someone else ──


def test_apply_confirm_rejects_another_users_batch(client, users):
    """The worst hole this task closes: with a batch id alone, /apply/confirm
    would send real email built from another user's approved drafts."""
    alice, bob = users
    batch_id = _seed_batch(alice, "alice-batch-1", drafts=[{"draft_id": "d1"}])
    payload = {"batch_id": batch_id, "approved_drafts": []}

    stolen = client.post("/api/mail/apply/confirm", json=payload, headers=bob.headers)
    own = client.post("/api/mail/apply/confirm", json=payload, headers=alice.headers)

    assert stolen.status_code == 404
    assert own.status_code == 200, "the owner must still be able to confirm their own batch"


def test_reapply_confirm_rejects_another_users_batch(client, users):
    alice, bob = users
    batch_id = _seed_batch(alice, "alice-batch-2", drafts=[{"original_app_id": "a1"}])
    payload = {"batch_id": batch_id, "approved_drafts": []}

    stolen = client.post("/api/mail/reapply/confirm", json=payload, headers=bob.headers)
    own = client.post("/api/mail/reapply/confirm", json=payload, headers=alice.headers)

    assert stolen.status_code == 404
    assert own.status_code == 200


def test_apply_regenerate_rejects_another_users_batch(client, users, monkeypatch):
    """Regenerating someone else's batch would overwrite the drafts sitting in
    their review queue — so the email they later approve is not the one they
    read."""
    alice, bob = users
    batch_id = _seed_batch(
        alice, "alice-batch-3", drafts=[{"draft_id": "d1", "job_info": {"role": "Engineer"}}]
    )

    async def _fake_regenerate(api_key, drafts_json, feedback, profile_context, identity):
        return [{"draft_id": "d1", "job_info": {"role": "Engineer"}, "cover_email": None}]

    monkeypatch.setattr(apply_router.llm_service, "regenerate_batch", _fake_regenerate)
    monkeypatch.setattr(apply_router.vectorstore, "query_profile", lambda *a, **k: [])

    payload = {"batch_id": batch_id, "feedback": "make it shorter"}
    stolen = client.post("/api/mail/apply/regenerate", json=payload, headers=bob.headers)
    own = client.post("/api/mail/apply/regenerate", json=payload, headers=alice.headers)

    assert stolen.status_code == 404
    assert own.status_code == 200


def test_reapply_draft_cannot_redraft_another_users_history(client, users, monkeypatch):
    """The date-range read feeds an outbound send. Bob asking for a window
    that contains only Alice's applications must find nothing at all, not
    re-draft from her history."""
    alice, bob = users
    _seed_application(alice, company_name="AliceCo")

    async def _fake_cover_email(api_key, job_info, profile_context, identity):
        return {"subject": "s", "body": "b"}

    monkeypatch.setattr(reapply_router.llm_service, "generate_cover_email", _fake_cover_email)
    monkeypatch.setattr(reapply_router.vectorstore, "query_profile", lambda *a, **k: [])

    today = datetime.now(timezone.utc).date()
    payload = {
        "start_date": str(today - timedelta(days=1)),
        "end_date": str(today + timedelta(days=1)),
    }

    stolen = client.post("/api/mail/reapply/draft", json=payload, headers=bob.headers)
    own = client.post("/api/mail/reapply/draft", json=payload, headers=alice.headers)

    assert stolen.status_code == 404
    assert own.status_code == 200
    assert own.json()["total_found"] == 1


# ── Auth is actually required ──


@pytest.mark.parametrize(
    "method,url,kwargs",
    [
        ("get", STATS_URL, {}),
        ("get", JOBS_URL, {}),
        ("get", f"{JOBS_URL}/6a76db085601ae5c18e7143d", {}),
        ("patch", f"{JOBS_URL}/6a76db085601ae5c18e7143d/status?status=rejected", {}),
        ("delete", f"{JOBS_URL}/6a76db085601ae5c18e7143d", {}),
        ("post", "/api/mail/apply/unified", {"data": {"text": "a job posting"}}),
        ("post", "/api/mail/apply/regenerate", {"json": {"batch_id": "b", "feedback": "f"}}),
        ("post", "/api/mail/apply/confirm", {"json": {"batch_id": "b", "approved_drafts": []}}),
        (
            "post",
            "/api/mail/reapply/draft",
            {"json": {"start_date": "2026-01-01", "end_date": "2026-01-02"}},
        ),
        ("post", "/api/mail/reapply/confirm", {"json": {"batch_id": "b", "approved_drafts": []}}),
    ],
)
def test_scoped_routes_require_a_token(client, users, method, url, kwargs):
    anonymous = getattr(client, method)(url, **kwargs)
    garbage = getattr(client, method)(
        url, headers={"Authorization": "Bearer not-a-jwt"}, **kwargs
    )

    assert anonymous.status_code == 401, f"{method.upper()} {url} is reachable without a token"
    assert garbage.status_code == 401
