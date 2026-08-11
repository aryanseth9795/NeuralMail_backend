"""Two-user isolation for the job-scraping module, driven through the real
HTTP routes.

Companion to tests/test_jobs_isolation.py and tests/test_gform_isolation.py,
same shape and same reasoning: the real `get_current_user`, the real
`modules.auth.store` lookups and the real query construction in
`shared/mongodb.py` all run. Only the I/O edges are replaced — the Motor
database (tests/fake_mongo.py, which *evaluates* filters rather than merely
recording them) and jobspy.

This file carries one assertion the other two do not have an analogue for.
`scraped_jobs` had a **suppression** bug, not a leakage one: the dedup lookup
was `{"job_hash": ...}` with no owner, so the first user to scrape a role
wrote rows that made those listings look like duplicates to everybody else,
who then silently never received them. Nothing errored, nothing leaked, and
the victim's results just came back short — which is precisely why
`test_one_users_scrape_does_not_suppress_the_listing_for_another` exists as
its own named test rather than being folded into "Alice cannot see Bob's
rows". Asserting only the leakage direction would have left the bug this
module actually had completely untested.

**jobspy is stubbed, for every test in this file, by an autouse fixture.** The
real `scrape_jobs` performs live HTTP against Indeed, LinkedIn and
ZipRecruiter. No test here may trigger a real scrape, and `_scrape_site`
swallows every exception per site — so a mis-wired stub would degrade to
"zero jobs found" rather than failing loudly. The scrape tests assert the stub
was actually called for that reason.

No MongoDB, no network. TestClient is constructed without `with`, so main.py's
lifespan (which would call ensure_indexes against a real Mongo) never runs —
the same arrangement tests/test_auth_router.py documents.
"""

import asyncio

import pytest
from fastapi.testclient import TestClient

import main
from modules.auth import service
from modules.auth import store as auth_store
from modules.job_scraping.services import dedup
from modules.job_scraping.services import scraper as scraper_service
from shared import mongodb
from tests.fake_mongo import install_fake_db

SCRAPE_URL = "/api/scraper/scrape"
LISTINGS_URL = "/api/scraper/listings"


# ── The jobspy stand-in ──


class _FakeFrame:
    """The two attributes `_scrape_site` uses of a pandas DataFrame."""

    def __init__(self, rows: list[dict]):
        self._rows = rows

    @property
    def empty(self) -> bool:
        return not self._rows

    def iterrows(self):
        return enumerate(self._rows)


class _StubJobspy:
    """Stands in for `jobspy.scrape_jobs`, which hits live job boards.

    Returns the same `rows` for every site, so the per-site fan-out in
    `scrape_for_roles` collapses back to one listing through its own internal
    dedup — the state a cross-run dedup test wants to start from.
    """

    def __init__(self):
        self.rows: list[dict] = []
        self.calls = 0

    def __call__(self, **kwargs):
        self.calls += 1
        return _FakeFrame([dict(row) for row in self.rows])


@pytest.fixture(autouse=True)
def jobspy(monkeypatch):
    stub = _StubJobspy()
    monkeypatch.setattr(scraper_service, "scrape_jobs", stub)
    return stub


def _posting(url: str, company: str = "Acme", role: str = "Python Developer") -> dict:
    """One row shaped like the jobspy output `normalize_jobspy_row` parses."""
    return {
        "company": company,
        "company_industry": "Software",
        "min_amount": 100000,
        "max_amount": 150000,
        "currency": "USD",
        "interval": "yearly",
        "location": "Remote",
        "job_type": "Full-time",
        "emails": "hr@example.com",
        "job_url": url,
        "title": role,
        "description": "Build things.",
        "site": "linkedin",
    }


# ── Users and seeding ──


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
    user = asyncio.run(auth_store.create_user(email, b"$2b$12$not-a-real-hash"))
    user_id = str(user["_id"])
    return User(user_id, service.create_access_token(user_id))


@pytest.fixture
def users(db):
    alice = _make_user("alice@example.com")
    bob = _make_user("bob@example.com")
    return alice, bob


def _seed_listing(user: User, url: str, **fields) -> str:
    """Insert one listing through the real writer, so the row is stamped
    exactly the way production stamps it. Returns its job_hash."""
    job = {
        "company_name": "Acme",
        "role": "Engineer",
        "job_apply_link": url,
        "search_role": "engineer",
        "source_site": "linkedin",
        "scraped_at": "2026-01-01T00:00:00+00:00",
    }
    job.update(fields)
    job["job_hash"] = dedup.generate_job_hash(job)
    asyncio.run(mongodb.save_scraped_jobs([job], user_id=user.id))
    return job["job_hash"]


def _hashes(body: dict) -> set:
    return {job["job_hash"] for job in body["jobs"]}


# ── The listings endpoint ──


def test_listings_returns_only_the_callers_jobs(client, users):
    alice, bob = users
    _seed_listing(alice, "https://boards.example.com/1", company_name="AliceCo")
    _seed_listing(alice, "https://boards.example.com/2", company_name="AliceCo Two")
    _seed_listing(bob, "https://boards.example.com/3", company_name="BobCo")

    alice_body = client.get(LISTINGS_URL, headers=alice.headers).json()
    bob_body = client.get(LISTINGS_URL, headers=bob.headers).json()

    assert alice_body["total"] == 2
    assert {j["company_name"] for j in alice_body["jobs"]} == {"AliceCo", "AliceCo Two"}
    assert bob_body["total"] == 1
    assert {j["company_name"] for j in bob_body["jobs"]} == {"BobCo"}


def test_listings_response_shape_is_unchanged(client, users):
    """Task 1.6 builds a frontend against these contracts: auth is the only
    thing this task was allowed to change about them.

    Includes the per-listing keys, not just the envelope: rows now carry a
    stored `user_id`, and returning raw documents would have leaked that
    storage detail into the payload as a new field.
    """
    alice, _ = users
    job_hash = _seed_listing(alice, "https://boards.example.com/1")

    body = client.get(LISTINGS_URL, headers=alice.headers).json()

    assert set(body) == {"total", "jobs"}
    assert "user_id" not in body["jobs"][0]
    assert body["jobs"][0]["job_hash"] == job_hash
    assert body["jobs"][0]["company_name"] == "Acme"
    assert isinstance(body["jobs"][0]["_id"], str)


def test_a_client_supplied_user_id_cannot_widen_the_scope(client, users):
    """`user_id` comes from the token and nowhere else: naming someone else's
    in the query string must change nothing. Query string only — this is a
    GET, so there is no body to test."""
    alice, bob = users
    _seed_listing(bob, "https://boards.example.com/bob", company_name="BobCo")
    _seed_listing(alice, "https://boards.example.com/alice", company_name="AliceCo")

    by_query = client.get(f"{LISTINGS_URL}?user_id={bob.id}", headers=alice.headers).json()

    assert by_query["total"] == 1
    assert by_query["jobs"][0]["company_name"] == "AliceCo"


def test_the_role_filter_narrows_within_the_caller_never_across(client, users):
    """`role` filters on `search_role`, and is ANDed with the owner rather
    than replacing the query — asking for a role only the other user searched
    must return nothing, not their rows."""
    alice, bob = users
    _seed_listing(bob, "https://boards.example.com/bob", search_role="rust engineer")
    _seed_listing(alice, "https://boards.example.com/alice", search_role="python developer")

    poached = client.get(f"{LISTINGS_URL}?role=rust engineer", headers=alice.headers).json()
    own = client.get(f"{LISTINGS_URL}?role=python developer", headers=alice.headers).json()

    assert poached["total"] == 0
    assert own["total"] == 1


def test_owner_can_still_read_their_own_listings(client, users):
    """The control. Without this, the isolation assertions above would also
    pass if scoping had simply broken the endpoint for everyone."""
    alice, _ = users
    _seed_listing(alice, "https://boards.example.com/1")

    response = client.get(LISTINGS_URL, headers=alice.headers)

    assert response.status_code == 200
    assert response.json()["total"] == 1


# ── The delete endpoint: 404, never 403 ──


def test_delete_another_users_listing_is_404_and_the_row_survives(client, users):
    """`job_hash` is md5 of a public job URL, so Alice does not need to have
    leaked Bob's hash — she can compute it from the posting. Ownership has to
    hold on its own, with the identifier assumed known."""
    alice, bob = users
    bob_hash = _seed_listing(bob, "https://boards.example.com/bob")
    assert bob_hash == dedup.generate_job_hash({"job_apply_link": "https://boards.example.com/bob"})

    response = client.delete(f"{LISTINGS_URL}/{bob_hash}", headers=alice.headers)

    assert response.status_code == 404, "must not be 403 — that would confirm the listing exists"
    assert client.get(LISTINGS_URL, headers=bob.headers).json()["total"] == 1


def test_deleting_a_hash_nobody_owns_is_indistinguishable(client, users):
    """Byte-identical answers, so a prober cannot tell a real listing they do
    not own from one that was never scraped."""
    alice, bob = users
    bob_hash = _seed_listing(bob, "https://boards.example.com/bob")

    real = client.delete(f"{LISTINGS_URL}/{bob_hash}", headers=alice.headers)
    fabricated = client.delete(f"{LISTINGS_URL}/{'f' * 32}", headers=alice.headers)

    assert real.status_code == fabricated.status_code == 404
    assert real.json() == fabricated.json()


def test_owner_can_still_delete_their_own_listing(client, users):
    alice, _ = users
    job_hash = _seed_listing(alice, "https://boards.example.com/1")

    response = client.delete(f"{LISTINGS_URL}/{job_hash}", headers=alice.headers)

    assert response.status_code == 200
    assert response.json() == {"status": "success", "message": "Job listing deleted"}
    assert client.get(LISTINGS_URL, headers=alice.headers).json()["total"] == 0


# ── The scrape endpoint, and the suppression bug ──


def test_scrape_saves_the_results_against_the_caller(client, users, jobspy):
    alice, bob = users
    jobspy.rows = [_posting("https://boards.example.com/42")]

    response = client.post(SCRAPE_URL, json={"roles": ["python developer"]}, headers=alice.headers)

    assert response.status_code == 200
    assert jobspy.calls > 0, "jobspy stub was never called — the pipeline did not run"
    assert response.json()["new_jobs"] == 1
    assert client.get(LISTINGS_URL, headers=alice.headers).json()["total"] == 1
    assert client.get(LISTINGS_URL, headers=bob.headers).json()["total"] == 0


def test_one_users_scrape_does_not_suppress_the_listing_for_another(client, users, jobspy):
    """**The suppression bug.** Not "Alice cannot see Bob's rows" — the
    opposite direction, and the one that used to be broken.

    With a global `{"job_hash": ...}` dedup lookup, Alice scraping this
    posting first writes a row that makes it read as a duplicate for Bob, who
    then never receives it. No error, no leak, no 403 — Bob's results are
    simply, invisibly short by one job. So the assertion that matters is that
    a listing Alice scraped is still *new* for Bob, and still lands in his
    listings.
    """
    alice, bob = users
    jobspy.rows = [_posting("https://boards.example.com/42", company="Acme")]

    alice_result = client.post(
        SCRAPE_URL, json={"roles": ["python developer"]}, headers=alice.headers
    ).json()
    bob_result = client.post(
        SCRAPE_URL, json={"roles": ["python developer"]}, headers=bob.headers
    ).json()

    assert alice_result["new_jobs"] == 1
    assert bob_result["total_found"] == 1
    assert bob_result["new_jobs"] == 1, (
        "Alice's scrape suppressed this listing for Bob — the dedup lookup is "
        "not scoped to the caller"
    )
    assert bob_result["duplicates_skipped"] == 0

    # And it is really stored for him, not merely reported as new.
    bob_listings = client.get(LISTINGS_URL, headers=bob.headers).json()
    alice_listings = client.get(LISTINGS_URL, headers=alice.headers).json()
    assert bob_listings["total"] == alice_listings["total"] == 1
    # Same job, same content hash, one row each — the hash stays
    # user-independent; only the lookup around it is scoped.
    assert _hashes(bob_listings) == _hashes(alice_listings)


def test_a_users_own_repeat_scrape_is_still_deduplicated(client, users, jobspy):
    """The mirror control for the test above. Per-user dedup must still be
    dedup: if scoping had simply stopped the lookup ever matching, the
    suppression assertion would pass for entirely the wrong reason and every
    user would re-save every listing on every scrape."""
    alice, _ = users
    jobspy.rows = [_posting("https://boards.example.com/42")]

    first = client.post(SCRAPE_URL, json={"roles": ["python developer"]}, headers=alice.headers).json()
    second = client.post(SCRAPE_URL, json={"roles": ["python developer"]}, headers=alice.headers).json()

    assert first["new_jobs"] == 1
    assert second["total_found"] == 1
    assert second["new_jobs"] == 0, "the caller's own prior scrape must still dedupe"
    assert second["duplicates_skipped"] == 1
    assert client.get(LISTINGS_URL, headers=alice.headers).json()["total"] == 1


def test_scrape_response_carries_no_storage_fields(client, users, jobspy):
    """The saved rows are copies (shared/mongodb.py:save_scraped_jobs), so
    neither the owner id nor the `_id` Motor injects on insert may appear in
    the jobs handed back to the caller — an ObjectId has no JSON encoder, and
    this response is the dict that gets serialized."""
    alice, _ = users
    jobspy.rows = [_posting("https://boards.example.com/42")]

    body = client.post(
        SCRAPE_URL, json={"roles": ["python developer"]}, headers=alice.headers
    ).json()

    assert body["jobs"]
    for job in body["jobs"]:
        assert "user_id" not in job
        assert "_id" not in job
        assert job["job_hash"]


# ── Auth is actually required ──


@pytest.mark.parametrize(
    "method,url,kwargs",
    [
        ("post", SCRAPE_URL, {"json": {"roles": ["python developer"]}}),
        ("get", LISTINGS_URL, {}),
        ("delete", f"{LISTINGS_URL}/{'a' * 32}", {}),
    ],
)
def test_scraper_routes_require_a_token(client, users, jobspy, method, url, kwargs):
    anonymous = getattr(client, method)(url, **kwargs)
    garbage = getattr(client, method)(
        url, headers={"Authorization": "Bearer not-a-jwt"}, **kwargs
    )

    assert anonymous.status_code == 401, f"{method.upper()} {url} is reachable without a token"
    assert garbage.status_code == 401
    # Belt and braces on the "no real scrape" rule: rejection must happen in
    # the dependency, before the handler (and jobspy) is ever reached.
    assert jobspy.calls == 0
