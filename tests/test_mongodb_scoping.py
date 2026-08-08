"""The invariant Task 1.5a exists to protect: every query shared/mongodb.py
issues is scoped to exactly one user.

This is written as a *systematic sweep* rather than one test per function, on
purpose. The failure mode being guarded against is not "function #7 is wrong
today" — it is "someone adds function #22 next month and forgets". So the
module's data-access functions are discovered by reflection, and:

  * `test_every_data_access_function_is_covered` fails if a discovered
    function is in neither CALL_TABLE nor DEFERRED_TO_LATER_TASKS. A new
    function cannot be added to this module without either being exercised
    here or being explicitly, visibly opted out.
  * `test_user_id_is_a_required_keyword_only_argument` pins the calling
    convention, so `user_id` can never be filled positionally by a
    client-supplied id.
  * `test_every_query_is_scoped_to_the_caller` runs each function against the
    recording fake and asserts every filter it issued, every document it
    inserted and every aggregate pipeline it ran carries the caller's
    `user_id`.

Together those three mean a newly added unscoped function fails the suite
three different ways, and the only way to make it pass is to scope it.

No MongoDB and no network: tests/fake_mongo.py stands in for the database,
installed by monkeypatching the `shared.mongodb.get_db` module attribute —
the same technique tests/test_auth_router.py uses for modules.auth.store.
"""

import inspect
from datetime import datetime, timedelta, timezone

import pytest

from shared import mongodb
from tests.fake_mongo import install_fake_db

# The caller's id, as the routers pass it: str(current_user["_id"]).
USER_ID = "6a76db085601ae5c18e7143d"

# A second, valid-looking id. Used to prove `user_id` is taken from the
# parameter and never from caller-supplied payload data.
OTHER_USER_ID = "6a76db085601ae5c18e7143e"

# Client-supplied identifiers. APP_ID must be a syntactically valid ObjectId,
# because the functions that take one call ObjectId() on it.
APP_ID = "6a76db085601ae5c18e71440"
BATCH_ID = "0a1b2c3d-4e5f-6071-8293-a4b5c6d7e8f9"

RANGE_START = datetime(2026, 1, 1, tzinfo=timezone.utc)
RANGE_END = RANGE_START + timedelta(days=30)


# Not data access — no user to scope to. Kept as an explicit list rather than
# a name-prefix rule so that adding infrastructure is a deliberate act.
INFRASTRUCTURE = frozenset({"close_db", "ensure_indexes"})

# Functions Task 1.5a deliberately does NOT scope, each owned by a later
# sub-task (see the brief's "Explicitly OUT of scope"). Listed by name so they
# are excluded on purpose rather than by oversight: anything *not* in this set
# must appear in CALL_TABLE below, so a newly added function is opted in by
# default and can only be opted out by editing this constant — a visible,
# reviewable act rather than a silent omission. Emptying this set is part of
# the definition of done for Task 1.5b.
DEFERRED_TO_LATER_TASKS = frozenset({
    "save_form_session",       # form_sessions     -> Task 1.5b
    "get_form_session",
    "update_form_session",
    "delete_form_session",
    "list_form_sessions",
    "save_form_application",   # form_applications -> Task 1.5b
    "get_form_applications",
})

# Every function that must be scoped, with the arguments needed to call it
# (everything except `user_id`, which the harness supplies).
CALL_TABLE: dict[str, dict] = {
    # batches
    "save_batch": {"batch_id": BATCH_ID, "drafts": []},
    "get_batch": {"batch_id": BATCH_ID},
    "update_batch_status": {"batch_id": BATCH_ID, "status": "completed"},
    "update_batch_drafts": {"batch_id": BATCH_ID, "drafts": []},
    # applications
    "save_application": {"record": {"company_name": "Acme", "status": "applied"}},
    "get_applications": {},
    "get_application": {"app_id": APP_ID},
    "update_application_status": {"app_id": APP_ID, "status": "rejected"},
    "delete_application": {"app_id": APP_ID},
    "get_dashboard_stats": {},
    "get_applications_by_date_range": {"start_date": RANGE_START, "end_date": RANGE_END},
    # reapplications
    "save_reapplication": {"record": {"company_name": "Acme", "status": "sent"}},
}

# Extra argument combinations for the functions with optional filters. These
# are not a second inventory — every name here is already in CALL_TABLE — they
# exist because an optional filter is a plausible place for the scope to get
# dropped (e.g. a `search` that replaces the query dict instead of extending
# it, or an `$or` that ends up as the whole query).
FILTER_VARIANTS: list[tuple[str, dict]] = [
    ("get_applications", {"status": "applied"}),
    ("get_applications", {"company": "Acme"}),
    ("get_applications", {"search": "engineer"}),
    ("get_applications", {"status": "applied", "company": "Acme", "search": "engineer"}),
    ("get_applications", {"skip": 10, "limit": 5}),
    (
        "get_applications_by_date_range",
        {"start_date": RANGE_START, "end_date": RANGE_END, "status": "applied"},
    ),
]


def _discovered_functions() -> set[str]:
    """Every public async function defined in shared.mongodb itself.

    Async, because Motor's API is: a synchronous data-access function in this
    module could not await a collection call, so there is nothing for a sync
    helper to leave unscoped. `get_db` is sync and therefore not discovered.
    """
    return {
        name
        for name, obj in inspect.getmembers(mongodb, inspect.iscoroutinefunction)
        if not name.startswith("_") and obj.__module__ == mongodb.__name__
    }


def _assert_operation_is_scoped(operation, user_id: str) -> None:
    if operation.kind == "aggregate":
        matches = [stage["$match"] for stage in operation.pipeline if "$match" in stage]
        assert matches, (
            f"aggregate on {operation.collection} has no $match stage — "
            f"it groups across every tenant: {operation.pipeline!r}"
        )
        assert any(match.get("user_id") == user_id for match in matches), (
            f"aggregate on {operation.collection} never $matches on the caller's "
            f"user_id: {operation.pipeline!r}"
        )
    elif operation.document is not None:
        assert operation.document.get("user_id") == user_id, (
            f"{operation.kind} into {operation.collection} stored no user_id "
            f"(document: {operation.document!r}) — the row would be unowned"
        )
    else:
        assert operation.filter.get("user_id") == user_id, (
            f"{operation.kind} on {operation.collection} is not scoped to the "
            f"caller (filter: {operation.filter!r})"
        )


async def _call_and_collect(monkeypatch, name: str, kwargs: dict, user_id: str = USER_ID):
    db = install_fake_db(monkeypatch)
    await getattr(mongodb, name)(**kwargs, user_id=user_id)
    return db


# ── 1. Coverage: a new function cannot slip through unnoticed ──


def test_every_data_access_function_is_covered():
    """The load-bearing test of this file. Anything defined in
    shared/mongodb.py that is neither infrastructure nor explicitly deferred
    must be exercised by CALL_TABLE below — so adding function #22 without
    scoping it fails here first, before anyone has to notice by hand."""
    discovered = _discovered_functions() - INFRASTRUCTURE
    expected = set(CALL_TABLE) | DEFERRED_TO_LATER_TASKS

    missing = discovered - expected
    assert not missing, (
        f"shared/mongodb.py defines {sorted(missing)}, which no scoping test covers. "
        "Add each to CALL_TABLE (and give it a keyword-only user_id), or — only if it "
        "belongs to a later sub-task — to DEFERRED_TO_LATER_TASKS."
    )

    stale = expected - discovered
    assert not stale, (
        f"{sorted(stale)} is listed here but no longer exists in shared/mongodb.py. "
        "Remove the stale entry so this table keeps describing the real module."
    )


def test_deferred_functions_are_not_silently_scoped_by_accident():
    """DEFERRED_TO_LATER_TASKS is an opt-out list, and an opt-out list that
    goes stale is worse than none. If a later task scopes one of these, this
    fails and forces it to move into CALL_TABLE where it gets real coverage."""
    for name in sorted(DEFERRED_TO_LATER_TASKS):
        signature = inspect.signature(getattr(mongodb, name))
        assert "user_id" not in signature.parameters, (
            f"{name} now takes a user_id, so it is no longer deferred — move it from "
            "DEFERRED_TO_LATER_TASKS into CALL_TABLE."
        )


# ── 2. Calling convention ──


@pytest.mark.parametrize("name", sorted(CALL_TABLE))
def test_user_id_is_a_required_keyword_only_argument(name):
    """Keyword-only and required. Positional would let a client-supplied
    identifier land in the owner slot through nothing worse than an argument
    reorder; a default would let a caller forget it entirely."""
    parameters = inspect.signature(getattr(mongodb, name)).parameters
    assert "user_id" in parameters, f"{name} takes no user_id — its queries cannot be scoped"

    user_id = parameters["user_id"]
    assert user_id.kind is inspect.Parameter.KEYWORD_ONLY, (
        f"{name}'s user_id must be keyword-only (declare it after a bare `*`)"
    )
    assert user_id.default is inspect.Parameter.empty, (
        f"{name}'s user_id must be required — a default makes forgetting it silent"
    )


# ── 3. Behaviour: every query actually carries the caller ──


@pytest.mark.parametrize("name", sorted(CALL_TABLE))
async def test_every_query_is_scoped_to_the_caller(monkeypatch, name):
    db = await _call_and_collect(monkeypatch, name, CALL_TABLE[name])

    assert db.operations, f"{name} issued no database operation at all"
    for operation in db.operations:
        _assert_operation_is_scoped(operation, USER_ID)


@pytest.mark.parametrize(
    "name,kwargs", FILTER_VARIANTS, ids=[f"{n}-{sorted(k)}" for n, k in FILTER_VARIANTS]
)
async def test_optional_filters_never_drop_the_scope(monkeypatch, name, kwargs):
    db = await _call_and_collect(monkeypatch, name, kwargs)

    assert db.operations
    for operation in db.operations:
        _assert_operation_is_scoped(operation, USER_ID)


# ── 4. The owner comes from the token, never from the payload ──


@pytest.mark.parametrize("name", ["save_application", "save_reapplication"])
async def test_writes_take_user_id_from_the_argument_not_the_record(monkeypatch, name):
    """Both writers accept a caller-built `record` dict. If a `user_id` in
    that dict could win, any request body field that reaches the record would
    become a way to write rows into someone else's account."""
    db = install_fake_db(monkeypatch)

    await getattr(mongodb, name)({"user_id": OTHER_USER_ID, "company_name": "Acme"}, user_id=USER_ID)

    inserts = [op for op in db.operations if op.kind == "insert_one"]
    assert len(inserts) == 1
    assert inserts[0].document["user_id"] == USER_ID


async def test_save_application_does_not_mutate_the_callers_record(monkeypatch):
    """The routers pass a dict they build inline today, but a writer that
    edits its argument is a trap for the first caller that reuses one."""
    install_fake_db(monkeypatch)
    record = {"company_name": "Acme"}

    await mongodb.save_application(record, user_id=USER_ID)

    assert record == {"company_name": "Acme"}


# ── 5. The by-id lookups: another user's row is simply not there ──


@pytest.mark.parametrize(
    "name,kwargs",
    [
        ("get_batch", {"batch_id": BATCH_ID}),
        ("get_application", {"app_id": APP_ID}),
        ("update_application_status", {"app_id": APP_ID, "status": "rejected"}),
        ("delete_application", {"app_id": APP_ID}),
        ("update_batch_status", {"batch_id": BATCH_ID, "status": "completed"}),
        ("update_batch_drafts", {"batch_id": BATCH_ID, "drafts": []}),
    ],
)
async def test_lookups_by_client_supplied_id_miss_another_users_row(monkeypatch, name, kwargs):
    """Seeded with a row that exists and is owned by someone else, each
    by-id function must report exactly what it reports for a row that does
    not exist (None / False) — that indistinguishability is what lets the
    routes answer 404 rather than 403."""
    db = install_fake_db(monkeypatch)
    db.applications.documents.append(
        {"_id": mongodb.ObjectId(APP_ID), "user_id": OTHER_USER_ID, "status": "applied"}
    )
    db.batches.documents.append(
        {"_id": BATCH_ID, "user_id": OTHER_USER_ID, "drafts": [{"draft_id": "d1"}]}
    )

    result = await getattr(mongodb, name)(**kwargs, user_id=USER_ID)

    assert not result, f"{name} reached a row owned by {OTHER_USER_ID}"


async def test_update_and_delete_leave_another_users_row_untouched(monkeypatch):
    db = install_fake_db(monkeypatch)
    victim = {
        "_id": mongodb.ObjectId(APP_ID),
        "user_id": OTHER_USER_ID,
        "status": "applied",
    }
    db.applications.documents.append(victim)

    await mongodb.update_application_status(APP_ID, "rejected", user_id=USER_ID)
    await mongodb.delete_application(APP_ID, user_id=USER_ID)

    assert db.applications.documents == [victim]
    assert victim["status"] == "applied"


async def test_a_users_own_row_is_still_reachable(monkeypatch):
    """The mirror of the tests above: scoping must not have turned into
    'nothing is ever found', which would pass every isolation assertion for
    entirely the wrong reason."""
    db = install_fake_db(monkeypatch)
    db.applications.documents.append(
        {"_id": mongodb.ObjectId(APP_ID), "user_id": USER_ID, "status": "applied"}
    )
    db.batches.documents.append({"_id": BATCH_ID, "user_id": USER_ID, "drafts": []})

    assert await mongodb.get_application(APP_ID, user_id=USER_ID) is not None
    assert await mongodb.get_batch(BATCH_ID, user_id=USER_ID) is not None
    assert await mongodb.update_application_status(APP_ID, "rejected", user_id=USER_ID) is True
    assert await mongodb.delete_application(APP_ID, user_id=USER_ID) is True


async def test_update_application_status_reports_success_for_an_unchanged_status(monkeypatch):
    """Regression net for the matched_count/modified_count switch: re-setting
    a status to the value it already holds is a successful update of a row
    the caller owns, not a 404."""
    db = install_fake_db(monkeypatch)
    db.applications.documents.append(
        {"_id": mongodb.ObjectId(APP_ID), "user_id": USER_ID, "status": "applied"}
    )

    # Same status, and the fake reports modified_count=0 when nothing changed
    # (updated_at is what makes the real driver report 1 — which is exactly
    # why relying on modified_count was fragile).
    result = await mongodb.update_application_status(APP_ID, "applied", user_id=USER_ID)

    assert result is True


# ── 6. The dashboard aggregate ──


async def test_dashboard_stats_counts_only_the_callers_rows(monkeypatch):
    db = install_fake_db(monkeypatch)
    now = datetime.now(timezone.utc)
    db.applications.documents.extend([
        {"_id": mongodb.ObjectId(), "user_id": USER_ID, "status": "applied", "applied_at": now},
        {"_id": mongodb.ObjectId(), "user_id": USER_ID, "status": "failed", "applied_at": now},
        {"_id": mongodb.ObjectId(), "user_id": OTHER_USER_ID, "status": "applied", "applied_at": now},
        {"_id": mongodb.ObjectId(), "user_id": OTHER_USER_ID, "status": "rejected", "applied_at": now},
    ])

    stats = await mongodb.get_dashboard_stats(user_id=USER_ID)

    assert stats["total"] == 2
    assert stats["sent"] == 1
    assert stats["failed"] == 1
    assert stats["rejected"] == 0
    assert stats["by_status"] == {"applied": 1, "failed": 1}
