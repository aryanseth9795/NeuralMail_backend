"""The invariant Tasks 1.5a, 1.5b and 1.5c exist to protect: every query
shared/mongodb.py issues is scoped to exactly one user.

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

All of which is worth exactly as much as the module's monopoly on data
access. It only sweeps `shared/mongodb.py`, so a collection queried from
somewhere else is simply invisible to it — which is what `scraped_jobs` was
until Task 1.5c moved it in here from two private `_get_collection()` helpers
under `modules/job_scraping/`. If a future collection grows its own back
door, these tests will stay green while saying nothing.

No MongoDB and no network: tests/fake_mongo.py stands in for the database,
installed by monkeypatching the `shared.mongodb.get_db` module attribute —
the same technique tests/test_auth_router.py uses for modules.auth.store.
"""

import copy
import inspect
from datetime import datetime, timedelta, timezone
from typing import NamedTuple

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
PREVIEW_ID = "b1c2d3e4-f5a6-7081-9203-a4b5c6d7e8fa"
# md5 of a public job URL — the shape dedup.generate_job_hash produces, and
# the most exposed client-supplied identifier in the codebase: an attacker can
# compute it from the posting rather than having to obtain it.
JOB_HASH = "9f2c8a1d4b6e7031f5a9c2d8e4b70316"

RANGE_START = datetime(2026, 1, 1, tzinfo=timezone.utc)
RANGE_END = RANGE_START + timedelta(days=30)


# Not data access — no user to scope to. Kept as an explicit list rather than
# a name-prefix rule so that adding infrastructure is a deliberate act.
INFRASTRUCTURE = frozenset({"close_db", "ensure_indexes"})

# Functions a later sub-task deliberately does not scope yet (see the
# relevant brief's "Explicitly OUT of scope"). Listed by name so they are
# excluded on purpose rather than by oversight: anything *not* in this set
# must appear in CALL_TABLE below, so a newly added function is opted in by
# default and can only be opted out by editing this constant — a visible,
# reviewable act rather than a silent omission.
#
# Empty as of Task 1.5b: the `form_sessions` functions that used to be listed
# here (save_form_session, list_form_sessions) now have real coverage in
# CALL_TABLE, and their five dead siblings (get_form_session,
# update_form_session, delete_form_session, save_form_application,
# get_form_applications) were deleted from shared/mongodb.py — git grep found
# zero callers for any of them repo-wide. Kept as a frozenset() rather than
# removed outright so the next sub-task that needs to defer something has an
# obvious place to add it.
DEFERRED_TO_LATER_TASKS = frozenset()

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
    "get_application_analytics": {},
    "get_applications_by_date_range": {"start_date": RANGE_START, "end_date": RANGE_END},
    # reapplications
    "save_reapplication": {"record": {"company_name": "Acme", "status": "sent"}},
    # form_sessions
    "save_form_session": {"preview_id": PREVIEW_ID, "data": {"form_url": "https://forms.example.com/x"}},
    "list_form_sessions": {},
    # scraped_jobs
    "scraped_job_exists": {"job_hash": JOB_HASH},
    "save_scraped_jobs": {"jobs": [{"job_hash": JOB_HASH, "company_name": "Acme"}]},
    "get_scraped_jobs": {},
    "delete_scraped_job": {"job_hash": JOB_HASH},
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
    ("list_form_sessions", {"skip": 5, "limit": 2}),
    ("get_scraped_jobs", {"role": "python developer"}),
    ("get_scraped_jobs", {"skip": 10, "limit": 5}),
    ("get_scraped_jobs", {"role": "python developer", "skip": 10, "limit": 5}),
]

class Write(NamedTuple):
    """One write function's poison call: the arguments to make it, and how
    many write operations making it must produce.

    `operations` is pinned because "every document written is owned by the
    caller" says nothing about a call that writes a *document too many*. A
    stray second insert, correctly owned, is still a bug — a duplicated row,
    or a write to a collection the function was never meant to touch.
    """

    kwargs: dict
    operations: int


# Call arguments whose *caller-supplied payload* carries someone else's
# user_id, one per write function in the module — where "write" means insert
# *or* update. Used twice below: to prove the argument beats the payload, and
# to prove the writer does not edit the caller's dicts. Kept separate from
# CALL_TABLE because these are not a second inventory —
# test_every_write_function_is_poison_tested discovers the real list of
# writers by running CALL_TABLE and asserts this table matches it, so a new
# writer cannot be added without landing here too.
POISONED_WRITES: dict[str, Write] = {
    "save_batch": Write(
        {
            # save_batch builds its own document rather than splatting a caller
            # dict, so the poison has to go where a caller dict actually reaches
            # it: inside `drafts`. The assertion is that nothing is ever lifted
            # out of there into the owner slot.
            "batch_id": BATCH_ID,
            "drafts": [{"draft_id": "d1", "user_id": OTHER_USER_ID}],
        },
        1,
    ),
    "save_application": Write({"record": {"user_id": OTHER_USER_ID, "company_name": "Acme"}}, 1),
    "save_reapplication": Write({"record": {"user_id": OTHER_USER_ID, "company_name": "Acme"}}, 1),
    "save_form_session": Write(
        {
            "preview_id": PREVIEW_ID,
            "data": {"user_id": OTHER_USER_ID, "form_url": "https://forms.example.com/x"},
        },
        1,
    ),
    "save_scraped_jobs": Write(
        {
            "jobs": [
                {"user_id": OTHER_USER_ID, "job_hash": JOB_HASH, "company_name": "Acme"},
                {"user_id": OTHER_USER_ID, "job_hash": "0" * 32, "company_name": "Globex"},
            ]
        },
        2,
    ),
    # The three updaters. They reach this table because an update's `$set` body
    # is a written document too — the fake records it, so the discovery below
    # classifies them as writers automatically rather than by anyone
    # remembering. Only `update_batch_drafts` actually carries a poisoned
    # `user_id`, nested in `drafts` the same way save_batch's poison is nested —
    # `update_batch_status` and `update_application_status` take nothing but a
    # scalar `status` string, so there is no dict in their payload for a
    # `user_id` to hide in at all, and they are here only so the derived-writer
    # check above has something to match against. Today all three `$set` only
    # *named* fields, so no payload could reach the owner slot regardless of
    # which of these three actually carries one; the moment one is rewritten as
    # `{"$set": {**payload}}`, the poison bites.
    "update_batch_status": Write({"batch_id": BATCH_ID, "status": "completed"}, 1),
    "update_batch_drafts": Write(
        {"batch_id": BATCH_ID, "drafts": [{"draft_id": "d1", "user_id": OTHER_USER_ID}]}, 1
    ),
    "update_application_status": Write({"app_id": APP_ID, "status": "rejected"}, 1),
}


def _is_async_callable(obj) -> bool:
    """Coroutine functions *and* async generator functions.

    Both, because they are disjoint categories in `inspect` and only the first
    is obvious: `inspect.iscoroutinefunction` returns False for
    `async def ... yield ...`, which is exactly the shape a streaming reader
    would take —

        async def iter_applications(*, since):
            async for doc in db.applications.find({}):   # unscoped
                yield doc

    — and this module currently returns whole lists, so a streaming reader is
    a plausible next addition. Checking only iscoroutinefunction would leave
    one invisible to all three layers of this sweep at once.
    """
    return inspect.iscoroutinefunction(obj) or inspect.isasyncgenfunction(obj)


def _discovered_functions() -> set[str]:
    """Every public async data-access function defined in shared.mongodb itself.

    Two exclusions, both deliberate:

    * **Sync functions.** Motor's API is awaitable, so a synchronous function
      in this module cannot issue a query at all. `get_db` is the only one and
      it opens the connection rather than reading through it.
    * **Underscore-prefixed helpers.** A private helper is only reachable
      through a public function, and the behavioural layer records *every*
      operation a public call produces — including the ones its helpers issue
      — so an unscoped query inside a private helper still fails
      `test_every_query_is_scoped_to_the_caller`. Requiring private helpers in
      CALL_TABLE would instead demand they be independently callable, which is
      not a constraint worth imposing. A private helper that no public
      function calls is dead code, and this file is not the thing that should
      catch that.
    """
    return {
        name
        for name, obj in inspect.getmembers(mongodb, _is_async_callable)
        if not name.startswith("_") and obj.__module__ == mongodb.__name__
    }


# The two operations that create a document outright. Everything else that
# carries one is an update, whose document is a `$set` body — a different
# question, answered by _assert_document_owner below.
INSERT_KINDS = frozenset({"insert_one", "insert_many"})


def _is_write(operation) -> bool:
    """Anything that puts field values into the database. Inserts and updates
    both qualify: an update is not a read that happens to write, it is a write
    whose payload can carry an owner just as an insert's can."""
    return operation.document is not None


def _assert_document_owner(operation, user_id: str) -> None:
    """The owner rule for a written document, in both shapes it arrives in.

    An **insert** must stamp the caller: a row with no `user_id` is unowned and
    every scoped query will miss it forever.

    An **update's `$set` body** must not *re*assign one. Absent is the correct
    and normal case — ownership was settled at insert. Present-and-equal is a
    harmless no-op. Present-and-different is the interesting one: it hands a
    row the caller legitimately owns to another account, which no filter can
    prevent, because the filter matched perfectly.
    """
    if operation.kind in INSERT_KINDS:
        assert operation.document.get("user_id") == user_id, (
            f"{operation.kind} into {operation.collection} stored no user_id "
            f"(document: {operation.document!r}) — the row would be unowned"
        )
    else:
        assert operation.document.get("user_id", user_id) == user_id, (
            f"{operation.kind} on {operation.collection} $sets user_id to "
            f"{operation.document.get('user_id')!r} (body: {operation.document!r}) — "
            "that gives one of the caller's own rows away to another account"
        )


def _assert_operation_is_scoped(operation, user_id: str) -> None:
    """Note the deliberate lack of an `elif` between the filter check and the
    document check. An update has **both**, and they answer different
    questions — "can I reach this row" and "what am I writing into it". An
    earlier version branched on `document is not None` and so silently stopped
    checking the filter the moment updates started recording a body.
    """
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
        return

    if operation.filter is not None:
        assert operation.filter.get("user_id") == user_id, (
            f"{operation.kind} on {operation.collection} is not scoped to the "
            f"caller (filter: {operation.filter!r})"
        )
    if operation.document is not None:
        _assert_document_owner(operation, user_id)


async def _call_and_collect(monkeypatch, name: str, kwargs: dict, user_id: str = USER_ID):
    db = install_fake_db(monkeypatch)
    function = getattr(mongodb, name)

    # Deep-copied because tests/fake_mongo.py reproduces the driver's habit of
    # writing the generated `_id` into the caller's dict in place. Every writer
    # copies before inserting, so nothing mutates CALL_TABLE today — but the
    # day one stops, an `_id` would settle into a shared nested payload here
    # and leak into every later test in file order, as a failure nowhere near
    # its cause.
    kwargs = copy.deepcopy(kwargs)

    if inspect.isasyncgenfunction(function):
        # Drained rather than awaited, so a streaming reader added later can go
        # straight into CALL_TABLE instead of forcing whoever adds it to
        # restructure this harness (and be tempted to skip it instead).
        async for _ in function(**kwargs, user_id=user_id):
            pass
    else:
        await function(**kwargs, user_id=user_id)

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


async def test_every_write_function_is_poison_tested(monkeypatch):
    """Keeps POISONED_WRITES honest by *discovery*, not by hand.

    The predecessor of this test named two functions in a parametrize list and
    called them with a single positional `record`. That shape is why
    save_form_session — whose payload is a second argument, `data` — was
    skipped when Task 1.5b added it, leaving the invariant implemented but
    unpinned for a whole function. A hand-maintained list of writers fails
    silently in exactly that way: nothing goes red, the coverage just quietly
    stops growing.

    So the list is derived instead. Every CALL_TABLE entry is run against the
    recording fake, and anything that writes a document — an insert's document
    or an update's `$set` body, `_is_write` does not distinguish — is by
    definition a write function and must appear in POISONED_WRITES below.

    Reaching updates was a second round of exactly the same lesson. This test
    shipped deriving from `operation.document`, which sounded exhaustive, while
    the fake recorded nothing but the *filter* for `update_one` — so the three
    updaters were classified as reads and the derivation quietly returned five
    names instead of eight. A discovery rule is only as wide as what the
    recorder records.
    """
    writers = set()
    for name, kwargs in CALL_TABLE.items():
        db = await _call_and_collect(monkeypatch, name, kwargs)
        if any(_is_write(operation) for operation in db.operations):
            writers.add(name)

    assert writers == set(POISONED_WRITES), (
        f"writers discovered by running CALL_TABLE: {sorted(writers)}; "
        f"writers covered by POISONED_WRITES: {sorted(POISONED_WRITES)}. "
        "Every function that inserts a document or $sets one must be "
        "poison-tested — add it to POISONED_WRITES with a payload carrying "
        "OTHER_USER_ID."
    )


@pytest.mark.parametrize("name", sorted(POISONED_WRITES))
async def test_writes_take_user_id_from_the_argument_not_the_payload(monkeypatch, name):
    """The invariant the whole phase rests on: a `user_id` sitting in a
    caller-supplied payload must never beat the `user_id` argument.

    If it could, any request field that reaches a stored record — a scraped
    row, a form answer, an application draft — becomes a way to write into
    somebody else's account. For an update the damage runs the other way and
    is easy to overlook: the filter matches perfectly, because the row really
    is the caller's, and the `$set` then signs it over to someone else.

    Every document the call writes is checked, not just the first, so a batch
    insert cannot smuggle an unowned row in behind a correctly-owned one — and
    the *number* of writes is pinned too, so it cannot smuggle one in behind a
    correctly-owned one either.
    """
    db = install_fake_db(monkeypatch)
    write = POISONED_WRITES[name]

    # Deep-copied because the next test proves writers *don't* mutate their
    # arguments — and a writer that does must not be able to corrupt the
    # shared table on its way to failing that one.
    await getattr(mongodb, name)(**copy.deepcopy(write.kwargs), user_id=USER_ID)

    writes = [op for op in db.operations if _is_write(op)]
    assert len(writes) == write.operations, (
        f"{name} issued {len(writes)} write operation(s), expected "
        f"{write.operations}: {[(op.kind, op.collection) for op in writes]}"
    )
    for operation in writes:
        _assert_document_owner(operation, USER_ID)


@pytest.mark.parametrize("name", sorted(POISONED_WRITES))
async def test_writes_do_not_mutate_the_callers_payload(monkeypatch, name):
    """A writer that edits its argument is a trap for the first caller that
    reuses one — and for save_scraped_jobs it is a live bug rather than a
    hypothetical: Motor's insert_many writes `_id: ObjectId` into every dict
    it is handed, and scrape_for_roles returns those same dicts in the HTTP
    response, where an ObjectId has no JSON encoder. tests/fake_mongo.py
    reproduces that in-place injection on purpose, so this assertion has
    something real to catch."""
    install_fake_db(monkeypatch)
    payload = copy.deepcopy(POISONED_WRITES[name].kwargs)

    await getattr(mongodb, name)(**payload, user_id=USER_ID)

    assert payload == POISONED_WRITES[name].kwargs, f"{name} modified the arguments it was given"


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
        # job_hash is not merely leakable like the two ids above — it is md5
        # of a public job URL, so an attacker computes it rather than
        # obtaining it. `scraped_job_exists` returning True across users would
        # be the suppression bug; `delete_scraped_job` returning True would be
        # destruction of someone else's row.
        ("scraped_job_exists", {"job_hash": JOB_HASH}),
        ("delete_scraped_job", {"job_hash": JOB_HASH}),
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
    db.scraped_jobs.documents.append(
        {"_id": mongodb.ObjectId(), "user_id": OTHER_USER_ID, "job_hash": JOB_HASH}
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
    listing = {"_id": mongodb.ObjectId(), "user_id": OTHER_USER_ID, "job_hash": JOB_HASH}
    db.scraped_jobs.documents.append(listing)

    await mongodb.update_application_status(APP_ID, "rejected", user_id=USER_ID)
    await mongodb.delete_application(APP_ID, user_id=USER_ID)
    await mongodb.delete_scraped_job(JOB_HASH, user_id=USER_ID)

    assert db.applications.documents == [victim]
    assert victim["status"] == "applied"
    assert db.scraped_jobs.documents == [listing]


async def test_a_users_own_row_is_still_reachable(monkeypatch):
    """The mirror of the tests above: scoping must not have turned into
    'nothing is ever found', which would pass every isolation assertion for
    entirely the wrong reason."""
    db = install_fake_db(monkeypatch)
    db.applications.documents.append(
        {"_id": mongodb.ObjectId(APP_ID), "user_id": USER_ID, "status": "applied"}
    )
    db.batches.documents.append({"_id": BATCH_ID, "user_id": USER_ID, "drafts": []})
    db.scraped_jobs.documents.append(
        {"_id": mongodb.ObjectId(), "user_id": USER_ID, "job_hash": JOB_HASH}
    )

    assert await mongodb.get_application(APP_ID, user_id=USER_ID) is not None
    assert await mongodb.get_batch(BATCH_ID, user_id=USER_ID) is not None
    assert await mongodb.update_application_status(APP_ID, "rejected", user_id=USER_ID) is True
    assert await mongodb.delete_application(APP_ID, user_id=USER_ID) is True
    # Dedup must still recognise the caller's *own* prior scrape: scoping that
    # made every lookup miss would pass every isolation assertion above while
    # quietly turning deduplication off.
    assert await mongodb.scraped_job_exists(JOB_HASH, user_id=USER_ID) is True
    assert await mongodb.delete_scraped_job(JOB_HASH, user_id=USER_ID) is True


class _FrozenClock:
    """Stands in for shared.mongodb's `datetime`, exposing only `now()` —
    the one thing update_application_status uses it for."""

    def __init__(self, instant: datetime):
        self._instant = instant

    def now(self, tz=None) -> datetime:
        return self._instant


async def test_update_application_status_reports_a_match_not_a_modification(monkeypatch):
    """Pins `matched_count` over `modified_count` at the only point where the
    two actually differ.

    Getting here takes a frozen clock, and that is the whole point. The same
    `$set` always writes a fresh `updated_at`, so in ordinary use the document
    *does* change and both implementations agree — which is why the naive
    version of this test ("re-set a status to its current value, assert True")
    pins nothing at all: it passes just as happily against
    `modified_count > 0`.

    The two diverge only when the write is a genuine no-op: same status *and*
    same `updated_at`. Freezing the clock and seeding that exact timestamp
    constructs it. In production this is the sub-millisecond double-submit
    case, not the everyday one — narrow, but it is the boundary that shows
    what the function is really being asked. "Did I find a row this user
    owns" is the question behind the route's 404; "did anything change" never
    was.
    """
    frozen = datetime(2026, 3, 4, 5, 6, 7, tzinfo=timezone.utc)
    monkeypatch.setattr(mongodb, "datetime", _FrozenClock(frozen))

    db = install_fake_db(monkeypatch)
    db.applications.documents.append({
        "_id": mongodb.ObjectId(APP_ID),
        "user_id": USER_ID,
        "status": "applied",
        "updated_at": frozen,
    })

    result = await mongodb.update_application_status(APP_ID, "applied", user_id=USER_ID)

    update = next(op for op in db.operations if op.kind == "update_one")
    assert update.filter["user_id"] == USER_ID

    # Guard the guard. Replay the identical write and assert the fake really
    # does report it as matched-but-unmodified. Without this, a future change
    # to the fake's modified_count bookkeeping would silently turn the
    # assertion below back into the non-discriminating version it replaced —
    # green, and pinning nothing.
    replay = await db.applications.update_one(
        {"_id": mongodb.ObjectId(APP_ID), "user_id": USER_ID},
        {"$set": {"status": "applied", "updated_at": frozen}},
    )
    assert (replay.matched_count, replay.modified_count) == (1, 0)

    assert result is True, (
        "a no-op write to a row the caller owns must still report success — "
        "reporting modified_count here would 404 an application that exists"
    )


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
