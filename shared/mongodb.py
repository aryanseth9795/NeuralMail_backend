"""Shared MongoDB service — async application storage via Motor.

Used by both NeuralMailer and NeuralAgent microservices.

## User scoping (Tasks 1.5a, 1.5b, 1.5c)

Every query against `batches`, `applications`, `reapplications`, `form_sessions`
(Task 1.5b) and `scraped_jobs` (Task 1.5c) is scoped to exactly one user. Three
rules hold for all of them, and any function added to those collections later
must hold them too — tests/test_mongodb_scoping.py enforces this by reflection,
so a new unscoped function fails the suite rather than shipping:

1. **`user_id` is a required, keyword-only argument.** Keyword-only on
   purpose: it is never interchangeable with a client-supplied identifier
   (`batch_id`, `app_id`), and making it keyword-only means a positional slip
   can never quietly put an attacker-controlled value where the owner id
   belongs.
2. **`user_id` originates only from the authenticated token** —
   `str(current_user["_id"])`, resolved by `modules.auth.deps.get_current_user`.
   Never from a request body, path segment, or query parameter. It is stored
   as the *string* form of the user's ObjectId, matching how
   `modules/auth/router.py` renders it and how every other id in this module
   (batch_id, preview_id, `str(result.inserted_id)`) is stored.
3. **Ownership lives in the query filter, not in a comparison afterwards.**
   For every lookup keyed on a client-supplied id, `user_id` is ANDed into the
   filter, so another user's document is *indistinguishable from one that does
   not exist*: the read returns None / the write matches nothing, and the
   caller's existing "not found" branch produces a **404**. That is the point —
   a 403 would confirm the record exists, which is itself a leak. The ObjectId
   ids these functions take are enumerable in practice (a Mongo ObjectId's
   5-byte random component is fixed per process and its 3-byte counter is
   sequential), so "the id is hard to guess" was never the control here.

`scraped_jobs` was reached through *two* private `_get_collection()` helpers
outside this module until Task 1.5c — one in
`modules/job_scraping/services/dedup.py`, one in
`modules/job_scraping/routers/scrape.py`. That was a second door: the sweep in
tests/test_mongodb_scoping.py discovers functions by reflection over *this*
module, so nothing it did could ever have noticed an unscoped `scraped_jobs`
query living somewhere else. The access moved here so the guardrail covers the
collection; `dedup.generate_job_hash` stayed where it was, because it is pure
and touches no database.

`form_applications` and the preview/edit functions on `form_sessions`
(`get_form_session`, `update_form_session`, `delete_form_session`,
`save_form_application`, `get_form_applications`) were deleted by Task 1.5b:
`git grep` found zero callers for any of them repo-wide, and scoping dead code
just creates the illusion that it was reviewed. If that preview/edit flow is
built later, build it against the conventions above.
"""

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import List, Optional

from motor.motor_asyncio import AsyncIOMotorClient
from bson import ObjectId

from shared.config import get_shared_settings

logger = logging.getLogger(__name__)

# Module-level client
_client: Optional[AsyncIOMotorClient] = None
_db = None

# Bound on how long ensure_indexes() waits for Mongo during startup. Same
# reasoning (and same value) as modules/auth/store.py's: the shared client is
# created without serverSelectionTimeoutMS, so it inherits PyMongo's 30s
# default, and an unreachable Mongo must not stall every boot for half a
# minute.
_INDEX_CREATION_TIMEOUT_SECONDS = 5


def get_db():
    """Get or create MongoDB connection."""
    global _client, _db

    if _db is not None:
        return _db

    settings = get_shared_settings()
    _client = AsyncIOMotorClient(settings.mongodb_uri)
    _db = _client[settings.mongodb_db_name]
    return _db


async def close_db():
    """Close MongoDB connection."""
    global _client, _db
    if _client:
        _client.close()
        _client = None
        _db = None


async def ensure_indexes() -> None:
    """Create the compound indexes the user-scoped queries need.

    Both `applications` indexes are prefixed on `user_id` because that is now
    the one filter every query carries; the second key is whatever that query
    actually sorts or ranges on (verified against the query shapes below, not
    guessed):

      * `(user_id, applied_at desc)` — get_applications' default sort,
        get_applications_by_date_range's range + sort, and
        get_dashboard_stats' this_week/today range counts.
      * `(user_id, status)` — get_dashboard_stats' sent/failed/rejected
        counts and get_applications' optional status filter.

    `form_sessions` gets the same shape for the same reason: list_form_sessions
    (Task 1.5b) filters on `user_id` and sorts on `created_at` descending, so
    `(user_id, created_at desc)` covers it exactly.

    `scraped_jobs` (Task 1.5c) gets two, one per query shape actually issued:

      * `(user_id, job_hash)` — the dedup lookup (`scraped_job_exists`) and the
        ownership-scoped `delete_scraped_job`, both of which are exactly this
        two-field equality match. Deliberately **not** unique: uniqueness would
        turn an unexpected duplicate into a partially-applied `insert_many`
        rather than a harmless extra row, and dedup already prevents the case.
      * `(user_id, scraped_at desc)` — get_scraped_jobs' sort, checked against
        the query rather than assumed. `scraped_at` is stored as an ISO-8601
        UTC *string* (dedup.py stamps `.isoformat()`), which sorts
        lexicographically in chronological order; the index works on it
        unchanged, and changing the stored type would change the response
        contract Task 1.6 builds against.

    `batches` needs neither: it is keyed by a client-supplied `_id` that
    already has Mongo's unique index, and `user_id` there is a single-document
    equality check on top of that lookup. `reapplications` is write-only.

    Idempotent, and — like modules/auth/store.py:ensure_indexes, whose
    behaviour this deliberately mirrors — must never crash or stall app
    startup: an unreachable Mongo is logged and the app boots without the
    index. Missing indexes make the scoped queries slow, never incorrect.
    """
    try:
        db = get_db()
        # return_exceptions: a bare gather propagates the first failure and
        # leaves its siblings running, which on an unreachable Mongo means a
        # "Task exception was never retrieved" warning at every boot. Collect
        # every outcome and log them instead.
        results = await asyncio.wait_for(
            asyncio.gather(
                db.applications.create_index([("user_id", 1), ("applied_at", -1)]),
                db.applications.create_index([("user_id", 1), ("status", 1)]),
                db.form_sessions.create_index([("user_id", 1), ("created_at", -1)]),
                db.scraped_jobs.create_index([("user_id", 1), ("job_hash", 1)]),
                db.scraped_jobs.create_index([("user_id", 1), ("scraped_at", -1)]),
                return_exceptions=True,
            ),
            timeout=_INDEX_CREATION_TIMEOUT_SECONDS,
        )
    except Exception as e:
        logger.error("Could not ensure indexes: %s", e, exc_info=True)
    else:
        for result in results:
            if isinstance(result, BaseException):
                logger.error("Could not ensure an index: %s", result, exc_info=result)


# ── NeuralMailer: Batch storage (HITL review) ──
#
# These four land together, and must stay together: /apply/confirm and
# /apply/regenerate read a batch back in the request right after
# /apply/unified wrote it, so a state where get_batch filters on a user_id
# that save_batch is not yet writing 404s every freshly created batch.

async def save_batch(batch_id: str, drafts: List[dict], *, user_id: str) -> None:
    db = get_db()
    await db.batches.insert_one({
        "_id": batch_id,
        "user_id": user_id,
        "drafts": drafts,
        "created_at": datetime.now(timezone.utc),
        "status": "pending_review",
    })


async def get_batch(batch_id: str, *, user_id: str) -> Optional[dict]:
    """Returns None for a batch that belongs to someone else, exactly as it
    does for one that does not exist — callers turn that into a 404, never a
    403. `batch_id` is a client-supplied UUID4: unguessable, but a leaked or
    logged one would otherwise be a permanent hijack of another user's
    drafts (read, overwrite, and send)."""
    db = get_db()
    return await db.batches.find_one({"_id": batch_id, "user_id": user_id})


async def update_batch_status(batch_id: str, status: str, *, user_id: str) -> bool:
    db = get_db()
    result = await db.batches.update_one(
        {"_id": batch_id, "user_id": user_id},
        {"$set": {"status": status, "updated_at": datetime.now(timezone.utc)}},
    )
    return result.matched_count > 0


async def update_batch_drafts(batch_id: str, drafts: list, *, user_id: str) -> bool:
    db = get_db()
    result = await db.batches.update_one(
        {"_id": batch_id, "user_id": user_id},
        {"$set": {"drafts": drafts, "updated_at": datetime.now(timezone.utc)}},
    )
    return result.matched_count > 0


# ── NeuralMailer: Application records ──

async def save_application(record: dict, *, user_id: str) -> str:
    db = get_db()
    # Built as a new dict, with user_id applied *after* the caller's fields:
    # the owner id is set here from the token and cannot be overridden by
    # anything that rode in on `record`.
    doc = {**record, "user_id": user_id, "applied_at": datetime.now(timezone.utc)}
    result = await db.applications.insert_one(doc)
    return str(result.inserted_id)


# Columns the dashboard table can sort by.
#
# A whitelist rather than passing the caller's string to Mongo: `sort` takes a
# field path, so an unchecked value lets a caller order by any field in the
# document — including ones the API deliberately does not return. Ordering by a
# hidden field leaks it a page at a time, which is a slow read but a read.
SORTABLE_FIELDS = ("applied_at", "company_name", "role", "status")


async def get_applications(
    skip: int = 0,
    limit: int = 20,
    status: Optional[str] = None,
    company: Optional[str] = None,
    search: Optional[str] = None,
    sort_by: str = "applied_at",
    sort_dir: int = -1,
    *,
    user_id: str,
) -> dict:
    db = get_db()
    # user_id is set unconditionally, unlike every optional filter below it.
    # The `$or` that `search` may add is a sibling key, so Mongo ANDs it with
    # this — a search can widen which of *your* rows match, never whose.
    query: dict = {"user_id": user_id}
    if status:
        query["status"] = status
    if company:
        query["company_name"] = {"$regex": company, "$options": "i"}
    if search:
        query["$or"] = [
            {"company_name": {"$regex": search, "$options": "i"}},
            {"role": {"$regex": search, "$options": "i"}},
            {"hr_email": {"$regex": search, "$options": "i"}},
        ]

    total = await db.applications.count_documents(query)

    field = sort_by if sort_by in SORTABLE_FIELDS else "applied_at"
    direction = -1 if sort_dir < 0 else 1
    # Tie-broken by applied_at so paging is stable. Sorting by status alone
    # leaves every "applied" row in an order Mongo is free to change between
    # calls, which shows up as a row appearing on both page 1 and page 2 while
    # another never appears at all.
    order = [(field, direction)]
    if field != "applied_at":
        order.append(("applied_at", -1))

    cursor = db.applications.find(query).sort(order).skip(skip).limit(limit)

    applications = []
    async for doc in cursor:
        doc["_id"] = str(doc["_id"])
        # Dropped so scoping leaves the response contract byte-identical to
        # what it was before Task 1.5a — /api/shared/jobs is what Task 1.6
        # builds against. Not a confidentiality measure (it is the caller's
        # own id, also served by GET /api/auth/me); it just keeps a storage
        # detail out of an API payload.
        doc.pop("user_id", None)
        applications.append(doc)

    return {"total": total, "applications": applications}


async def get_application(app_id: str, *, user_id: str) -> Optional[dict]:
    """None for another user's application, identically to one that does not
    exist — the caller raises 404 either way, so a prober cannot tell a real
    id it does not own from a fabricated one."""
    db = get_db()
    try:
        doc = await db.applications.find_one({"_id": ObjectId(app_id), "user_id": user_id})
        if doc:
            doc["_id"] = str(doc["_id"])
            doc.pop("user_id", None)  # see get_applications: response contract
        return doc
    except Exception:
        return None


async def update_application_status(app_id: str, status: str, *, user_id: str) -> bool:
    """False (→ 404 at the route) when the id belongs to someone else.

    Reports on `matched_count`, not `modified_count`, because the question
    behind the route's 404 is "did I find a row this user owns" — not "did
    anything change".

    The practical difference is narrow, and worth stating precisely so nobody
    re-litigates it from a wrong premise: this same `$set` always writes a
    fresh `updated_at`, so an ordinary re-submit of an unchanged status still
    modifies the document and *both* readings return True. They diverge only
    when the write is a genuine no-op — same status and same `updated_at`,
    i.e. a sub-millisecond double submit — where `modified_count` would 404 an
    application that plainly exists. `matched_count` is the correct reading of
    the question either way; it is not a fix for a live bug.

    Ownership is unaffected by the choice: a cross-user attempt matches
    nothing under both.
    """
    db = get_db()
    try:
        result = await db.applications.update_one(
            {"_id": ObjectId(app_id), "user_id": user_id},
            {"$set": {"status": status, "updated_at": datetime.now(timezone.utc)}},
        )
        return result.matched_count > 0
    except Exception:
        return False


async def delete_application(app_id: str, *, user_id: str) -> bool:
    """The destructive half of the ObjectId IDOR: without `user_id` in this
    filter, an enumerated id permanently destroys another user's record."""
    db = get_db()
    try:
        result = await db.applications.delete_one({"_id": ObjectId(app_id), "user_id": user_id})
        return result.deleted_count > 0
    except Exception:
        return False


async def get_dashboard_stats(*, user_id: str) -> dict:
    db = get_db()
    now = datetime.now(timezone.utc)
    week_ago = now - timedelta(days=7)
    today_start = now.replace(hour=0, minute=0, second=0, microsecond=0)

    total = await db.applications.count_documents({"user_id": user_id})
    sent = await db.applications.count_documents({"user_id": user_id, "status": "applied"})
    failed = await db.applications.count_documents({"user_id": user_id, "status": "failed"})
    rejected = await db.applications.count_documents({"user_id": user_id, "status": "rejected"})
    this_week = await db.applications.count_documents(
        {"user_id": user_id, "applied_at": {"$gte": week_ago}}
    )
    today = await db.applications.count_documents(
        {"user_id": user_id, "applied_at": {"$gte": today_start}}
    )

    # $match first, so the $group only ever sees this user's documents —
    # a $match placed after the $group would group across every tenant and
    # then filter the (already leaked) totals.
    pipeline = [
        {"$match": {"user_id": user_id}},
        {"$group": {"_id": "$status", "count": {"$sum": 1}}},
        {"$sort": {"count": -1}},
    ]
    by_status: dict = {}
    async for doc in db.applications.aggregate(pipeline):
        by_status[doc["_id"] or "unknown"] = doc["count"]

    return {
        "total": total, "sent": sent, "failed": failed,
        "rejected": rejected, "this_week": this_week,
        "today": today, "by_status": by_status,
    }


# Statuses that mean the other side actually came back to you. A rejection is
# a response — it is the outcome nobody wants, but it is not silence, and
# folding it into "no reply" would make the response rate measure something
# nobody asked about. `ghosted` is explicitly the absence of one, and `failed`
# never left the building.
RESPONDED_STATUSES = ("interview", "offer", "rejected")

# Applications that actually went out. `failed` is the one status that means
# the email never left, so it is not an application in any sense the dashboard
# cares about — it is a delivery problem, reported under its own status.
#
# Everything that counts applications uses this: the total, the response-rate
# denominator, the funnel's entry stage, and the daily series. They are shown
# next to each other, so a row counted by one and not another is a dashboard
# whose own numbers disagree.
SENT_STATUSES = ("applied", "interview", "offer", "rejected", "ghosted")

# The funnel, in order. Each stage counts applications that reached *at least*
# that stage, which is what makes the bars monotonically non-increasing: an
# offer implies an interview happened even if the row never sat at "interview"
# long enough to be observed there.
_FUNNEL_IMPLIED_BY = {
    "applied": SENT_STATUSES,
    "interview": ("interview", "offer"),
    "offer": ("offer",),
}


async def get_application_analytics(*, user_id: str, days: int = 90) -> dict:
    """Dashboard analytics over the caller's applications for a time window.

    Every pipeline here opens with `$match` on `user_id`, for the same reason
    spelled out in get_dashboard_stats: a `$match` placed after a `$group`
    aggregates across every tenant and then filters totals that have already
    been computed from other people's rows.

    `days <= 0` means "all time" — the window filter is dropped rather than
    inverted.

    Deliberately absent: any time-to-response metric. It would need a timestamp
    for the status *transition*, and the schema has no such field —
    `updated_at` (see update_application_status) is rewritten by any edit at
    all, including a correction typed months later, so a median computed from
    it would look precise and mean nothing.
    """
    db = get_db()
    now = datetime.now(timezone.utc)

    match: dict = {"user_id": user_id}
    window_start: Optional[datetime] = None
    if days > 0:
        window_start = (now - timedelta(days=days - 1)).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        match["applied_at"] = {"$gte": window_start}

    # ── Daily series ──
    series_pipeline = [
        {"$match": match},
        {
            "$group": {
                "_id": {"$dateToString": {"format": "%Y-%m-%d", "date": "$applied_at"}},
                # Not `$sum: 1`. A failed send is a row, but it is not an
                # application that went out, and counting it here would make
                # the chart total more than the figure printed beside it.
                "applied": {
                    "$sum": {"$cond": [{"$in": ["$status", list(SENT_STATUSES)]}, 1, 0]}
                },
                "responded": {
                    "$sum": {"$cond": [{"$in": ["$status", list(RESPONDED_STATUSES)]}, 1, 0]}
                },
            }
        },
        {"$sort": {"_id": 1}},
    ]
    by_day: dict = {}
    async for doc in db.applications.aggregate(series_pipeline):
        by_day[doc["_id"]] = {"applied": doc["applied"], "responded": doc["responded"]}

    # Zero-filled, so a quiet week renders as a flat line rather than as a
    # chart that silently closes the gap and implies activity that never
    # happened. Only possible for a bounded window; "all time" hands back just
    # the days that have data.
    series = []
    if window_start is not None:
        for offset in range(days):
            day = window_start + timedelta(days=offset)
            key = day.strftime("%Y-%m-%d")
            point = by_day.get(key, {"applied": 0, "responded": 0})
            series.append({"date": key, **point})
    else:
        series = [{"date": key, **value} for key, value in sorted(by_day.items())]

    # ── Status counts, and the funnel derived from them ──
    status_pipeline = [
        {"$match": match},
        {"$group": {"_id": "$status", "count": {"$sum": 1}}},
        {"$sort": {"count": -1}},
    ]
    by_status: dict = {}
    async for doc in db.applications.aggregate(status_pipeline):
        by_status[doc["_id"] or "unknown"] = doc["count"]

    funnel = [
        {"stage": stage, "count": sum(by_status.get(s, 0) for s in implied)}
        for stage, implied in _FUNNEL_IMPLIED_BY.items()
    ]

    reached = sum(by_status.get(s, 0) for s in _FUNNEL_IMPLIED_BY["applied"])
    responded = sum(by_status.get(s, 0) for s in RESPONDED_STATUSES)
    # Denominator excludes `failed`: an email that never sent cannot be
    # ignored by a recruiter, and counting it as an unanswered application
    # punishes the user for their own SMTP outage.
    response_rate = round(responded / reached, 4) if reached else 0.0

    # ── Top companies ──
    company_pipeline = [
        {"$match": match},
        {"$group": {"_id": "$company_name", "count": {"$sum": 1}}},
        {"$sort": {"count": -1, "_id": 1}},
        {"$limit": 8},
    ]
    top_companies = [
        {"company": doc["_id"] or "Unknown", "count": doc["count"]}
        async for doc in db.applications.aggregate(company_pipeline)
    ]

    # ── Form fills over the same window ──
    form_match: dict = {"user_id": user_id}
    if window_start is not None:
        form_match["created_at"] = {"$gte": window_start}
    forms = await db.form_sessions.count_documents(form_match)

    return {
        "days": days,
        "series": series,
        "by_status": by_status,
        "funnel": funnel,
        "total": reached,
        "responded": responded,
        "response_rate": response_rate,
        "top_companies": top_companies,
        "forms": forms,
    }


# ── NeuralAgent: Form sessions ──
#
# `get_form_session`, `update_form_session`, `delete_form_session`,
# `save_form_application` and `get_form_applications` (and the entire
# `form_applications` collection) lived here until Task 1.5b. `git grep` found
# zero callers for any of them repo-wide — the preview/edit flow they imply
# was never wired up — so they were deleted rather than scoped, following the
# precedent Task 1.5a set for `get_reapplications` / `get_reapplication_stats`
# below.

async def save_form_session(preview_id: str, data: dict, *, user_id: str) -> None:
    """Save a form-fill session for user review.

    Built as a new dict, with `_id`/`user_id`/`created_at` applied *after* the
    caller's fields — same rule as save_application/save_reapplication: the
    owner comes from the token and cannot be overridden by anything in
    `data`, and the caller's own dict is left untouched.
    """
    db = get_db()
    doc = {
        **data,
        "_id": preview_id,
        "preview_id": preview_id,
        "user_id": user_id,
        "created_at": datetime.now(timezone.utc),
    }
    await db.form_sessions.insert_one(doc)


async def list_form_sessions(skip: int = 0, limit: int = 20, *, user_id: str) -> dict:
    """List the caller's form-fill sessions, most recent first."""
    db = get_db()
    query = {"user_id": user_id}
    total = await db.form_sessions.count_documents(query)
    cursor = db.form_sessions.find(query).sort("created_at", -1).skip(skip).limit(limit)
    sessions = []
    async for doc in cursor:
        doc["preview_id"] = str(doc.pop("_id", ""))
        # Dropped for the same reason get_applications drops it: keeps the
        # response contract byte-identical to what it was before Task 1.5b.
        doc.pop("user_id", None)
        sessions.append(doc)
    return {"total": total, "sessions": sessions}


# ── Re-Apply: date-range query (READ from applications, never writes) ──

async def get_applications_by_date_range(
    start_date: datetime,
    end_date: datetime,
    status: Optional[str] = None,
    *,
    user_id: str,
) -> List[dict]:
    """Fetch the caller's applications in a date range for bulk re-apply.
    Read-only on the applications collection.

    Scoping this one is not just a confidentiality fix: its results feed
    /api/mail/reapply/draft → /api/mail/reapply/confirm, which performs a
    real outbound send. Unscoped, a user could re-draft from another user's
    history and email a third-party HR contact from it.
    """
    db = get_db()
    query: dict = {
        "user_id": user_id,
        "applied_at": {
            "$gte": start_date,
            "$lte": end_date,
        },
    }
    if status:
        query["status"] = status

    cursor = db.applications.find(query).sort("applied_at", -1)
    results = []
    async for doc in cursor:
        doc["_id"] = str(doc["_id"])
        results.append(doc)
    return results


# ── Re-Apply: separate reapplications collection (never touches applications) ──

async def save_reapplication(record: dict, *, user_id: str) -> str:
    """Save a completed re-application to the isolated reapplications collection."""
    db = get_db()
    # Same ordering rule as save_application: user_id is applied last, so the
    # owner comes from the token and not from anything in `record`.
    doc = {**record, "user_id": user_id, "reapplied_at": datetime.now(timezone.utc)}
    result = await db.reapplications.insert_one(doc)
    return str(result.inserted_id)


# `get_reapplications` and `get_reapplication_stats` lived here until Task
# 1.5a. Both had zero callers anywhere in the repo (`git grep` found only
# their own `def` lines), so they were deleted rather than migrated —
# scoping unreachable code just creates the illusion that it was reviewed.
# Whoever builds the re-application history endpoint should write them
# against the user_id convention documented at the top of this module.


# ── Job Scraping: scraped job listings ──
#
# Moved here from modules/job_scraping/ by Task 1.5c. See the module docstring:
# living outside this file put the collection outside the reflection-driven
# sweep in tests/test_mongodb_scoping.py, which is the only thing that makes
# "every query is scoped" hold for functions nobody has written yet.
#
# `scraped_jobs` is **per-user**: each user gets their own listings and their
# own dedup. The trade that buys is duplication — the same listing is stored
# once per interested user — and it was chosen deliberately over a shared
# catalog, because a shared one makes one user's scrape suppress the listing
# for everyone else (see scraped_job_exists).

async def scraped_job_exists(job_hash: str, *, user_id: str) -> bool:
    """Has *this user* already got this listing?

    The `user_id` in this filter is not a confidentiality control — it is a
    correctness one, and the failure it prevents is the opposite of a leak.
    Unscoped (`{"job_hash": job_hash}`, as this lookup read until Task 1.5c),
    the first user to scrape a role writes rows that make the same listing
    look like a duplicate to *every other* user, who then never receives it.
    Nothing errors, nothing leaks, and the missing job is invisible: the
    caller's own results simply come back short. Cross-tenant suppression is
    a quieter bug than cross-tenant disclosure, which is exactly why it needs
    a test of its own (tests/test_scraper_isolation.py).

    `job_hash` stays content-based and user-independent (see
    dedup.generate_job_hash): the hash identifies *the job*, and the scoping
    happens in this lookup. Folding `user_id` into the hash input would make
    the same job hash differently per user, break the stable identifier the
    API already returns in plaintext, and foreclose a shared catalog later.
    """
    db = get_db()
    doc = await db.scraped_jobs.find_one({"user_id": user_id, "job_hash": job_hash})
    return doc is not None


async def save_scraped_jobs(jobs: List[dict], *, user_id: str) -> int:
    """Store freshly scraped listings against the caller. Returns the count
    inserted; a storage failure is logged and reported as 0 rather than
    failing the whole scrape, which is the behaviour this replaces.

    Inserts **copies**, with `user_id` applied after the caller's fields. Two
    separate reasons, both load-bearing:

    1. Same ordering rule as save_application — the owner comes from the token
       and cannot be overridden by anything that rode in on a scraped row.
    2. Motor's `insert_many` injects `_id: ObjectId` into each supplied dict
       *in place*, and these very dicts are handed back to the caller
       (scrape_for_roles returns them in the HTTP response), where an ObjectId
       has no JSON encoder.
    """
    if not jobs:
        return 0

    db = get_db()
    docs = [{**job, "user_id": user_id} for job in jobs]
    try:
        result = await db.scraped_jobs.insert_many(docs, ordered=False)
        return len(result.inserted_ids)
    except Exception as e:
        logger.error("Failed to save scraped jobs: %s", e, exc_info=True)
        return 0


async def get_scraped_jobs(
    role: Optional[str] = None,
    skip: int = 0,
    limit: int = 20,
    *,
    user_id: str,
) -> dict:
    """List the caller's scraped listings, most recent first.

    `role` filters on `search_role` — the role the caller searched for, not a
    field of the job — and is a sibling key, so Mongo ANDs it with `user_id`:
    it can narrow which of *your* listings match, never whose.
    """
    db = get_db()
    query: dict = {"user_id": user_id}
    if role:
        query["search_role"] = role

    total = await db.scraped_jobs.count_documents(query)
    cursor = db.scraped_jobs.find(query).sort("scraped_at", -1).skip(skip).limit(limit)

    jobs = []
    async for doc in cursor:
        doc["_id"] = str(doc["_id"])
        # Dropped for the same reason get_applications drops it: rows now
        # carry a stored user_id, and returning raw documents would add a new
        # field to a response contract Task 1.6 builds against.
        doc.pop("user_id", None)
        jobs.append(doc)

    return {"total": total, "jobs": jobs}


async def delete_scraped_job(job_hash: str, *, user_id: str) -> bool:
    """False (→ 404 at the route) when the hash is not this caller's.

    `job_hash` is the most exposed identifier in the codebase: md5 of a
    *public* job URL (dedup.generate_job_hash), so anyone who can see the
    posting can compute it without needing a leak at all — and the API returns
    it in plaintext besides. The ObjectId and UUID4 ids elsewhere at least
    require a leak to abuse; this one does not.

    So ownership is in the filter, not a comparison afterwards: a hash the
    caller does not own matches nothing and is indistinguishable from one that
    was never scraped. The route answers **404, not 403** — a 403 would
    confirm that somebody, somewhere, has that listing.
    """
    db = get_db()
    result = await db.scraped_jobs.delete_one({"user_id": user_id, "job_hash": job_hash})
    return result.deleted_count > 0
