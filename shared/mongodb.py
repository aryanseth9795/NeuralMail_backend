"""Shared MongoDB service — async application storage via Motor.

Used by both NeuralMailer and NeuralAgent microservices.

## User scoping (Tasks 1.5a, 1.5b)

Every query against `batches`, `applications`, `reapplications` and (as of
Task 1.5b) `form_sessions` is scoped to exactly one user. Three rules hold for
all of them, and any function added to those collections later must hold them
too — tests/test_mongodb_scoping.py enforces this by reflection, so a new
unscoped function fails the suite rather than shipping:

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


async def get_applications(
    skip: int = 0,
    limit: int = 20,
    status: Optional[str] = None,
    company: Optional[str] = None,
    search: Optional[str] = None,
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
    cursor = db.applications.find(query).sort("applied_at", -1).skip(skip).limit(limit)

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
