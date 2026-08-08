"""The only module that touches MongoDB for users.

Everything else in the auth module (service.py, deps.py, router.py) goes
through the functions here rather than importing shared.mongodb.get_db()
directly. That makes it possible for tests/test_auth_router.py to
monkeypatch this module and exercise the full register/login/refresh/me
flow without a running MongoDB.
"""

import asyncio
import logging
from datetime import datetime, timezone
from typing import Optional

from bson import ObjectId
from bson.errors import InvalidId
from pymongo.errors import DuplicateKeyError

from modules.auth.models import UserSettings
from shared.mongodb import get_db

logger = logging.getLogger(__name__)

# Bound on how long ensure_indexes() will wait for Mongo during startup.
# shared/mongodb.py's client is created with no serverSelectionTimeoutMS,
# so it inherits PyMongo's 30s default — and we're explicitly told not to
# change that shared client (it would alter timeout behaviour for every
# other caller in the app). asyncio.wait_for bounds *this* call only.
_INDEX_CREATION_TIMEOUT_SECONDS = 5


class EmailAlreadyExistsError(Exception):
    """Raised by create_user() when the unique email index rejects an
    insert (a duplicate slipping in between the router's existence check
    and the insert — a race, not the common case)."""


# Outcome of the most recent ensure_indexes() call, queryable via
# index_status() below. `None` until ensure_indexes() has run at least once.
# This exists because a 5s bound (see _INDEX_CREATION_TIMEOUT_SECONDS's own
# comment for why 5s, specifically, is correct) can plausibly be missed on a
# real cold start — Render + Atlas M0 doing SRV DNS + TLS + SCRAM auth in one
# shot — and until now that failure was observable only by reading stdout at
# the exact moment it happened. Without the index, register()'s
# DuplicateKeyError -> EmailAlreadyExistsError translation (store.py's
# create_user) never fires, so two concurrent registrations for the same
# email can both succeed silently. Recording the outcome here — rather than
# just logging it — is what makes that state queryable after the fact (a
# future readiness check, an admin endpoint, a startup assertion in a
# stricter environment) instead of only ever having existed in a log line
# that scrolled past. Building that consumer (e.g. /api/health) is Task 2.2,
# not this fix — this only makes the fact available to query.
_index_status: dict = {"ready": None, "error": None}


def index_status() -> dict:
    """The outcome of the most recent ensure_indexes() call:
    `{"ready": True}` if the unique users.email index is confirmed present,
    `{"ready": False, "error": "<message>"}` if the last attempt failed
    (timed out or raised), or `{"ready": None, "error": None}` if
    ensure_indexes() has not run yet. Never raises."""
    return dict(_index_status)


async def ensure_indexes() -> None:
    """Create the unique index on users.email.

    Idempotent (create_index is a no-op if the index already exists in the
    same shape) and must never crash app startup, or stall it for long: if
    Mongo is unreachable (e.g. localhost while the owner migrates to
    Atlas), this must fail fast rather than block every boot for PyMongo's
    default 30s server-selection timeout. Never retried automatically — logs
    the failure (at ERROR, not swallowed into a bare print()) and records it
    in module state via index_status() so the outcome survives past the
    moment it happened, then lets the app continue booting.
    """
    try:
        db = get_db()
        await asyncio.wait_for(
            db.users.create_index("email", unique=True),
            timeout=_INDEX_CREATION_TIMEOUT_SECONDS,
        )
    except Exception as e:
        logger.error("Could not ensure users.email unique index: %s", e, exc_info=True)
        _index_status["ready"] = False
        _index_status["error"] = str(e)
    else:
        _index_status["ready"] = True
        _index_status["error"] = None


def _reattach_utc(doc: Optional[dict]) -> Optional[dict]:
    """The shared Motor client is created without tz_aware=True (see
    shared/mongodb.py), so every datetime read back from BSON comes back
    naive — even though we always write our own datetimes (created_at
    today; more fields will follow in later tasks) as
    datetime.now(timezone.utc). Reattach UTC tzinfo on read so callers get
    what the documented shape promises ("timezone-aware UTC"), without
    changing the client's global tz_aware setting for every other
    collection in the app.

    Iterates every top-level field rather than special-casing
    "created_at" by name, so it doesn't silently stop working the moment
    a second datetime field (updated_at, last_login_at, ...) is added to
    this document in a later task. See the task report for why the real
    fix is tz_aware=True on the shared client, and why that's out of
    scope here.
    """
    if doc is None:
        return doc
    for key, value in doc.items():
        if isinstance(value, datetime) and value.tzinfo is None:
            doc[key] = value.replace(tzinfo=timezone.utc)
    return doc


async def get_user_by_email(email: str) -> Optional[dict]:
    """Case-insensitive lookup — emails are stored lowercased, so lower the
    query side too."""
    db = get_db()
    doc = await db.users.find_one({"email": email.lower()})
    return _reattach_utc(doc)


async def get_user_by_id(user_id: str) -> Optional[dict]:
    db = get_db()
    try:
        oid = ObjectId(user_id)
    except (InvalidId, TypeError):
        return None
    doc = await db.users.find_one({"_id": oid})
    return _reattach_utc(doc)


async def create_user(email: str, password_hash: bytes) -> dict:
    """Insert a new user with empty (Task-1.2-populated-later) settings.
    Returns the inserted document (with `_id` set)."""
    db = get_db()
    doc = {
        "email": email.lower(),
        "password_hash": password_hash,
        "created_at": datetime.now(timezone.utc),
        "settings": UserSettings().model_dump(),
    }
    try:
        result = await db.users.insert_one(doc)
    except DuplicateKeyError as e:
        raise EmailAlreadyExistsError(email) from e
    doc["_id"] = result.inserted_id
    return doc


async def update_user_settings(user_id: str, updates: dict) -> bool:
    """Apply a partial update to users.<id>.settings via `$set` on
    individually dotted fields (`settings.<field>`) — never a
    whole-subdocument replace. That's what makes PUT /api/auth/me/keys a
    genuine partial update: a request containing only `resend_api_key`
    must not clear the stored Gemini key, and a whole-document `$set` (or
    a replace_one) would do exactly that by dropping every field the
    caller didn't send.

    `updates` values are expected to already be in storage form (Fernet
    ciphertext for the two key fields, plain strings for the two email
    fields) — this function does no encryption itself, matching the rest
    of this module's job of being the only thing that touches Mongo.

    Returns:
        True if the update matched an existing user document (or
        `updates` was empty, so there was nothing to fail). False if the
        user_id was malformed, or — the real case callers must handle —
        the user document was deleted between get_current_user()
        resolving it earlier in the same request and this write actually
        reaching Mongo. Callers must check this and surface a 404 rather
        than reporting success for a write that touched nothing; a
        discarded `update_one` result would silently do exactly that.
    """
    if not updates:
        return True
    db = get_db()
    try:
        oid = ObjectId(user_id)
    except (InvalidId, TypeError):
        return False
    set_doc = {f"settings.{field}": value for field, value in updates.items()}
    result = await db.users.update_one({"_id": oid}, {"$set": set_doc})
    return result.matched_count > 0
