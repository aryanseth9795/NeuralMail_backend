"""The only module that touches MongoDB for users.

Everything else in the auth module (service.py, deps.py, router.py) goes
through the functions here rather than importing shared.mongodb.get_db()
directly. That makes it possible for tests/test_auth_router.py to
monkeypatch this module and exercise the full register/login/refresh/me
flow without a running MongoDB.
"""

import asyncio
from datetime import datetime, timezone
from typing import Optional

from bson import ObjectId
from bson.errors import InvalidId
from pymongo.errors import DuplicateKeyError

from modules.auth.models import UserSettings
from shared.mongodb import get_db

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


async def ensure_indexes() -> None:
    """Create the unique index on users.email.

    Idempotent (create_index is a no-op if the index already exists in the
    same shape) and must never crash app startup, or stall it for long: if
    Mongo is unreachable (e.g. localhost while the owner migrates to
    Atlas), this must fail fast rather than block every boot for PyMongo's
    default 30s server-selection timeout. Log and continue.
    """
    try:
        db = get_db()
        await asyncio.wait_for(
            db.users.create_index("email", unique=True),
            timeout=_INDEX_CREATION_TIMEOUT_SECONDS,
        )
    except Exception as e:
        print(f"Warning: could not ensure users.email index: {e}")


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
