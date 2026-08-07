"""The only module that touches MongoDB for users.

Everything else in the auth module (service.py, deps.py, router.py) goes
through the functions here rather than importing shared.mongodb.get_db()
directly. That makes it possible for tests/test_auth_router.py to
monkeypatch this module and exercise the full register/login/refresh/me
flow without a running MongoDB.
"""

from datetime import datetime, timezone
from typing import Optional

from bson import ObjectId
from bson.errors import InvalidId
from pymongo.errors import DuplicateKeyError

from modules.auth.models import UserSettings
from shared.mongodb import get_db


class EmailAlreadyExistsError(Exception):
    """Raised by create_user() when the unique email index rejects an
    insert (a duplicate slipping in between the router's existence check
    and the insert — a race, not the common case)."""


async def ensure_indexes() -> None:
    """Create the unique index on users.email.

    Idempotent (create_index is a no-op if the index already exists in the
    same shape) and must never crash app startup: Mongo may be briefly
    unreachable, or — during the Atlas migration — not running at all in
    dev. Log and continue, same tolerance the app already has elsewhere.
    """
    try:
        db = get_db()
        await db.users.create_index("email", unique=True)
    except Exception as e:
        print(f"Warning: could not ensure users.email index: {e}")


def _reattach_utc(doc: Optional[dict]) -> Optional[dict]:
    """The shared Motor client is created without tz_aware=True (see
    shared/mongodb.py), so datetimes read back from BSON come back naive —
    even though we always write created_at as datetime.now(timezone.utc).
    Reattach UTC tzinfo on read so callers (and the schema, which documents
    created_at as timezone-aware UTC) get what they expect, without having
    to change the client's global tz_aware setting for every other
    collection in the app."""
    if doc is not None and isinstance(doc.get("created_at"), datetime) and doc["created_at"].tzinfo is None:
        doc["created_at"] = doc["created_at"].replace(tzinfo=timezone.utc)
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
