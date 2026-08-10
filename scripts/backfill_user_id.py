"""Task 1.5f: assign pre-multi-tenant documents to the first registered user.

## Why this exists

Tasks 1.5a-1.5c made every query in shared/mongodb.py require a `user_id`.
Documents written before that migration have no `user_id` field at all, so
every scoped query now misses them — not deleted, just permanently
unreachable through the app. The owner decided that history should be kept
rather than abandoned, so this one-off script stamps those orphans with the
id of the user who is meant to own them.

This is **not** an endpoint, a startup hook, or anything the app runs on its
own. It is invoked by hand, by the person operating the deployment:

    ./venv/Scripts/python.exe scripts/backfill_user_id.py            # dry run
    ./venv/Scripts/python.exe scripts/backfill_user_id.py --apply    # writes

## What it touches, and what it deliberately does not

Backfilled — real, currently-visitable history:
    * `applications`      — GET /api/applications and the dashboard.
    * `reapplications`     — written by the re-apply flow.
    * `scraped_jobs`       — GET /api/jobs/scraped (per-user listings).
    * `form_sessions`      — GET /fill-form/history, backed by
      `shared.mongodb.list_form_sessions`, which the frontend calls via
      `getFormHistory()` (frontend/lib/api.ts). A real, scoped, user-visible
      history page — a pre-migration session is invisible on that page the
      exact same way a pre-migration application is invisible on the
      dashboard, so it belongs in this list for the same reason.

Deliberately skipped:
    * `batches` — pending HITL email-review state. There is no endpoint
      that lists batches at all (only single-batch lookup by an id the
      caller must already hold, e.g. `get_batch`) — checked directly
      against `modules/mail/routers/apply.py` and `reapply.py`, neither of
      which defines one. A pre-migration batch_id is therefore unreachable
      regardless of a user_id stamp, and its drafts are stale the moment a
      newer batch supersedes them. This is the one collection in this
      module's original scope for which "no list-all endpoint" is actually
      true — see the task report for the earlier, incorrect version of this
      docstring, which claimed the same of `form_sessions` without checking.

Also out of scope, and untouched by this script or anything else in this
repo change:
    * uploaded files still sitting at the pre-1.5d path (`./uploads/*`) —
      the user can re-upload; guessing whose orphan file is whose among
      several would be worse than asking.
    * Chroma embeddings in the old shared `user_profile` collection — Phase
      1.4 re-ingests from scratch, so there is nothing durable to migrate.

## Safety model

1. **Dry-run by default.** No flag mutates nothing; `--apply` is required to
   write anything.
2. **Idempotent.** Every write is scoped by `{"user_id": {"$exists": False}}`,
   so a second run (dry or applied) finds zero orphans and changes nothing.
3. **Never overwrites an existing `user_id`.** The `$exists` filter is the
   only thing that selects which documents this script will ever touch; nothing
   here ever `$set`s a `user_id` that survived that filter.
4. **Refuses to guess.** Zero registered users, or more than one without an
   explicit `--user-id`, both abort with no write. See `resolve_target_user`.
5. **Talks to collections directly** (via `shared.mongodb.get_db()`), not
   through shared/mongodb.py's scoped helper functions — appropriate for a
   one-off migration, and it keeps this script outside the reflection-driven
   sweep in tests/test_mongodb_scoping.py, whose contract is specifically
   about the *application's* query surface.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from typing import Optional

# Python puts *this file's own directory* (scripts/) on sys.path[0] when the
# script is run by path, which is how the docstring above says to run it — so
# `shared` is not importable without help. The test suite never saw this:
# pytest.ini sets `pythonpath = .`, handing the tests a backend root that the
# operator's actual command line does not get. Put the root on the path here,
# before the first first-party import, so the documented invocation works on
# its own terms.
_BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(_BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(_BACKEND_ROOT))

from shared.mongodb import get_db  # noqa: E402 — must follow the sys.path bootstrap above

# The four collections that carry real, user-facing history from before
# user_id scoping existed — each reachable through a real, scoped list/GET
# endpoint today. Deliberately not `batches` — see the module docstring and
# the task report.
COLLECTIONS_TO_BACKFILL: tuple[str, ...] = (
    "applications",
    "reapplications",
    "scraped_jobs",
    "form_sessions",
)

# Named here only so a reader (and a test) can see the exclusion is a
# deliberate, visible decision rather than an omission. Not used by any
# backfill logic below — this collection is simply never mentioned in
# COLLECTIONS_TO_BACKFILL. `form_sessions` used to be listed here too; it
# was moved into COLLECTIONS_TO_BACKFILL once GET /fill-form/history was
# confirmed to be a real history endpoint rather than assumed to lack one
# — see the task report.
EPHEMERAL_COLLECTIONS_SKIPPED: tuple[str, ...] = ("batches",)

# The filter that makes this script idempotent and non-destructive: a
# document is an "orphan" only if the field is entirely absent. A document
# that already carries *any* user_id — including one that doesn't match the
# target user — never matches this filter and is therefore never touched.
ORPHAN_FILTER: dict = {"user_id": {"$exists": False}}


class Refused(Exception):
    """Raised when the target user cannot be determined unambiguously.

    Every case that raises this is a case where guessing would risk handing
    one user's history to another — exactly what Tasks 1.5a-1.5e spent five
    sub-tasks preventing at the query layer. This script must not undo that
    at the migration layer.
    """


def _format_users(users: list[dict]) -> str:
    return "\n".join(
        f"  {user['_id']}  {user.get('email', '<no email>')}" for user in users
    )


async def resolve_target_user(db, explicit_user_id: Optional[str]) -> dict:
    """Return the single user document to assign orphans to, or raise
    `Refused`.

    Sorted by `created_at` ascending so "first registered" is well-defined
    and reproducible — the same ordering `modules/auth/store.py` writes at
    registration time.
    """
    users = [doc async for doc in db.users.find({}).sort("created_at", 1)]

    if not users:
        raise Refused(
            "No registered users found. There is no one to assign orphaned "
            "documents to — register a user first, then re-run this script."
        )

    if explicit_user_id is not None:
        for user in users:
            if str(user["_id"]) == explicit_user_id:
                return user
        raise Refused(
            f"--user-id {explicit_user_id!r} does not match any registered "
            f"user. {len(users)} user(s) are registered:\n{_format_users(users)}"
        )

    if len(users) > 1:
        raise Refused(
            f"{len(users)} users are registered; refusing to guess which one "
            "owns the orphaned documents — that would silently hand one "
            "user's history to another. Re-run with --user-id <id> naming "
            f"one explicitly:\n{_format_users(users)}"
        )

    return users[0]


async def backfill_collection(
    db, name: str, target_user_id: str, *, apply: bool
) -> dict:
    """Report (and, if `apply`, perform) the backfill for one collection.

    Orphans are updated one at a time by `_id` rather than via a single
    bulk `update_many`, so this works identically against a real Motor
    collection and against tests/fake_mongo.py's FakeCollection, which
    implements `update_one` (used throughout the rest of the app) but not
    `update_many`.
    """
    collection = getattr(db, name)
    orphans = [doc async for doc in collection.find(ORPHAN_FILTER)]

    updated = 0
    if apply:
        for doc in orphans:
            result = await collection.update_one(
                {"_id": doc["_id"]}, {"$set": {"user_id": target_user_id}}
            )
            if result.modified_count:
                updated += 1

    return {"collection": name, "found": len(orphans), "updated": updated}


async def run(db, *, apply: bool, user_id: Optional[str] = None) -> int:
    """The whole operation against an already-open database handle.

    Takes `db` as a parameter (rather than calling `get_db()` itself) so
    tests can hand it a `tests/fake_mongo.py` FakeDatabase and this function
    never has to know the difference.

    Returns a process exit code: 0 on success (including a clean dry run),
    1 if the run was refused.
    """
    try:
        target = await resolve_target_user(db, user_id)
    except Refused as exc:
        print(f"REFUSED: {exc}")
        return 1

    target_id = str(target["_id"])
    print(f"Target user: {target_id}  <{target.get('email', '<no email>')}>")
    if user_id is None:
        print("Resolved as the first registered user, by created_at ascending.")
    else:
        print(f"Resolved via explicit --user-id={user_id!r}.")

    mode = "APPLY (writing changes)" if apply else "DRY RUN (no changes will be written)"
    print(f"Mode: {mode}")
    print()

    for name in COLLECTIONS_TO_BACKFILL:
        result = await backfill_collection(db, name, target_id, apply=apply)
        if apply:
            print(f"  {name}: {result['found']} orphan(s) found, {result['updated']} updated")
        else:
            print(f"  {name}: {result['found']} orphan(s) found, would update {result['found']}")

    print()
    if apply:
        print("Apply complete.")
    else:
        print("Dry run complete — no changes were written. Re-run with --apply to write them.")

    return 0


def _parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Backfill user_id onto pre-multi-tenant documents in applications, "
            "reapplications, scraped_jobs and form_sessions. Dry-run by "
            "default; pass --apply to actually write."
        )
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write the backfill. Without this flag, the script only reports "
        "what it would do and writes nothing.",
    )
    parser.add_argument(
        "--user-id",
        default=None,
        help="Explicit target user id (users._id as a string). Required if "
        "more than one user is registered; optional if exactly one is.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list] = None) -> int:  # pragma: no cover — exercised by hand, not by the suite
    """CLI entry point. Not called by any test in this repo: doing so would
    call the real `get_db()` and reach whatever MongoDB is configured in the
    environment, which is exactly what this script's tests must never do.
    """
    args = _parse_args(argv)
    db = get_db()
    return asyncio.run(run(db, apply=args.apply, user_id=args.user_id))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
