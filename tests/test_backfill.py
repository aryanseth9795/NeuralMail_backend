"""Tests for scripts/backfill_user_id.py — Task 1.5f.

This script touches **live production data** when the owner runs it for
real, so these tests are the entire evidence base for its safety claims; see
the module docstring on scripts/backfill_user_id.py and the task report for
the safety model this pins.

No test here ever calls `scripts.backfill_user_id.main()`. `main()` is the
only thing in that module that calls the real `shared.mongodb.get_db()`, and
calling it would reach whatever MongoDB the environment happens to be
configured against — exactly what this suite (and the task's hard
constraint) must never do. Every test below drives `run()` /
`resolve_target_user()` / `backfill_collection()` directly against a
tests/fake_mongo.py FakeDatabase, the same technique
tests/test_mongodb_scoping.py uses.
"""

import copy
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from bson import ObjectId

from scripts.backfill_user_id import (
    COLLECTIONS_TO_BACKFILL,
    EPHEMERAL_COLLECTIONS_SKIPPED,
    Refused,
    _parse_args,
    backfill_collection,
    resolve_target_user,
    run,
)
from tests.fake_mongo import install_fake_db

EARLIER = datetime(2025, 1, 1, tzinfo=timezone.utc)
LATER = EARLIER + timedelta(days=30)

OTHER_USER_ID = "6a76db085601ae5c18e7143e"  # syntactically valid but unregistered


def _user(created_at: datetime, email: str) -> dict:
    return {"_id": ObjectId(), "email": email, "created_at": created_at}


def _orphan(**fields) -> dict:
    """A pre-migration document: no user_id field at all."""
    doc = {"_id": ObjectId(), "company_name": "Acme"}
    doc.update(fields)
    return doc


def _owned(user_id: str, **fields) -> dict:
    doc = {"_id": ObjectId(), "company_name": "Acme", "user_id": user_id}
    doc.update(fields)
    return doc


# ── CLI wiring: dry-run is the default, --apply is an explicit opt-in ──


def test_no_arguments_means_dry_run():
    args = _parse_args([])
    assert args.apply is False
    assert args.user_id is None


def test_apply_flag_opts_into_writing():
    args = _parse_args(["--apply"])
    assert args.apply is True


def test_user_id_flag_is_captured():
    args = _parse_args(["--user-id", "abc123"])
    assert args.user_id == "abc123"


def test_the_documented_invocation_actually_runs():
    """`python scripts/backfill_user_id.py` must import.

    Running a file by path puts *its own directory* (scripts/) on sys.path[0],
    not the backend root — so `from shared.mongodb import get_db` fails with
    ModuleNotFoundError unless the script puts the root there itself. Every
    other test in this file missed that because pytest.ini sets
    `pythonpath = .`, handing the suite a root the real invocation never gets.

    `--help` returns inside _parse_args, well before main() calls get_db(), so
    this stays inside the suite's hard constraint of never reaching a real
    MongoDB. PYTHONPATH is stripped so an operator's shell can't supply the
    very thing being tested for.
    """
    backend_root = Path(__file__).resolve().parents[1]
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}

    result = subprocess.run(
        [sys.executable, os.path.join("scripts", "backfill_user_id.py"), "--help"],
        cwd=str(backend_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert "ModuleNotFoundError" not in result.stderr, result.stderr
    assert result.returncode == 0, result.stderr


# ── Dry run writes nothing ──


async def test_dry_run_writes_nothing(monkeypatch):
    db = install_fake_db(monkeypatch)
    user = _user(EARLIER, "owner@example.com")
    db.users.documents.append(user)
    orphan = _orphan()
    db.applications.documents.append(orphan)
    snapshot = copy.deepcopy(db.applications.documents)

    exit_code = await run(db, apply=False)

    assert exit_code == 0
    assert db.applications.documents == snapshot
    assert "user_id" not in db.applications.documents[0]


async def test_dry_run_reports_what_it_would_do_without_writing(monkeypatch, capsys):
    db = install_fake_db(monkeypatch)
    user = _user(EARLIER, "owner@example.com")
    db.users.documents.append(user)
    db.applications.documents.append(_orphan())
    db.reapplications.documents.append(_orphan())
    db.scraped_jobs.documents.append(_orphan())
    db.form_sessions.documents.append(_orphan())

    exit_code = await run(db, apply=False)

    assert exit_code == 0
    out = capsys.readouterr().out
    assert str(user["_id"]) in out
    assert "owner@example.com" in out
    assert "DRY RUN" in out
    # Nothing written despite being reported as a would-be change.
    for name in COLLECTIONS_TO_BACKFILL:
        for doc in getattr(db, name).documents:
            assert "user_id" not in doc


# ── --apply stamps exactly the orphans and nothing else ──


async def test_apply_stamps_orphans_only(monkeypatch):
    db = install_fake_db(monkeypatch)
    user = _user(EARLIER, "owner@example.com")
    db.users.documents.append(user)
    target_id = str(user["_id"])

    orphan = _orphan()
    already_someone_elses = _owned(OTHER_USER_ID)
    db.applications.documents.extend([orphan, already_someone_elses])

    exit_code = await run(db, apply=True)

    assert exit_code == 0
    stamped = next(d for d in db.applications.documents if d["_id"] == orphan["_id"])
    untouched = next(
        d for d in db.applications.documents if d["_id"] == already_someone_elses["_id"]
    )
    assert stamped["user_id"] == target_id
    assert untouched["user_id"] == OTHER_USER_ID  # never overwritten
    assert len(db.applications.documents) == 2  # nothing inserted, nothing deleted


async def test_apply_reports_per_collection_counts(monkeypatch, capsys):
    db = install_fake_db(monkeypatch)
    user = _user(EARLIER, "owner@example.com")
    db.users.documents.append(user)
    db.applications.documents.extend([_orphan(), _orphan()])
    db.reapplications.documents.append(_orphan())
    # scraped_jobs left empty on purpose: 0 found, 0 updated must be reported too.
    db.form_sessions.documents.append(_orphan())

    exit_code = await run(db, apply=True)

    assert exit_code == 0
    out = capsys.readouterr().out
    assert "applications: 2 orphan(s) found, 2 updated" in out
    assert "reapplications: 1 orphan(s) found, 1 updated" in out
    assert "scraped_jobs: 0 orphan(s) found, 0 updated" in out
    assert "form_sessions: 1 orphan(s) found, 1 updated" in out


# ── Idempotence: a second --apply run is a no-op ──


async def test_second_apply_run_is_a_no_op(monkeypatch):
    db = install_fake_db(monkeypatch)
    user = _user(EARLIER, "owner@example.com")
    db.users.documents.append(user)
    db.applications.documents.append(_orphan())
    db.reapplications.documents.append(_orphan())
    db.scraped_jobs.documents.append(_orphan())

    first = await run(db, apply=True)
    snapshot_after_first = copy.deepcopy(
        {name: getattr(db, name).documents for name in COLLECTIONS_TO_BACKFILL}
    )

    second = await run(db, apply=True)

    assert (first, second) == (0, 0)
    for name in COLLECTIONS_TO_BACKFILL:
        assert getattr(db, name).documents == snapshot_after_first[name]

    # And directly: the second pass finds zero orphans in every collection.
    for name in COLLECTIONS_TO_BACKFILL:
        result = await backfill_collection(db, name, str(user["_id"]), apply=True)
        assert result == {"collection": name, "found": 0, "updated": 0}


# ── A document with a different existing user_id is never touched ──


async def test_document_with_a_different_user_id_is_never_touched(monkeypatch):
    db = install_fake_db(monkeypatch)
    user = _user(EARLIER, "owner@example.com")
    db.users.documents.append(user)
    victim = _owned(OTHER_USER_ID)
    db.applications.documents.append(victim)
    db.reapplications.documents.append(_owned(OTHER_USER_ID))
    db.scraped_jobs.documents.append(_owned(OTHER_USER_ID))

    exit_code = await run(db, apply=True)

    assert exit_code == 0
    for name in COLLECTIONS_TO_BACKFILL:
        for doc in getattr(db, name).documents:
            assert doc["user_id"] == OTHER_USER_ID


# ── Refuse ambiguity: zero users ──


async def test_zero_users_refuses(monkeypatch, capsys):
    db = install_fake_db(monkeypatch)
    orphan = _orphan()
    db.applications.documents.append(orphan)

    exit_code = await run(db, apply=True)

    assert exit_code == 1
    assert "user_id" not in db.applications.documents[0]
    assert "REFUSED" in capsys.readouterr().out


async def test_resolve_target_user_raises_on_zero_users(monkeypatch):
    db = install_fake_db(monkeypatch)
    try:
        await resolve_target_user(db, None)
        assert False, "expected Refused"
    except Refused as exc:
        assert "No registered users" in str(exc)


# ── Refuse ambiguity: two users, no --user-id ──


async def test_two_users_without_user_id_refuses(monkeypatch, capsys):
    db = install_fake_db(monkeypatch)
    db.users.documents.append(_user(EARLIER, "first@example.com"))
    db.users.documents.append(_user(LATER, "second@example.com"))
    orphan = _orphan()
    db.applications.documents.append(orphan)

    exit_code = await run(db, apply=True)

    assert exit_code == 1
    assert "user_id" not in db.applications.documents[0]
    out = capsys.readouterr().out
    assert "REFUSED" in out
    assert "first@example.com" in out and "second@example.com" in out


# ── Two users, with --user-id: proceeds against the named one ──


async def test_two_users_with_user_id_proceeds_against_named_user(monkeypatch):
    db = install_fake_db(monkeypatch)
    first = _user(EARLIER, "first@example.com")
    second = _user(LATER, "second@example.com")
    db.users.documents.extend([first, second])
    orphan = _orphan()
    db.applications.documents.append(orphan)

    exit_code = await run(db, apply=True, user_id=str(second["_id"]))

    assert exit_code == 0
    stamped = db.applications.documents[0]
    # Proves the explicit --user-id wins over "first registered" — the
    # orphan goes to `second`, not `first`.
    assert stamped["user_id"] == str(second["_id"])
    assert stamped["user_id"] != str(first["_id"])


async def test_user_id_not_matching_any_registered_user_refuses(monkeypatch):
    db = install_fake_db(monkeypatch)
    db.users.documents.append(_user(EARLIER, "first@example.com"))
    db.users.documents.append(_user(LATER, "second@example.com"))

    try:
        await resolve_target_user(db, OTHER_USER_ID)
        assert False, "expected Refused"
    except Refused as exc:
        assert OTHER_USER_ID in str(exc)


# ── The ephemeral collection is left alone; form_sessions is not ephemeral ──


async def test_ephemeral_collections_are_left_alone(monkeypatch):
    db = install_fake_db(monkeypatch)
    db.users.documents.append(_user(EARLIER, "owner@example.com"))
    # `batches` is the only genuinely unreachable collection: no list-all
    # endpoint exists, so a stamped user_id would buy nothing.
    assert EPHEMERAL_COLLECTIONS_SKIPPED == ("batches",)
    for name in EPHEMERAL_COLLECTIONS_SKIPPED:
        assert name not in COLLECTIONS_TO_BACKFILL

    batch_orphan = {"_id": "batch-uuid-1", "drafts": []}
    db.batches.documents.append(batch_orphan)

    exit_code = await run(db, apply=True)

    assert exit_code == 0
    assert db.batches.documents == [batch_orphan]
    assert "user_id" not in db.batches.documents[0]


async def test_form_sessions_are_backfilled_not_skipped(monkeypatch):
    """GET /fill-form/history is a real, scoped, user-visible page.

    An orphaned session is invisible there for exactly the same reason an
    orphaned application is invisible on the dashboard, so it is history
    worth restoring — not ephemeral state.
    """
    db = install_fake_db(monkeypatch)
    user = _user(EARLIER, "owner@example.com")
    db.users.documents.append(user)
    assert "form_sessions" in COLLECTIONS_TO_BACKFILL
    assert "form_sessions" not in EPHEMERAL_COLLECTIONS_SKIPPED

    session_orphan = {"_id": "session-uuid-1", "form_url": "https://forms.example.com/x"}
    owned = {"_id": "session-uuid-2", "user_id": OTHER_USER_ID}
    db.form_sessions.documents.extend([session_orphan, owned])

    exit_code = await run(db, apply=True)

    assert exit_code == 0
    assert db.form_sessions.documents[0]["user_id"] == str(user["_id"])
    # The already-owned session keeps its owner.
    assert db.form_sessions.documents[1]["user_id"] == OTHER_USER_ID


# ── "First registered" is resolved by created_at ascending, and it shows ──


async def test_single_user_is_resolved_as_first_registered(monkeypatch, capsys):
    db = install_fake_db(monkeypatch)
    user = _user(EARLIER, "owner@example.com")
    db.users.documents.append(user)

    target = await resolve_target_user(db, None)

    assert target["_id"] == user["_id"]


async def test_ambiguous_refusal_lists_users_by_created_at_not_insertion_order(monkeypatch):
    """Two users refuses regardless of order (see
    test_two_users_without_user_id_refuses) — this pins that the listing in
    the refusal message itself is chronological, so an operator reading it
    to pick a --user-id sees "first registered" actually first.

    Inserted out of chronological order on purpose: this only passes if
    resolve_target_user sorts on created_at rather than trusting collection
    order.
    """
    db = install_fake_db(monkeypatch)
    later = _user(LATER, "second@example.com")
    earlier = _user(EARLIER, "first@example.com")
    db.users.documents.extend([later, earlier])

    try:
        await resolve_target_user(db, None)
        assert False, "expected Refused"
    except Refused as exc:
        message = str(exc)
        assert message.index("first@example.com") < message.index("second@example.com")
