"""Test-session bootstrap.

Makes the suite reproducible on a fresh clone / CI, where no .env exists.
shared/config.py:SharedSettings.jwt_secret defaults to "" (deliberately, so
production never signs with an empty secret) — but that same empty default
means service.create_access_token()/decode_token() raise RuntimeError for
*any* test that isn't the ones specifically exercising that empty-secret
guard. On a machine with a local .env (this one, during development) that
never showed up, because .env supplied a real secret and masked it.

encryption_key (shared/crypto.py, Task 1.2) has the exact same shape of
problem for the exact same reason — it also defaults to "" so production
never encrypts with an empty key — so it gets the exact same treatment
here: a test-only value, set the same guarded way.

This must run before shared.config.get_shared_settings() is called by
*any* import in the test session — pytest guarantees conftest.py in this
directory loads before any test module here is imported, so setting the
env var at import time of this file is early enough.
"""

import atexit
import os
import shutil
import tempfile
from pathlib import Path

import pytest

# Deliberately not os.environ.setdefault(): that only fills a key that's
# *absent*, but service._get_secret() treats an empty string the same as
# absent ("if not secret: raise") — and a caller (or CI) can perfectly
# well export JWT_SECRET="" rather than leaving it unset. Match that same
# falsy check here, or a present-but-empty JWT_SECRET slips through and
# the whole point of this file is defeated.
if not os.environ.get("JWT_SECRET"):
    os.environ["JWT_SECRET"] = "test-secret-not-for-production-do-not-use"

# Same reasoning as JWT_SECRET above, applied to shared/crypto.py's key.
# This is a real, valid Fernet key (generate one the same way:
# `python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"`)
# — it has to decode successfully as 32 url-safe-base64 bytes for
# Fernet(...) to accept it at all — but it is test-only and is never used
# for anything but this suite's own encrypt/decrypt round trips.
if not os.environ.get("ENCRYPTION_KEY"):
    os.environ["ENCRYPTION_KEY"] = "bksA8VMn14mR1fjezecl_bxpgEC_vj67CSn3lCS6Ksw="

# The *default* ChromaDB directory for the whole session, set here rather than
# left to fixtures. Unconditionally, unlike the two secrets above: there is no
# such thing as a caller who wants the suite writing to their real store.
#
# This is prevention, where `real_data_directories_stay_untouched` below is
# only detection. A test that forgets to redirect ChromaDB does not fail —
# ./chroma_data is an ordinary working path — it succeeds, and
# `ingest_profile` deletes a collection outright on its way. Detecting that in
# teardown reports the loss after it has happened; making the default harmless
# means it never does. Both are kept, because they close the hole from
# opposite ends.
_TEST_CHROMA_DIR = tempfile.mkdtemp(prefix="jobberai-tests-chroma-")
atexit.register(shutil.rmtree, _TEST_CHROMA_DIR, True)
os.environ["CHROMA_PERSIST_DIR"] = _TEST_CHROMA_DIR

from shared import storage  # noqa: E402
from shared.config import get_shared_settings  # noqa: E402

# get_shared_settings() is @lru_cache()d. If it was already called (and
# memoized an empty jwt_secret) by something imported before this file —
# shouldn't happen given the load-order guarantee above, but this is a
# one-line, zero-cost guard against that ever going stale — clear it so
# the env var set above is what actually gets read.
get_shared_settings.cache_clear()


# ── The suite never writes to the developer's real data (Task 1.5d) ──
#
# Everything else in this suite is fake by construction: there is no Mongo and
# no network, so a test that forgot to stub something simply fails. The two
# directories below are the exception — they are ordinary local paths that
# *work*, so a test that forgets to redirect `shared.storage.UPLOADS_ROOT` or
# `chroma_persist_dir` doesn't fail, it quietly overwrites the developer's own
# résumé or rewrites their profile embeddings. `shared/vectorstore.py`'s
# `ingest_profile` deletes a whole collection, so "quietly" there means
# "irreversibly".
#
# Two layers, because they do different jobs:
#
#   * `uploads_root_is_never_the_real_one` and the CHROMA_PERSIST_DIR default
#     set above *prevent*: the defaults every test inherits point somewhere
#     disposable, so forgetting costs nothing.
#   * `real_data_directories_stay_untouched` *detects*: it compares a snapshot
#     and fails in teardown. That is after the fact — it reports a deleted
#     collection rather than stopping one — so it is the backstop, not the
#     guarantee. It exists to catch a route into these paths that the
#     redirections above do not cover.
#
# Anchored on this file rather than the working directory. `UPLOADS_ROOT` and
# `chroma_persist_dir` are themselves CWD-relative today, so a different CWD
# would move the real data too — but that is a coincidence to rely on, and a
# guard that silently checks an empty tree is worse than none.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_PROTECTED_DIRECTORIES = (_REPO_ROOT / "chroma_data", _REPO_ROOT / "uploads")


@pytest.fixture(autouse=True)
def uploads_root_is_never_the_real_one(tmp_path, monkeypatch):
    """Every test gets a disposable upload tree unless it asks for its own.

    `shared/storage.py` reads `UPLOADS_ROOT` at call time and is the only
    place an uploaded-file path is built, so this one line redirects every
    path in the application. Tests that want to inspect the tree (see
    tests/test_uploads_isolation.py's `uploads_root`) patch it again to a
    location they hold a handle to; autouse fixtures are set up first, so the
    more specific one wins.
    """
    monkeypatch.setattr(storage, "UPLOADS_ROOT", str(tmp_path / "uploads-default"))


def _snapshot(path: Path) -> dict:
    """Every entry under `path`: files by size and modification time,
    directories by name. `{}` if `path` does not exist, so its later
    *creation* shows up as a diff.

    Directories are included because a bare `ensure_user_uploads_dir` creates
    an empty one and writes no file at all — invisible to a files-only sweep,
    and still real data appearing in a real tree.
    """
    entries: dict = {}
    if not path.exists():
        return entries
    for child in path.rglob("*"):
        key = str(child.relative_to(path))
        try:
            entries[key] = "dir" if child.is_dir() else (child.stat().st_size, child.stat().st_mtime_ns)
        except OSError:  # pragma: no cover — raced away mid-walk
            continue
    return entries


@pytest.fixture
def bypass_onboarding_gate():
    """Neutralise `require_onboarded` for a test about what happens *past* the
    front door.

    Opt-in, never autouse. The onboarding gate (`modules/auth/onboarding.py`)
    is a precondition on every route that drafts, sends, fills or scrapes, so
    without this every test in the isolation and identity suites would stop at
    a 403 and never reach the behaviour it was written to protect —
    cross-tenant batch access, per-user Resend credentials, the
    identity-not-configured refusal.

    Overriding is deliberately preferred over handing those fixtures
    fully-onboarded users. Several of them exist precisely to check what
    happens when a credential is *missing* or unreadable
    (test_email_isolation's 400 and 409 cases); making their users complete
    enough to pass the gate would delete the condition under test. The gate's
    own behaviour — who is refused, which routes are gated, and which must
    never be — is owned by tests/test_onboarding.py, which does not use this
    fixture.

    `require_onboarded` is attached via `dependencies=[...]`, so its return
    value is discarded and the override needs no body.
    """
    import main
    from modules.auth import onboarding

    main.app.dependency_overrides[onboarding.require_onboarded] = lambda: None
    yield
    main.app.dependency_overrides.pop(onboarding.require_onboarded, None)


@pytest.fixture(autouse=True)
def real_data_directories_stay_untouched():
    before = {path: _snapshot(path) for path in _PROTECTED_DIRECTORIES}
    yield
    for path in _PROTECTED_DIRECTORIES:
        after = _snapshot(path)
        assert after == before[path], (
            f"this test wrote to {path}, which is real local data, not a fixture. "
            "Point shared.storage.UPLOADS_ROOT / chroma_persist_dir at tmp_path "
            "instead — see tests/test_uploads_isolation.py and "
            "tests/test_vectorstore_isolation.py for the fixtures that do it."
        )
