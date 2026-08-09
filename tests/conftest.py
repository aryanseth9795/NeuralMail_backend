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

import os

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
# Cheap enough to run on every test (fourteen files today), and it is worth
# far more than the equivalent code review: it holds for tests nobody has
# written yet.
_PROTECTED_DIRECTORIES = ("./chroma_data", "./uploads")


def _snapshot(path: str) -> dict:
    """Every file under `path`, by size and modification time. `{}` if the
    directory does not exist — its later *creation* then shows up as a diff."""
    entries = {}
    for root, _dirs, files in os.walk(path):
        for name in files:
            full = os.path.join(root, name)
            try:
                info = os.stat(full)
            except OSError:  # pragma: no cover — raced away mid-walk
                continue
            entries[os.path.relpath(full, path)] = (info.st_size, info.st_mtime_ns)
    return entries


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
