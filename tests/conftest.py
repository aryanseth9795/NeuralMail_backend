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
