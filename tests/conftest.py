"""Test-session bootstrap.

Makes the suite reproducible on a fresh clone / CI, where no .env exists.
shared/config.py:SharedSettings.jwt_secret defaults to "" (deliberately, so
production never signs with an empty secret) — but that same empty default
means service.create_access_token()/decode_token() raise RuntimeError for
*any* test that isn't the ones specifically exercising that empty-secret
guard. On a machine with a local .env (this one, during development) that
never showed up, because .env supplied a real secret and masked it.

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

from shared.config import get_shared_settings  # noqa: E402

# get_shared_settings() is @lru_cache()d. If it was already called (and
# memoized an empty jwt_secret) by something imported before this file —
# shouldn't happen given the load-order guarantee above, but this is a
# one-line, zero-cost guard against that ever going stale — clear it so
# the env var set above is what actually gets read.
get_shared_settings.cache_clear()
