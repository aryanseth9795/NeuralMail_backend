"""Fernet-based encryption for per-user secrets (Gemini/Resend API keys)
stored in Mongo.

This is the module Phase 0 deliberately deferred (Task 0.2 deleted a dead,
broken copy rather than build it speculatively). Task 1.2 is its first real
consumer: modules/auth/router.py encrypts a user's API keys before they're
written to users.settings, and decrypts them (briefly, in-memory, only to
mask them for display — see modules/auth/keys_service.mask_key) when
reading them back.

Mirrors the empty-secret guard in modules/auth/service.py's _get_secret()
(~line 60-70): encrypt()/decrypt() must never run with an empty encryption
key. Raise a clear, actionable RuntimeError right at this boundary instead
of letting Fernet() fail deep inside the cryptography library with an
opaque error.
"""

from cryptography.fernet import Fernet

from shared.config import get_shared_settings


def _get_fernet() -> Fernet:
    key = get_shared_settings().encryption_key
    if not key:
        raise RuntimeError(
            "ENCRYPTION_KEY is not set. Generate one with: "
            'python -c "from cryptography.fernet import Fernet; '
            'print(Fernet.generate_key().decode())" '
            "and set it in .env as ENCRYPTION_KEY=<value>."
        )
    return Fernet(key.encode("ascii"))


def encrypt(plaintext: str) -> str:
    """Encrypt plaintext, returning the Fernet token as an ASCII str.

    Fernet tokens are URL-safe base64 ASCII, so the result can be stored
    as a plain Mongo string field — no BSON binary needed.
    """
    return _get_fernet().encrypt(plaintext.encode("utf-8")).decode("ascii")


def decrypt(token: str) -> str:
    """Decrypt a Fernet token produced by encrypt().

    Raises cryptography.fernet.InvalidToken if the token is malformed, was
    tampered with, or was encrypted under a different key than the one
    currently configured — never returns garbage for a bad token.
    """
    return _get_fernet().decrypt(token.encode("ascii")).decode("utf-8")
