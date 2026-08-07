"""Pure auth logic: bcrypt password hashing/verification and JWT
encode/decode.

PURE — no DB, no FastAPI imports. Everything here must be testable in
complete isolation (see tests/test_auth_service.py), which is what lets the
whole auth module be exercised without a running MongoDB.
"""

from datetime import datetime, timedelta, timezone

import bcrypt
import jwt

from shared.config import get_shared_settings

ACCESS_TOKEN_TYPE = "access"
REFRESH_TOKEN_TYPE = "refresh"


class TokenError(Exception):
    """Base class for all token decode failures. Callers that just want a
    401 can catch this; callers that care why can catch the subclasses."""


class TokenExpiredError(TokenError):
    """The token's `exp` claim is in the past."""


class TokenInvalidError(TokenError):
    """Signature invalid, malformed token, or missing required claims."""


class TokenWrongTypeError(TokenError):
    """The token's `type` claim doesn't match what the caller asked for
    (e.g. a refresh token presented where an access token is required)."""


# ── Passwords ──


def hash_password(password: str) -> bytes:
    """Hash a password with bcrypt. Caller must have already enforced the
    72-byte limit (see modules.auth.models) — this does not truncate."""
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt())


def verify_password(password: str, password_hash: bytes) -> bool:
    """Check a password against a bcrypt hash. Returns False (never raises)
    for a mismatch, an over-length input, or any other bcrypt ValueError —
    all of those just mean "not a valid match"."""
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash)
    except ValueError:
        return False


# ── JWTs ──


def _get_secret() -> str:
    """Fetch the configured JWT secret, refusing to proceed with an empty
    one. Never sign or verify with "" — that would make every unsigned or
    wrongly-signed token in the world valid."""
    secret = get_shared_settings().jwt_secret
    if not secret:
        raise RuntimeError(
            "JWT_SECRET is not set. Generate one with: "
            'python -c "import secrets; print(secrets.token_urlsafe(48))" '
            "and set it in .env as JWT_SECRET=<value>."
        )
    return secret


def _create_token(user_id: str, token_type: str, expires_delta: timedelta) -> str:
    settings = get_shared_settings()
    secret = _get_secret()
    now = datetime.now(timezone.utc)
    payload = {
        "sub": user_id,
        "iat": now,
        "exp": now + expires_delta,
        "type": token_type,
    }
    return jwt.encode(payload, secret, algorithm=settings.jwt_algorithm)


def create_access_token(user_id: str) -> str:
    settings = get_shared_settings()
    return _create_token(
        user_id, ACCESS_TOKEN_TYPE, timedelta(minutes=settings.access_token_expire_minutes)
    )


def create_refresh_token(user_id: str) -> str:
    settings = get_shared_settings()
    return _create_token(
        user_id, REFRESH_TOKEN_TYPE, timedelta(days=settings.refresh_token_expire_days)
    )


def decode_token(token: str, expected_type: str) -> str:
    """Decode and verify a JWT, returning the `sub` (user id) claim.

    The `type` claim is checked explicitly and must equal `expected_type` —
    without this, a 30-day refresh token could be presented anywhere an
    access token is accepted, defeating the short access-token lifetime.

    Raises:
        TokenExpiredError: `exp` has passed.
        TokenWrongTypeError: `type` claim doesn't match `expected_type`.
        TokenInvalidError: bad signature, malformed token, or missing
            required claims. Never returns None for bad input.
    """
    settings = get_shared_settings()
    secret = _get_secret()

    try:
        payload = jwt.decode(token, secret, algorithms=[settings.jwt_algorithm])
    except jwt.ExpiredSignatureError as e:
        raise TokenExpiredError("token has expired") from e
    except jwt.InvalidTokenError as e:
        raise TokenInvalidError("token is invalid") from e

    token_type = payload.get("type")
    if token_type != expected_type:
        raise TokenWrongTypeError(f"expected a {expected_type!r} token, got {token_type!r}")

    sub = payload.get("sub")
    if not sub:
        raise TokenInvalidError("token missing 'sub' claim")

    return sub
