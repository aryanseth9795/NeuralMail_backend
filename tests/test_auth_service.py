"""Pure unit tests for modules.auth.service — no DB, no HTTP, no network.

These exercise password hashing and JWT encode/decode in isolation, which
is only possible because service.py has no DB or FastAPI imports.
"""

from datetime import datetime, timedelta, timezone

import jwt
import pytest
from pydantic import ValidationError

from modules.auth import service
from modules.auth.models import LoginRequest, RegisterRequest
from shared.config import get_shared_settings


# ── Password hashing ──


def test_hash_and_verify_round_trip():
    h = service.hash_password("correct horse battery staple")
    assert service.verify_password("correct horse battery staple", h) is True


def test_verify_wrong_password_fails():
    h = service.hash_password("correct horse battery staple")
    assert service.verify_password("not the right password", h) is False


def test_same_password_hashes_differently_each_time():
    """bcrypt salts each hash; two hashes of the same password must differ,
    but both must still verify against that same password."""
    h1 = service.hash_password("same password")
    h2 = service.hash_password("same password")

    assert h1 != h2
    assert service.verify_password("same password", h1) is True
    assert service.verify_password("same password", h2) is True


def test_verify_password_oversized_input_returns_false_not_raise():
    """bcrypt.checkpw() raises ValueError for >72-byte input; verify_password
    must swallow that and report "not a match" rather than propagate."""
    h = service.hash_password("a normal password")
    oversized = "x" * 73
    assert service.verify_password(oversized, h) is False


# ── bcrypt's 72-byte limit, enforced at the schema layer ──


def test_73_byte_password_rejected_by_register_schema():
    long_password = "a" * 73
    assert len(long_password.encode("utf-8")) == 73
    with pytest.raises(ValidationError):
        RegisterRequest(email="user@example.com", password=long_password)


def test_72_byte_password_accepted_by_register_schema():
    ok_password = "a" * 72
    req = RegisterRequest(email="user@example.com", password=ok_password)
    assert req.password == ok_password


def test_oversized_multibyte_password_rejected_by_register_schema():
    """A UTF-8 emoji is 4 bytes — 20 of them is 80 bytes, well over the
    72-byte ceiling, even though it's only 20 *characters*."""
    emoji_password = "\U0001F600" * 20
    assert len(emoji_password) == 20
    assert len(emoji_password.encode("utf-8")) == 80
    with pytest.raises(ValidationError):
        RegisterRequest(email="user@example.com", password=emoji_password)


def test_73_byte_password_rejected_by_login_schema():
    with pytest.raises(ValidationError):
        LoginRequest(email="user@example.com", password="a" * 73)


# ── Token encode/decode ──


def test_access_and_refresh_tokens_decode_to_same_user_id():
    user_id = "507f1f77bcf86cd799439011"
    access = service.create_access_token(user_id)
    refresh = service.create_refresh_token(user_id)

    assert service.decode_token(access, expected_type="access") == user_id
    assert service.decode_token(refresh, expected_type="refresh") == user_id


def test_access_token_rejected_when_expecting_refresh():
    token = service.create_access_token("user-1")
    with pytest.raises(service.TokenWrongTypeError):
        service.decode_token(token, expected_type="refresh")


def test_refresh_token_rejected_when_expecting_access():
    token = service.create_refresh_token("user-1")
    with pytest.raises(service.TokenWrongTypeError):
        service.decode_token(token, expected_type="access")


def test_expired_token_raises_without_sleeping():
    """Construct an already-expired token directly (same secret/algorithm
    service.py uses) instead of waiting for a real token to expire."""
    settings = get_shared_settings()
    now = datetime.now(timezone.utc)
    payload = {
        "sub": "user-1",
        "iat": now - timedelta(minutes=20),
        "exp": now - timedelta(minutes=5),
        "type": "access",
    }
    token = jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)

    with pytest.raises(service.TokenExpiredError):
        service.decode_token(token, expected_type="access")


def test_token_signed_with_different_secret_raises():
    payload = {
        "sub": "user-1",
        "iat": datetime.now(timezone.utc),
        "exp": datetime.now(timezone.utc) + timedelta(minutes=5),
        "type": "access",
    }
    token = jwt.encode(payload, "a-totally-different-secret", algorithm="HS256")

    with pytest.raises(service.TokenInvalidError):
        service.decode_token(token, expected_type="access")


def test_garbage_token_raises_not_none():
    with pytest.raises(service.TokenInvalidError):
        service.decode_token("this-is-not-a-jwt-at-all", expected_type="access")


def test_token_missing_sub_claim_raises():
    settings = get_shared_settings()
    now = datetime.now(timezone.utc)
    payload = {"iat": now, "exp": now + timedelta(minutes=5), "type": "access"}
    token = jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)

    with pytest.raises(service.TokenInvalidError):
        service.decode_token(token, expected_type="access")


# ── jwt_secret must never be used empty ──


class _EmptySecretSettings:
    jwt_secret = ""
    jwt_algorithm = "HS256"
    access_token_expire_minutes = 15
    refresh_token_expire_days = 30


def test_empty_jwt_secret_raises_on_sign(monkeypatch):
    monkeypatch.setattr(service, "get_shared_settings", lambda: _EmptySecretSettings())
    with pytest.raises(RuntimeError):
        service.create_access_token("user-1")


def test_empty_jwt_secret_raises_on_decode(monkeypatch):
    token = service.create_access_token("user-1")  # signed with the real (configured) secret
    monkeypatch.setattr(service, "get_shared_settings", lambda: _EmptySecretSettings())
    with pytest.raises(RuntimeError):
        service.decode_token(token, expected_type="access")
