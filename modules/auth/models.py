"""Pydantic schemas for the auth module, plus the shape of the `users`
Mongo document (`settings` sub-shape lives here as `UserSettings` so
store.py doesn't duplicate the field defaults).

No DB or FastAPI imports here beyond Pydantic itself — kept alongside
service.py's purity rule so schemas can be unit tested without a DB.
"""

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, EmailStr, field_validator

# bcrypt 5.x raises ValueError for passwords over 72 *bytes* (not
# characters). Reject here, at the schema boundary, so hash_password() /
# verify_password() never see an over-long input and never need to decide
# whether to truncate (they must not — truncation would make two different
# passwords equivalent).
_MAX_PASSWORD_BYTES = 72
_MIN_PASSWORD_LENGTH = 8


def _check_password_bytes(password: str) -> str:
    if len(password.encode("utf-8")) > _MAX_PASSWORD_BYTES:
        raise ValueError(f"password must be at most {_MAX_PASSWORD_BYTES} bytes (UTF-8 encoded)")
    return password


class UserSettings(BaseModel):
    """Per-user settings. Created empty at registration; Task 1.2 populates
    real values (per-user API keys, sender identity, provider choice)."""

    gemini_api_key: Optional[str] = None
    resend_api_key: Optional[str] = None
    sender_email: Optional[str] = None
    reply_to_email: Optional[str] = None
    llm_provider: str = "gemini"


class RegisterRequest(BaseModel):
    email: EmailStr
    password: str

    @field_validator("password")
    @classmethod
    def _validate_password(cls, v: str) -> str:
        v = _check_password_bytes(v)
        if len(v) < _MIN_PASSWORD_LENGTH:
            raise ValueError(f"password must be at least {_MIN_PASSWORD_LENGTH} characters")
        return v


class LoginRequest(BaseModel):
    email: EmailStr
    password: str

    @field_validator("password")
    @classmethod
    def _validate_password(cls, v: str) -> str:
        # Only the byte ceiling is enforced here (not the 8-char minimum):
        # login checks an existing password, it doesn't set a new one, and
        # bcrypt.checkpw() raises on >72 bytes exactly like hashpw() does —
        # this guard keeps an oversized login attempt a clean validation
        # error instead of a 500.
        return _check_password_bytes(v)


class RefreshRequest(BaseModel):
    refresh_token: str


class TokenPair(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"


class UserPublic(BaseModel):
    """GET /me response shape — deliberately excludes password_hash and
    settings. Also used as the route's response_model so FastAPI enforces
    the field whitelist even if a caller-side bug ever tried to hand back
    the full user document."""

    id: str
    email: EmailStr
    created_at: datetime
