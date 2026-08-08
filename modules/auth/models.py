"""Pydantic schemas for the auth module, plus the shape of the `users`
Mongo document (`settings` sub-shape lives here as `UserSettings` so
store.py doesn't duplicate the field defaults).

No DB or FastAPI imports here beyond Pydantic itself — kept alongside
service.py's purity rule so schemas can be unit tested without a DB.
"""

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, EmailStr, field_validator

# Tri-state machine-readable signal for one provider key field.
#   "unset"      - never configured; nothing stored.
#   "ok"         - stored (or just-validated) and decrypts fine; usable.
#   "unreadable" - a value is stored but cannot be decrypted under the
#                  current ENCRYPTION_KEY (rotation, env mixup, a legacy
#                  plaintext value) — recoverable via a fresh PUT, but NOT
#                  usable right now.
KeyStatus = Literal["unset", "ok", "unreadable"]

# bcrypt 5.x raises ValueError for passwords over 72 *bytes* (not
# characters). Reject here, at the schema boundary, so hash_password() /
# verify_password() never see an over-long input and never need to decide
# whether to truncate (they must not — truncation would make two different
# passwords equivalent).
_MAX_PASSWORD_BYTES = 72
_MIN_PASSWORD_LENGTH = 8


def _check_password_bytes(password: str) -> str:
    if len(password.encode("utf-8")) > _MAX_PASSWORD_BYTES:
        raise ValueError(f"Password must be at most {_MAX_PASSWORD_BYTES} bytes (UTF-8 encoded)")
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


class UpdateKeysRequest(BaseModel):
    """PUT /me/keys request body. Every field is optional, and this is a
    genuine partial update: a field the caller omits leaves the
    corresponding stored value untouched (see
    store.update_user_settings — it $sets only the fields present here,
    never the whole settings subdocument). API keys are validated against
    their provider before anything is written; emails are not secrets and
    aren't validated against anything external."""

    gemini_api_key: Optional[str] = None
    resend_api_key: Optional[str] = None
    sender_email: Optional[EmailStr] = None
    reply_to_email: Optional[EmailStr] = None

    @field_validator("gemini_api_key", "resend_api_key")
    @classmethod
    def _strip_and_reject_blank(cls, v: Optional[str]) -> Optional[str]:
        """Strip surrounding whitespace and reject an empty/whitespace-only
        result. Two concrete failures this prevents: (1) `""` would
        otherwise survive `exclude_none` in the router (it's not None) and
        trigger a real, pointless outbound validation request; (2) a
        trailing newline (easy to paste in from a terminal/`.env`) makes
        httpx's header-building raise `LocalProtocolError` when sent as
        Resend's Authorization header — that's malformed *input*, not a
        provider outage, but LocalProtocolError subclasses httpx.HTTPError
        and would otherwise be reported to the user as a 503. Reject it
        here, at the schema boundary, before it ever reaches keys_service.
        """
        if v is None:
            return v
        v = v.strip()
        if not v:
            raise ValueError("API key must not be empty or whitespace-only")
        return v


class KeysResponse(BaseModel):
    """GET/PUT /me/keys response shape. `gemini_api_key` / `resend_api_key`
    here are always the *masked* display form (see
    modules.auth.keys_service.mask_key) or None if never configured —
    this model is never constructed from a plaintext key, by construction
    of the router code that builds it. Emails are returned in full; they
    aren't secrets.

    `*_configured` is the machine-readable "can this be used right now?"
    signal — it is False for both "never set" and "stored but undecryptable"
    (see `*_status`, and keys_service.KeyUndecryptable). It used to be true
    for an undecryptable key too (computed as `*_masked is not None`, and
    the undecryptable sentinel string is non-None) — that was an actively
    wrong answer to "can this user draft?" for any code branching on it, and
    is what `*_status` exists to disambiguate: `*_configured` collapses to a
    plain usable/not-usable bool for simple callers, `*_status` keeps the
    distinction between "never set" and "set but broken" for callers (e.g. a
    settings-page badge) that need to render those two states differently.
    """

    gemini_api_key: Optional[str] = None
    gemini_configured: bool = False
    gemini_status: KeyStatus = "unset"
    resend_api_key: Optional[str] = None
    resend_configured: bool = False
    resend_status: KeyStatus = "unset"
    sender_email: Optional[str] = None
    reply_to_email: Optional[str] = None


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
