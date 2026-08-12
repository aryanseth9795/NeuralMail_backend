"""Pydantic schemas for the auth module, plus the shape of the `users`
Mongo document (`settings` sub-shape lives here as `UserSettings` so
store.py doesn't duplicate the field defaults).

No DB or FastAPI imports here beyond Pydantic itself — kept alongside
service.py's purity rule so schemas can be unit tested without a DB.
"""

import re
from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, EmailStr, Field, field_validator

# ── Writing notes: the word cap ──
#
# This field is injected verbatim into the prompt for every draft, so its
# ceiling is a per-generation token cost, not just a database concern. At
# 10,000 words that is roughly 13,000 tokens added to every single draft the
# user asks for — deliberate, and worth knowing before it is raised again.
#
# Counted in *words* rather than characters, so the two ends have to agree on
# what a word is. The definition is "a run of non-whitespace", which is the
# one rule that means the same thing in Python's `re` and in JavaScript's
# RegExp without either side special-casing anything. The frontend mirrors it
# in lib/writingNotes.ts, and the same fixtures are pinned in both test
# suites — but this side is authoritative: the browser check exists to give a
# fast answer, not to be the gate.
WRITING_NOTES_MAX_WORDS = 10_000

_WORD = re.compile(r"\S+")


def count_words(text: str) -> int:
    """Words in a piece of free text, where a word is a run of non-whitespace."""
    return len(_WORD.findall(text))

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


# The settings fields that are *not* secrets: stored as plain text, never
# Fernet-encrypted, never masked, returned in full by GET/PUT /me/keys.
#
# Named once, here, next to UserSettings, because three places have to agree
# on exactly this list — the request schema, the response schema, and the
# router's pass-through to store.update_user_settings. When they disagreed by
# hand-written repetition, adding a field meant remembering three edits and
# the failure mode was a field that silently never persisted.
#
# `sender_email` and `reply_to_email` (Task 1.2) set the treatment the Task
# 1.5g identity fields below follow exactly: plain string in, plain string
# out, per-field `$set`.
PLAIN_SETTINGS_FIELDS = (
    "sender_email",
    "reply_to_email",
    # ── Candidate identity (Task 1.5g) ──
    "full_name",
    "headline",
    "phone",
    "portfolio_url",
    "github_url",
    "linkedin_url",
    "contact_email",
    "writing_notes",
)


class UserSettings(BaseModel):
    """Per-user settings. Created empty at registration; Task 1.2 populates
    the per-user API keys and sender identity, Task 1.5g the candidate
    identity that signs a cover email.

    The identity fields are deliberately *structured settings*, not values
    inferred from the résumé by RAG. An LLM asked to read a phone number or
    an email address out of retrieved text can produce a plausible-looking
    wrong one, and nobody would ever notice: the application email simply
    goes out with a dead number on it. A slightly-off sentence about a
    project is visible on a read-through; a wrong digit is not. Experience
    and projects *do* come from RAG (see COVER_EMAIL_PROMPT's
    `{profile_context}`) — only the contact facts are typed in.
    """

    gemini_api_key: Optional[str] = None
    resend_api_key: Optional[str] = None
    sender_email: Optional[str] = None
    reply_to_email: Optional[str] = None
    llm_provider: str = "gemini"

    # ── Candidate identity (Task 1.5g) ──
    # Not secrets: no Fernet, no masking, returned in full — exactly how
    # sender_email is handled one field up.
    full_name: Optional[str] = None
    headline: Optional[str] = None  # e.g. "B.Tech ECE, IIIT Bhagalpur (2025)"
    phone: Optional[str] = None
    portfolio_url: Optional[str] = None
    github_url: Optional[str] = None
    linkedin_url: Optional[str] = None
    # Falls back to the registration email when unset, so the sign-off can
    # never be missing an address — see
    # modules.mail.services.identity.resolve_identity.
    contact_email: Optional[str] = None
    # One optional free-text field for the emphasis/ordering preferences that
    # used to be hardcoded into COVER_EMAIL_PROMPT around one person's CV
    # ("lead with the UltraTech internship", "then JobberAI, then Finzz...",
    # "never mention years of experience"). Injected verbatim when set. One
    # field, deliberately — not a rules engine and not a template DSL.
    writing_notes: Optional[str] = None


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

    # ── Candidate identity (Task 1.5g) ──
    # `contact_email` gets EmailStr because that is exactly how the two
    # address fields above are already treated; the rest are free text (a
    # phone number's shape is not something this app should have opinions
    # about, and a portfolio URL may legitimately be typed without a scheme).
    full_name: Optional[str] = None
    headline: Optional[str] = None
    phone: Optional[str] = None
    portfolio_url: Optional[str] = None
    github_url: Optional[str] = None
    linkedin_url: Optional[str] = None
    contact_email: Optional[EmailStr] = None
    # Capped, unlike the fields above, because this one is injected verbatim
    # into an LLM prompt: an unbounded free-text field there is unbounded
    # tokens on every draft the user generates. The cap is a word count rather
    # than a character count — see WRITING_NOTES_MAX_WORDS — and is enforced by
    # _limit_writing_notes below rather than by `max_length`, which can only
    # count characters.
    writing_notes: Optional[str] = None

    @field_validator(
        "full_name",
        "headline",
        "phone",
        "portfolio_url",
        "github_url",
        "linkedin_url",
        "writing_notes",
    )
    @classmethod
    def _strip_identity_text(cls, v: Optional[str]) -> Optional[str]:
        """Strip surrounding whitespace, and let the result stand even if it
        is empty.

        Deliberately *not* `_strip_and_reject_blank`'s treatment: for an API
        key, a blank string is malformed input with no meaning, so it's a 422.
        For an identity field it has an obvious meaning — "clear this" — and
        rejecting it would leave a user no way to remove a phone number they
        no longer want on their outgoing mail. A stored blank reads back as
        unset everywhere downstream (see
        modules.mail.services.identity._clean), which for `full_name`
        specifically means drafting returns the first-run state again rather
        than signing a letter with an empty name.
        """
        return v.strip() if v is not None else v

    @field_validator("writing_notes")
    @classmethod
    def _limit_writing_notes(cls, v: Optional[str]) -> Optional[str]:
        """Reject notes over the word cap.

        Runs after `_strip_identity_text` (validators fire in definition
        order), so the surrounding whitespace a paste brings with it is gone
        before anything is counted.

        Rejected rather than truncated. Truncation would silently cut someone's
        instructions mid-sentence and then feed the fragment to the model on
        every draft, which is a worse outcome than being told the text is too
        long — the user cannot see the prompt, so they would never find out.
        """
        if v is None:
            return v

        words = count_words(v)
        if words > WRITING_NOTES_MAX_WORDS:
            raise ValueError(
                f"writing notes must be {WRITING_NOTES_MAX_WORDS:,} words or fewer "
                f"(received {words:,})"
            )
        return v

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

    # ── Candidate identity (Task 1.5g) ──
    # Additive only: nothing above changed shape, so Task 1.6 (and the
    # existing frontend) keep working against the same contract. Returned in
    # full — these are not secrets, so there is no masked form of them and no
    # `*_configured` flag to go with them.
    full_name: Optional[str] = None
    headline: Optional[str] = None
    phone: Optional[str] = None
    portfolio_url: Optional[str] = None
    github_url: Optional[str] = None
    linkedin_url: Optional[str] = None
    contact_email: Optional[str] = None
    writing_notes: Optional[str] = None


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
