"""Provider API key validation — pure HTTP via httpx, no provider SDKs.

Why no SDKs, and why this matters more than it looks: `google.generativeai`
validates a key via `genai.configure(api_key=...)`, which mutates
*process-global* state. Calling that per-request to check one user's key
would stomp on every other concurrent request using a different user's
key — precisely the bug Task 1.3 exists to remove from this app. This
module must not reintroduce it. httpx calls carry no such global state,
and httpx is also what Task 1.3's own per-user LLM calls will use once the
SDK is gone, so this code survives that migration unchanged.

This module also owns mask_key(): the only display-safe rendering of a
provider key. Keeping it here (next to the validation functions, which are
the other place a plaintext key is briefly in memory) means there's a
single, easy-to-audit place that knows what a "safe to show the user"
version of a key looks like.

And it owns get_user_key(): the single fetch-and-decrypt-with-guard
accessor for a stored key. /me/keys uses it (via router.py) to mask a
value for display; Task 1.3 will use the exact same function on every
LLM/email call to get the real key. One call site means one place that
has to remember an ENCRYPTION_KEY mismatch (rotation, an environment
mixup, a legacy plaintext value) is recoverable, not a 500.
"""

import logging

import httpx
from cryptography.fernet import InvalidToken

from shared import crypto

# httpx logs the full request URL at INFO level on its own logger (not
# this app's), and validate_gemini_key()'s request below puts the key
# directly in that URL's query string (?key=<KEY>) — that's the provider's
# own API shape (see the brief's pinned endpoint), not a choice made here.
# Nothing in this app calls logging.basicConfig() today, so that INFO log
# is currently silent — but that silence is one ordinary
# "turn on INFO logging" line away from printing every validated Gemini
# key to stdout/a log aggregator. Silence it at the source instead of
# depending on every future caller never enabling INFO-level root logging.
logging.getLogger("httpx").setLevel(logging.WARNING)

# Short timeout: this runs synchronously in the request path of PUT
# /me/keys (validate-before-save), so a slow/hanging provider must not
# hang the save. 5s per the task brief.
_TIMEOUT_SECONDS = 5.0

_GEMINI_MODELS_URL = "https://generativelanguage.googleapis.com/v1beta/models"
_RESEND_DOMAINS_URL = "https://api.resend.com/domains"

# HTTP statuses each provider is documented (Gemini) or observed (Resend)
# to use for "this key is wrong." Anything outside these sets on a non-200
# response is NOT treated as an invalid key — see _check_response()'s
# docstring for why that asymmetry is deliberate.
_GEMINI_INVALID_KEY_STATUSES = frozenset({400, 401, 403})
_RESEND_INVALID_KEY_STATUSES = frozenset({401, 403})

# Provider error bodies can be arbitrarily large (an upstream WAF/CDN 502
# page in front of Resend, for instance, can be a full HTML document).
# Cap what ends up in an exception message / HTTPException detail.
_MAX_ERROR_TEXT_CHARS = 200

_MASK_MIN_LENGTH = 12
_MASK_BULLET = "•"
_MASK_REVEAL_CHARS = 4

# Shown instead of a masked key when a stored value exists but can't be
# decrypted under the currently configured ENCRYPTION_KEY (see
# KeyUndecryptable). Deliberately distinct from mask_key()'s own output
# (always bullets, plus for long keys four real characters at each end) so
# it reads as "this is broken, re-enter it" rather than as an odd-looking
# key.
UNDECRYPTABLE_DISPLAY_VALUE = "⚠ stored key unreadable — please re-enter it"


class InvalidProviderKey(Exception):
    """The provider reached us and rejected the key. Never raised for a
    network failure, and never raised for a response status this module
    doesn't specifically recognize as an invalid-key status — see
    ProviderUnavailableError, which callers must map to a different HTTP
    status (503, not 400). An unreachable, erroring, or unrecognized-status
    provider is not evidence that the key is wrong."""


class ProviderUnavailableError(Exception):
    """The provider could not be reached at all (timeout, DNS failure,
    connection refused, ...), returned a 5xx/429, or returned some other
    status this module doesn't recognize as an invalid-key response — in
    every case, the key was never actually validated one way or the other.
    Maps to 503 at the router, distinct from InvalidProviderKey's 400."""


class KeyNotConfigured(Exception):
    """The requested field is None/absent in the user's stored settings —
    there is nothing to decrypt. Distinct from KeyUndecryptable, which
    means a value *is* stored but won't decrypt."""


class KeyUndecryptable(Exception):
    """A value is stored for this field but doesn't decrypt under the
    currently configured ENCRYPTION_KEY (key rotation, a staging/prod
    environment mixup, or a legacy pre-Task-1.2 plaintext value). This is
    a recoverable state — the user can overwrite the field with a fresh
    PUT — so callers must not let it become an unhandled 500."""


def mask_key(key: str) -> str:
    """Mask a provider key for display.

    >=12 chars: first 4 + 4 bullets + last 4, e.g. "AIzaSy...4f2c" becomes
    "AIza••••4f2c" (per the task brief's own example).

    <12 chars: fully masked with a fixed-width bullet string. Neither the
    key's characters nor its length ever appear in the output — a key that
    short has too little room to hide anything behind a first-4/last-4
    reveal, so it gets none.
    """
    if len(key) < _MASK_MIN_LENGTH:
        return _MASK_BULLET * 8
    return f"{key[:_MASK_REVEAL_CHARS]}{_MASK_BULLET * 4}{key[-_MASK_REVEAL_CHARS:]}"


def redact_key(text: str, key: str) -> str:
    """Some providers echo the submitted key back verbatim in their error
    body (seen in the wild from API gateways: "invalid key: <key>"). Strip
    it before this text can reach a response, a log line, or an exception
    message anywhere upstream of this function.

    Public rather than private because it is not only this module's concern:
    `modules/mail/services/email_service.py` (Task 1.5e) returns Resend's
    error text to the user in `SendResult.error` and needs the same
    guarantee. One definition, one place to audit — a second copy is a
    second place to forget.

    Both the key *and* its escaped rendering are stripped. A plain
    `text.replace(key, ...)` is blind to the way error formatters render a
    key containing a control character: h11 reports a bad Authorization
    header as `Illegal header value b'Bearer re_ABCD\\nEFGH_secret'`, where
    the newline is the two literal characters `\\` and `n`, so the raw key
    never appears as a substring and the redaction silently misses. That is
    reachable here today — a stored key with an internal newline produces
    exactly this text inside validate_resend_key's ProviderUnavailableError,
    which the router returns to the user as a 503 detail. Redacting
    `key.encode("unicode_escape")` as well closes it for every caller of
    this function rather than at one call site."""
    if not key:
        return text
    text = text.replace(key, "[REDACTED]")
    escaped = key.encode("unicode_escape").decode("ascii")
    if escaped != key:
        text = text.replace(escaped, "[REDACTED]")
    return text


def truncate_provider_text(text: str) -> str:
    """Cap arbitrary provider error text (which can be a full HTML page —
    a WAF/CDN 502 in front of Resend, for instance) before it flows into
    an exception message and, from there, an HTTPException detail.

    Public alongside redact_key and provider_message: any path that puts
    third-party text into a user-visible message needs the cap, including
    ones that never see an httpx.Response (a transport error's own string —
    see email_service's send path, which used to redact without capping)."""
    if len(text) <= _MAX_ERROR_TEXT_CHARS:
        return text
    return text[:_MAX_ERROR_TEXT_CHARS] + "... [truncated]"


def provider_message(response: httpx.Response, key: str) -> str:
    """Best-effort extraction of a human-readable message from a
    provider's JSON error body, falling back to the raw (still redacted,
    still truncated) response text if the body isn't the shape expected.

    Public for the same reason as redact_key: the email send path
    (Task 1.5e) surfaces Resend's error text to the user and must get the
    redaction *and* the truncation from here rather than growing its own."""
    try:
        data = response.json()
    except ValueError:
        return truncate_provider_text(redact_key(response.text, key))

    if isinstance(data, dict):
        error = data.get("error")
        if isinstance(error, dict) and isinstance(error.get("message"), str):
            return truncate_provider_text(redact_key(error["message"], key))
        if isinstance(data.get("message"), str):
            return truncate_provider_text(redact_key(data["message"], key))

    return truncate_provider_text(redact_key(response.text, key))


def _check_response(
    response: httpx.Response, key: str, provider_name: str, invalid_key_statuses: frozenset
) -> None:
    """Classify a provider's HTTP response. Returns normally on 200;
    otherwise raises InvalidProviderKey or ProviderUnavailableError.

    The two ways this can be wrong cost the user very differently.
    Wrongly reporting "your key is invalid" leads someone to delete a
    perfectly good credential. Wrongly reporting "provider unavailable"
    just costs one retry, which will fail again with the same message if
    the key really is bad. So the classification is deliberately
    conservative in one direction only: a status has to be on this
    provider's own *documented/observed* invalid-key list to produce a
    400. A 5xx, a 429 (rate-limited — says nothing about the key), or any
    status this module doesn't specifically recognize (a CDN/WAF page, an
    undocumented new status code, ...) is treated as "the provider had a
    bad moment," never as "the key is wrong." When unsure, don't accuse
    the key.
    """
    if response.status_code == 200:
        return
    if response.status_code in invalid_key_statuses:
        raise InvalidProviderKey(
            f"{provider_name} rejected this key: {provider_message(response, key)}"
        )
    raise ProviderUnavailableError(
        f"{provider_name} returned an unexpected response (HTTP {response.status_code}) while "
        f"validating this key: {provider_message(response, key)}"
    )


async def validate_gemini_key(key: str) -> None:
    """GET /v1beta/models?key=<KEY>. 200 = valid; 400/401/403 = invalid;
    anything else (5xx, 429, a status this module doesn't recognize) is
    treated as the provider being unavailable, not the key being wrong.

    Raises:
        InvalidProviderKey: the provider reached us and rejected the key.
            The exception message is the provider's own explanation (with
            the key itself redacted if it was echoed back, and capped in
            length), which the router surfaces as the 400 detail.
        ProviderUnavailableError: the HTTP request itself failed (timeout,
            DNS failure, connection refused, ...), or the provider
            responded with something other than 200 or a recognized
            invalid-key status — the key was never actually validated
            either way. The router must map this to 503, not 400.
    """
    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT_SECONDS) as client:
            response = await client.get(_GEMINI_MODELS_URL, params={"key": key})
    except httpx.HTTPError as e:
        raise ProviderUnavailableError(
            f"Could not reach the Gemini API to validate this key: {redact_key(str(e), key)}"
        ) from e

    _check_response(response, key, "Gemini", _GEMINI_INVALID_KEY_STATUSES)


async def validate_resend_key(key: str) -> None:
    """GET /domains with `Authorization: Bearer <KEY>`. 200 = valid;
    401/403 = invalid; anything else is treated as the provider being
    unavailable (see validate_gemini_key's docstring for the reasoning).

    Raises the same two exceptions as validate_gemini_key, with the same
    meaning.
    """
    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT_SECONDS) as client:
            response = await client.get(
                _RESEND_DOMAINS_URL, headers={"Authorization": f"Bearer {key}"}
            )
    except httpx.HTTPError as e:
        raise ProviderUnavailableError(
            f"Could not reach the Resend API to validate this key: {redact_key(str(e), key)}"
        ) from e

    _check_response(response, key, "Resend", _RESEND_INVALID_KEY_STATUSES)


def get_user_key(user: dict, field: str) -> str:
    """Fetch and decrypt one stored provider key (`gemini_api_key` or
    `resend_api_key`) off a user document's `settings`.

    This is the single call site for "give me the real key" — router.py
    uses it (via mask_key()) to render a display value for /me/keys, and
    Task 1.3 should use this exact function to get the real key on every
    LLM/email call, rather than re-implementing the
    read-then-decrypt-then-guard-InvalidToken sequence at each entry
    point.

    Raises:
        KeyNotConfigured: the field is None/absent — there's nothing to
            decrypt.
        KeyUndecryptable: a value is present but doesn't decrypt under
            the currently configured ENCRYPTION_KEY. Recoverable (the
            user can overwrite it with a new PUT) — callers must not let
            this become an unhandled 500.
    """
    ciphertext = (user.get("settings") or {}).get(field)
    if not ciphertext:
        raise KeyNotConfigured(field)
    try:
        return crypto.decrypt(ciphertext)
    except InvalidToken as e:
        raise KeyUndecryptable(field) from e
