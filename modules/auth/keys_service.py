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
"""

import httpx

# Short timeout: this runs synchronously in the request path of PUT
# /me/keys (validate-before-save), so a slow/hanging provider must not
# hang the save. 5s per the task brief.
_TIMEOUT_SECONDS = 5.0

_GEMINI_MODELS_URL = "https://generativelanguage.googleapis.com/v1beta/models"
_RESEND_DOMAINS_URL = "https://api.resend.com/domains"

_MASK_MIN_LENGTH = 12
_MASK_BULLET = "•"
_MASK_REVEAL_CHARS = 4


class InvalidProviderKey(Exception):
    """The provider reached us and rejected the key. Never raised for a
    network failure — see ProviderUnavailableError, which callers must map
    to a different HTTP status (503, not 400). An unreachable provider is
    not evidence that the key is wrong."""


class ProviderUnavailableError(Exception):
    """The provider could not be reached at all (timeout, DNS failure,
    connection refused, ...) — the key was never actually checked. Maps to
    503 at the router, distinct from InvalidProviderKey's 400."""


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


def _redact(text: str, key: str) -> str:
    """Some providers echo the submitted key back verbatim in their error
    body (seen in the wild from API gateways: "invalid key: <key>"). Strip
    it before this text can reach a response, a log line, or an exception
    message anywhere upstream of this function."""
    if not key:
        return text
    return text.replace(key, "[REDACTED]")


def _provider_message(response: httpx.Response, key: str) -> str:
    """Best-effort extraction of a human-readable message from a
    provider's JSON error body, falling back to the raw (still redacted)
    response text if the body isn't the shape expected."""
    try:
        data = response.json()
    except ValueError:
        return _redact(response.text, key)

    if isinstance(data, dict):
        error = data.get("error")
        if isinstance(error, dict) and isinstance(error.get("message"), str):
            return _redact(error["message"], key)
        if isinstance(data.get("message"), str):
            return _redact(data["message"], key)

    return _redact(response.text, key)


async def validate_gemini_key(key: str) -> None:
    """GET /v1beta/models?key=<KEY>. 200 = valid. Anything else = invalid.

    Raises:
        InvalidProviderKey: the provider reached us and rejected the key.
            The exception message is the provider's own explanation (with
            the key itself redacted if it was echoed back), which the
            router surfaces as the 400 detail.
        ProviderUnavailableError: the HTTP request itself failed (timeout,
            DNS failure, connection refused, ...) — the key was never
            actually checked. The router must map this to 503, not 400.
    """
    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT_SECONDS) as client:
            response = await client.get(_GEMINI_MODELS_URL, params={"key": key})
    except httpx.HTTPError as e:
        raise ProviderUnavailableError(
            f"Could not reach the Gemini API to validate this key: {_redact(str(e), key)}"
        ) from e

    if response.status_code == 200:
        return
    raise InvalidProviderKey(f"Gemini rejected this key: {_provider_message(response, key)}")


async def validate_resend_key(key: str) -> None:
    """GET /domains with `Authorization: Bearer <KEY>`. 200 = valid.
    Anything else (401 in practice) = invalid.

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
            f"Could not reach the Resend API to validate this key: {_redact(str(e), key)}"
        ) from e

    if response.status_code == 200:
        return
    raise InvalidProviderKey(f"Resend rejected this key: {_provider_message(response, key)}")
