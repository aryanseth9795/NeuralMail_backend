"""Resend email delivery — the REST API over httpx, with a per-call key.

Why the `resend` SDK is gone (Task 1.5e)
----------------------------------------
`resend` 2.27.0 has no client object. `resend/request.py` builds

    "Authorization": f"Bearer {resend.api_key}"

from the *module global*, and it reads it at **send time**. So the fix
Task 1.3 applied to Gemini — "bind the key to a per-call client object" —
simply does not exist for this SDK.

That makes the obvious performance fix actively dangerous. The old
`send_email` was synchronous and ran inside a `for` loop over approved
drafts, blocking the event loop on every HTTP round trip. The natural
repair is `asyncio.to_thread`, and with a module-global key that would
convert today's *cooperative* race (single thread; the window is only
between awaits) into a genuine *preemptive* one: thread A sets
`resend.api_key`, thread B overwrites it, thread A's request is built
afterwards and goes out on **user B's key**. Fixing the latency bug that
way would have created a cross-user credential leak.

So the SDK is gone. This module speaks Resend's REST API directly through
`httpx`, exactly as `modules/auth/keys_service.py::validate_resend_key`
already does, and the key is a plain parameter of `send_email` — never
module state, never read from a request body. Two concurrent sends cannot
influence each other's credentials because there is no shared place for a
credential to live: the key travels down the call stack and into one
request's headers.

Nothing in this module is wrapped in `asyncio.to_thread`, deliberately —
see the paragraph above. The send path is `async` end to end.

The two-mode sender rule
------------------------
Resend will only accept a `from` address on a domain the *key's own
account* has verified. Most users have not verified one, so a send resolves
into one of two modes (see `resolve_sender`, which is the single place that
decision is made):

  (a) OWN_DOMAIN — the user has saved a `sender_email` in their settings.
      That address is used verbatim as `from`. `reply_to` is their saved
      `reply_to_email` if they set one, otherwise omitted (Resend then
      routes replies to `from`, which is theirs anyway).

  (b) PLATFORM — the user has **not** saved a `sender_email`. This is the
      first-run state and requires no configuration from them at all. The
      deployment's shared address (`PLATFORM_SENDER_EMAIL`) is used as
      `from`, and `reply_to` is set to their saved `reply_to_email`, or —
      if they never set one — the email address they registered with. A
      recruiter replying therefore still reaches the user.

Mode (a) is selected purely by "did the user save a sender_email?". This
module never asks Resend whether the domain is actually verified: that is
an extra round trip on every send, and the failure it would prevent is
already reported clearly by Resend's own 403 on the send itself.

Key hygiene
-----------
The API key must never reach a log, an exception message, or a response
body. Resend's error payloads are echoed back to the user (they end up in
`SendResult.error`, which is serialized to the client), so every provider
message is passed through `keys_service.redact_key` and truncated first —
the same helpers `keys_service` uses on its own validation errors, imported
rather than re-implemented so there is one audited definition of
"safe to show". Importing `keys_service` also inherits its
`logging.getLogger("httpx").setLevel(WARNING)`; unlike Gemini's, this key
travels in a header rather than a URL, so it is not in httpx's log line to
begin with.
"""

import base64
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional, List

import httpx

from modules.auth import keys_service
from modules.mail.config import get_settings

_RESEND_EMAILS_URL = "https://api.resend.com/emails"

# Longer than keys_service's 5s: a send carries base64 attachments (a résumé
# plus a cover letter is routinely a few MB once encoded), where validation
# carries nothing.
_TIMEOUT_SECONDS = 30.0

# Statuses that mean "this key is not usable" *on the send endpoint* — worth
# naming in the error text, because the fix ("re-enter your key") is
# completely different from the fix for a 422 (bad recipient) or a 5xx (try
# again later).
#
# 401 only, and deliberately NOT the {401, 403} that keys_service uses. That
# set is correct for `GET /domains`, where 403 really does mean the key was
# refused. On `POST /emails` a 403 is overwhelmingly
# "The <domain> domain is not verified" — a *sender configuration* problem,
# and, because Resend verifies domains per account, the single most likely
# way a send fails in this app (every user of a shared platform domain has to
# verify it in their own account). Reporting that as a rejected API key sends
# someone to Settings to replace a perfectly good credential, which is the
# exact mistake keys_service._check_response's asymmetric-risk comment exists
# to avoid. A 403 falls through to the generic branch, which quotes Resend's
# own message — and Resend's message names the domain and the fix.
_KEY_REJECTED_STATUSES = frozenset({401})

OWN_DOMAIN: Literal["own_domain"] = "own_domain"
PLATFORM: Literal["platform"] = "platform"

SenderMode = Literal["own_domain", "platform"]

# Single-sourced, user-facing text for the three "you have to go configure
# something" states. Both send routers surface these verbatim, so the wording
# only exists once and the settings UI (Task 1.6) can match it — and, more
# importantly, can *branch* on it: KEY_NOT_CONFIGURED_DETAIL and
# SENDER_NOT_CONFIGURED_DETAIL are both 400s, so the status code alone does
# not separate "add a key" from "choose a sender address". Comparing against
# these exported constants does. (KEY_UNREADABLE_DETAIL has its own 409 and
# needs no such help, but is exported for symmetry.)
KEY_NOT_CONFIGURED_DETAIL = (
    "No Resend API key is configured for your account. Add one under "
    "Settings → Keys before sending email."
)
KEY_UNREADABLE_DETAIL = (
    "Your stored Resend API key could not be read — it was most likely saved "
    "under a different encryption key. Re-enter it under Settings → Keys."
)
SENDER_NOT_CONFIGURED_DETAIL = (
    "No sender address is available: you have not saved a sender email under "
    "Settings → Keys, and this deployment has no shared sender address "
    "configured."
)

# Wall-clock ceiling for one confirm request's whole send loop.
#
# The loop is sequential and each send has its own 30s timeout, so N drafts
# against an unresponsive Resend is 30N seconds of a client connection held
# open — 25 minutes for a 50-draft batch, long after any reverse proxy has
# given up and taken the results array with it. A deadline is not a retry
# (which is out of scope): it bounds the request and, crucially, lets the
# response still say which drafts were sent and which were not attempted.
# 300s is far more than a realistic batch needs at Resend's couple-of-sends-
# per-second, and far less than the uncapped worst case.
BATCH_TIME_BUDGET_SECONDS = 300.0
BATCH_BUDGET_EXHAUSTED_DETAIL = (
    "This batch ran out of time before this draft was sent — nothing was sent "
    "for it. Confirm the remaining drafts again to continue."
)


class EmailSendError(Exception):
    """Resend refused the send, or could not be reached at all. The message
    is safe to show a user: the provider's own explanation with the API key
    redacted out of it and the length capped."""


class SenderNotConfigured(Exception):
    """Neither sender mode is available: the user has not saved a
    `sender_email` *and* this deployment has no `PLATFORM_SENDER_EMAIL`, so
    there is no address to send from. Recoverable by the user (save a
    sender_email) or by the operator (configure the platform address)."""


@dataclass(frozen=True)
class SenderIdentity:
    """The resolved outcome of the two-mode rule for one user.

    `mode` is carried alongside the addresses because it is the thing worth
    reporting: a UI that wants to say "sending as you" vs. "sending on your
    behalf, replies come back to you" needs to know which happened, and it
    should not have to re-derive it by comparing addresses.
    """

    mode: SenderMode
    from_email: str
    from_name: Optional[str] = None
    reply_to: Optional[str] = None


def _clean(value) -> str:
    return (value or "").strip() if isinstance(value, str) else ""


def resolve_sender(user: dict) -> SenderIdentity:
    """Apply the two-mode sender rule to one authenticated user document.

    Mode (a), OWN_DOMAIN, when `settings.sender_email` is set: send as that
    address. Mode (b), PLATFORM, otherwise: send as the deployment's shared
    address with `reply_to` pointing back at the user, so a user who has
    configured nothing still gets working, replyable email.

    In mode (b) the reply address falls back through
    `settings.reply_to_email` → the account email the user registered with.
    The account email is always present, which is what makes mode (b)
    zero-configuration.

    Raises:
        SenderNotConfigured: mode (a) is unavailable (no user sender_email)
            and mode (b) is too (no PLATFORM_SENDER_EMAIL on this
            deployment). Callers must surface this as an actionable 4xx, not
            a 500 — both halves of it are fixable.
    """
    settings = user.get("settings") or {}
    user_sender = _clean(settings.get("sender_email"))
    user_reply_to = _clean(settings.get("reply_to_email"))

    if user_sender:
        return SenderIdentity(
            mode=OWN_DOMAIN,
            from_email=user_sender,
            # No display name: there is no per-user display-name field
            # anywhere in `users.settings` today, and inventing one here
            # would be a settings field the rest of the system does not
            # know about. The hardcoded "Aryan Seth" that used to sit here
            # is exactly what this task removes.
            from_name=None,
            reply_to=user_reply_to or None,
        )

    platform = get_settings()
    platform_email = _clean(platform.platform_sender_email)
    if not platform_email:
        raise SenderNotConfigured(SENDER_NOT_CONFIGURED_DETAIL)

    return SenderIdentity(
        mode=PLATFORM,
        from_email=platform_email,
        from_name=_clean(platform.platform_sender_name) or None,
        reply_to=user_reply_to or _clean(user.get("email")) or None,
    )


def resolve_send_credentials(user: dict) -> tuple[str, SenderIdentity]:
    """Everything a send needs, derived from the authenticated user document
    and nothing else: their own decrypted Resend key and their resolved
    sender identity.

    This is the only place either is produced for the mail module, so the
    key can be traced from `users.settings` to `send_email`'s parameter in
    one hop and never touches module state on the way.

    Raises:
        keys_service.KeyNotConfigured: the common first-run state — the user
            has never saved a Resend key. Callers must distinguish this from
            "your key was rejected" (which only Resend can tell us, at send
            time) and must not 500 on it.
        keys_service.KeyUndecryptable: a key is stored but will not decrypt
            under the current ENCRYPTION_KEY. Also recoverable — the user
            re-enters it.
        SenderNotConfigured: see resolve_sender.
    """
    api_key = keys_service.get_user_key(user, "resend_api_key")
    return api_key, resolve_sender(user)


class SendBudget:
    """The wall clock for one batch's send loop.

    Started when the loop starts; `exhausted()` is checked before each draft,
    so a batch that runs long stops attempting sends and reports the rest as
    not-attempted rather than holding the request open indefinitely. Nothing
    is ever interrupted mid-send — a send that has started always finishes on
    its own timeout, so this can never leave the caller unsure whether an
    email went out.
    """

    def __init__(self, seconds: Optional[float] = None):
        # Read at construction, not bound as a default argument, so a test
        # (or an operator patching the constant) actually changes it.
        budget = BATCH_TIME_BUDGET_SECONDS if seconds is None else seconds
        self._deadline = time.monotonic() + budget

    def exhausted(self) -> bool:
        return time.monotonic() >= self._deadline


def _recipients(to: str) -> List[str]:
    """Resend takes a list. Preserves the pre-1.5e behaviour of accepting a
    single string holding several addresses separated by commas or
    semicolons — that shape comes straight from an HR-email field a user can
    type into."""
    return [address.strip() for address in to.replace(";", ",").split(",") if address.strip()]


def _from_header(sender_email: str, sender_name: Optional[str]) -> str:
    name = _clean(sender_name)
    return f"{name} <{sender_email}>" if name else sender_email


def encode_attachments(attachment_paths: List[str]) -> List[dict]:
    """Read each existing path and encode it for the wire.

    Public so a caller sending a *batch* can do this once instead of once per
    email. Every draft in a batch attaches the same one or two files, and
    re-reading and re-base64-ing a 3 MB résumé thirty times is thirty
    synchronous chunks of work on the event loop — a smaller version of
    exactly the stall this task exists to remove. Pass the result to
    `send_email(attachments=...)`.

    Base64, not the SDK's `list(f.read())` byte-array idiom: that idiom was
    a quirk of `resend`'s own serializer (Phase 0 Task 0.5 correctly left it
    alone for that reason). Resend's REST API documents `content` as a
    base64 string, so calling it directly makes base64 the correct — and now
    testable — encoding.

    Missing paths are skipped rather than raising: `storage.attachment_paths`
    already returns None for a file the user never uploaded, and a résumé
    that vanished between the check and the send should not lose the email.

    This read is synchronous on purpose. It is a local disk read of a file
    the caller just stat()ed, and the alternative — `asyncio.to_thread` —
    is the exact construct this task exists to keep away from the send path.
    """
    attachments = []
    for path in attachment_paths:
        if not path or not os.path.exists(path):
            continue
        with open(path, "rb") as handle:
            content = base64.b64encode(handle.read()).decode("ascii")
        attachments.append({"filename": Path(path).name, "content": content})
    return attachments


def _raise_for_response(response: httpx.Response, api_key: str) -> None:
    """Turn a non-2xx Resend response into an EmailSendError whose message is
    safe to hand back to the user.

    `keys_service.provider_message` does the work that matters: it pulls the
    human-readable string out of Resend's JSON error body, strips the API key
    if the provider echoed it back, and caps the length so a CDN/WAF HTML
    page cannot be pasted wholesale into a `SendResult.error` field.
    """
    if 200 <= response.status_code < 300:
        return

    detail = keys_service.provider_message(response, api_key)
    if response.status_code in _KEY_REJECTED_STATUSES:
        raise EmailSendError(f"Resend rejected your API key: {detail}")
    raise EmailSendError(f"Resend refused this email (HTTP {response.status_code}): {detail}")


async def send_email(
    api_key: str,
    *,
    to: str,
    subject: str,
    body: str,
    sender_email: str,
    sender_name: Optional[str] = None,
    reply_to_email: Optional[str] = None,
    attachment_paths: Optional[List[str]] = None,
    attachments: Optional[List[dict]] = None,
) -> dict:
    """Send one email through Resend's REST API on the caller's own key.

    `api_key` is positional and first because it is not optional context —
    it is who this send is billed to and authenticated as. It is used once,
    to build this request's Authorization header, and is never stored.

    Args:
        api_key: the sending user's own Resend key (see
            resolve_send_credentials — it comes from their encrypted
            settings, never from a request body).
        to: one address, or several separated by commas/semicolons.
        subject / body: the plain-text email.
        sender_email / sender_name: the resolved `from` identity — see
            resolve_sender for which mode produced it.
        reply_to_email: where replies go. In platform mode this is what
            keeps a recruiter's reply reaching the user.
        attachment_paths: local file paths; missing ones are skipped. Read
            and base64-encoded here, which is the convenient form for a
            one-off send.
        attachments: already-encoded attachments, as `encode_attachments`
            returns them. Takes precedence over `attachment_paths` when
            supplied — the form a batch sender should use, so the same
            résumé is not re-read and re-encoded once per draft.

    Returns:
        Resend's parsed JSON response (`{"id": ...}` on success), or `{}` if
        it returned a success status with no JSON body.

    Raises:
        EmailSendError: Resend rejected the send, or could not be reached.
            The message is redacted and length-capped, so it is safe to put
            in an API response.
    """
    # Whitespace-strip the key before it is used *or* redacted, matching what
    # PUT /me/keys already does to it at the schema boundary (see
    # modules/auth/models.py's _strip_and_reject_blank). Two concrete reasons,
    # the second of which is a leak: a trailing newline makes httpx raise
    # LocalProtocolError while building the Authorization header, and that
    # exception's message embeds the *escaped* header bytes
    # (b'Bearer re_...\\n') — so redacting a literal match on the un-stripped
    # key would miss, and the key body would ride out in `SendResult.error`.
    api_key = _clean(api_key)
    if not api_key:
        raise EmailSendError("No Resend API key was supplied for this send.")

    recipients = _recipients(to)
    if not recipients:
        raise EmailSendError("No recipient email address was supplied.")

    payload: dict = {
        "from": _from_header(sender_email, sender_name),
        "to": recipients,
        "subject": subject,
        "text": body,
    }

    reply_to = _clean(reply_to_email)
    if reply_to:
        payload["reply_to"] = reply_to

    encoded = attachments if attachments is not None else encode_attachments(attachment_paths or [])
    if encoded:
        payload["attachments"] = encoded

    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT_SECONDS) as client:
            response = await client.post(
                _RESEND_EMAILS_URL,
                headers={"Authorization": f"Bearer {api_key}"},
                json=payload,
            )
    except httpx.HTTPError as e:
        # This string is returned to the client (it becomes
        # `SendResult.error`), so it gets both halves of the treatment every
        # other path into that field already gets via provider_message:
        # redaction, because httpx does put header bytes in an exception
        # message (LocalProtocolError quotes them — which is why the key is
        # stripped above before it can produce one), and truncation, because
        # an httpx.HTTPError string is not length-bounded either.
        detail = keys_service.truncate_provider_text(keys_service.redact_key(str(e), api_key))
        raise EmailSendError(f"Could not reach Resend to send this email: {detail}") from None

    _raise_for_response(response, api_key)

    try:
        result = response.json()
    except ValueError:
        return {}
    return result if isinstance(result, dict) else {}
