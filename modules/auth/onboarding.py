"""Is this account actually set up enough to use the product?

Before this module the answer was "find out the hard way". Registration handed
a brand-new user straight into the app, and the first thing they did failed:
drafting raised `IdentityNotConfigured` with no name to sign as, or
`KeyNotConfigured` with no Gemini key, or the send failed with no Resend
credentials, or the letter came out hollow because no résumé had ever been
ingested. Every one of those refusals is correct — see
`modules/mail/services/identity.py` for why a missing name must be a refusal
rather than a default — but they all arrive *after* the user has done the work
of uploading a job posting, which is the worst possible moment to learn that
step one was never done.

This module moves that question to the front door. Four steps, all required:

    identity  full_name, headline, phone, contact_email
    gemini    a Gemini key that is stored *and* decrypts
    email     a Resend key that is stored and decrypts, plus sender_email
    resume    the canonical résumé document present in the caller's own
              upload directory (named by `shared.storage.CANONICAL_FILENAMES`,
              never spelled out here — see tests/test_uploads_isolation.py)

Derived, never stored
---------------------
There is deliberately no `onboarding_completed` flag on the user document. A
stored boolean is a second source of truth, and it starts lying the moment the
underlying state changes — a user clears their phone number in Settings, or
`ENCRYPTION_KEY` gets rotated and their stored Gemini key stops decrypting. The
flag still says "onboarded", the app still breaks, and now it breaks *past* the
gate that existed to prevent exactly that. Everything `compute_onboarding_state`
reads is already in memory (`get_current_user` loaded the whole document) apart
from one `os.path.exists`, so deriving it per request costs approximately
nothing and cannot drift.

The one thing deliberately left out of the gate is the vector-store chunk
count. It needs a round trip to ChromaDB, which is too much to put in a
per-request dependency; the résumé file existing on disk is the cheap proxy,
and `GET /api/auth/me/onboarding` reports the real chunk count on top for
display.

Undecryptable counts as incomplete
----------------------------------
`keys_service` already distinguishes three states — unset, ok, unreadable
(see `modules/auth/models.py`'s `KeyStatus`) — precisely because "stored but
unusable" is a real thing that happens. Both non-ok states fail the gate here.
Treating `unreadable` as configured would wave a user through to a draft that
cannot possibly run.
"""

from typing import Optional

from fastapi import Depends, HTTPException, status

from modules.auth import keys_service
from modules.auth.deps import get_current_user
from shared import storage

# Machine-readable discriminator for the 403 this module raises. The frontend
# has to tell "you are not onboarded" apart from every other 403 without
# parsing prose — the same reason `IDENTITY_NOT_CONFIGURED_DETAIL` and
# `KEY_NOT_CONFIGURED_DETAIL` exist as named constants rather than as literals
# typed out at each raise site.
ONBOARDING_INCOMPLETE_CODE = "onboarding_incomplete"

ONBOARDING_INCOMPLETE_DETAIL = (
    "Your account setup isn't finished, so this action can't run yet. "
    "Complete onboarding to continue."
)

# The identity fields a cover email is written and signed with. `full_name` is
# the one drafting already refuses without; the other three are required here
# because an application email with no phone number or no reply address is a
# worse outcome than a slightly longer signup.
IDENTITY_REQUIRED_FIELDS = ("full_name", "headline", "phone", "contact_email")

# Ordered — the wizard walks them in this sequence, and the 403 payload lists
# what is missing in the same order the user will be asked for it.
STEP_ORDER = ("identity", "gemini", "email", "resume")


def _is_blank(value: object) -> bool:
    """True for None, a non-string, or a string that is empty once stripped.

    Whitespace counts as blank on purpose: `UpdateKeysRequest` strips identity
    text and lets the result stand even when empty (that is how a field gets
    *cleared*), so `"   "` never reaches storage — but a value written before
    that validator existed still could, and a name of three spaces is not a
    name.
    """
    return not isinstance(value, str) or not value.strip()


def _key_usable(user: dict, field: str) -> bool:
    """True only when the stored key both exists and decrypts.

    Goes through `keys_service.get_user_key` rather than checking the raw
    settings value for truthiness, because a ciphertext that no longer decrypts
    is still a non-empty string — truthy, and useless.
    """
    try:
        keys_service.get_user_key(user, field)
    except (keys_service.KeyNotConfigured, keys_service.KeyUndecryptable):
        return False
    return True


def _resume_uploaded(user_id: str) -> bool:
    """True when the caller's own upload directory holds their résumé.

    The path (and the filename) comes from `shared.storage`, which is the only
    module allowed to know either — a literal filename here would be a path
    that is not per-user, which is what tests/test_uploads_isolation.py sweeps
    the whole tree for.

    Fails *closed* on a malformed user id or an unreadable directory. That is
    the safe direction for a gate: reporting "not uploaded" sends the user back
    to a step they can complete, while reporting "uploaded" on an error would
    wave them through to a draft with no résumé behind it.
    """
    try:
        return storage.attachment_paths(user_id=user_id)["resume"] is not None
    except (ValueError, OSError):
        return False


def compute_onboarding_state(user: dict) -> dict:
    """The four-step setup state of one user document.

    Pure apart from a single `os.path.exists` — no database, no network, no
    vector store. `user` is the document `get_current_user` already loaded.

    Returns:
        {
          "complete": bool,
          "incomplete_steps": ["identity", ...],   # in STEP_ORDER
          "steps": {
            "identity": {"complete": bool, "missing": ["phone", ...]},
            ...
          },
        }

    `missing` names the specific fields a step is waiting on, so the wizard can
    highlight them rather than re-asking for everything in the step.
    """
    settings = user.get("settings") or {}
    user_id = str(user.get("_id", ""))

    identity_missing = [f for f in IDENTITY_REQUIRED_FIELDS if _is_blank(settings.get(f))]

    gemini_missing = [] if _key_usable(user, "gemini_api_key") else ["gemini_api_key"]

    email_missing = []
    if not _key_usable(user, "resend_api_key"):
        email_missing.append("resend_api_key")
    if _is_blank(settings.get("sender_email")):
        email_missing.append("sender_email")

    resume_missing = [] if _resume_uploaded(user_id) else ["resume"]

    steps = {
        "identity": {"complete": not identity_missing, "missing": identity_missing},
        "gemini": {"complete": not gemini_missing, "missing": gemini_missing},
        "email": {"complete": not email_missing, "missing": email_missing},
        "resume": {"complete": not resume_missing, "missing": resume_missing},
    }

    incomplete = [name for name in STEP_ORDER if not steps[name]["complete"]]
    return {"complete": not incomplete, "incomplete_steps": incomplete, "steps": steps}


def onboarding_incomplete_error(state: dict) -> HTTPException:
    """The 403 for an unfinished account.

    `detail` is a dict rather than a bare string so the client can branch on
    `code` — a 403 from here and a 403 from anywhere else must not look the
    same to `lib/api.ts`, which redirects to the wizard for one and not the
    other. `incomplete_steps` rides along so the wizard can open on the right
    step instead of making the user find it.

    403 rather than 401: the credentials are perfectly good. Answering 401
    would send the frontend's refresh path chasing a token problem that does
    not exist, and eventually log the user out of a session that was never
    broken.
    """
    return HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail={
            "code": ONBOARDING_INCOMPLETE_CODE,
            "message": ONBOARDING_INCOMPLETE_DETAIL,
            "incomplete_steps": state["incomplete_steps"],
        },
    )


async def require_onboarded(current_user: dict = Depends(get_current_user)) -> dict:
    """Route dependency: 403 unless all four steps are done.

    Returns the same user document `get_current_user` resolved, so a handler
    can depend on this *instead of* `get_current_user` rather than in addition
    to it — FastAPI caches the inner dependency within a request, so there is
    one token decode and one user lookup either way.

    Goes on the routes that *do* something (draft, send, fill, scrape). It must
    never go on `/api/auth/*`, `/api/shared/ingest`, or
    `/api/shared/profile/*` — those are what the wizard itself calls, and
    gating them would make onboarding impossible to finish.
    """
    state = compute_onboarding_state(current_user)
    if not state["complete"]:
        raise onboarding_incomplete_error(state)
    return current_user
