"""The candidate identity a cover email is written and signed as (Task 1.5g).

What this replaces
------------------
`COVER_EMAIL_PROMPT` used to open with "You are writing a job application
cover email as Aryan Seth" and carry a block headed
`CANDIDATE IDENTITY (HARDCODED — use exactly as-is)` holding one real
person's name, degree, employer, portfolio, GitHub, LinkedIn, email address
and phone number — and it signed every letter with them.

Task 1.5e fixed the *envelope*: after it, a second user's application mail
goes out from their own address on their own Resend key. The *letter* was
still the operator's. A second user's email arrived signed "Aryan Seth" with
the operator's personal phone number in the body, sent to a recruiter who now
has it. This module is where the letter's identity comes from instead: the
authenticated user's own settings, and nowhere else.

Why the contact fields are typed in, not retrieved
--------------------------------------------------
Experience and projects come from RAG — `{profile_context}`, the user's own
résumé chunks in their own vector collection (Task 1.5d). The contact facts
deliberately do not. An LLM asked to pull a phone number out of retrieved
text can return a plausible-looking wrong one, and nobody would ever catch
it: the email just goes out with a dead number on it. A slightly-off project
sentence is visible on a read-through; a transposed digit is not.

Why a missing name is a refusal, not a default
----------------------------------------------
`resolve_identity` raises `IdentityNotConfigured` when the user has not saved
a `full_name`. The two alternatives are both worse than refusing:
`[Your Name]` reaching a recruiter's inbox (the prompt has banned placeholder
brackets for as long as it has existed, which is not the same as preventing
them), or the model inventing a name — signing a stranger's letter with
somebody who does not exist. Everything else degrades quietly: an unset
portfolio/GitHub/LinkedIn/phone line is dropped from the sign-off rather than
rendered as an empty label, and `contact_email` falls back to the address the
user registered with, so it is never absent.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

# Single-sourced, user-facing text for the one "you have to go configure
# something" state this module can produce. Exported and compared against
# rather than transcribed, for the same reason
# email_service.KEY_NOT_CONFIGURED_DETAIL is: the drafting routes can return
# more than one 400, and a UI (Task 1.6) needs to tell them apart without
# parsing prose.
IDENTITY_NOT_CONFIGURED_DETAIL = (
    "No name is configured for your account, so there is nobody to write this "
    "application as. Add your name under Settings → Profile before drafting."
)

# The heading `writing_notes_block` emits. Named, because the STRICT RULES
# section of COVER_EMAIL_PROMPT refers to this section by name ("unless the
# WRITING PREFERENCES section, if present, asks for..."), so "is the section
# actually there?" cannot be answered by searching the rendered prompt for the
# words alone — it needs this exact heading.
WRITING_NOTES_HEADER = "WRITING PREFERENCES (from this candidate — follow them)"


class IdentityNotConfigured(Exception):
    """The user has not saved a `full_name`, so there is no identity to write
    the letter as. The common first-run state, exactly like
    `keys_service.KeyNotConfigured` — an actionable 4xx at the router, never a
    500, and never a draft signed with an invented name."""


@dataclass(frozen=True)
class CandidateIdentity:
    """One user's resolved identity, ready to render into a prompt.

    Frozen, and built once per request at the point the graph is invoked (see
    `DraftState.identity`), for the same reason `gemini_api_key` and `user_id`
    are pinned there: concurrent draft runs for different users share this
    process, and a value re-read inside a node is a value that can be read
    for the wrong user.

    `full_name` and `contact_email` are plain `str` rather than `Optional`
    because `resolve_identity` is the only constructor callers use and it
    guarantees both: the first by refusing to build an identity without it,
    the second by falling back to the registration email.
    """

    full_name: str
    contact_email: str
    headline: Optional[str] = None
    phone: Optional[str] = None
    portfolio_url: Optional[str] = None
    github_url: Optional[str] = None
    linkedin_url: Optional[str] = None
    writing_notes: Optional[str] = None


def _clean(value) -> str:
    """Whitespace-stripped string, or "" for anything that isn't usable text.

    Same helper, same reasoning as `email_service._clean`: a settings value
    that is `None`, missing, or whitespace-only must read as *unset*, not as a
    value. Without it a user who saved a stray space for `phone` gets a
    sign-off line reading `+` and nothing else.
    """
    return value.strip() if isinstance(value, str) else ""


def _optional(value) -> Optional[str]:
    return _clean(value) or None


def resolve_identity(user: dict) -> CandidateIdentity:
    """Build the calling user's identity from their own settings document.

    The identity comes from the authenticated user and nothing else — never
    module state, never a request body, and never inferred from the résumé
    (see this module's docstring for why that last one is a deliberate
    exclusion rather than an omission).

    Raises:
        IdentityNotConfigured: no `full_name` is saved. Callers must surface
            this as an actionable 4xx that names the fix, distinct from a
            500 and distinct from the missing-Resend-key 400 next to it.
    """
    settings = user.get("settings") or {}

    full_name = _clean(settings.get("full_name"))
    if not full_name:
        raise IdentityNotConfigured(IDENTITY_NOT_CONFIGURED_DETAIL)

    return CandidateIdentity(
        full_name=full_name,
        # The registration email is always present, which is what keeps the
        # sign-off's contact line from ever being empty for a user who has
        # only filled in their name.
        contact_email=_clean(settings.get("contact_email")) or _clean(user.get("email")),
        headline=_optional(settings.get("headline")),
        phone=_optional(settings.get("phone")),
        portfolio_url=_optional(settings.get("portfolio_url")),
        github_url=_optional(settings.get("github_url")),
        linkedin_url=_optional(settings.get("linkedin_url")),
        writing_notes=_optional(settings.get("writing_notes")),
    )


def _labelled(pairs: List[Tuple[str, Optional[str]]], indent: str = "") -> List[str]:
    """`"Label: value"` for every pair with a value, and nothing at all for
    the rest.

    The "and nothing at all" half is the point. Emitting `Phone:` with an
    empty right-hand side, or `Phone: None`, puts a broken line into the
    prompt — and the model will faithfully copy a broken line into the email
    it writes. Omission is the only rendering of "unset" that cannot end up
    in a recruiter's inbox.
    """
    return [f"{indent}{label}: {value}" for label, value in pairs if value]


def identity_block(identity: CandidateIdentity) -> str:
    """The CANDIDATE IDENTITY section's body — the facts the model may state
    about the person, and the only source it is allowed to take them from."""
    return "\n".join(
        _labelled([
            ("Name", identity.full_name),
            ("Headline", identity.headline),
            ("Email", identity.contact_email),
            ("Phone", identity.phone),
            ("Portfolio", identity.portfolio_url),
            ("GitHub", identity.github_url),
            ("LinkedIn", identity.linkedin_url),
        ])
    )


def signoff_block(identity: CandidateIdentity, indent: str = "   ") -> str:
    """The literal sign-off the email must end with.

    Rendered here rather than described to the model, because "sign off with
    whichever of these the user has" invites the model to fill the gaps. What
    it gets is the exact text, with unset lines already absent.
    """
    lines = _labelled(
        [
            ("Portfolio", identity.portfolio_url),
            ("GitHub", identity.github_url),
            ("LinkedIn", identity.linkedin_url),
        ],
        indent=indent,
    )
    lines.append(f"{indent}Resume attached.")
    lines.append("")
    lines.append(f"{indent}Looking forward to the conversation.")
    lines.append("")
    lines.append(f"{indent}Best,")
    lines.append(f"{indent}{identity.full_name}")
    if identity.phone:
        lines.append(f"{indent}{identity.phone}")
    lines.append(f"{indent}{identity.contact_email}")
    return "\n".join(lines)


def writing_notes_block(identity: CandidateIdentity) -> str:
    """The user's own emphasis rules, or the empty string.

    This is what carries the preferences that used to be hardcoded around one
    person's CV — "lead with the UltraTech internship", the strict
    JobberAI → Finzz → Stock Labs → UR Shop ordering, "never mention years of
    experience (you're a fresh graduate)". Those are genuine preferences, not
    universal truths, so they belong to the user who holds them; the owner can
    paste them in here and get the previous behaviour back verbatim.

    Empty when unset, header and all — a heading with nothing under it reads
    to the model as a section it should invent content for.
    """
    if not identity.writing_notes:
        return ""
    rule = "═" * 59
    return f"\n{rule}\n{WRITING_NOTES_HEADER}\n{rule}\n{identity.writing_notes}\n"
