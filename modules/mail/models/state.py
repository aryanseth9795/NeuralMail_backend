"""NeuralMailer LangGraph state."""

from typing import TypedDict, Optional, List

from modules.mail.services.identity import CandidateIdentity


class DraftState(TypedDict):
    """LangGraph state for the email draft workflow (per-job)."""

    # Input
    images_b64: List[str]
    job_text: Optional[str]
    # The Gemini key every LLM node in this graph runs on. Carried in state
    # rather than read from settings inside the nodes so that one graph run is
    # pinned to one key: Task 1.5 makes this the calling user's own key, and
    # concurrent runs for different users must never share it (Task 1.3).
    # Populated where the graph is invoked (modules/mail/routers/apply.py).
    gemini_api_key: str
    # The user this graph run belongs to, carried for exactly the same reason
    # and populated at exactly the same place as gemini_api_key above (Task
    # 1.5d). The two ChromaDB nodes — check_duplicate and
    # fetch_profile_context — read per-user collections, so a run that lost
    # this would either read nobody's data or, worse, somebody else's.
    user_id: str
    # Who this letter is written and signed as (Task 1.5g) — the calling
    # user's own name, contact details and links, resolved from their settings
    # and pinned here at the same single `ainvoke` site as the two fields
    # above, for the same reason. The cover-email prompt used to carry one
    # hardcoded person instead, so every user's mail went out signed as the
    # operator with the operator's phone number in the body.
    identity: CandidateIdentity

    # After extraction
    job_info: Optional[dict]

    # After duplicate check
    is_duplicate: bool
    duplicate_details: Optional[dict]

    # After RAG retrieval
    profile_context: Optional[str]
    # True if profile retrieval failed but the draft continued anyway
    # (degraded-but-honest). Distinct from `error`, which flags hard
    # failures that the API surfaces as a failed draft.
    profile_degraded: Optional[bool]

    # After email generation
    cover_email: Optional[dict]

    # Error tracking
    error: Optional[str]

    # Final status
    draft_status: str  # "drafted" | "duplicate" | "error"
