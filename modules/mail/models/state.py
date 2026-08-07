"""NeuralMailer LangGraph state."""

from typing import TypedDict, Optional, List


class DraftState(TypedDict):
    """LangGraph state for the email draft workflow (per-job)."""

    # Input
    images_b64: List[str]
    job_text: Optional[str]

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
