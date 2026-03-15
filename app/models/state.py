from typing import TypedDict, Optional, List


class DraftState(TypedDict):
    """LangGraph state for the draft workflow (per-job)."""

    # Input
    images_b64: List[str]
    job_text: Optional[str]

    # After extraction
    job_info: Optional[dict]  # {company_name, role, hr_email, description, requirements, location, salary_range, job_url}

    # After duplicate check
    is_duplicate: bool
    duplicate_details: Optional[dict]  # {matched_job, applied_on, similarity_score}

    # After RAG retrieval
    profile_context: Optional[str]

    # After email generation
    cover_email: Optional[dict]  # {subject, body}

    # Error tracking
    error: Optional[str]

    # Final status
    draft_status: str  # "drafted" | "duplicate" | "error"
