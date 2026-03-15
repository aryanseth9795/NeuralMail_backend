"""LangGraph workflow definition — draft-only (no email sending).

Duplicate flow: ALL jobs now go through the full pipeline regardless of duplicate status.
If a duplicate is found, it is flagged in state but email is still generated so
the user can CHOOSE to send or skip.
"""

from langgraph.graph import StateGraph, END

from app.models.state import DraftState
from app.graph.nodes import (
    extract_job_info,
    check_duplicate,
    fetch_profile_context,
    generate_cover_email,
)


def _should_continue(state: DraftState) -> str:
    """Conditional edge: only stop pipeline on hard errors, NOT duplicates."""
    if state.get("error"):
        return "end"
    # Duplicates are no longer blocked — let the email be generated
    # The frontend will show a warning alert with previous application details
    return "continue"


def build_draft_workflow():
    """Build and compile the LangGraph draft workflow.

    Flow:
        START → extract_job_info → check_duplicate → [conditional]
          ├── error → END
          └── new job OR duplicate → fetch_profile_context → generate_cover_email → END
    """
    workflow = StateGraph(DraftState)

    # Add nodes
    workflow.add_node("extract_job_info", extract_job_info)
    workflow.add_node("check_duplicate", check_duplicate)
    workflow.add_node("fetch_profile_context", fetch_profile_context)
    workflow.add_node("generate_cover_email", generate_cover_email)

    # Set entry point
    workflow.set_entry_point("extract_job_info")

    # Add edges
    workflow.add_edge("extract_job_info", "check_duplicate")

    # Conditional edge: only errors stop the pipeline; duplicates continue
    workflow.add_conditional_edges(
        "check_duplicate",
        _should_continue,
        {
            "continue": "fetch_profile_context",
            "end": END,
        },
    )

    workflow.add_edge("fetch_profile_context", "generate_cover_email")
    workflow.add_edge("generate_cover_email", END)

    return workflow.compile()


# Pre-built compiled graph
draft_graph = build_draft_workflow()
