"""NeuralMailer LangGraph workflow — draft-only pipeline."""

from langgraph.graph import StateGraph, END

from modules.mail.models.state import DraftState
from modules.mail.graph.nodes import (
    extract_job_info,
    check_duplicate,
    fetch_profile_context,
    generate_cover_email,
)


def _should_continue(state: DraftState) -> str:
    """Conditional edge: only stop on hard errors, not duplicates."""
    if state.get("error"):
        return "end"
    return "continue"


def build_draft_workflow():
    """Build and compile the LangGraph email draft workflow.

    Flow: extract_job_info → check_duplicate → [error|ok] → fetch_profile_context → generate_cover_email
    """
    workflow = StateGraph(DraftState)

    workflow.add_node("extract_job_info", extract_job_info)
    workflow.add_node("check_duplicate", check_duplicate)
    workflow.add_node("fetch_profile_context", fetch_profile_context)
    workflow.add_node("generate_cover_email", generate_cover_email)

    workflow.set_entry_point("extract_job_info")
    workflow.add_edge("extract_job_info", "check_duplicate")
    workflow.add_conditional_edges(
        "check_duplicate",
        _should_continue,
        {"continue": "fetch_profile_context", "end": END},
    )
    workflow.add_edge("fetch_profile_context", "generate_cover_email")
    workflow.add_edge("generate_cover_email", END)

    return workflow.compile()


draft_graph = build_draft_workflow()
