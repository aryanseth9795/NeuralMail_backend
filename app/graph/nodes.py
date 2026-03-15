"""LangGraph node functions for the draft workflow."""

from app.services import llm as llm_service
from app.services import vectorstore
from app.models.state import DraftState


def extract_job_info(state: DraftState) -> dict:
    """Node 1: Extract structured job info from screenshot or text using Gemini."""
    try:
        job_info = llm_service.extract_job_unified(state.get("job_text"), state.get("images_b64", []))
        return {"job_info": job_info, "error": None}
    except Exception as e:
        return {
            "job_info": None,
            "error": f"Extraction failed: {str(e)}",
            "draft_status": "error",
        }


def check_duplicate(state: DraftState) -> dict:
    """Node 2: Check ChromaDB for duplicate applications.

    When a duplicate is found, the job is still flagged with is_duplicate=True
    and duplicate_details populated — but draft_status is NOT set to 'duplicate'.
    This allows the pipeline to continue and generate a draft email.
    The frontend shows a warning alert; the user decides whether to send.
    """
    if state.get("error"):
        return {"is_duplicate": False}

    try:
        job_info = state["job_info"]
        job_text = f"{job_info.get('company_name', '')} {job_info.get('role', '')} {job_info.get('description', '')}"

        duplicate = vectorstore.check_duplicate(job_text)

        if duplicate:
            # Re-evaluate the potential duplicate using the LLM for strict matching
            llm_eval = llm_service.evaluate_duplicate(
                new_job=job_info,
                existing_job={"matched_text": duplicate["matched_job"], "applied_on": duplicate["applied_on"], "metadata": duplicate.get("metadata", {})}
            )
            
            # Combine the results
            return {
                "is_duplicate": llm_eval["is_duplicate"],
                "duplicate_details": {
                    "matched_job": duplicate["matched_job"],
                    "applied_on": duplicate["applied_on"],
                    "similarity_score": llm_eval["similarity_score"],
                    "reason": llm_eval.get("reason", "No reason provided")
                }
            }
        return {"is_duplicate": False, "duplicate_details": None}
    except Exception as e:
        # Don't block on dedup errors — treat as non-duplicate
        print(f"Warning: Duplicate check failed: {e}")
        return {"is_duplicate": False, "duplicate_details": None}


def fetch_profile_context(state: DraftState) -> dict:
    """Node 3: Retrieve relevant profile chunks via RAG."""
    try:
        job_info = state["job_info"]
        query = f"{job_info.get('role', '')} {job_info.get('requirements', '')} {job_info.get('description', '')}"

        chunks = vectorstore.query_profile(query, k=5)
        context = "\n\n---\n\n".join(chunks) if chunks else "No profile data available."

        return {"profile_context": context}
    except Exception as e:
        return {"profile_context": f"Profile retrieval failed: {str(e)}"}


def generate_cover_email(state: DraftState) -> dict:
    """Node 4: Generate personalized cover email using Gemini."""
    try:
        job_info = state["job_info"]
        profile_context = state.get("profile_context", "")

        email = llm_service.generate_cover_email(job_info, profile_context)
        return {
            "cover_email": email,
            "draft_status": "drafted",
        }
    except Exception as e:
        return {
            "cover_email": None,
            "error": f"Email generation failed: {str(e)}",
            "draft_status": "error",
        }
