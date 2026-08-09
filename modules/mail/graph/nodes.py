"""NeuralMailer LangGraph node functions."""

from modules.mail.services import llm as llm_service
from shared import vectorstore
from modules.mail.models.state import DraftState


async def extract_job_info(state: DraftState) -> dict:
    """Node 1: Extract structured job info from screenshot or text using Gemini."""
    try:
        job_info = await llm_service.extract_job_unified(
            state["gemini_api_key"],
            state.get("job_text"),
            state.get("images_b64", []),
        )
        return {"job_info": job_info, "error": None}
    except Exception as e:
        return {"job_info": None, "error": f"Extraction failed: {str(e)}", "draft_status": "error"}


async def check_duplicate(state: DraftState) -> dict:
    """Node 2: Check ChromaDB for duplicate applications."""
    if state.get("error"):
        return {"is_duplicate": False}

    # Read outside the try on purpose. Inside it, a state missing `user_id`
    # would be swallowed by the `except` below and reported as "no duplicate"
    # — deduplication silently switched off, which is precisely the failure
    # this scoping is supposed to make impossible to have quietly.
    user_id = state["user_id"]

    try:
        job_info = state["job_info"]
        job_text = (
            f"{job_info.get('company_name', '')} "
            f"{job_info.get('role', '')} "
            f"{job_info.get('description', '')}"
        )
        # Assuming vectorstore is sync
        import asyncio
        duplicate = await asyncio.to_thread(
            vectorstore.check_duplicate, job_text, user_id=user_id
        )

        if duplicate:
            llm_eval = await llm_service.evaluate_duplicate(
                state["gemini_api_key"],
                new_job=job_info,
                existing_job={
                    "matched_text": duplicate["matched_job"],
                    "applied_on": duplicate["applied_on"],
                    "metadata": duplicate.get("metadata", {}),
                },
            )
            return {
                "is_duplicate": llm_eval["is_duplicate"],
                "duplicate_details": {
                    "matched_job": duplicate["matched_job"],
                    "applied_on": duplicate["applied_on"],
                    "similarity_score": llm_eval["similarity_score"],
                    "reason": llm_eval.get("reason", "No reason provided"),
                },
            }
        return {"is_duplicate": False, "duplicate_details": None}
    except Exception as e:
        print(f"Warning: Duplicate check failed: {e}")
        return {"is_duplicate": False, "duplicate_details": None}


async def fetch_profile_context(state: DraftState) -> dict:
    """Node 3: Retrieve relevant profile chunks via RAG."""
    import asyncio

    # Outside the try for the same reason as check_duplicate above: the
    # `except` here degrades to an empty profile context, so a missing
    # `user_id` would show up as a bland, un-personalised cover email rather
    # than as an error anyone would notice.
    user_id = state["user_id"]

    try:
        job_info = state["job_info"]
        query = (
            f"{job_info.get('role', '')} "
            f"{job_info.get('requirements', '')} "
            f"{job_info.get('description', '')}"
        )
        chunks = await asyncio.to_thread(vectorstore.query_profile, query, k=5, user_id=user_id)
        context = "\n\n---\n\n".join(chunks) if chunks else "No profile data available."
        return {"profile_context": context}
    except Exception as e:
        # Degraded-but-honest: never feed the exception text to the LLM as
        # if it were the candidate's profile. Flag the degradation instead
        # of setting `error`, which would surface as a failed draft even
        # though generate_cover_email can still succeed.
        print(f"Warning: Profile retrieval failed: {e}")
        return {"profile_context": "", "profile_degraded": True}


async def generate_cover_email(state: DraftState) -> dict:
    """Node 4: Generate personalized cover email using Gemini."""
    # Read outside the try, for the third time in this file and for the same
    # reason as check_duplicate and fetch_profile_context: the `except` below
    # turns anything raised in here into a per-draft "Email generation failed"
    # string. A state that lost `identity` is a wiring bug, not a draft that
    # happened not to work, and it must not be reported as the latter.
    identity = state["identity"]

    try:
        job_info = state["job_info"]
        profile_context = state.get("profile_context", "")
        email = await llm_service.generate_cover_email(
            state["gemini_api_key"], job_info, profile_context, identity
        )
        return {"cover_email": email, "draft_status": "drafted"}
    except Exception as e:
        return {
            "cover_email": None,
            "error": f"Email generation failed: {str(e)}",
            "draft_status": "error",
        }
