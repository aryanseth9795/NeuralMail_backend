"""Neural AI Form Fill Router for Chrome Extension.

Both routes are behind `Depends(get_current_user)` (Task 1.5b) and every
session they read or write is scoped to `str(current_user["_id"])`, the same
convention shared/mongodb.py documents for the mail module.

`vectorstore.query_profile` below used to read from a process-wide singleton
shared across every user, so one user's profile content could surface in
another user's generated answers even though the Mongo session it got stamped
into was correctly scoped. Task 1.5d closed that: the call now names the
caller and reads that caller's own ChromaDB collection.

Auth here broke `frontend/jobber-extension/`, which called POST /fill-form
with no Authorization header. That extension is tracked in the *frontend*
repo, not a separate one, and now signs in and sends a bearer token of its
own — see Agent/plan/jobber-extension-revamp-spec.md.
"""

import asyncio
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from typing import List, Optional

from shared import vectorstore, mongodb
from modules.auth.deps import get_current_user, get_gemini_api_key
from modules.auth.onboarding import require_onboarded
from modules.gform.utils import agent_parser

router = APIRouter(tags=["Forms"])


# ── Request / Response Models ──

class Question(BaseModel):
    index: int
    question: str
    type: str
    options: List[str] = Field(default_factory=list)

class FillFormRequest(BaseModel):
    questions: List[Question]
    form_url: Optional[str] = None          # The Google Form URL (sent by extension)
    form_title: Optional[str] = None        # Page title (sent by extension)

class AnswerItem(BaseModel):
    index: int
    question: str
    answer: str

class FillFormResponse(BaseModel):
    session_id: str
    answers: List[AnswerItem]
    metadata: dict = Field(default_factory=dict)


# ── Helpers ──

async def _profile_context(user_id: str, company: str, role: str) -> str:
    """The caller's own profile chunks, joined for prompt context."""
    chunks = await asyncio.to_thread(
        vectorstore.query_profile,
        f"Experience and skills for role {role} at {company}",
        k=8,
        user_id=user_id,
    )
    return "\n\n---\n\n".join(chunks) if chunks else "No specific profile context."


# ── Endpoints ──

@router.post(
    "/fill-form",
    response_model=FillFormResponse,
    dependencies=[Depends(require_onboarded)],
)
async def fill_form(
    payload: FillFormRequest, current_user: dict = Depends(get_current_user)
):
    """Generate answers for scraped form questions and persist session to DB."""
    user_id = str(current_user["_id"])
    session_id = str(uuid.uuid4())
    api_key = get_gemini_api_key()
    answers = []

    # Build a text blob from all questions for metadata extraction
    questions_text = "\n".join(
        f"Q{q.index+1}: {q.question}" + (f" (Options: {', '.join(q.options)})" if q.options else "")
        for q in payload.questions
    )

    # Extract company/role metadata from form title + questions using LLM
    metadata_input = ""
    if payload.form_title:
        metadata_input += f"Form Title: {payload.form_title}\n\n"
    metadata_input += questions_text

    metadata = await agent_parser.extract_form_metadata(api_key, metadata_input[:3000])
    company = metadata.get("company", "Unknown")
    role = metadata.get("role", "Unknown")

    # Fetch profile context from ChromaDB
    context = await _profile_context(user_id, company, role)

    # Call the batch API
    batch_results = await agent_parser.generate_batch_field_answers(
        api_key,
        company=company,
        role=role,
        questions=payload.questions,
        profile_context=context,
        user_instructions=""
    )
    
    # Map results back to answers based on index
    results_map = {item.get("index"): item for item in batch_results if isinstance(item, dict)}

    for q in payload.questions:
        ans_dict = results_map.get(q.index, {})
        
        answer_text = ans_dict.get("answer", "")
        if isinstance(answer_text, list):
            answer_text = ",".join(answer_text)

        answers.append(AnswerItem(
            index=q.index,
            question=q.question,
            answer=str(answer_text)
        ))

    # Persist session to MongoDB
    session_record = {
        "session_id": session_id,
        "form_url": payload.form_url or "",
        "form_title": payload.form_title or "",
        "company": company,
        "role": role,
        "questions_count": len(payload.questions),
        "questions": [q.model_dump() for q in payload.questions],
        "answers": [a.model_dump() for a in answers],
        "status": "filled",
        "filled_at": datetime.now(timezone.utc),
    }
    await mongodb.save_form_session(session_id, session_record, user_id=user_id)

    return FillFormResponse(
        session_id=session_id,
        answers=answers,
        metadata={"company": company, "role": role}
    )


class RegenerateRequest(BaseModel):
    question: Question
    company: Optional[str] = None
    role: Optional[str] = None


class RegenerateResponse(BaseModel):
    index: int
    answer: str


@router.post(
    "/regenerate-answer",
    response_model=RegenerateResponse,
    dependencies=[Depends(require_onboarded)],
)
async def regenerate_answer(
    payload: RegenerateRequest, current_user: dict = Depends(get_current_user)
):
    """Re-answer a single question during review.

    Deliberately does not write a `form_sessions` record: regeneration is a
    mid-review refinement, not a completed fill. The session is persisted by
    `fill_form` when the user confirms.

    Reuses `generate_batch_field_answers` with a one-element list rather than
    introducing a second prompt — the batch prompt already handles a single
    question, and a parallel prompt would be a second thing to keep in sync.
    """
    user_id = str(current_user["_id"])
    api_key = get_gemini_api_key()

    company = payload.company or "Unknown"
    role = payload.role or "Unknown"

    context = await _profile_context(user_id, company, role)

    batch_results = await agent_parser.generate_batch_field_answers(
        api_key,
        company=company,
        role=role,
        questions=[payload.question],
        profile_context=context,
        user_instructions="",
    )

    answer_text = ""
    for item in batch_results:
        if isinstance(item, dict) and item.get("index") == payload.question.index:
            answer_text = item.get("answer", "")
            break
    else:
        # No matching item found in batch_results
        raise HTTPException(
            status_code=502,
            detail="The model didn't return an answer for that question. Try again."
        )

    if isinstance(answer_text, list):
        answer_text = ",".join(answer_text)

    return RegenerateResponse(index=payload.question.index, answer=str(answer_text))


@router.get("/fill-form/history")
async def form_fill_history(
    skip: int = 0, limit: int = 20, current_user: dict = Depends(get_current_user)
):
    """List the caller's past form-fill sessions, most recent first."""
    user_id = str(current_user["_id"])
    return await mongodb.list_form_sessions(skip=skip, limit=limit, user_id=user_id)
