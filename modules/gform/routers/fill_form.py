"""Neural AI Form Fill Router for Chrome Extension."""

import asyncio
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter
from pydantic import BaseModel, Field
from typing import List, Optional

from shared import vectorstore, mongodb
from modules.auth.deps import get_gemini_api_key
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


# ── Endpoints ──

@router.post("/fill-form", response_model=FillFormResponse)
async def fill_form(payload: FillFormRequest):
    """Generate answers for scraped form questions and persist session to DB."""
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
    context_query = f"Experience and skills for role {role} at {company}"
    chunks = await asyncio.to_thread(vectorstore.query_profile, context_query, k=8)
    context = "\n\n---\n\n".join(chunks) if chunks else "No specific profile context."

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
    await mongodb.save_form_session(session_id, session_record)

    return FillFormResponse(
        session_id=session_id,
        answers=answers,
        metadata={"company": company, "role": role}
    )


@router.get("/fill-form/history")
async def form_fill_history(skip: int = 0, limit: int = 20):
    """List past form-fill sessions, most recent first."""
    return await mongodb.list_form_sessions(skip=skip, limit=limit)
