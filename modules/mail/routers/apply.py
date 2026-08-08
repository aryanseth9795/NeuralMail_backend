"""NeuralMailer apply router — two-phase HITL workflow.

Every route is behind `Depends(get_current_user)` and every batch it reads or
writes is scoped to `str(current_user["_id"])`. The batch id travels in the
request body between phase 1 and phase 2, so before Task 1.5a anyone holding
one could regenerate — or *send* — from another user's approved drafts. That
ownership check now lives in the Mongo filter, which is why `get_batch`
returning None here is a plain 404 for both "no such batch" and "not yours".
"""

import asyncio
import uuid
import base64
import os
import tempfile
import json
from typing import List, Optional

from fastapi import APIRouter, Depends, UploadFile, File, Form, HTTPException

from modules.auth.deps import get_current_user, get_gemini_api_key
from modules.mail.services import llm as llm_service
from shared import vectorstore
from modules.mail.services.email_service import send_email
from shared import mongodb
from modules.mail.graph.workflow import draft_graph
from modules.mail.utils.parsers import pdf_to_images
from modules.mail.models.schemas import (
    JobInfo, CoverEmail, DraftResponse, BatchDraftResponse,
    ConfirmRequest, ConfirmResponse, SendResult, BatchRegenerateRequest,
)

router = APIRouter(tags=["Apply"])


def _get_attachment_paths() -> dict:
    """Find resume and cover letter PDFs in ./uploads/."""
    uploads_dir = "./uploads"
    result: dict = {"resume": None, "cover_letter": None}
    resume_path = os.path.join(uploads_dir, "resume.pdf")
    cover_letter_path = os.path.join(uploads_dir, "cover_letter.pdf")
    if os.path.exists(resume_path):
        result["resume"] = resume_path
    if os.path.exists(cover_letter_path):
        result["cover_letter"] = cover_letter_path
    return result


async def _process_uploaded_files(files: List[UploadFile]) -> List[str]:
    """Convert uploaded files to list of base64 images for Gemini Vision."""
    all_images = []
    for file in files:
        content = await file.read()
        ext = os.path.splitext(file.filename or "")[1].lower()
        if ext == ".pdf":
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf", mode="wb") as tmp:
                tmp.write(content)
                tmp_path = tmp.name
            try:
                page_images = pdf_to_images(tmp_path)
                all_images.extend(page_images)
            finally:
                os.unlink(tmp_path)
        elif ext in (".png", ".jpg", ".jpeg", ".webp", ".gif"):
            b64 = base64.b64encode(content).decode("utf-8")
            all_images.append(b64)
        else:
            print(f"Skipping unsupported file: {file.filename}")
    return all_images


@router.post("/apply/unified", response_model=BatchDraftResponse)
async def apply_unified(
    text: Optional[str] = Form(None),
    files: Optional[List[UploadFile]] = File(None),
    current_user: dict = Depends(get_current_user),
):
    """Phase 1: Accept text and/or images → extract → draft emails → return for review."""
    if not text and not files:
        raise HTTPException(status_code=400, detail="Must provide text or files")

    user_id = str(current_user["_id"])
    batch_id = str(uuid.uuid4())
    api_key = get_gemini_api_key()
    all_images = []
    if files:
        all_images = await _process_uploaded_files(files)

    segments = []
    if text and files:
        segments = [{"job_index": 0, "page_indices": list(range(len(all_images))), "text_content": text}]
    elif text and not files:
        segments = [{"job_index": 0, "page_indices": [], "text_content": text}]
    elif files and not text:
        if not all_images:
            raise HTTPException(status_code=400, detail="No processable images found")
        if len(all_images) == 1:
            segments = [{"job_index": 0, "page_indices": [0], "text_content": ""}]
        else:
            try:
                segments = await llm_service.segment_jobs(api_key, all_images)
            except Exception as e:
                print(f"Segmentation failed: {e}")
                segments = [{"job_index": i, "page_indices": [i], "text_content": ""} for i in range(len(all_images))]

    drafts = []
    for seg in segments:
        draft_id = str(uuid.uuid4())
        page_indices = seg.get("page_indices", [])
        segment_images = [all_images[int(i)] for i in page_indices if int(i) < len(all_images)]
        job_text = seg.get("text_content", "") or text or None

        try:
            initial_state = {
                "images_b64": segment_images,
                "job_text": job_text,
                "gemini_api_key": api_key,
                "job_info": None,
                "is_duplicate": False,
                "duplicate_details": None,
                "profile_context": None,
                "cover_email": None,
                "error": None,
                "draft_status": "processing",
            }
            result = await draft_graph.ainvoke(initial_state)
            draft = DraftResponse(
                draft_id=draft_id,
                job_info=JobInfo(**(result.get("job_info") or {})),
                cover_email=CoverEmail(**result["cover_email"]) if result.get("cover_email") else None,
                draft_status=result.get("draft_status", "error"),
                duplicate_details=result.get("duplicate_details"),
                error=result.get("error"),
            )
        except Exception as e:
            draft = DraftResponse(
                draft_id=draft_id, job_info=JobInfo(),
                cover_email=None, draft_status="error", error=str(e),
            )
        drafts.append(draft)

    try:
        await mongodb.save_batch(batch_id, [d.model_dump() for d in drafts], user_id=user_id)
    except Exception as e:
        print(f"Warning: Failed to save batch: {e}")

    return BatchDraftResponse(batch_id=batch_id, total_jobs_found=len(drafts), drafts=drafts)


@router.post("/apply/regenerate", response_model=BatchDraftResponse)
async def apply_regenerate(
    request: BatchRegenerateRequest, current_user: dict = Depends(get_current_user)
):
    """Regenerate drafts based on user feedback."""
    user_id = str(current_user["_id"])
    # Ownership check: a batch belonging to another user is not found, so the
    # 404 below covers it — and the expensive LLM call never runs for it.
    batch = await mongodb.get_batch(request.batch_id, user_id=user_id)
    if not batch:
        raise HTTPException(status_code=404, detail=f"Batch {request.batch_id} not found")

    drafts_list = batch.get("drafts", [])
    if not drafts_list:
        raise HTTPException(status_code=400, detail="Batch contains no drafts")

    drafts_json = json.dumps(drafts_list, indent=2)
    combined_query = " ".join([d.get("job_info", {}).get("role", "") for d in drafts_list])
    try:
        chunks = await asyncio.to_thread(vectorstore.query_profile, combined_query, k=5)
        profile_context = "\n\n---\n\n".join(chunks) if chunks else ""
    except Exception:
        profile_context = ""

    try:
        new_drafts = await llm_service.regenerate_batch(
            get_gemini_api_key(), drafts_json, request.feedback, profile_context
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Regeneration failed: {e}")

    final_drafts = []
    for d in new_drafts:
        draft_id = d.get("draft_id", str(uuid.uuid4()))
        cover_email = d.get("cover_email")
        final_drafts.append(DraftResponse(
            draft_id=draft_id,
            job_info=JobInfo(**d.get("job_info", {})),
            cover_email=CoverEmail(**cover_email) if cover_email else None,
            draft_status="drafted" if cover_email else "error",
        ))

    try:
        await mongodb.update_batch_drafts(
            request.batch_id, [d.model_dump() for d in final_drafts], user_id=user_id
        )
    except Exception as e:
        print(f"Warning: Failed to update batch: {e}")

    return BatchDraftResponse(batch_id=request.batch_id, total_jobs_found=len(final_drafts), drafts=final_drafts)


@router.post("/apply/confirm", response_model=ConfirmResponse)
async def apply_confirm(request: ConfirmRequest, current_user: dict = Depends(get_current_user)):
    """Phase 2: Send approved emails → log applications."""
    user_id = str(current_user["_id"])
    # Ownership check before anything is sent: the batch must be this user's,
    # or it is a 404 and no email leaves the building.
    batch = await mongodb.get_batch(request.batch_id, user_id=user_id)
    if not batch:
        raise HTTPException(status_code=404, detail=f"Batch {request.batch_id} not found")

    saved_drafts = {d["draft_id"]: d for d in batch.get("drafts", [])}
    file_paths = _get_attachment_paths()
    results = []

    for approved in request.approved_drafts:
        draft_id = approved.draft_id
        saved_draft = saved_drafts.get(draft_id, {})
        job_info = saved_draft.get("job_info", {})
        hr_email = approved.hr_email or job_info.get("hr_email", "")

        if not hr_email:
            results.append(SendResult(draft_id=draft_id, status="failed", error="No HR email found"))
            continue

        attachments = []
        if approved.attach_resume and file_paths.get("resume"):
            attachments.append(file_paths["resume"])
        if approved.attach_cover_letter and file_paths.get("cover_letter"):
            attachments.append(file_paths["cover_letter"])

        try:
            send_email(
                to=hr_email,
                subject=approved.cover_email.subject,
                body=approved.cover_email.body,
                attachment_paths=attachments or None,
            )
            try:
                await asyncio.to_thread(vectorstore.log_application, job_info, draft_id)
            except Exception as e:
                print(f"Warning: ChromaDB log failed: {e}")
            try:
                await mongodb.save_application({
                    "batch_id": request.batch_id,
                    "draft_id": draft_id,
                    "company_name": job_info.get("company_name", ""),
                    "role": job_info.get("role", ""),
                    "hr_email": hr_email,
                    "job_description": job_info.get("description", ""),
                    "cover_email_subject": approved.cover_email.subject,
                    "cover_email_body": approved.cover_email.body,
                    "status": "applied",
                }, user_id=user_id)
            except Exception as e:
                print(f"Warning: MongoDB log failed: {e}")
            results.append(SendResult(draft_id=draft_id, status="sent"))
        except Exception as e:
            results.append(SendResult(draft_id=draft_id, status="failed", error=str(e)))

    try:
        await mongodb.update_batch_status(request.batch_id, "completed", user_id=user_id)
    except Exception:
        pass

    return ConfirmResponse(batch_id=request.batch_id, results=results)
