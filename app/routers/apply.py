"""Apply router — two-phase HITL workflow.

POST /apply/batch   → segment, extract, dedup, draft emails → return previews
POST /apply/confirm → send approved emails → log to DB
"""

import asyncio
import uuid
import base64
import os
import tempfile
from typing import List, Optional

from fastapi import APIRouter, UploadFile, File, Form, HTTPException

from app.services import llm as llm_service
from app.services import vectorstore
from app.services import email_service
from app.services import mongodb
from app.graph.workflow import draft_graph
from app.utils.parsers import pdf_to_images
from app.models.schemas import (
    JobInfo,
    CoverEmail,
    DraftResponse,
    BatchDraftResponse,
    ConfirmRequest,
    ConfirmResponse,
    SendResult,
    BatchRegenerateRequest,
)

router = APIRouter(tags=["Apply"])


def _get_attachment_paths() -> dict:
    """Find resume PDF and cover letter PDF in ./uploads/ for attachment.
    
    These files are saved by the ingest router when user uploads their profile.
    
    Returns:
        {"resume": str | None, "cover_letter": str | None}
    """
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
            # Convert PDF pages to images
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf", mode="wb") as tmp:
                tmp.write(content)
                tmp_path = tmp.name
            try:
                page_images = pdf_to_images(tmp_path)
                all_images.extend(page_images)
            finally:
                os.unlink(tmp_path)

        elif ext in (".png", ".jpg", ".jpeg", ".webp", ".gif"):
            # Direct image
            b64 = base64.b64encode(content).decode("utf-8")
            all_images.append(b64)

        else:
            # Unsupported format — skip with warning
            print(f"Skipping unsupported file: {file.filename}")

    return all_images


@router.post("/apply/unified", response_model=BatchDraftResponse)
async def apply_unified(text: Optional[str] = Form(None), files: Optional[List[UploadFile]] = File(None)):
    """Phase 1: Accept unstructured text and/or images/PDFs → segment → extract → draft email → return for review.

    Accepts: text, images (PNG/JPG/WEBP), and PDFs.
    Returns: batch_id + list of drafts for user to review/edit/approve.
    """
    if not text and not files:
        raise HTTPException(status_code=400, detail="Must provide at least text or files")

    batch_id = str(uuid.uuid4())

    # Step 1: Convert all files to base64 images
    all_images = []
    if files:
        all_images = await _process_uploaded_files(files)

    # Step 2: Segment into individual jobs
    segments = []
    
    if text and files:
        # Multimodal (text + images) -> treat as one single job
        segments = [{"job_index": 0, "page_indices": list(range(len(all_images))), "text_content": text}]
    elif text and not files:
        # Text only -> Single job
        segments = [{"job_index": 0, "page_indices": [], "text_content": text}]
    elif files and not text:
        # Images only -> Use segmentation model
        if not all_images:
            raise HTTPException(status_code=400, detail="No processable images found in uploaded files")
            
        if len(all_images) == 1:
            segments = [{"job_index": 0, "page_indices": [0], "text_content": ""}]
        else:
            try:
                segments = await asyncio.to_thread(llm_service.segment_jobs, all_images)
            except Exception as e:
                print(f"Segmentation failed: {e}")
                segments = [{"job_index": i, "page_indices": [i], "text_content": ""} for i in range(len(all_images))]

    # Step 3: Run draft workflow for each segment
    drafts = []
    for seg in segments:
        draft_id = str(uuid.uuid4())
        
        page_indices = seg.get("page_indices", [])
        segment_images = [all_images[int(i)] for i in page_indices if int(i) < len(all_images)]
        
        job_text = seg.get("text_content", "")
        if text and not job_text:
            job_text = text

        try:
            initial_state = {
                "images_b64": segment_images,
                "job_text": job_text if job_text else None,
                "job_info": None,
                "is_duplicate": False,
                "duplicate_details": None,
                "profile_context": None,
                "cover_email": None,
                "error": None,
                "draft_status": "processing",
            }

            result = await asyncio.to_thread(draft_graph.invoke, initial_state)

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
                draft_id=draft_id,
                job_info=JobInfo(),
                cover_email=None,
                draft_status="error",
                error=str(e),
            )

        drafts.append(draft)

    # Step 4: Save batch to MongoDB for later confirmation
    batch_data = {"drafts": [d.model_dump() for d in drafts]}
    try:
        await mongodb.save_batch(batch_id, batch_data["drafts"])
    except Exception as e:
        print(f"Warning: Failed to save batch to MongoDB: {e}")

    return BatchDraftResponse(
        batch_id=batch_id,
        total_jobs_found=len(drafts),
        drafts=drafts,
    )


@router.post("/apply/regenerate", response_model=BatchDraftResponse)
async def apply_regenerate(request: BatchRegenerateRequest):
    """Regenerate a batch of drafts based on user feedback.
    
    The LLM may return fewer drafts (if merged/deleted) or modified drafts.
    """
    batch_id = request.batch_id
    feedback = request.feedback

    # Retrieve batch from MongoDB
    batch = await mongodb.get_batch(batch_id)
    if not batch:
        raise HTTPException(status_code=404, detail=f"Batch {batch_id} not found")

    drafts_list = batch.get("drafts", [])
    if not drafts_list:
        raise HTTPException(status_code=400, detail="Batch contains no drafts")

    import json
    drafts_json = json.dumps(drafts_list, indent=2)

    # Gather a combined profile context for the whole batch
    combined_query = " ".join([d.get("job_info", {}).get("role", "") for d in drafts_list])
    try:
        chunks = vectorstore.query_profile(combined_query, k=5)
        profile_context = "\n\n---\n\n".join(chunks) if chunks else "No profile data available."
    except Exception as e:
        print(f"Warning: Failed to fetch profile context: {e}")
        profile_context = ""

    # Call LLM to regenerate
    try:
        new_drafts = await asyncio.to_thread(llm_service.regenerate_batch, drafts_json, feedback, profile_context)
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Regeneration failed: {e}")

    # Convert the LLM's JSON list back into DraftResponse models
    final_drafts = []
    for d in new_drafts:
        # Fallback in case LLM omitted some fields
        draft_id = d.get("draft_id", str(uuid.uuid4()))
        job_info = d.get("job_info", {})
        cover_email = d.get("cover_email")
        
        final_drafts.append(
            DraftResponse(
                draft_id=draft_id,
                job_info=JobInfo(**job_info),
                cover_email=CoverEmail(**cover_email) if cover_email else None,
                draft_status="drafted" if cover_email else "error",
            )
        )

    # Convert DraftResponse objects back directly to dictionaries
    new_drafts_dict_list = [d.model_dump() for d in final_drafts]

    # Save updated drafts back to MongoDB
    try:
        await mongodb.update_batch_drafts(batch_id, new_drafts_dict_list)
    except Exception as e:
        print(f"Warning: Failed to update batch in MongoDB: {e}")

    return BatchDraftResponse(
        batch_id=batch_id,
        total_jobs_found=len(final_drafts),
        drafts=final_drafts,
    )


@router.post("/apply/confirm", response_model=ConfirmResponse)
async def apply_confirm(request: ConfirmRequest):
    """Phase 2: Send approved (and possibly edited) emails → log applications.

    Called after user has reviewed drafts from /apply/batch.
    """
    batch_id = request.batch_id
    results = []

    # Retrieve batch from MongoDB
    batch = await mongodb.get_batch(batch_id)
    if not batch:
        raise HTTPException(status_code=404, detail=f"Batch {batch_id} not found")

    # Build a draft lookup from the saved batch
    saved_drafts = {d["draft_id"]: d for d in batch.get("drafts", [])}

    file_paths = _get_attachment_paths()

    for approved in request.approved_drafts:
        draft_id = approved.draft_id
        saved_draft = saved_drafts.get(draft_id, {})
        job_info = saved_draft.get("job_info", {})
        
        # Use frontend's edited HR email if provided, otherwise fallback to original extracted email
        hr_email = approved.hr_email if approved.hr_email else job_info.get("hr_email", "")

        if not hr_email:
            results.append(SendResult(
                draft_id=draft_id,
                status="failed",
                error="No HR email address found for this job",
            ))
            continue

        # Build attachment list based on user's selections
        attachments = []
        if approved.attach_resume and file_paths.get("resume"):
            attachments.append(file_paths["resume"])
        if approved.attach_cover_letter and file_paths.get("cover_letter"):
            attachments.append(file_paths["cover_letter"])

        # Send email
        try:
            email_service.send_email(
                to=hr_email,
                subject=approved.cover_email.subject,
                body=approved.cover_email.body,
                attachment_paths=attachments if attachments else None,
            )

            # Log to ChromaDB for future dedup
            try:
                vectorstore.log_application(job_info, draft_id)
            except Exception as e:
                print(f"Warning: Failed to log to ChromaDB: {e}")

            # Log to MongoDB
            try:
                await mongodb.save_application(
                    {
                        "batch_id": batch_id,
                        "draft_id": draft_id,
                        "company_name": job_info.get("company_name", ""),
                        "role": job_info.get("role", ""),
                        "hr_email": hr_email,
                        "job_description": job_info.get("description", ""),
                        "cover_email_subject": approved.cover_email.subject,
                        "cover_email_body": approved.cover_email.body,
                        "status": "applied",
                    }
                )
            except Exception as e:
                print(f"Warning: Failed to log to MongoDB: {e}")

            results.append(SendResult(draft_id=draft_id, status="sent"))

        except Exception as e:
            results.append(SendResult(
                draft_id=draft_id,
                status="failed",
                error=str(e),
            ))

    # Update batch status
    try:
        await mongodb.update_batch_status(batch_id, "completed")
    except Exception:
        pass

    return ConfirmResponse(batch_id=batch_id, results=results)
