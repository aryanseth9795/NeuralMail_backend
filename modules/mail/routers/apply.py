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

from fastapi import APIRouter, Depends, UploadFile, File, Form, HTTPException, status

from modules.auth import keys_service
from modules.auth.deps import get_current_user, get_gemini_api_key
from modules.auth.onboarding import require_onboarded
from modules.mail.services import llm as llm_service
from shared import storage, vectorstore
# Imported as a module, not `from ... import send_email`: the whole point of
# Task 1.5e is that the send is per-user and testable, and binding the
# function object into this namespace at import time is what makes a
# monkeypatch on the service invisible here. Same reasoning as the
# store/keys_service imports in modules/auth/router.py.
from modules.mail.services import email_service
# Module import, not `from ... import resolve_identity` — same reasoning as
# email_service directly above.
from modules.mail.services import identity as identity_service
from shared import mongodb
from modules.mail.graph.workflow import draft_graph
from modules.mail.utils.parsers import pdf_to_images
from modules.mail.models.schemas import (
    JobInfo, CoverEmail, DraftResponse, BatchDraftResponse,
    ConfirmRequest, ConfirmResponse, SendResult, BatchRegenerateRequest,
)

router = APIRouter(tags=["Apply"])


def _send_credentials(current_user: dict) -> tuple[str, email_service.SenderIdentity]:
    """The caller's own Resend key and resolved sender identity, or an
    actionable 4xx.

    The three failures are kept apart on purpose, because the user does
    something different about each:

      * 400, no key stored — the **common first-run state**, not an error.
        Nobody has done anything wrong; they just have not been to Settings
        yet. It must never be a 500, and it must be distinguishable from
        "Resend rejected your key", which is not something this process can
        know before it tries: that arrives as a per-draft `failed` result
        carrying Resend's own 401 text.
      * 409, a key is stored but will not decrypt (ENCRYPTION_KEY rotated,
        environments mixed up). Also recoverable — re-enter it — but the fix
        is "overwrite the one that's there", not "add one".
      * 400, no sender address available at all (see
        email_service.resolve_sender).

    Resolved once per request, before the send loop, so a whole batch cannot
    half-send and then discover there was never a key.
    """
    try:
        return email_service.resolve_send_credentials(current_user)
    except keys_service.KeyNotConfigured:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=email_service.KEY_NOT_CONFIGURED_DETAIL,
        ) from None
    except keys_service.KeyUndecryptable:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=email_service.KEY_UNREADABLE_DETAIL,
        ) from None
    except email_service.SenderNotConfigured as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from None


def _drafting_identity(current_user: dict) -> identity_service.CandidateIdentity:
    """The caller's own candidate identity, or an actionable 400.

    A user who has not saved their name is in the **first-run state**, the
    same class of thing as not having saved a Resend key yet (see
    `_send_credentials` above): nobody has done anything wrong, they have just
    not been to Settings. It must not be a 500, and it must not be papered
    over — the two ways of papering over it are `[Your Name]` reaching a
    recruiter and the model inventing a person, and drafting nothing is better
    than either.

    Resolved once per request, before any LLM call, so a batch cannot
    half-draft and then discover there was never a name to sign with.
    """
    try:
        return identity_service.resolve_identity(current_user)
    except identity_service.IdentityNotConfigured:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=identity_service.IDENTITY_NOT_CONFIGURED_DETAIL,
        ) from None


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


@router.post(
    "/apply/unified",
    response_model=BatchDraftResponse,
    dependencies=[Depends(require_onboarded)],
)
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
    # Before any uploaded file is parsed or any token is spent: a user with no
    # name saved cannot be written as, so there is nothing to draft.
    identity = _drafting_identity(current_user)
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
                # Pinned into the state at invocation for the same reason
                # gemini_api_key is (Task 1.3): the graph's ChromaDB nodes
                # must read the *caller's* profile and dedup history, and
                # concurrent runs for different users share this process.
                "user_id": user_id,
                # Pinned here, not re-read per node, for the same reason as
                # the two fields above (Task 1.5g): this is who the letter is
                # signed as, and a concurrent run for another user must not
                # be able to influence it.
                "identity": identity,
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


@router.post(
    "/apply/regenerate",
    response_model=BatchDraftResponse,
    dependencies=[Depends(require_onboarded)],
)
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

    # Regeneration is allowed to rewrite a body, merge two, or fill in one that
    # phase 1 left as null — and its output goes straight to /apply/confirm.
    # So it needs a real name for the same reason drafting does.
    identity = _drafting_identity(current_user)

    drafts_json = json.dumps(drafts_list, indent=2)
    combined_query = " ".join([d.get("job_info", {}).get("role", "") for d in drafts_list])
    try:
        chunks = await asyncio.to_thread(
            vectorstore.query_profile, combined_query, k=5, user_id=user_id
        )
        profile_context = "\n\n---\n\n".join(chunks) if chunks else ""
    except Exception:
        profile_context = ""

    try:
        new_drafts = await llm_service.regenerate_batch(
            get_gemini_api_key(), drafts_json, request.feedback, profile_context, identity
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


@router.post(
    "/apply/confirm",
    response_model=ConfirmResponse,
    dependencies=[Depends(require_onboarded)],
)
async def apply_confirm(request: ConfirmRequest, current_user: dict = Depends(get_current_user)):
    """Phase 2: Send approved emails → log applications."""
    user_id = str(current_user["_id"])
    # Ownership check before anything is sent: the batch must be this user's,
    # or it is a 404 and no email leaves the building.
    batch = await mongodb.get_batch(request.batch_id, user_id=user_id)
    if not batch:
        raise HTTPException(status_code=404, detail=f"Batch {request.batch_id} not found")

    saved_drafts = {d["draft_id"]: d for d in batch.get("drafts", [])}
    file_paths = storage.attachment_paths(user_id=user_id)
    # The caller's own key and sender identity — one resolution for the whole
    # batch, held in a local. It is never assigned anywhere a second request
    # could see it, which is the entire difference between this and the
    # process-global credential it replaces.
    #
    # Only resolved when there is actually something to send: confirming an
    # empty approval list is a no-op, and must not start demanding a key the
    # user has not configured yet.
    api_key, sender = _send_credentials(current_user) if request.approved_drafts else (None, None)
    # Read and base64-encoded once for the whole batch, not once per draft:
    # every draft attaches the same résumé, and re-encoding a few MB per
    # iteration is a smaller copy of the very event-loop stall this task
    # removes. `encode_attachments` yields [] for a file the user never
    # uploaded, so a missing one simply contributes nothing below.
    encoded_attachments = (
        {kind: email_service.encode_attachments([path]) for kind, path in file_paths.items() if path}
        if request.approved_drafts
        else {}
    )
    budget = email_service.SendBudget()
    results = []

    # Sequential, deliberately. The bug this task fixes is that the *event
    # loop* was blocked for the duration of each send, which stalled every
    # other user's request; awaiting httpx fixes that whether or not this
    # loop fans out. What `asyncio.gather` would add is concurrency *within
    # one user's batch* — against a provider whose rate limit is a couple of
    # requests per second, with multi-MB attachments, and with no retry layer
    # (out of scope by the brief) to catch the 429s it would earn. A batch
    # that sends a little slower is a far better trade than a batch that
    # silently fails a third of its emails.
    for approved in request.approved_drafts:
        draft_id = approved.draft_id

        # Checked before the attempt, never mid-send, so every draft is
        # either definitely sent, definitely failed, or explicitly reported
        # as not attempted.
        if budget.exhausted():
            results.append(SendResult(
                draft_id=draft_id,
                status="failed",
                error=email_service.BATCH_BUDGET_EXHAUSTED_DETAIL,
            ))
            continue

        saved_draft = saved_drafts.get(draft_id, {})
        job_info = saved_draft.get("job_info", {})
        hr_email = approved.hr_email or job_info.get("hr_email", "")

        if not hr_email:
            results.append(SendResult(draft_id=draft_id, status="failed", error="No HR email found"))
            continue

        attachments = []
        if approved.attach_resume:
            attachments.extend(encoded_attachments.get("resume", []))
        if approved.attach_cover_letter:
            attachments.extend(encoded_attachments.get("cover_letter", []))

        try:
            await email_service.send_email(
                api_key,
                to=hr_email,
                subject=approved.cover_email.subject,
                body=approved.cover_email.body,
                sender_email=sender.from_email,
                sender_name=sender.from_name,
                reply_to_email=sender.reply_to,
                attachments=attachments,
            )
            try:
                await asyncio.to_thread(
                    vectorstore.log_application, job_info, draft_id, user_id=user_id
                )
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
