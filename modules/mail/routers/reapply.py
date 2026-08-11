"""NeuralMailer re-apply router — bulk redraft & resend from historical date range.

Phase 1: POST /api/mail/reapply/draft   → fetch past apps, re-draft cover emails
Phase 2: POST /api/mail/reapply/confirm → send approved drafts, store to reapplications collection

Both routes are behind `Depends(get_current_user)`. The date-range read in
phase 1 is scoped to the caller for more than confidentiality: its results are
re-drafted and, on approval in phase 2, actually emailed to a third-party HR
address. Unscoped, one user could build and send real outbound mail from
another user's application history.
"""

import uuid
import asyncio
from datetime import datetime, timedelta
from typing import List

from fastapi import APIRouter, Depends, HTTPException, status

from modules.auth import keys_service
from modules.auth.deps import get_current_user, get_gemini_api_key
from modules.auth.onboarding import require_onboarded
from modules.mail.services import llm as llm_service
from shared import storage, vectorstore
# Module import, not `from ... import send_email` — see the matching comment
# in modules/mail/routers/apply.py.
from modules.mail.services import email_service
from modules.mail.services import identity as identity_service
from shared import mongodb
from modules.mail.models.schemas import (
    ReapplyRequest,
    ReapplyDraft,
    ReapplyBatchResponse,
    ReapplyApprovedDraft,
    ReapplyConfirmRequest,
    ReapplyConfirmResponse,
    ReapplySendResult,
)

router = APIRouter(tags=["ReApply"])

# ── Rate limiting: 5 concurrent LLM calls to stay within 15 RPM ──
_SEMAPHORE = asyncio.Semaphore(5)


def _send_credentials(current_user: dict) -> tuple[str, email_service.SenderIdentity]:
    """The caller's own Resend key and resolved sender identity, or an
    actionable 4xx. Identical contract to apply.py's `_send_credentials` —
    see that one for why the three failure states map to different statuses
    (400 first-run / 409 unreadable / 400 no sender address) and why the
    resolution happens once, before the loop.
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
    """The caller's own candidate identity, or an actionable 400. Identical
    contract to apply.py's `_drafting_identity` — see that one for why a
    missing name is the first-run state rather than a 500, and why it is
    resolved once, up front, rather than per draft."""
    try:
        return identity_service.resolve_identity(current_user)
    except identity_service.IdentityNotConfigured:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=identity_service.IDENTITY_NOT_CONFIGURED_DETAIL,
        ) from None


async def _redraft_single(
    api_key: str,
    app: dict,
    semaphore: asyncio.Semaphore,
    *,
    user_id: str,
    identity: identity_service.CandidateIdentity,
) -> ReapplyDraft:
    """Re-draft a single application using existing profile RAG + LLM generation.

    Skips extraction and duplicate check — job info already exists in DB.
    """
    async with semaphore:
        original_app_id = app["_id"]
        job_info = {
            "company_name": app.get("company_name", ""),
            "role": app.get("role", ""),
            "hr_email": app.get("hr_email", ""),
            "description": app.get("job_description", ""),
            "requirements": "",
            "location": "",
            "salary_range": "",
            "job_url": "",
        }

        try:
            # RAG profile context (ChromaDB — no LLM call)
            query = f"{job_info['role']} {job_info['description']}"
            try:
                chunks = await asyncio.to_thread(
                    vectorstore.query_profile, query, k=5, user_id=user_id
                )
                profile_context = "\n\n---\n\n".join(chunks) if chunks else ""
            except Exception as e:
                print(f"Warning: Profile RAG failed for {original_app_id}: {e}")
                profile_context = ""

            # Generate new cover email (1 LLM call)
            new_email = await llm_service.generate_cover_email(
                api_key, job_info, profile_context, identity
            )

            return ReapplyDraft(
                original_app_id=original_app_id,
                company_name=job_info["company_name"],
                role=job_info["role"],
                hr_email=job_info["hr_email"],
                original_subject=app.get("cover_email_subject", ""),
                original_body=app.get("cover_email_body", ""),
                new_cover_email=new_email if isinstance(new_email, dict) else None,
                draft_status="drafted" if new_email else "error",
                error=None,
            )
        except Exception as e:
            return ReapplyDraft(
                original_app_id=original_app_id,
                company_name=job_info["company_name"],
                role=job_info["role"],
                hr_email=job_info["hr_email"],
                original_subject=app.get("cover_email_subject", ""),
                original_body=app.get("cover_email_body", ""),
                new_cover_email=None,
                draft_status="error",
                error=str(e),
            )


@router.post(
    "/reapply/draft",
    response_model=ReapplyBatchResponse,
    dependencies=[Depends(require_onboarded)],
)
async def reapply_draft(request: ReapplyRequest, current_user: dict = Depends(get_current_user)):
    """Phase 1: Fetch the caller's applications in a date range and re-draft cover emails.

    Reads from the 'applications' collection (read-only).
    Processes up to 5 concurrently to respect the 15 RPM LLM limit.
    """
    user_id = str(current_user["_id"])
    # Up front, before the date parsing and the Mongo read: re-drafting writes
    # a fresh letter for every application in the range, and every one of them
    # is signed.
    identity = _drafting_identity(current_user)

    # Parse dates
    try:
        start_dt = datetime.strptime(request.start_date, "%Y-%m-%d")
        # Make end_date inclusive (end of day)
        end_dt = datetime.strptime(request.end_date, "%Y-%m-%d") + timedelta(days=1) - timedelta(seconds=1)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid date format. Use YYYY-MM-DD.")

    if start_dt > end_dt:
        raise HTTPException(status_code=400, detail="start_date must be before end_date.")

    # Fetch original applications (read-only)
    apps = await mongodb.get_applications_by_date_range(
        start_date=start_dt,
        end_date=end_dt,
        status=request.status_filter or None,
        user_id=user_id,
    )

    if not apps:
        raise HTTPException(
            status_code=404,
            detail=f"No applications found between {request.start_date} and {request.end_date}."
            + (f" (status: {request.status_filter})" if request.status_filter else ""),
        )

    # Process all concurrently, capped at 5 via semaphore
    semaphore = asyncio.Semaphore(5)
    api_key = get_gemini_api_key()
    tasks = [
        _redraft_single(api_key, app, semaphore, user_id=user_id, identity=identity)
        for app in apps
    ]
    drafts: List[ReapplyDraft] = await asyncio.gather(*tasks)

    batch_id = str(uuid.uuid4())
    total_drafted = sum(1 for d in drafts if d.draft_status == "drafted")

    # Persist the batch so Phase 2 can retrieve it
    try:
        await mongodb.save_batch(
            batch_id,
            [d.model_dump() for d in drafts],
            user_id=user_id,
        )
    except Exception as e:
        print(f"Warning: Failed to save reapply batch: {e}")

    return ReapplyBatchResponse(
        batch_id=batch_id,
        total_found=len(apps),
        total_drafted=total_drafted,
        drafts=drafts,
    )


@router.post(
    "/reapply/confirm",
    response_model=ReapplyConfirmResponse,
    dependencies=[Depends(require_onboarded)],
)
async def reapply_confirm(
    request: ReapplyConfirmRequest, current_user: dict = Depends(get_current_user)
):
    """Phase 2: Send approved re-drafted emails and save to 'reapplications' collection.

    Reads the batch from MongoDB, sends each email, stores results in the
    isolated 'reapplications' collection — never writes to 'applications'.
    """
    user_id = str(current_user["_id"])
    # Ownership check before any send: another user's batch is a 404 here.
    batch = await mongodb.get_batch(request.batch_id, user_id=user_id)
    if not batch:
        raise HTTPException(status_code=404, detail=f"Batch {request.batch_id} not found.")

    # Build a lookup from original_app_id → draft
    saved_drafts: dict = {d["original_app_id"]: d for d in batch.get("drafts", [])}
    file_paths = storage.attachment_paths(user_id=user_id)
    # See apply.py's confirm handler: resolved once, held in a local, never
    # module state — and only when there is something to send.
    api_key, sender = _send_credentials(current_user) if request.approved_drafts else (None, None)
    # Encoded once for the whole batch — see apply.py's confirm handler.
    encoded_attachments = (
        {kind: email_service.encode_attachments([path]) for kind, path in file_paths.items() if path}
        if request.approved_drafts
        else {}
    )
    budget = email_service.SendBudget()
    results: List[ReapplySendResult] = []

    # Sequential for the same reason as apply.py's send loop — the event-loop
    # stall is fixed by awaiting httpx, and fanning out inside one user's
    # batch would only buy per-batch speed at the price of Resend rate-limit
    # rejections that nothing here retries.
    for approved in request.approved_drafts:
        original_app_id = approved.original_app_id

        # Bounded like apply.py's loop: checked before the attempt, never
        # mid-send.
        if budget.exhausted():
            results.append(ReapplySendResult(
                original_app_id=original_app_id,
                status="failed",
                error=email_service.BATCH_BUDGET_EXHAUSTED_DETAIL,
            ))
            continue

        saved_draft = saved_drafts.get(original_app_id, {})

        # Use override HR email if provided, else fall back to original
        hr_email = (approved.hr_email or "").strip() or saved_draft.get("hr_email", "")
        if not hr_email:
            results.append(ReapplySendResult(
                original_app_id=original_app_id,
                status="failed",
                error="No HR email available",
            ))
            continue

        # Resolve attachments (already encoded, once, above)
        attachments = []
        if approved.attach_resume:
            attachments.extend(encoded_attachments.get("resume", []))
        if approved.attach_cover_letter:
            attachments.extend(encoded_attachments.get("cover_letter", []))

        subject = approved.cover_email.subject
        body = approved.cover_email.body

        try:
            await email_service.send_email(
                api_key,
                to=hr_email,
                subject=subject,
                body=body,
                sender_email=sender.from_email,
                sender_name=sender.from_name,
                reply_to_email=sender.reply_to,
                attachments=attachments,
            )

            # Save to isolated reapplications collection
            try:
                await mongodb.save_reapplication({
                    "original_app_id": original_app_id,
                    "batch_id": request.batch_id,
                    "company_name": saved_draft.get("company_name", ""),
                    "role": saved_draft.get("role", ""),
                    "hr_email": hr_email,
                    "original_subject": saved_draft.get("original_subject", ""),
                    "original_body": saved_draft.get("original_body", ""),
                    "new_subject": subject,
                    "new_body": body,
                    "status": "sent",
                }, user_id=user_id)
            except Exception as e:
                print(f"Warning: Failed to save reapplication record: {e}")

            results.append(ReapplySendResult(original_app_id=original_app_id, status="sent"))

        except Exception as e:
            # Still try to log the failure
            try:
                await mongodb.save_reapplication({
                    "original_app_id": original_app_id,
                    "batch_id": request.batch_id,
                    "company_name": saved_draft.get("company_name", ""),
                    "role": saved_draft.get("role", ""),
                    "hr_email": hr_email,
                    "original_subject": saved_draft.get("original_subject", ""),
                    "original_body": saved_draft.get("original_body", ""),
                    "new_subject": subject,
                    "new_body": body,
                    "status": "failed",
                }, user_id=user_id)
            except Exception:
                pass
            results.append(ReapplySendResult(
                original_app_id=original_app_id,
                status="failed",
                error=str(e),
            ))

    try:
        await mongodb.update_batch_status(request.batch_id, "reapply_completed", user_id=user_id)
    except Exception:
        pass

    return ReapplyConfirmResponse(batch_id=request.batch_id, results=results)
