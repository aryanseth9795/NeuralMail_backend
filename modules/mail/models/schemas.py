"""NeuralMailer model schemas."""

from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import datetime


class JobInfo(BaseModel):
    company_name: str = ""
    role: str = ""
    hr_email: str = ""
    description: str = ""
    requirements: str = ""
    location: str = ""
    salary_range: str = ""
    job_url: str = ""


class CoverEmail(BaseModel):
    subject: str
    body: str


class DraftResponse(BaseModel):
    draft_id: str
    job_info: JobInfo
    cover_email: Optional[CoverEmail] = None
    draft_status: str  # "drafted" | "duplicate" | "error"
    duplicate_details: Optional[dict] = None
    error: Optional[str] = None


class BatchDraftResponse(BaseModel):
    batch_id: str
    total_jobs_found: int
    drafts: List[DraftResponse]


class BatchRegenerateRequest(BaseModel):
    batch_id: str
    feedback: str


class ApprovedDraft(BaseModel):
    draft_id: str
    cover_email: CoverEmail
    hr_email: Optional[str] = None
    attach_resume: bool = True
    attach_cover_letter: bool = True


class ConfirmRequest(BaseModel):
    batch_id: str
    approved_drafts: List[ApprovedDraft]


class SendResult(BaseModel):
    draft_id: str
    status: str  # "sent" | "failed"
    error: Optional[str] = None


class ConfirmResponse(BaseModel):
    batch_id: str
    results: List[SendResult]


class ApplicationRecord(BaseModel):
    id: Optional[str] = Field(None, alias="_id")
    batch_id: str
    draft_id: str
    company_name: str
    role: str
    hr_email: str
    job_description: str
    cover_email_subject: str
    cover_email_body: str
    status: str = "applied"
    applied_at: datetime = Field(default_factory=datetime.utcnow)

    model_config = {"populate_by_name": True}


class ApplicationListResponse(BaseModel):
    total: int
    applications: List[ApplicationRecord]


# ── Re-Apply schemas (isolated from regular apply flow) ──

class ReapplyRequest(BaseModel):
    """Request to re-draft cover emails for a date range."""
    start_date: str      # ISO date string YYYY-MM-DD
    end_date: str        # ISO date string YYYY-MM-DD
    status_filter: Optional[str] = None  # e.g. "applied", "ghosted"


class ReapplyDraft(BaseModel):
    """A single re-drafted email for review."""
    original_app_id: str
    company_name: str
    role: str
    hr_email: str
    original_subject: str
    original_body: str
    new_cover_email: Optional[CoverEmail] = None
    draft_status: str            # "drafted" | "error"
    error: Optional[str] = None


class ReapplyBatchResponse(BaseModel):
    """Phase 1 response — all re-drafted emails for the date range."""
    batch_id: str
    total_found: int
    total_drafted: int
    drafts: List[ReapplyDraft]


class ReapplyApprovedDraft(BaseModel):
    """A single approved re-draft ready to send."""
    original_app_id: str
    cover_email: CoverEmail
    hr_email: Optional[str] = None   # override; if None, uses original
    attach_resume: bool = True
    attach_cover_letter: bool = True


class ReapplyConfirmRequest(BaseModel):
    """Phase 2 — send the approved re-drafted emails."""
    batch_id: str
    approved_drafts: List[ReapplyApprovedDraft]


class ReapplySendResult(BaseModel):
    original_app_id: str
    status: str          # "sent" | "failed"
    error: Optional[str] = None


class ReapplyConfirmResponse(BaseModel):
    batch_id: str
    results: List[ReapplySendResult]


class ReapplicationRecord(BaseModel):
    """Stored in the separate 'reapplications' MongoDB collection."""
    id: Optional[str] = Field(None, alias="_id")
    original_app_id: str       # link back to original application
    batch_id: str
    company_name: str
    role: str
    hr_email: str              # may differ from original if user edited
    original_subject: str
    original_body: str
    new_subject: str
    new_body: str
    status: str = "sent"       # "sent" | "failed"
    reapplied_at: datetime = Field(default_factory=datetime.utcnow)

    model_config = {"populate_by_name": True}
