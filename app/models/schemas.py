from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import datetime


# ── Job Info ──

class JobInfo(BaseModel):
    company_name: str = ""
    role: str = ""
    hr_email: str = ""
    description: str = ""
    requirements: str = ""
    location: str = ""
    salary_range: str = ""
    job_url: str = ""


# ── Cover Email ──

class CoverEmail(BaseModel):
    subject: str
    body: str


# ── Draft (returned from /apply/batch) ──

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


# ── Removed TextApplyRequest ──


# ── Confirm (input to /apply/confirm) ──

class ApprovedDraft(BaseModel):
    draft_id: str
    cover_email: CoverEmail  # possibly edited by user
    hr_email: Optional[str] = None  # user-edited HR email
    attach_resume: bool = True
    attach_cover_letter: bool = True


class ConfirmRequest(BaseModel):
    batch_id: str
    approved_drafts: List[ApprovedDraft]


# ── Confirm response ──

class SendResult(BaseModel):
    draft_id: str
    status: str  # "sent" | "failed"
    error: Optional[str] = None


class ConfirmResponse(BaseModel):
    batch_id: str
    results: List[SendResult]


# ── Job application record (MongoDB) ──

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
    status: str = "applied"  # applied | failed | rejected
    applied_at: datetime = Field(default_factory=datetime.utcnow)

    model_config = {"populate_by_name": True}


class ApplicationListResponse(BaseModel):
    total: int
    applications: List[ApplicationRecord]
