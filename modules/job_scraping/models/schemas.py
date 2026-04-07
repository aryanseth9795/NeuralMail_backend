"""Pydantic schemas for the Job Scraping module."""

from typing import Optional, List
from pydantic import BaseModel


class ScrapeRequest(BaseModel):
    roles: List[str]
    max_results_per_role: int = 10


class JobListing(BaseModel):
    company_name: Optional[str] = None
    company_detail: Optional[str] = None
    salary: Optional[str] = None
    location: Optional[str] = None
    experience_required: Optional[str] = None
    other_requirements: Optional[str] = None
    hr_email_or_number: Optional[str] = None
    job_apply_link: Optional[str] = None
    role: Optional[str] = None
    description: Optional[str] = None
    source_site: Optional[str] = None
    search_role: Optional[str] = None
    job_type: Optional[str] = None
    scraped_at: Optional[str] = None
    job_hash: Optional[str] = None


class ScrapeResponse(BaseModel):
    status: str
    total_found: int
    new_jobs: int
    duplicates_skipped: int
    jobs: List[dict]
