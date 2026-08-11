"""Job Scraping routers — trigger scrapes and browse saved listings.

All three routes are behind `Depends(get_current_user)` (Task 1.5c) and every
listing they read, write or delete is scoped to `str(current_user["_id"])` —
never to anything taken from the path, query string or body.

This module used to reach MongoDB itself through a private
`_get_collection()`. It no longer touches the database at all: every query
lives in `shared/mongodb.py`, which is the only module the scoping sweep in
tests/test_mongodb_scoping.py can see. Please keep it that way — a query added
back here would be invisible to that guardrail.

`DELETE /listings/{job_hash}` is the sharp one. `job_hash` is md5 of a public
job URL, so it is self-computable by anyone who can see the posting and is
returned in plaintext by the two routes above it. Ownership is enforced inside
the Mongo filter (see mongodb.delete_scraped_job), so another user's listing is
indistinguishable from one that does not exist, and the answer is **404, never
403** — a 403 would confirm the listing is out there.
"""

from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Query

from modules.auth.deps import get_current_user
from modules.auth.onboarding import require_onboarded
from modules.job_scraping.models.schemas import ScrapeRequest, ScrapeResponse
from modules.job_scraping.services.scraper import scrape_for_roles
from shared import mongodb

router = APIRouter(tags=["Job Scraping"])


@router.post(
    "/scrape",
    response_model=ScrapeResponse,
    dependencies=[Depends(require_onboarded)],
)
async def trigger_scrape(
    req: ScrapeRequest, current_user: dict = Depends(get_current_user)
):
    """Trigger an autonomous job scrape via python-jobspy across multiple job boards."""
    if not req.roles:
        return ScrapeResponse(
            status="error", total_found=0, new_jobs=0,
            duplicates_skipped=0, jobs=[]
        )
    result = await scrape_for_roles(
        req.roles, req.max_results_per_role, user_id=str(current_user["_id"])
    )
    return result


@router.get("/listings")
async def get_scraped_jobs(
    role: Optional[str] = None,
    skip: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
    current_user: dict = Depends(get_current_user),
):
    """Retrieve the caller's scraped job listings, with an optional role filter."""
    return await mongodb.get_scraped_jobs(
        role=role, skip=skip, limit=limit, user_id=str(current_user["_id"])
    )


@router.delete("/listings/{job_hash}")
async def delete_scraped_job(
    job_hash: str, current_user: dict = Depends(get_current_user)
):
    """Delete one of the caller's scraped listings by its dedup hash."""
    deleted = await mongodb.delete_scraped_job(
        job_hash, user_id=str(current_user["_id"])
    )
    if not deleted:
        raise HTTPException(status_code=404, detail="Job listing not found")
    return {"status": "success", "message": "Job listing deleted"}
