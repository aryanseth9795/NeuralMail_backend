"""Job Scraping routers — trigger scrapes and browse saved listings."""

from typing import Optional
from fastapi import APIRouter, Query

from modules.job_scraping.models.schemas import ScrapeRequest, ScrapeResponse
from modules.job_scraping.services.scraper import scrape_for_roles
from shared.mongodb import get_db  # use the function, NOT the _db variable

router = APIRouter(tags=["Job Scraping"])

COLLECTION_NAME = "scraped_jobs"


def _get_collection():
    """Return the scraped_jobs Motor collection, or None if DB is unavailable.

    Must call get_db() per request. `from shared.mongodb import _db` binds this
    module's name to the *value* of _db at import time — which is None, because
    the connection is created lazily. get_db() rebinds shared.mongodb._db but
    can never rebind a copy made in another module, so the copy stays None
    forever. Mirrors services/dedup.py:_get_collection, which already carries
    the same warning.
    """
    db = get_db()
    if db is None:
        return None
    return db[COLLECTION_NAME]


@router.post("/scrape", response_model=ScrapeResponse)
async def trigger_scrape(req: ScrapeRequest):
    """Trigger an autonomous job scrape via python-jobspy across multiple job boards."""
    if not req.roles:
        return ScrapeResponse(
            status="error", total_found=0, new_jobs=0,
            duplicates_skipped=0, jobs=[]
        )
    result = await scrape_for_roles(req.roles, req.max_results_per_role)
    return result


@router.get("/listings")
async def get_scraped_jobs(
    role: Optional[str] = None,
    skip: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
):
    """Retrieve scraped job listings from MongoDB with optional role filter."""
    collection = _get_collection()
    if collection is None:
        return {"total": 0, "jobs": []}

    query = {}
    if role:
        query["search_role"] = role

    total = await collection.count_documents(query)
    cursor = collection.find(query).sort("scraped_at", -1).skip(skip).limit(limit)

    jobs = []
    async for doc in cursor:
        doc["_id"] = str(doc["_id"])
        jobs.append(doc)

    return {"total": total, "jobs": jobs}


@router.delete("/listings/{job_hash}")
async def delete_scraped_job(job_hash: str):
    """Delete a scraped job listing by its dedup hash."""
    collection = _get_collection()
    if collection is None:
        return {"status": "error", "message": "DB not connected"}

    result = await collection.delete_one({"job_hash": job_hash})
    if result.deleted_count == 1:
        return {"status": "success", "message": "Job listing deleted"}
    return {"status": "error", "message": "Job listing not found"}
