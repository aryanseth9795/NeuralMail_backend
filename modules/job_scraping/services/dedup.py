from datetime import datetime, timezone
import hashlib
import logging
from typing import Dict, Any, List

from shared.mongodb import get_db  # use the function, NOT the _db variable

logger = logging.getLogger(__name__)

COLLECTION_NAME = "scraped_jobs"


def _get_collection():
    """Return the scraped_jobs Motor collection, or None if DB is unavailable."""
    db = get_db()
    if db is None:
        return None
    return db[COLLECTION_NAME]


def generate_job_hash(job: Dict[str, Any]) -> str:
    """Creates a deterministic hash based on apply link → company|role|location → description."""
    url = str(job.get("job_apply_link", "") or "").strip()
    company = str(job.get("company_name", "") or "").lower().strip()
    role = str(job.get("role", "") or "").lower().strip()
    location = str(job.get("location", "") or "").lower().strip()

    if url:
        hash_input = url
    elif company or role:
        hash_input = f"{company}|{role}|{location}"
    else:
        desc = str(job.get("description", "") or "").lower().strip()
        site = str(job.get("source_site", "") or "")
        hash_input = f"{site}|{desc[:100]}"

    return hashlib.md5(hash_input.encode("utf-8")).hexdigest()


async def filter_new_jobs(jobs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Stamp each job with hash + timestamp, return only jobs not already in MongoDB."""
    collection = _get_collection()

    new_jobs = []
    for job in jobs:
        job_hash = generate_job_hash(job)
        job["job_hash"] = job_hash
        job["scraped_at"] = datetime.now(timezone.utc).isoformat()

        if collection is None:
            # DB unavailable — treat everything as new (no dedup possible)
            new_jobs.append(job)
        else:
            existing = await collection.find_one({"job_hash": job_hash})
            if not existing:
                new_jobs.append(job)

    return new_jobs


async def save_new_jobs(jobs: List[Dict[str, Any]]) -> int:
    """Insert new job listings into MongoDB. Returns count inserted."""
    if not jobs:
        return 0

    collection = _get_collection()
    if collection is None:
        logger.error("Cannot save jobs — MongoDB collection unavailable.")
        return 0

    try:
        # Insert COPIES — Motor's insert_many injects _id:ObjectId into each dict
        # in-place. If we insert the originals, the caller's dicts become
        # non-serializable by Pydantic (ObjectId has no JSON encoder).
        copies = [{**job} for job in jobs]
        result = await collection.insert_many(copies, ordered=False)
        return len(result.inserted_ids)
    except Exception as e:
        logger.error(f"Failed to save scraped jobs: {e}")
        return 0
