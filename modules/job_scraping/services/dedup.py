"""Deduplication for scraped job listings.

Two things live here, and only two: the content hash that identifies a job,
and the per-user filter built on top of it. Neither touches MongoDB directly
any more.

Until Task 1.5c this module owned its own `_get_collection()` and queried
`scraped_jobs` itself. That put the collection outside the reflection-driven
sweep in tests/test_mongodb_scoping.py, which only ever looks at
`shared/mongodb.py` — so an unscoped `scraped_jobs` query added here would
have failed nothing. All the data access moved into `shared/mongodb.py`;
`generate_job_hash` stayed, because it is pure.
"""

from datetime import datetime, timezone
import hashlib
from typing import Dict, Any, List

from shared import mongodb

# No logger here any more: the one thing this module used to log was the
# storage failure in `save_new_jobs`, and that moved to
# `mongodb.save_scraped_jobs` along with the insert itself.


def generate_job_hash(job: Dict[str, Any]) -> str:
    """Creates a deterministic hash based on apply link → company|role|location → description.

    Content-based and **user-independent**, deliberately: the hash identifies
    *the job*, and per-user scoping happens in the lookup
    (`mongodb.scraped_job_exists`), not in the hash input. Folding a user_id in
    here would make the same posting hash differently for every user, change
    an identifier the API already returns in plaintext, and rule out ever
    sharing a catalog between users.
    """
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


async def filter_new_jobs(jobs: List[Dict[str, Any]], *, user_id: str) -> List[Dict[str, Any]]:
    """Stamp each job with hash + timestamp, return the ones this user has not
    already scraped.

    "This user" is the whole point of the `user_id` argument. The existence
    check it feeds used to be global, so the first user to scrape a role
    silently suppressed those listings for everybody else — see
    `mongodb.scraped_job_exists`.
    """
    new_jobs = []
    for job in jobs:
        job_hash = generate_job_hash(job)
        job["job_hash"] = job_hash
        job["scraped_at"] = datetime.now(timezone.utc).isoformat()

        if not await mongodb.scraped_job_exists(job_hash, user_id=user_id):
            new_jobs.append(job)

    return new_jobs
