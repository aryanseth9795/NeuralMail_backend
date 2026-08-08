import asyncio
import logging
import math
from typing import List, Dict, Any
from jobspy import scrape_jobs

from modules.job_scraping.services.dedup import filter_new_jobs, generate_job_hash
from shared import mongodb

logger = logging.getLogger(__name__)

# Supported sites in this version of python-jobspy (1.1.x)
# glassdoor and google were removed — not in Site enum for 1.1.x
SITES = ["indeed", "linkedin", "zip_recruiter"]

# For India + remote abroad focus as requested
SCRAPE_LOCATION = "Remote"
COUNTRY_INDEED = "India"


def normalize_jobspy_row(row, target_role: str) -> Dict[str, Any]:
    """Convert a python-jobspy pandas row into our unified JobListing schema."""

    def clean_str(val) -> str:
        if val is None or (isinstance(val, float) and math.isnan(val)):
            return ""
        return str(val).strip()

    salary_str = ""
    min_amt = clean_str(row.get("min_amount"))
    if min_amt:
        salary_str = (
            f"{min_amt} - {clean_str(row.get('max_amount'))} "
            f"{clean_str(row.get('currency', 'USD'))}/"
            f"{clean_str(row.get('interval', 'yearly'))}"
        )

    desc = clean_str(row.get("description"))
    location = clean_str(row.get('location'))
    job_type = clean_str(row.get('job_type'))
    if location and job_type:
        display_location = f"{location} ({job_type})"
    elif job_type:
        display_location = job_type
    else:
        display_location = location
    return {
        "company_name": clean_str(row.get("company")),
        "company_detail": clean_str(row.get("company_industry")) or "Unknown",
        "salary": salary_str,
        "location": display_location,
        "experience_required": "",
        "other_requirements": "",
        "hr_email_or_number": clean_str(row.get("emails")),
        "job_apply_link": clean_str(row.get("job_url")),
        "role": clean_str(row.get("title")),
        "description": desc[:1000] if desc else "",
        "source_site": clean_str(row.get("site")),
        "search_role": target_role,
        "job_type": clean_str(row.get("job_type")),
    }


async def _scrape_site(site: str, role: str, results_wanted: int) -> list:
    """Scrape a single site for a role, returning normalized rows. Returns [] on any error."""
    try:
        df = await asyncio.to_thread(
            scrape_jobs,
            site_name=[site],
            search_term=role,
            location=SCRAPE_LOCATION,
            results_wanted=results_wanted,
            country_indeed=COUNTRY_INDEED,
        )
        if df is None or df.empty:
            return []
        return [normalize_jobspy_row(row, role) for _, row in df.iterrows()]
    except Exception as e:
        # Log per-site failures without failing the whole role
        logger.warning(f"[{site}] Could not scrape '{role}': {e}")
        return []


async def scrape_for_roles(
    roles: List[str], max_results_per_role: int = 10, *, user_id: str
) -> Dict[str, Any]:
    """Orchestrates the scraping pipeline using python-jobspy.

    Each site is tried independently so a 403 from one board
    doesn't block results from the others.
    Returns ALL found jobs (including duplicates) so the frontend
    can display them; `new_jobs` count reflects only newly saved ones.

    `user_id` is required and keyword-only, matching shared/mongodb.py's
    convention: it comes from `str(current_user["_id"])` at the route and
    scopes both halves of the storage step — which listings count as already
    seen, and who the saved rows belong to.
    """
    total_found = 0
    new_jobs_count = 0
    all_found_jobs: list = []   # every job from every site (for display)

    for role in roles:
        logger.info(f"Scraping role: '{role}' across sites: {SITES}")

        # Try each site independently in parallel
        site_results = await asyncio.gather(
            *[_scrape_site(site, role, max_results_per_role) for site in SITES]
        )
        role_jobs: list = []
        for batch in site_results:
            role_jobs.extend(batch)

        # 1. Internal deduplication within this run's results
        unique_role_jobs = []
        seen_hashes = set()
        for job in role_jobs:
            j_hash = generate_job_hash(job)
            if j_hash not in seen_hashes:
                seen_hashes.add(j_hash)
                job["job_hash"] = j_hash  # Give it a hash early for the frontend
                unique_role_jobs.append(job)

        if not unique_role_jobs:
            logger.info(f"No unique jobs found for role '{role}' across all sites.")
            continue

        # total_found is now the number of UNIQUE jobs found this run
        total_found += len(unique_role_jobs)

        # 2. Cross-run deduplication against MongoDB, within this user's own
        #    listings only — another user having scraped the same posting must
        #    not make it invisible here.
        new_jobs = await filter_new_jobs(unique_role_jobs, user_id=user_id)
        if new_jobs:
            saved = await mongodb.save_scraped_jobs(new_jobs, user_id=user_id)
            if saved:
                new_jobs_count += saved
                logger.info(f"Saved {saved} new jobs for role '{role}'")

        # 3. Always collect all UNIQUE found jobs for the frontend response
        all_found_jobs.extend(unique_role_jobs)

    return {
        "status": "success",
        "total_found": total_found,
        "new_jobs": new_jobs_count,
        "duplicates_skipped": total_found - new_jobs_count,
        "jobs": all_found_jobs,   # Full list — UI shows all, badge shows new count
    }
