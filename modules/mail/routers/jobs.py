"""NeuralMailer jobs router.

Every route here is scoped to the authenticated caller. `user_id` is derived
from `Depends(get_current_user)` and nothing else — it is never read from the
path, the query string, or the body, so no request can ask for another user's
rows however it is shaped.

The three `{app_id}` routes are the ObjectId IDOR closed by Task 1.5a. The
ownership check is inside the Mongo filter (see shared/mongodb.py), not a
comparison here, so an id belonging to another user is indistinguishable from
one that does not exist and falls through the *existing* "not found" branches
below: **404, never 403** — a 403 would confirm the record exists.
"""

from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Query

from modules.auth.deps import get_current_user
from shared import mongodb

router = APIRouter(tags=["Jobs"])


@router.get("/jobs/stats")
async def get_job_stats(current_user: dict = Depends(get_current_user)):
    return await mongodb.get_dashboard_stats(user_id=str(current_user["_id"]))


@router.get("/jobs/analytics")
async def get_analytics(
    days: int = Query(90, ge=0, le=365),
    current_user: dict = Depends(get_current_user),
):
    """Time series, funnel, and rollups for the dashboard. `days=0` = all time.

    Declared above `/jobs/{app_id}`, like `/jobs/stats` is, because FastAPI
    matches in declaration order — registered after it, this path would be
    swallowed by the path parameter and arrive as a lookup for an application
    whose id is the literal string "analytics".
    """
    return await mongodb.get_application_analytics(
        user_id=str(current_user["_id"]), days=days
    )


@router.get("/jobs")
async def list_jobs(
    skip: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
    status: Optional[str] = None,
    company: Optional[str] = None,
    search: Optional[str] = None,
    sort_by: str = Query("applied_at"),
    sort_dir: int = Query(-1, ge=-1, le=1),
    current_user: dict = Depends(get_current_user),
):
    """A page of the caller's applications.

    `sort_by` is checked against `mongodb.SORTABLE_FIELDS` rather than passed
    through — see the note there. An unknown column falls back to the default
    ordering instead of erroring: the table is a read, and a 422 over a stale
    bookmarked query string helps nobody.
    """
    return await mongodb.get_applications(
        skip=skip,
        limit=limit,
        status=status,
        company=company,
        search=search,
        sort_by=sort_by,
        sort_dir=sort_dir,
        user_id=str(current_user["_id"]),
    )


@router.get("/jobs/{app_id}")
async def get_job(app_id: str, current_user: dict = Depends(get_current_user)):
    app = await mongodb.get_application(app_id, user_id=str(current_user["_id"]))
    if not app:
        raise HTTPException(status_code=404, detail="Application not found")
    return app


@router.patch("/jobs/{app_id}/status")
async def update_job_status(
    app_id: str, status: str, current_user: dict = Depends(get_current_user)
):
    success = await mongodb.update_application_status(
        app_id, status, user_id=str(current_user["_id"])
    )
    if not success:
        raise HTTPException(status_code=404, detail="Application not found")
    return {"status": "updated", "new_status": status}


@router.delete("/jobs/{app_id}")
async def delete_job(app_id: str, current_user: dict = Depends(get_current_user)):
    success = await mongodb.delete_application(app_id, user_id=str(current_user["_id"]))
    if not success:
        raise HTTPException(status_code=404, detail="Application not found")
    return {"status": "deleted"}
