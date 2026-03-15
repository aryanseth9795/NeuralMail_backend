"""Jobs router — list, search, manage, and get stats for past applications."""

from typing import Optional

from fastapi import APIRouter, HTTPException, Query

from app.services import mongodb

router = APIRouter(tags=["Jobs"])


@router.get("/jobs/stats")
async def get_job_stats():
    """Return aggregate dashboard statistics."""
    return await mongodb.get_dashboard_stats()


@router.get("/jobs")
async def list_jobs(
    skip: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
    status: Optional[str] = None,
    company: Optional[str] = None,
    search: Optional[str] = None,
):
    """List past job applications with pagination, filters, and search."""
    result = await mongodb.get_applications(
        skip=skip,
        limit=limit,
        status=status,
        company=company,
        search=search,
    )
    return result


@router.get("/jobs/{app_id}")
async def get_job(app_id: str):
    """Get a single job application by ID."""
    app = await mongodb.get_application(app_id)
    if not app:
        raise HTTPException(status_code=404, detail="Application not found")
    return app


@router.patch("/jobs/{app_id}/status")
async def update_job_status(app_id: str, status: str):
    """Update the status of a job application."""
    success = await mongodb.update_application_status(app_id, status)
    if not success:
        raise HTTPException(status_code=404, detail="Application not found")
    return {"status": "updated", "new_status": status}


@router.delete("/jobs/{app_id}")
async def delete_job(app_id: str):
    """Delete a job application record."""
    success = await mongodb.delete_application(app_id)
    if not success:
        raise HTTPException(status_code=404, detail="Application not found")
    return {"status": "deleted"}
