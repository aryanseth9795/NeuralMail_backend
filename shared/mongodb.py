"""Shared MongoDB service — async application storage via Motor.

Used by both NeuralMailer and NeuralAgent microservices.
"""

from datetime import datetime, timedelta, timezone
from typing import List, Optional

from motor.motor_asyncio import AsyncIOMotorClient
from bson import ObjectId

from shared.config import get_shared_settings

# Module-level client
_client: Optional[AsyncIOMotorClient] = None
_db = None


def get_db():
    """Get or create MongoDB connection."""
    global _client, _db

    if _db is not None:
        return _db

    settings = get_shared_settings()
    _client = AsyncIOMotorClient(settings.mongodb_uri)
    _db = _client[settings.mongodb_db_name]
    return _db


async def close_db():
    """Close MongoDB connection."""
    global _client, _db
    if _client:
        _client.close()
        _client = None
        _db = None


# ── NeuralMailer: Batch storage (HITL review) ──

async def save_batch(batch_id: str, drafts: List[dict]) -> None:
    db = get_db()
    await db.batches.insert_one({
        "_id": batch_id,
        "drafts": drafts,
        "created_at": datetime.now(timezone.utc),
        "status": "pending_review",
    })


async def get_batch(batch_id: str) -> Optional[dict]:
    db = get_db()
    return await db.batches.find_one({"_id": batch_id})


async def update_batch_status(batch_id: str, status: str) -> None:
    db = get_db()
    await db.batches.update_one(
        {"_id": batch_id},
        {"$set": {"status": status, "updated_at": datetime.now(timezone.utc)}},
    )


async def update_batch_drafts(batch_id: str, drafts: list) -> None:
    db = get_db()
    await db.batches.update_one(
        {"_id": batch_id},
        {"$set": {"drafts": drafts, "updated_at": datetime.now(timezone.utc)}},
    )


# ── NeuralMailer: Application records ──

async def save_application(record: dict) -> str:
    db = get_db()
    record["applied_at"] = datetime.now(timezone.utc)
    result = await db.applications.insert_one(record)
    return str(result.inserted_id)


async def get_applications(
    skip: int = 0,
    limit: int = 20,
    status: Optional[str] = None,
    company: Optional[str] = None,
    search: Optional[str] = None,
) -> dict:
    db = get_db()
    query: dict = {}
    if status:
        query["status"] = status
    if company:
        query["company_name"] = {"$regex": company, "$options": "i"}
    if search:
        query["$or"] = [
            {"company_name": {"$regex": search, "$options": "i"}},
            {"role": {"$regex": search, "$options": "i"}},
            {"hr_email": {"$regex": search, "$options": "i"}},
        ]

    total = await db.applications.count_documents(query)
    cursor = db.applications.find(query).sort("applied_at", -1).skip(skip).limit(limit)

    applications = []
    async for doc in cursor:
        doc["_id"] = str(doc["_id"])
        applications.append(doc)

    return {"total": total, "applications": applications}


async def get_application(app_id: str) -> Optional[dict]:
    db = get_db()
    try:
        doc = await db.applications.find_one({"_id": ObjectId(app_id)})
        if doc:
            doc["_id"] = str(doc["_id"])
        return doc
    except Exception:
        return None


async def update_application_status(app_id: str, status: str) -> bool:
    db = get_db()
    try:
        result = await db.applications.update_one(
            {"_id": ObjectId(app_id)},
            {"$set": {"status": status, "updated_at": datetime.now(timezone.utc)}},
        )
        return result.modified_count > 0
    except Exception:
        return False


async def delete_application(app_id: str) -> bool:
    db = get_db()
    try:
        result = await db.applications.delete_one({"_id": ObjectId(app_id)})
        return result.deleted_count > 0
    except Exception:
        return False


async def get_dashboard_stats() -> dict:
    db = get_db()
    now = datetime.now(timezone.utc)
    week_ago = now - timedelta(days=7)
    today_start = now.replace(hour=0, minute=0, second=0, microsecond=0)

    total = await db.applications.count_documents({})
    sent = await db.applications.count_documents({"status": "applied"})
    failed = await db.applications.count_documents({"status": "failed"})
    rejected = await db.applications.count_documents({"status": "rejected"})
    this_week = await db.applications.count_documents({"applied_at": {"$gte": week_ago}})
    today = await db.applications.count_documents({"applied_at": {"$gte": today_start}})

    pipeline = [
        {"$group": {"_id": "$status", "count": {"$sum": 1}}},
        {"$sort": {"count": -1}},
    ]
    by_status: dict = {}
    async for doc in db.applications.aggregate(pipeline):
        by_status[doc["_id"] or "unknown"] = doc["count"]

    return {
        "total": total, "sent": sent, "failed": failed,
        "rejected": rejected, "this_week": this_week,
        "today": today, "by_status": by_status,
    }


# ── NeuralAgent: Form sessions ──

async def save_form_session(preview_id: str, data: dict) -> None:
    """Save a form-fill session for user review."""
    db = get_db()
    data["preview_id"] = preview_id
    data["created_at"] = datetime.now(timezone.utc)
    await db.form_sessions.insert_one({"_id": preview_id, **data})


async def get_form_session(preview_id: str) -> Optional[dict]:
    """Retrieve a form-fill session."""
    db = get_db()
    doc = await db.form_sessions.find_one({"_id": preview_id})
    if doc:
        doc.pop("_id", None)
    return doc


async def update_form_session(preview_id: str, updates: dict) -> None:
    """Update a form-fill session."""
    db = get_db()
    updates["updated_at"] = datetime.now(timezone.utc)
    await db.form_sessions.update_one(
        {"_id": preview_id},
        {"$set": updates},
    )


async def delete_form_session(preview_id: str) -> bool:
    """Delete a form-fill session."""
    db = get_db()
    result = await db.form_sessions.delete_one({"_id": preview_id})
    return result.deleted_count > 0


async def list_form_sessions(skip: int = 0, limit: int = 20) -> dict:
    """List form-fill sessions, most recent first."""
    db = get_db()
    total = await db.form_sessions.count_documents({})
    cursor = db.form_sessions.find({}).sort("created_at", -1).skip(skip).limit(limit)
    sessions = []
    async for doc in cursor:
        doc["preview_id"] = str(doc.pop("_id", ""))
        sessions.append(doc)
    return {"total": total, "sessions": sessions}


# ── NeuralAgent: Form applications (completed) ──

async def save_form_application(record: dict) -> str:
    """Save a completed form-fill application record."""
    db = get_db()
    record["filled_at"] = datetime.now(timezone.utc)
    result = await db.form_applications.insert_one(record)
    return str(result.inserted_id)


async def get_form_applications(skip: int = 0, limit: int = 20) -> dict:
    """List completed form-fill applications."""
    db = get_db()
    total = await db.form_applications.count_documents({})
    cursor = db.form_applications.find({}).sort("filled_at", -1).skip(skip).limit(limit)
    apps = []
    async for doc in cursor:
        doc["_id"] = str(doc["_id"])
        apps.append(doc)
    return {"total": total, "applications": apps}


# ── Re-Apply: date-range query (READ from applications, never writes) ──

async def get_applications_by_date_range(
    start_date: datetime,
    end_date: datetime,
    status: Optional[str] = None,
) -> List[dict]:
    """Fetch applications in a date range for bulk re-apply. Read-only on applications collection."""
    db = get_db()
    query: dict = {
        "applied_at": {
            "$gte": start_date,
            "$lte": end_date,
        }
    }
    if status:
        query["status"] = status

    cursor = db.applications.find(query).sort("applied_at", -1)
    results = []
    async for doc in cursor:
        doc["_id"] = str(doc["_id"])
        results.append(doc)
    return results


# ── Re-Apply: separate reapplications collection (never touches applications) ──

async def save_reapplication(record: dict) -> str:
    """Save a completed re-application to the isolated reapplications collection."""
    db = get_db()
    record["reapplied_at"] = datetime.now(timezone.utc)
    result = await db.reapplications.insert_one(record)
    return str(result.inserted_id)


async def get_reapplications(
    skip: int = 0,
    limit: int = 20,
) -> dict:
    """List re-applications, most recent first."""
    db = get_db()
    total = await db.reapplications.count_documents({})
    cursor = db.reapplications.find({}).sort("reapplied_at", -1).skip(skip).limit(limit)
    records = []
    async for doc in cursor:
        doc["_id"] = str(doc["_id"])
        records.append(doc)
    return {"total": total, "reapplications": records}


async def get_reapplication_stats() -> dict:
    """Stats for the reapplications collection."""
    db = get_db()
    total = await db.reapplications.count_documents({})
    sent = await db.reapplications.count_documents({"status": "sent"})
    failed = await db.reapplications.count_documents({"status": "failed"})
    return {"total": total, "sent": sent, "failed": failed}
