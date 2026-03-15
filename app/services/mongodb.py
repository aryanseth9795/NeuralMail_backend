"""MongoDB service — async application storage via Motor."""

from datetime import datetime, timedelta
from typing import List, Optional

from motor.motor_asyncio import AsyncIOMotorClient
from bson import ObjectId

from app.config import get_settings

# Module-level client
_client: Optional[AsyncIOMotorClient] = None
_db = None


def get_db():
    """Get or create MongoDB connection."""
    global _client, _db

    if _db is not None:
        return _db

    settings = get_settings()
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


# ── Batch storage (for HITL review) ──

async def save_batch(batch_id: str, drafts: List[dict]) -> None:
    """Save a draft batch for user review."""
    db = get_db()
    await db.batches.insert_one(
        {
            "_id": batch_id,
            "drafts": drafts,
            "created_at": datetime.utcnow(),
            "status": "pending_review",
        }
    )


async def get_batch(batch_id: str) -> Optional[dict]:
    """Retrieve a batch by ID."""
    db = get_db()
    return await db.batches.find_one({"_id": batch_id})


async def update_batch_status(batch_id: str, status: str) -> None:
    """Update batch status (pending_review → confirmed → completed)."""
    db = get_db()
    await db.batches.update_one(
        {"_id": batch_id},
        {"$set": {"status": status, "updated_at": datetime.utcnow()}},
    )


async def update_batch_drafts(batch_id: str, drafts: list) -> None:
    """Update the entire drafts array in a batch."""
    db = get_db()
    await db.batches.update_one(
        {"_id": batch_id},
        {"$set": {"drafts": drafts, "updated_at": datetime.utcnow()}},
    )


# ── Application records ──

async def save_application(record: dict) -> str:
    """Save a confirmed application record.

    Returns: inserted document ID
    """
    db = get_db()
    record["applied_at"] = datetime.utcnow()
    result = await db.applications.insert_one(record)
    return str(result.inserted_id)


async def get_applications(
    skip: int = 0,
    limit: int = 20,
    status: Optional[str] = None,
    company: Optional[str] = None,
    search: Optional[str] = None,
) -> dict:
    """Query applications with pagination and optional filters.

    Returns: {"total": int, "applications": [...]}
    """
    db = get_db()

    query: dict = {}
    if status:
        query["status"] = status
    if company:
        query["company_name"] = {"$regex": company, "$options": "i"}
    if search:
        # Full-text search across company, role, and HR email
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
    """Get a single application by ID."""
    db = get_db()
    try:
        doc = await db.applications.find_one({"_id": ObjectId(app_id)})
        if doc:
            doc["_id"] = str(doc["_id"])
        return doc
    except Exception:
        return None


async def update_application_status(app_id: str, status: str) -> bool:
    """Update an application's status."""
    db = get_db()
    try:
        result = await db.applications.update_one(
            {"_id": ObjectId(app_id)},
            {"$set": {"status": status, "updated_at": datetime.utcnow()}},
        )
        return result.modified_count > 0
    except Exception:
        return False


async def delete_application(app_id: str) -> bool:
    """Delete an application record by ID."""
    db = get_db()
    try:
        result = await db.applications.delete_one({"_id": ObjectId(app_id)})
        return result.deleted_count > 0
    except Exception:
        return False


async def get_dashboard_stats() -> dict:
    """Return aggregate dashboard statistics.

    Returns:
    {
      "total": int,
      "sent": int,
      "failed": int,
      "this_week": int,
      "today": int,
      "by_status": {"applied": N, "failed": N, "rejected": N, ...}
    }
    """
    db = get_db()

    now = datetime.utcnow()
    week_ago = now - timedelta(days=7)
    today_start = now.replace(hour=0, minute=0, second=0, microsecond=0)

    total = await db.applications.count_documents({})
    sent = await db.applications.count_documents({"status": "applied"})
    failed = await db.applications.count_documents({"status": "failed"})
    rejected = await db.applications.count_documents({"status": "rejected"})
    this_week = await db.applications.count_documents({"applied_at": {"$gte": week_ago}})
    today = await db.applications.count_documents({"applied_at": {"$gte": today_start}})

    # Per-status breakdown
    pipeline = [
        {"$group": {"_id": "$status", "count": {"$sum": 1}}},
        {"$sort": {"count": -1}},
    ]
    by_status: dict = {}
    async for doc in db.applications.aggregate(pipeline):
        by_status[doc["_id"] or "unknown"] = doc["count"]

    return {
        "total": total,
        "sent": sent,
        "failed": failed,
        "rejected": rejected,
        "this_week": this_week,
        "today": today,
        "by_status": by_status,
    }
