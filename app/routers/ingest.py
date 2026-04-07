"""Ingest router — profile document ingestion and status."""

import asyncio
import os
import tempfile
from typing import List, Optional

from fastapi import APIRouter, UploadFile, File

from app.config import get_settings
from app.utils.parsers import parse_pdf, read_docx, read_text_file, _chunk_text
from app.services.vectorstore import ingest_profile, _init, _profile_collection

router = APIRouter(tags=["Profile"])

UPLOADS_DIR = "./uploads"


def _ensure_uploads_dir():
    """Ensure uploads directory exists."""
    os.makedirs(UPLOADS_DIR, exist_ok=True)


def _save_uploaded_file(content: bytes, filename: str):
    """Save an uploaded PDF to ./uploads/ with a standardized name.

    Convention:
      - If filename contains 'resume' or 'cv' → saved as resume.pdf
      - If filename contains 'cover' → saved as cover_letter.pdf
      - Otherwise → saved with original filename
    """
    _ensure_uploads_dir()
    name_lower = filename.lower()

    if name_lower.endswith(".pdf"):
        if "resume" in name_lower or "cv" in name_lower:
            dest = os.path.join(UPLOADS_DIR, "resume.pdf")
        elif "cover" in name_lower:
            dest = os.path.join(UPLOADS_DIR, "cover_letter.pdf")
        else:
            dest = os.path.join(UPLOADS_DIR, filename)

        with open(dest, "wb") as f:
            f.write(content)


def _parse_uploaded_file(content: bytes, filename: str) -> List[dict]:
    """Parse a single uploaded file into chunks."""
    suffix = os.path.splitext(filename)[1].lower()

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    try:
        if suffix == ".pdf":
            text = parse_pdf(tmp_path)
        elif suffix in (".docx", ".doc"):
            text = read_docx(tmp_path)
        elif suffix in (".txt", ".md"):
            text = read_text_file(tmp_path)
        else:
            return []
    finally:
        os.unlink(tmp_path)

    if not text.strip():
        return []

    return _chunk_text(text, filename)


@router.get("/profile/status")
async def profile_status():
    """Return the current profile ingestion status (chunk count + sources)."""
    def _check_status():
        _init()
        count = _profile_collection.count()
        if count == 0:
            return {
                "status": "empty",
                "chunks": 0,
                "sources": [],
                "message": "No profile ingested yet.",
            }

        # Get unique sources
        result = _profile_collection.get(include=["metadatas"])
        sources = list({m.get("source", "unknown") for m in result["metadatas"]})

        return {
            "status": "ready",
            "chunks": count,
            "sources": sources,
            "message": f"Profile ready: {count} chunks from {len(sources)} file(s).",
        }

    try:
        return await asyncio.to_thread(_check_status)
    except Exception as e:
        return {"status": "error", "chunks": 0, "sources": [], "message": str(e)}


@router.get("/profile/uploads")
async def list_uploaded_files():
    """List uploaded resume and cover letter files."""
    _ensure_uploads_dir()
    files = {}

    resume_path = os.path.join(UPLOADS_DIR, "resume.pdf")
    cover_letter_path = os.path.join(UPLOADS_DIR, "cover_letter.pdf")

    if os.path.exists(resume_path):
        stat = os.stat(resume_path)
        files["resume"] = {
            "filename": "resume.pdf",
            "size_bytes": stat.st_size,
            "uploaded": True,
        }
    else:
        files["resume"] = {"filename": None, "size_bytes": 0, "uploaded": False}

    if os.path.exists(cover_letter_path):
        stat = os.stat(cover_letter_path)
        files["cover_letter"] = {
            "filename": "cover_letter.pdf",
            "size_bytes": stat.st_size,
            "uploaded": True,
        }
    else:
        files["cover_letter"] = {"filename": None, "size_bytes": 0, "uploaded": False}

    return files


@router.delete("/profile/uploads/{file_type}")
async def delete_uploaded_file(file_type: str):
    """Delete an uploaded file. file_type must be 'resume' or 'cover_letter'."""
    if file_type not in ("resume", "cover_letter"):
        return {"status": "error", "message": "file_type must be 'resume' or 'cover_letter'"}

    filename = "resume.pdf" if file_type == "resume" else "cover_letter.pdf"
    path = os.path.join(UPLOADS_DIR, filename)

    if os.path.exists(path):
        os.remove(path)
        return {"status": "success", "message": f"{file_type} deleted"}
    return {"status": "warning", "message": f"No {file_type} found to delete"}


@router.post("/ingest")
async def ingest_profile_docs(files: Optional[List[UploadFile]] = File(None)):
    """Ingest (or re-ingest) profile documents into ChromaDB.

    Uploading new files REPLACES the existing profile — always a full refresh.
    Accepts: PDF, DOCX, TXT, MD.

    PDF files containing 'resume' or 'cv' in the name are saved as attachments.
    PDF files containing 'cover' in the name are saved as cover letter attachments.

    If no files provided, reads from data/profile/ directory.
    """
    settings = get_settings()

    if files:
        # Parse each uploaded file individually
        chunks = []
        skipped = []
        for file in files:
            content = await file.read()
            filename = file.filename or "unknown"

            # Persist PDF files for email attachment
            _save_uploaded_file(content, filename)

            # Parse for RAG ingestion
            file_chunks = await asyncio.to_thread(_parse_uploaded_file, content, filename)
            if file_chunks:
                chunks.extend(file_chunks)
            else:
                skipped.append(file.filename)
    else:
        # Read from default profile directory
        from app.utils.parsers import load_profile_docs
        profile_dir = settings.profile_dir
        if not os.path.exists(profile_dir):
            os.makedirs(profile_dir, exist_ok=True)
            return {
                "status": "warning",
                "message": f"Profile directory created at {os.path.abspath(profile_dir)}. "
                           "Place your resume PDF, cover letter, etc. there and call again.",
                "chunks_ingested": 0,
                "sources": [],
            }
        chunks = load_profile_docs(profile_dir)
        skipped = []

    if not chunks:
        return {
            "status": "warning",
            "message": "No parseable content found. Supported: PDF, DOCX, TXT, MD.",
            "chunks_ingested": 0,
            "sources": [],
        }

    count = await asyncio.to_thread(ingest_profile, chunks)
    sources = list({c["metadata"]["source"] for c in chunks})

    return {
        "status": "success",
        "message": f"Profile updated: {count} chunks ingested from {len(sources)} file(s).",
        "chunks_ingested": count,
        "sources": sources,
        "skipped": skipped,
    }
