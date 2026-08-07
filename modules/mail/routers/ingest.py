"""NeuralMailer ingest router — profile document ingestion."""

from fastapi import APIRouter, UploadFile, File
from typing import List, Optional
import asyncio
import tempfile
import os

from modules.mail.config import get_settings
from modules.mail.utils.parsers import parse_pdf, read_docx, read_text_file, _chunk_text, load_profile_docs
from shared.vectorstore import ingest_profile, _init, _profile_collection

router = APIRouter(tags=["Profile"])
UPLOADS_DIR = "./uploads"


def _ensure_uploads_dir():
    os.makedirs(UPLOADS_DIR, exist_ok=True)


def _save_uploaded_file(content: bytes, filename: str):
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
    try:
        _init()
        count = _profile_collection.count()
        if count == 0:
            return {"status": "empty", "chunks": 0, "sources": [], "message": "No profile ingested yet."}
        result = _profile_collection.get(include=["metadatas"])
        sources = list({m.get("source", "unknown") for m in result["metadatas"]})
        return {"status": "ready", "chunks": count, "sources": sources,
                "message": f"Profile ready: {count} chunks from {len(sources)} file(s)."}
    except Exception as e:
        return {"status": "error", "chunks": 0, "sources": [], "message": str(e)}


@router.get("/profile/uploads")
async def list_uploaded_files():
    _ensure_uploads_dir()
    files = {}
    for key, filename in [("resume", "resume.pdf"), ("cover_letter", "cover_letter.pdf")]:
        path = os.path.join(UPLOADS_DIR, filename)
        if os.path.exists(path):
            stat = os.stat(path)
            files[key] = {"filename": filename, "size_bytes": stat.st_size, "uploaded": True}
        else:
            files[key] = {"filename": None, "size_bytes": 0, "uploaded": False}
    return files


@router.delete("/profile/uploads/{file_type}")
async def delete_uploaded_file(file_type: str):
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
    """Ingest profile documents into ChromaDB."""
    settings = get_settings()
    if files:
        chunks = []
        skipped = []
        for file in files:
            content = await file.read()
            filename = file.filename or "unknown"
            _save_uploaded_file(content, filename)
            file_chunks = _parse_uploaded_file(content, filename)
            if file_chunks:
                chunks.extend(file_chunks)
            else:
                skipped.append(file.filename)
    else:
        profile_dir = settings.profile_dir
        if not os.path.exists(profile_dir):
            os.makedirs(profile_dir, exist_ok=True)
            return {"status": "warning", "message": f"Profile directory created at {profile_dir}.",
                    "chunks_ingested": 0, "sources": []}
        chunks = load_profile_docs(profile_dir)
        skipped = []

    if not chunks:
        return {"status": "warning", "message": "No parseable content found.", "chunks_ingested": 0, "sources": []}

    count = await asyncio.to_thread(ingest_profile, chunks)
    sources = list({c["metadata"]["source"] for c in chunks})
    return {"status": "success", "message": f"Profile updated: {count} chunks from {len(sources)} file(s).",
            "chunks_ingested": count, "sources": sources, "skipped": skipped}
