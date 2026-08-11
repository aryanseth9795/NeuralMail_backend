"""NeuralMailer ingest router — profile document ingestion.

All four routes are behind `Depends(get_current_user)` (Task 1.5d). They were
the last unauthenticated routes that touched user data: anyone could upload a
résumé, list the uploaded files, delete them, or re-ingest the profile — and
because both the upload directory and the ChromaDB collection were global,
each of those acted on *everyone's* data at once.

Uploads now live under `./uploads/{user_id}/` (`shared/storage.py`) and the
profile chunks in a per-user ChromaDB collection (`shared/vectorstore.py`).
Response shapes are unchanged: Task 1.6 builds against them.
"""

from fastapi import APIRouter, Depends, HTTPException, UploadFile, File
from typing import List, Optional
import asyncio
import tempfile
import os

from modules.auth.deps import get_current_user
from modules.mail.config import get_settings
from modules.mail.utils.parsers import parse_pdf, read_docx, read_text_file, _chunk_text, load_profile_docs
from shared import storage, vectorstore

router = APIRouter(tags=["Profile"])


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
async def profile_status(current_user: dict = Depends(get_current_user)):
    user_id = str(current_user["_id"])
    try:
        status = await asyncio.to_thread(vectorstore.get_profile_status, user_id=user_id)
    except Exception as e:
        return {"status": "error", "chunks": 0, "sources": [], "message": str(e)}

    if status["status"] == "empty":
        return {**status, "message": "No profile ingested yet."}

    count = status["chunks"]
    sources = status["sources"]
    return {**status, "message": f"Profile ready: {count} chunks from {len(sources)} file(s)."}


@router.get("/profile/uploads")
async def list_uploaded_files(current_user: dict = Depends(get_current_user)):
    user_id = str(current_user["_id"])
    storage.ensure_user_uploads_dir(user_id=user_id)
    files = {}
    for key, filename in storage.CANONICAL_FILENAMES.items():
        path = storage.user_file_path(filename, user_id=user_id)
        if os.path.exists(path):
            stat = os.stat(path)
            files[key] = {"filename": filename, "size_bytes": stat.st_size, "uploaded": True}
        else:
            files[key] = {"filename": None, "size_bytes": 0, "uploaded": False}
    return files


@router.delete("/profile/uploads/{file_type}")
async def delete_uploaded_file(file_type: str, current_user: dict = Depends(get_current_user)):
    if file_type not in storage.CANONICAL_FILENAMES:
        return {"status": "error", "message": "file_type must be 'resume' or 'cover_letter'"}
    user_id = str(current_user["_id"])
    path = storage.user_file_path(storage.CANONICAL_FILENAMES[file_type], user_id=user_id)
    if os.path.exists(path):
        os.remove(path)
        return {"status": "success", "message": f"{file_type} deleted"}
    return {"status": "warning", "message": f"No {file_type} found to delete"}


def _reingest_from_disk(user_id: str) -> tuple[int, List[str]]:
    """Rebuild the caller's profile collection from every PDF currently in
    their upload directory. Returns `(chunks_ingested, sources)`.

    This exists because `vectorstore.ingest_profile` is a **full refresh** — it
    deletes and re-creates the collection (see its own comment on why: a
    delete-by-ids + add leaves stale embeddings in ChromaDB's cached HNSW
    index). Handing it the chunks of a single freshly uploaded file would
    therefore erase every other document the user has ingested. Uploading a
    cover letter would silently wipe the résumé the letters are written from.

    So a single-file upload re-reads the whole directory and ingests the union.
    The invariant that buys: the collection always reflects what is on disk.
    """
    directory = storage.ensure_user_uploads_dir(user_id=user_id)
    chunks: List[dict] = []
    for name in sorted(os.listdir(directory)):
        path = os.path.join(directory, name)
        if not os.path.isfile(path):
            continue
        with open(path, "rb") as handle:
            chunks.extend(_parse_uploaded_file(handle.read(), name))
    if not chunks:
        return 0, []
    count = vectorstore.ingest_profile(chunks, user_id=user_id)
    return count, sorted({c["metadata"]["source"] for c in chunks})


@router.post("/profile/uploads/{file_type}")
async def upload_canonical_file(
    file_type: str,
    file: UploadFile = File(...),
    current_user: dict = Depends(get_current_user),
):
    """Store one document under its **canonical** name, then re-ingest.

    `POST /profile/uploads/resume` files the upload as the caller's résumé
    whatever they happened to call it locally — the destination comes from
    `storage.CANONICAL_FILENAMES`, keyed by the `file_type` in the path.

    `shared/storage.py:save_upload` cannot do this: it infers the destination
    from the *client's own filename*, treating a PDF as the résumé only when
    that name happens to contain "resume" or "cv". A file named after its
    owner and the year, uploaded through `/ingest`, is stored under its own
    name instead — so `attachment_paths()["resume"]` stays None, no résumé is
    ever attached to an outgoing application, and the onboarding résumé step
    can never be satisfied. The user is given no indication of any of this.

    `/ingest` keeps its filename-sniffing behaviour: it is legitimately a bulk
    "here is everything about me" call where the caller has not said what each
    file is. This route is the opposite — the caller states the kind in the
    path — so it does not need to guess and must not.
    """
    if file_type not in storage.CANONICAL_FILENAMES:
        raise HTTPException(
            status_code=400, detail="file_type must be 'resume' or 'cover_letter'"
        )

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    # PDF only, and rejected rather than quietly accepted. Both canonical names
    # end in `.pdf` and `storage.attachment_paths` only ever looks for those,
    # so writing a .docx under one of them would produce a file that gets
    # attached to real outbound mail and cannot be opened by the recipient.
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files can be stored as a résumé or cover letter.",
        )

    user_id = str(current_user["_id"])
    destination = storage.user_file_path(
        storage.CANONICAL_FILENAMES[file_type], user_id=user_id
    )
    storage.ensure_user_uploads_dir(user_id=user_id)
    with open(destination, "wb") as handle:
        handle.write(content)

    chunks_ingested, sources = await asyncio.to_thread(_reingest_from_disk, user_id)
    return {
        "status": "success",
        "message": f"{file_type} saved: {chunks_ingested} chunks from {len(sources)} file(s).",
        "file_type": file_type,
        "filename": storage.CANONICAL_FILENAMES[file_type],
        "size_bytes": len(content),
        "chunks_ingested": chunks_ingested,
        "sources": sources,
    }


@router.post("/ingest")
async def ingest_profile_docs(
    files: Optional[List[UploadFile]] = File(None),
    current_user: dict = Depends(get_current_user),
):
    """Ingest profile documents into ChromaDB."""
    user_id = str(current_user["_id"])
    settings = get_settings()
    if files:
        chunks = []
        skipped = []
        for file in files:
            content = await file.read()
            filename = file.filename or "unknown"
            storage.save_upload(content, filename, user_id=user_id)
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

    count = await asyncio.to_thread(vectorstore.ingest_profile, chunks, user_id=user_id)
    sources = list({c["metadata"]["source"] for c in chunks})
    return {"status": "success", "message": f"Profile updated: {count} chunks from {len(sources)} file(s).",
            "chunks_ingested": count, "sources": sources, "skipped": skipped}
