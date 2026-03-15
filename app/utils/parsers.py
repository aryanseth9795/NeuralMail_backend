"""File parsing utilities for PDF, DOCX, and profile document chunking."""

import base64
import os
from pathlib import Path
from typing import List

import fitz  # PyMuPDF


def parse_pdf(file_path: str) -> str:
    """Extract all text from a PDF file."""
    doc = fitz.open(file_path)
    text_parts = []
    for page in doc:
        text_parts.append(page.get_text())
    doc.close()
    return "\n".join(text_parts)


def pdf_to_images(file_path: str, dpi: int = 200) -> List[str]:
    """Convert each PDF page to a base64-encoded PNG image."""
    doc = fitz.open(file_path)
    images = []
    for page in doc:
        mat = fitz.Matrix(dpi / 72, dpi / 72)
        pix = page.get_pixmap(matrix=mat)
        img_bytes = pix.tobytes("png")
        b64 = base64.b64encode(img_bytes).decode("utf-8")
        images.append(b64)
    doc.close()
    return images


def read_docx(file_path: str) -> str:
    """Extract text from a .docx file."""
    from docx import Document

    doc = Document(file_path)
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    return "\n".join(paragraphs)


def read_text_file(file_path: str) -> str:
    """Read a plain text file."""
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def load_profile_docs(profile_dir: str) -> List[dict]:
    """Load and chunk all profile files from the given directory.

    Returns a list of dicts: [{"text": ..., "metadata": {"source": ..., "section": ...}}]
    """
    chunks = []
    profile_path = Path(profile_dir)

    if not profile_path.exists():
        return chunks

    for file in profile_path.iterdir():
        if file.is_dir():
            continue

        ext = file.suffix.lower()
        try:
            if ext == ".pdf":
                text = parse_pdf(str(file))
            elif ext in (".docx", ".doc"):
                text = read_docx(str(file))
            elif ext in (".txt", ".md"):
                text = read_text_file(str(file))
            else:
                continue

            if not text.strip():
                continue

            # Semantic chunking: split by double newlines or section headers
            sections = _chunk_text(text, file.name)
            chunks.extend(sections)
        except Exception as e:
            print(f"Warning: Failed to parse {file.name}: {e}")

    return chunks


def _chunk_text(text: str, source: str, max_chunk_size: int = 800) -> List[dict]:
    """Split text into semantic chunks, trying to keep sections together."""

    # Split on double newlines (common section separator)
    raw_sections = text.split("\n\n")
    chunks = []
    current_chunk = ""
    chunk_idx = 0

    for section in raw_sections:
        section = section.strip()
        if not section:
            continue

        # If adding this section would exceed max size, save current and start new
        if current_chunk and len(current_chunk) + len(section) > max_chunk_size:
            chunks.append(
                {
                    "text": current_chunk.strip(),
                    "metadata": {"source": source, "chunk_index": chunk_idx},
                }
            )
            chunk_idx += 1
            current_chunk = section + "\n\n"
        else:
            current_chunk += section + "\n\n"

    # Don't forget the last chunk
    if current_chunk.strip():
        chunks.append(
            {
                "text": current_chunk.strip(),
                "metadata": {"source": source, "chunk_index": chunk_idx},
            }
        )

    return chunks


def image_file_to_base64(file_path: str) -> str:
    """Convert an image file to base64 string."""
    with open(file_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")
