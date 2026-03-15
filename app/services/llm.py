"""Google Gemini LLM service — vision, text generation, and embeddings."""

import json
import time
import base64
from typing import List, Optional

import google.generativeai as genai

from app.config import get_settings
from app.utils.prompts import (
    JOB_SEGMENTATION_PROMPT,
    JOB_EXTRACTION_PROMPT,
    COVER_EMAIL_PROMPT,
    BATCH_REGENERATE_PROMPT,
    DUPLICATE_CHECK_PROMPT,
)


def _get_client():
    """Configure and return Gemini client."""
    settings = get_settings()
    genai.configure(api_key=settings.gemini_api_key)
    return genai


def _retry_with_backoff(func, max_retries: int = 3, base_delay: float = 1.0):
    """Retry a function with exponential backoff."""
    for attempt in range(max_retries):
        try:
            return func()
        except Exception as e:
            if attempt == max_retries - 1:
                raise e
            delay = base_delay * (2**attempt)
            print(f"Retry {attempt + 1}/{max_retries} after {delay}s: {e}")
            time.sleep(delay)


def _parse_json_response(text: str) -> dict:
    """Parse JSON from LLM response, handling markdown code fences."""
    text = text.strip()
    
    # Try fully extracting from within a code block if present
    import re
    code_block_match = re.search(r'```(?:json)?(.*?)```', text, re.DOTALL)
    if code_block_match:
        text = code_block_match.group(1).strip()
    else:
        # Simple heuristic to extract JSON array or object if surrounded by markdown
        if text.startswith("```json"):
            text = text[7:]
        elif text.startswith("```"):
            text = text[3:]
            
        if text.endswith("```"):
            text = text[:-3]
            
        text = text.strip()
    
    print(f"RAW LLM JSON OUTPUT:\n{text}\n")
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        # Fallback: try to find the first [ or { and the last ] or }
        start_idx = text.find('[')
        start_obj_idx = text.find('{')
        
        if start_idx != -1 and (start_obj_idx == -1 or start_idx < start_obj_idx):
            end_idx = text.rfind(']')
            if end_idx != -1:
                return json.loads(text[start_idx:end_idx+1])
        elif start_obj_idx != -1:
            end_idx = text.rfind('}')
            if end_idx != -1:
                return json.loads(text[start_obj_idx:end_idx+1])
                
        raise e


def segment_jobs(images_b64: List[str]) -> List[dict]:
    """Identify and segment individual job postings from multiple images/pages.

    Args:
        images_b64: List of base64-encoded images (pages or screenshots)

    Returns:
        List of job segments: [{"job_index": 0, "page_indices": [0], "job_title_hint": "...", "text_content": "..."}]
    """
    _get_client()
    settings = get_settings()

    # Build content parts: prompt + all images
    parts = [JOB_SEGMENTATION_PROMPT]
    for i, img_b64 in enumerate(images_b64):
        img_data = base64.b64decode(img_b64)
        parts.append(f"\n--- Page/Image {i} ---\n")
        parts.append({"mime_type": "image/png", "data": img_data})

    model = genai.GenerativeModel(settings.gemini_vision_model)

    def _call():
        response = model.generate_content(
            parts,
            generation_config=genai.GenerationConfig(
                response_mime_type="application/json",
                temperature=0.1,
            ),
        )
        return _parse_json_response(response.text)

    result = _retry_with_backoff(_call)

    # Handle both {"jobs": [...]} and direct [...] formats
    if isinstance(result, dict) and "jobs" in result:
        return result["jobs"]
    elif isinstance(result, list):
        return result
    return [result]


def extract_job_unified(text: Optional[str], images_b64: List[str]) -> dict:
    """Extract structured job info from a combination of text and/or screenshots.

    Returns: {"company_name": ..., "role": ..., "hr_email": ..., ...}
    """
    _get_client()
    settings = get_settings()

    parts = [JOB_EXTRACTION_PROMPT]
    
    if text:
        parts.append(f"\nUser provided text/description:\n{text}\n")
        
    for img_b64 in images_b64:
        img_data = base64.b64decode(img_b64)
        parts.append({"mime_type": "image/png", "data": img_data})

    model = genai.GenerativeModel(settings.gemini_vision_model)

    def _call():
        response = model.generate_content(
            parts,
            generation_config=genai.GenerationConfig(
                response_mime_type="application/json",
                temperature=0.1,
            ),
        )
        return _parse_json_response(response.text)

    return _retry_with_backoff(_call)


def generate_cover_email(job_info: dict, profile_context: str) -> dict:
    """Generate a personalized cover email.

    Returns: {"subject": "...", "body": "..."}
    """
    _get_client()
    settings = get_settings()

    prompt = COVER_EMAIL_PROMPT.format(
        company_name=job_info.get("company_name", ""),
        role=job_info.get("role", ""),
        description=job_info.get("description", ""),
        requirements=job_info.get("requirements", ""),
        profile_context=profile_context,
    )

    model = genai.GenerativeModel(settings.gemini_text_model)

    def _call():
        response = model.generate_content(
            prompt,
            generation_config=genai.GenerationConfig(
                response_mime_type="application/json",
                temperature=0.4,
            ),
        )
        return _parse_json_response(response.text)

    return _retry_with_backoff(_call)


def regenerate_batch(drafts_json: str, feedback: str, profile_context: str) -> list:
    """Regenerate a batch of drafts based on user feedback.

    Returns: A list of updated drafts.
    """
    _get_client()
    settings = get_settings()

    prompt = BATCH_REGENERATE_PROMPT.format(
        drafts_json=drafts_json,
        feedback=feedback,
        profile_context=profile_context,
    )

    model = genai.GenerativeModel(settings.gemini_text_model)

    def _call():
        response = model.generate_content(
            prompt,
            generation_config=genai.GenerationConfig(
                response_mime_type="application/json",
                temperature=0.4,
            ),
        )
        result = _parse_json_response(response.text)
        if isinstance(result, list):
            return result
        elif isinstance(result, dict) and "drafts" in result:
            return result["drafts"]
        return [result]

    return _retry_with_backoff(_call)


def evaluate_duplicate(new_job: dict, existing_job: dict) -> dict:
    """Use LLM to determine exact duplicate percentage.
    
    Returns: {"is_duplicate": bool, "similarity_score": float, "reason": str}
    """
    _get_client()
    settings = get_settings()

    prompt = DUPLICATE_CHECK_PROMPT.format(
        new_job=json.dumps(new_job, indent=2),
        existing_job=json.dumps(existing_job, indent=2),
    )

    model = genai.GenerativeModel(settings.gemini_text_model)

    def _call():
        response = model.generate_content(
            prompt,
            generation_config=genai.GenerationConfig(
                response_mime_type="application/json",
                temperature=0.1,
            ),
        )
        return _parse_json_response(response.text)

    # Provide a fallback in case of errors so the application pipeline isn't blocked completely
    try:
        return _retry_with_backoff(_call)
    except Exception as e:
        print(f"Warning: LLM duplicate evaluation failed: {e}")
        return {
            "is_duplicate": False,
            "similarity_score": 0.0,
            "reason": "Failed to evaluate duplicate exactly."
        }


def embed_text(text: str) -> List[float]:
    """Generate text embedding using Gemini embedding model."""
    _get_client()
    settings = get_settings()

    def _call():
        result = genai.embed_content(
            model=f"models/{settings.gemini_embedding_model}",
            content=text,
            task_type="retrieval_document",
        )
        return result["embedding"]

    return _retry_with_backoff(_call)


def embed_texts(texts: List[str]) -> List[List[float]]:
    """Generate embeddings for multiple texts (batch)."""
    _get_client()
    settings = get_settings()

    def _call():
        result = genai.embed_content(
            model=f"models/{settings.gemini_embedding_model}",
            content=texts,
            task_type="retrieval_document",
        )
        return result["embedding"]

    return _retry_with_backoff(_call)
