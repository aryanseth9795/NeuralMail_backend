"""Shared Google Gemini LLM service — vision, text generation, and embeddings.

This module is used by both NeuralMailer and NeuralAgent microservices.
Service-specific prompt imports are passed in as parameters rather than imported
here, keeping this module decoupled from service-specific logic.
"""

import json
import re
import time
import base64
import logging
from typing import List, Optional

import google.generativeai as genai

from shared.config import get_shared_settings
from shared.rate_limiter import get_limiter

logger = logging.getLogger(__name__)


def _get_client():
    """Configure and return Gemini client."""
    settings = get_shared_settings()
    genai.configure(api_key=settings.gemini_api_key)
    return genai

def _get_limiter_instance():
    """Get initialized rate limiter."""
    settings = get_shared_settings()
    # "global" is a placeholder key until Phase 1.3 introduces per-user API
    # keys/quotas, at which point this becomes the user's id.
    return get_limiter("global", settings.max_rpm)


def _parse_json_response(text: str) -> dict:
    """Parse JSON from LLM response, handling markdown code fences."""
    text = text.strip()

    code_block_match = re.search(r'```(?:json)?(.*?)```', text, re.DOTALL)
    if code_block_match:
        text = code_block_match.group(1).strip()
    else:
        if text.startswith("```json"):
            text = text[7:]
        elif text.startswith("```"):
            text = text[3:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()

    logger.debug(f"RAW LLM JSON OUTPUT:\n{text}\n")
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        start_idx = text.find('[')
        start_obj_idx = text.find('{')
        if start_idx != -1 and (start_obj_idx == -1 or start_idx < start_obj_idx):
            end_idx = text.rfind(']')
            if end_idx != -1:
                return json.loads(text[start_idx:end_idx + 1])
        elif start_obj_idx != -1:
            end_idx = text.rfind('}')
            if end_idx != -1:
                return json.loads(text[start_obj_idx:end_idx + 1])
        raise e


async def segment_jobs(images_b64: List[str], segmentation_prompt: str) -> List[dict]:
    """Identify and segment individual job postings from multiple images/pages."""
    _get_client()
    limiter = _get_limiter_instance()
    settings = get_shared_settings()

    parts = [segmentation_prompt]
    for i, img_b64 in enumerate(images_b64):
        img_data = base64.b64decode(img_b64)
        parts.append(f"\n--- Page/Image {i} ---\n")
        parts.append({"mime_type": "image/png", "data": img_data})

    model = genai.GenerativeModel(settings.gemini_vision_model)

    async def _call():
        # Call generate_content asynchronously
        response = await model.generate_content_async(
            parts,
            generation_config=genai.GenerationConfig(
                response_mime_type="application/json",
                temperature=0.1,
            ),
        )
        return _parse_json_response(response.text)

    result = await limiter.call_with_rate_limit(_call)

    if isinstance(result, dict) and "jobs" in result:
        return result["jobs"]
    elif isinstance(result, list):
        return result
    return [result]


async def extract_job_unified(text: Optional[str], images_b64: List[str], extraction_prompt: str) -> dict:
    """Extract structured job info from text and/or screenshots."""
    _get_client()
    limiter = _get_limiter_instance()
    settings = get_shared_settings()

    parts = [extraction_prompt]
    if text:
        parts.append(f"\nUser provided text/description:\n{text}\n")
    for img_b64 in images_b64:
        img_data = base64.b64decode(img_b64)
        parts.append({"mime_type": "image/png", "data": img_data})

    model = genai.GenerativeModel(settings.gemini_vision_model)

    async def _call():
        response = await model.generate_content_async(
            parts,
            generation_config=genai.GenerationConfig(
                response_mime_type="application/json",
                temperature=0.1,
            ),
        )
        return _parse_json_response(response.text)

    return await limiter.call_with_rate_limit(_call)


async def generate_text(prompt: str, temperature: float = 0.4) -> dict:
    """Generate structured JSON output from a text prompt."""
    _get_client()
    limiter = _get_limiter_instance()
    settings = get_shared_settings()
    model = genai.GenerativeModel(settings.gemini_text_model)

    async def _call():
        response = await model.generate_content_async(
            prompt,
            generation_config=genai.GenerationConfig(
                response_mime_type="application/json",
                temperature=temperature,
            ),
        )
        return _parse_json_response(response.text)

    return await limiter.call_with_rate_limit(_call)


async def generate_text_safe(prompt: str, temperature: float = 0.4, fallback: dict = None) -> dict:
    """Generate JSON with a fallback on failure — never raises."""
    try:
        return await generate_text(prompt, temperature)
    except Exception as e:
        logger.warning(f"LLM generation failed: {e}")
        return fallback or {}


async def embed_text(text: str) -> List[float]:
    """Generate text embedding using Gemini embedding model."""
    _get_client()
    limiter = _get_limiter_instance()
    settings = get_shared_settings()

    async def _call():
        result = await genai.embed_content_async(
            model=settings.gemini_embedding_model,
            content=text,
            task_type="retrieval_document",
        )
        return result["embedding"]

    return await limiter.call_with_rate_limit(_call)


async def embed_texts(texts: List[str]) -> List[List[float]]:
    """Generate embeddings for multiple texts (batch)."""
    _get_client()
    limiter = _get_limiter_instance()
    settings = get_shared_settings()

    async def _call():
        result = await genai.embed_content_async(
            model=settings.gemini_embedding_model,
            content=texts,
            task_type="retrieval_document",
        )
        return result["embedding"]

    return await limiter.call_with_rate_limit(_call)
