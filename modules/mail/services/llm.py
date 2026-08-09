"""NeuralMailer LLM service — wraps shared LLM with service-specific prompts.

Every function takes `api_key` as its first argument and passes it straight
through to `shared.llm` (Task 1.3). This module holds no key state of its own;
callers get the key from `modules.auth.deps.get_gemini_api_key()`.
"""

import json
from typing import List, Optional

from shared import llm as shared_llm
from modules.mail.services.identity import (
    CandidateIdentity,
    identity_block,
    signoff_block,
    writing_notes_block,
)
from modules.mail.utils.prompts import (
    JOB_SEGMENTATION_PROMPT,
    JOB_EXTRACTION_PROMPT,
    COVER_EMAIL_PROMPT,
    BATCH_REGENERATE_PROMPT,
    DUPLICATE_CHECK_PROMPT,
)


async def segment_jobs(api_key: str, images_b64: List[str]) -> List[dict]:
    """Identify and segment individual job postings from multiple images/pages."""
    return await shared_llm.segment_jobs(api_key, images_b64, JOB_SEGMENTATION_PROMPT)


async def extract_job_unified(api_key: str, text: Optional[str], images_b64: List[str]) -> dict:
    """Extract structured job info from text and/or screenshots."""
    return await shared_llm.extract_job_unified(api_key, text, images_b64, JOB_EXTRACTION_PROMPT)


async def generate_cover_email(
    api_key: str,
    job_info: dict,
    profile_context: str,
    identity: CandidateIdentity,
) -> dict:
    """Generate a personalized cover email. Returns {"subject": ..., "body": ...}

    `identity` is required, not defaulted (Task 1.5g). A default would be a
    silent path back to an unsigned — or worse, a model-invented — letter, and
    the whole point of this parameter is that the letter is written as the
    authenticated caller. It is resolved once per request from that user's
    settings and pinned, never re-read here; see
    modules/mail/services/identity.py.
    """
    prompt = COVER_EMAIL_PROMPT.format(
        candidate_name=identity.full_name,
        identity_block=identity_block(identity),
        signoff_block=signoff_block(identity),
        writing_notes_block=writing_notes_block(identity),
        company_name=job_info.get("company_name", ""),
        role=job_info.get("role", ""),
        description=job_info.get("description", ""),
        requirements=job_info.get("requirements", ""),
        profile_context=profile_context,
    )
    return await shared_llm.generate_text(api_key, prompt, temperature=0.4)


async def regenerate_batch(
    api_key: str,
    drafts_json: str,
    feedback: str,
    profile_context: str,
    identity: CandidateIdentity,
) -> list:
    """Regenerate a batch of drafts based on user feedback.

    Takes the identity for the same reason `generate_cover_email` does, though
    for a narrower one: this prompt never carried a hardcoded identity, so
    there is nothing here to leak. What it can do is write a body from
    scratch — a draft that errored in phase 1 is stored with a null
    `cover_email`, and the output shape this prompt demands has a body for
    every draft — and its output is sendable as-is via /apply/confirm. Without
    a name in scope that body gets an invented one.
    """
    prompt = BATCH_REGENERATE_PROMPT.format(
        candidate_name=identity.full_name,
        identity_block=identity_block(identity),
        signoff_block=signoff_block(identity),
        drafts_json=drafts_json,
        feedback=feedback,
        profile_context=profile_context,
    )
    result = await shared_llm.generate_text(api_key, prompt, temperature=0.4)
    if isinstance(result, list):
        return result
    elif isinstance(result, dict) and "drafts" in result:
        return result["drafts"]
    return [result]


async def evaluate_duplicate(api_key: str, new_job: dict, existing_job: dict) -> dict:
    """Use LLM to evaluate if two jobs are duplicates."""
    prompt = DUPLICATE_CHECK_PROMPT.format(
        new_job=json.dumps(new_job, indent=2),
        existing_job=json.dumps(existing_job, indent=2),
    )
    return await shared_llm.generate_text_safe(
        api_key,
        prompt,
        temperature=0.1,
        fallback={"is_duplicate": False, "similarity_score": 0.0, "reason": "Evaluation failed."},
    )
