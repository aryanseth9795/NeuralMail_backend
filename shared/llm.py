"""Shared Google Gemini LLM service — vision, text generation, and embeddings.

This module is used by both NeuralMailer and NeuralAgent microservices.
Service-specific prompt imports are passed in as parameters rather than imported
here, keeping this module decoupled from service-specific logic.

**Every public function takes the API key explicitly** (Task 1.3). The previous
implementation called `genai.configure(api_key=...)` from `google-generativeai`,
which mutates *process-global* SDK state: with per-user keys, user A's request
would set the global key and user B's already-in-flight request would then bill
its work to A's key. Under asyncio the two interleave at every `await`. That bug
is not fixable inside `google-generativeai` — the key is module-level by design —
so this module now uses `google-genai`, whose `genai.Client(api_key=...)` binds
the key to a single client object built fresh per call. There is no module-level
client and no global configuration step anywhere in this file.

Layering: this module is pure infrastructure. It may import `shared.config` and
`shared.rate_limiter` and nothing from `modules.*`. Resolving *which* key a
request should use is an application concern and lives in exactly one place
outside this file (`modules/auth/deps.py:get_gemini_api_key`), which is what lets
Task 1.5 swap the key source to the authenticated user without touching this
module.

Note on `google-generativeai`: it is deliberately still a dependency. ChromaDB's
`GoogleGenerativeAiEmbeddingFunction` (used by `shared/vectorstore.py`) imports
it internally. Nothing in *this* file uses it any more. Phase 1.4 removes it.
"""

import json
import re
import base64
import logging
from typing import List, Optional

from google import genai
from google.genai import types

from shared.config import get_shared_settings
from shared.rate_limiter import get_limiter

logger = logging.getLogger(__name__)


def _build_client(api_key: str) -> genai.Client:
    """Build a Gemini client bound to this one call's API key.

    Deliberately *not* cached and deliberately not module-level: the whole point
    of the migration is that the key travels with the client object rather than
    living in shared process state, so two concurrent requests with different
    keys can never see each other's.

    An empty key raises here rather than reaching the API, which would otherwise
    fail with an opaque 400 from the provider several frames later.
    """
    if not api_key:
        raise ValueError(
            "A Gemini API key is required. None was supplied to shared.llm — "
            "see modules/auth/deps.py:get_gemini_api_key for where it is resolved."
        )
    return genai.Client(api_key=api_key)


def _get_limiter_instance():
    """Get the rate limiter for the identity making this call.

    "global" is a placeholder bucket key: Task 1.5 puts the routers behind
    `get_current_user`, and at that point this becomes the calling user's id so
    each user gets their own token bucket instead of every user sharing one.
    The bucket key must stay a non-secret identifier — never the API key itself
    (see the note on `_limiters` in shared/rate_limiter.py).
    """
    settings = get_shared_settings()
    return get_limiter("global", settings.max_rpm)


def _response_text(response) -> str:
    """Pull the text off a GenerateContentResponse.

    `google-generativeai`'s `.text` raised when a response carried no usable
    text (safety block, empty candidate list). `google-genai`'s `.text` is a
    property that simply returns `None` in that case, which would otherwise
    surface downstream as an unrelated `AttributeError: 'NoneType' has no
    attribute 'strip'` inside the JSON parser. Restore the "raises on no text"
    behaviour with a message that says what actually happened.
    """
    text = response.text
    if text is None:
        raise RuntimeError(
            f"Gemini returned no text. finish/blocked details: {response.prompt_feedback!r}"
        )
    return text


def _embedding_vectors(response, expected: int) -> List[List[float]]:
    """Pull the vectors off an EmbedContentResponse, in request order.

    Both `EmbedContentResponse.embeddings` and `ContentEmbedding.values` are
    Optional in google-genai's own types, so the happy-path
    `response.embeddings[0].values` would degrade into a `TypeError:
    'NoneType' is not subscriptable` or a silent `None` in the returned vector
    list. `_response_text` guards the generate path for the same reason; this
    is its counterpart for the embed path. `expected` is the number of inputs
    sent, so a short or reordered batch is caught here rather than silently
    mis-aligning vectors against the texts they are supposed to describe.
    """
    embeddings = response.embeddings
    if not embeddings:
        raise RuntimeError("Gemini returned no embeddings.")
    if len(embeddings) != expected:
        raise RuntimeError(
            f"Gemini returned {len(embeddings)} embeddings for {expected} input(s)."
        )
    vectors = []
    for i, embedding in enumerate(embeddings):
        if embedding.values is None:
            raise RuntimeError(f"Gemini returned an embedding with no values at index {i}.")
        vectors.append(embedding.values)
    return vectors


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
        # Two independent salvage attempts, not an if/elif chain. They used to
        # be chained, which meant a stray '[' anywhere before the object — one
        # unmatched bracket in the model's prose, e.g.
        # 'Options [a, b and the result is {"role":"dev"}' — entered the array
        # branch, returned nothing, and skipped the object branch entirely,
        # discarding a perfectly good {...}.
        #
        # The array attempt can fail in two distinct ways and BOTH have to fall
        # through, which is why its json.loads is guarded rather than bare:
        #   - no closing ']' at all       -> `if end_idx != -1` is False
        #   - a ']' exists but the span isn't valid JSON, e.g.
        #     'Options [a, b] and the result is {"role":"dev"}'
        #                                   -> json.loads raises a NEW error
        # An unguarded json.loads here lets that second error escape this
        # `except` block untouched, skipping object salvage just as the old
        # if/elif did — and it is worse than the original `e`, because it points
        # at a character inside the array substring rather than at the response.
        # A model listing options in prose usually *does* close its bracket, so
        # this is the commoner shape of the two.
        #
        # The object attempt's json.loads is deliberately left unguarded: it is
        # the LAST attempt, so there is nothing left to fall through to, and its
        # error points inside the {...} span — the most specific diagnostic
        # available — rather than at char 0 of the whole response.
        #
        # Whichever marker comes first is still tried first, so inputs where
        # both salvages could succeed keep their existing winner. The original
        # error is re-raised whenever neither salvage had anything to try.
        start_idx = text.find('[')
        start_obj_idx = text.find('{')

        if start_idx != -1 and (start_obj_idx == -1 or start_idx < start_obj_idx):
            end_idx = text.rfind(']')
            if end_idx != -1:
                try:
                    return json.loads(text[start_idx:end_idx + 1])
                except json.JSONDecodeError:
                    pass  # fall through to object salvage
        if start_obj_idx != -1:
            end_idx = text.rfind('}')
            if end_idx != -1:
                return json.loads(text[start_obj_idx:end_idx + 1])
        raise e


async def segment_jobs(api_key: str, images_b64: List[str], segmentation_prompt: str) -> List[dict]:
    """Identify and segment individual job postings from multiple images/pages."""
    client = _build_client(api_key)
    limiter = _get_limiter_instance()
    settings = get_shared_settings()

    parts = [segmentation_prompt]
    for i, img_b64 in enumerate(images_b64):
        img_data = base64.b64decode(img_b64)
        parts.append(f"\n--- Page/Image {i} ---\n")
        parts.append(types.Part.from_bytes(data=img_data, mime_type="image/png"))

    async def _call():
        response = await client.aio.models.generate_content(
            model=settings.gemini_vision_model,
            contents=parts,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.1,
            ),
        )
        return _parse_json_response(_response_text(response))

    result = await limiter.call_with_rate_limit(_call)

    if isinstance(result, dict) and "jobs" in result:
        return result["jobs"]
    elif isinstance(result, list):
        return result
    return [result]


async def extract_job_unified(
    api_key: str, text: Optional[str], images_b64: List[str], extraction_prompt: str
) -> dict:
    """Extract structured job info from text and/or screenshots."""
    client = _build_client(api_key)
    limiter = _get_limiter_instance()
    settings = get_shared_settings()

    parts = [extraction_prompt]
    if text:
        parts.append(f"\nUser provided text/description:\n{text}\n")
    for img_b64 in images_b64:
        img_data = base64.b64decode(img_b64)
        parts.append(types.Part.from_bytes(data=img_data, mime_type="image/png"))

    async def _call():
        response = await client.aio.models.generate_content(
            model=settings.gemini_vision_model,
            contents=parts,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.1,
            ),
        )
        return _parse_json_response(_response_text(response))

    return await limiter.call_with_rate_limit(_call)


async def generate_text(api_key: str, prompt: str, temperature: float = 0.4) -> dict:
    """Generate structured JSON output from a text prompt."""
    client = _build_client(api_key)
    limiter = _get_limiter_instance()
    settings = get_shared_settings()

    async def _call():
        response = await client.aio.models.generate_content(
            model=settings.gemini_text_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=temperature,
            ),
        )
        return _parse_json_response(_response_text(response))

    return await limiter.call_with_rate_limit(_call)


async def generate_text_safe(
    api_key: str, prompt: str, temperature: float = 0.4, fallback: dict = None
) -> dict:
    """Generate JSON with a fallback on failure — never raises."""
    try:
        return await generate_text(api_key, prompt, temperature)
    except Exception as e:
        logger.warning(f"LLM generation failed: {e}")
        return fallback or {}


async def embed_text(api_key: str, text: str) -> List[float]:
    """Generate text embedding using Gemini embedding model."""
    client = _build_client(api_key)
    limiter = _get_limiter_instance()
    settings = get_shared_settings()

    async def _call():
        # `settings.gemini_embedding_model` carries a "models/" prefix.
        # google-genai normalizes model names itself (google/genai/_transformers.py
        # :t_model prepends "models/" only when absent), so both the prefixed and
        # bare forms work — verified against the live API. No normalization needed.
        #
        # task_type: google-generativeai lower-cased the string and mapped it to
        # an enum, so "retrieval_document" went over the wire as
        # RETRIEVAL_DOCUMENT. google-genai passes the string through untouched,
        # so the upper-case spelling here is what preserves the old request.
        result = await client.aio.models.embed_content(
            model=settings.gemini_embedding_model,
            contents=text,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
        )
        return _embedding_vectors(result, expected=1)[0]

    return await limiter.call_with_rate_limit(_call)


async def embed_texts(api_key: str, texts: List[str]) -> List[List[float]]:
    """Generate embeddings for multiple texts (batch)."""
    client = _build_client(api_key)
    limiter = _get_limiter_instance()
    settings = get_shared_settings()

    async def _call():
        # See embed_text() for the model-prefix and task_type notes.
        result = await client.aio.models.embed_content(
            model=settings.gemini_embedding_model,
            contents=texts,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
        )
        return _embedding_vectors(result, expected=len(texts))

    return await limiter.call_with_rate_limit(_call)
