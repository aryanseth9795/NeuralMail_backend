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
the key to a single client object.

`_build_client()` below *is* cached (`functools.lru_cache`, added in the Phase 1
final-review fix wave — constructing a real client costs ~473ms of blocking CPU,
almost entirely `ssl.create_default_context()` re-parsing the CA bundle from
disk) — there is a module-level cache of client objects, keyed exactly on the
API key. That is a different shape of state from the `genai.configure()` bug
above: this is many independent cache entries addressed by exact key match,
never one mutable "current key" slot two different callers can stomp on. See
`_build_client`'s own docstring for the full reasoning and the accepted
trade-off (a decrypted key now lives in memory for as long as its cache entry
does, not just for one call).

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

import asyncio
import json
import re
import base64
import logging
from functools import lru_cache
from typing import List, Optional

from google import genai
from google.genai import types

from shared.config import get_shared_settings
from shared.rate_limiter import get_limiter

logger = logging.getLogger(__name__)

# Bound on how many distinct API keys' clients stay resident at once. LRU:
# the least-recently-used key's client (and, transitively, the key string
# itself) is evicted once a 257th distinct key shows up in one process's
# lifetime. This does not bound *how long* a given key can stay cached — an
# actively-used key can live in this cache indefinitely — see the caching
# rationale on _build_client below for why that's an accepted trade-off here.
_CLIENT_CACHE_SIZE = 256


@lru_cache(maxsize=_CLIENT_CACHE_SIZE)
def _build_client(api_key: str) -> genai.Client:
    """Build (or, on a cache hit, reuse) a Gemini client bound to this one
    call's API key.

    Cached, keyed on the API key itself — deliberately, not carelessly.
    `genai.Client.__init__` costs ~473ms of blocking CPU (it builds two
    independent `ssl.SSLContext`s — one for httpx, one for websockets — each
    re-parsing the CA bundle off disk; that's ~99.6% of construction cost),
    and this function is called at every LLM entry point in this module,
    including batch call sites (e.g. reapply.py's 5-way concurrent redraft)
    that construct one client per call *for the same user's key*. Caching
    collapses that to one real construction per distinct key.

    Why keying on the secret itself is safe, not just convenient: the cache
    key *is* the API key, so `_build_client(key_a)` and `_build_client(key_b)`
    can never collide or return each other's client for `key_a != key_b` —
    a client is only ever handed back to a caller that already presented the
    exact key it was built from. This is a different shape of state from the
    bug this migration removed (`genai.configure()` mutating one process-wide
    "current key" that every concurrent caller shared regardless of which
    key it asked for) — this cache holds many independent entries, addressed
    by exact key match, never a single mutable slot two different callers
    can stomp on. Two concurrent calls with different keys still get two
    independent client objects; see tests/test_llm_client_isolation.py.

    The accepted trade-off: a decrypted API key now lives in process memory
    for as long as its cache entry survives (bounded by
    `_CLIENT_CACHE_SIZE` LRU eviction, or a process restart) rather than
    only for the duration of one call. That is a real increase in how long a
    revoked/rotated key's plaintext can linger in memory versus the
    uncached, build-fresh-every-call version. It was accepted here rather
    than falling back to `await asyncio.to_thread(_build_client, api_key)`
    (uncached, off-thread-but-still-473ms-every-call) because (a) the
    isolation property that matters — no cross-user reuse — holds by
    construction regardless of caching, and (b) the batch-redraft call
    pattern above means the uncached fallback still wastes ~473ms per extra
    call for a key already seen this process. Call sites still dispatch
    this through `asyncio.to_thread` (see e.g. generate_text below) so a
    *miss* — a never-before-seen key — still can't block the event loop.

    An empty key raises here rather than reaching the API, which would otherwise
    fail with an opaque 400 from the provider several frames later. (A raised
    call is never memoized by lru_cache, so this check re-runs on every
    empty-key call rather than being cached as a "valid" result.)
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
    # Dispatched through to_thread even though _build_client is cached: a
    # cache *hit* is a near-instant dict lookup, but a cache *miss* (a key
    # this process hasn't seen, or one evicted since) still pays the full
    # ~473ms genai.Client() construction cost — see _build_client's
    # docstring. Running that synchronously here would put exactly the same
    # blocking-CPU-on-the-event-loop problem back for every new key.
    client = await asyncio.to_thread(_build_client, api_key)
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
    # Dispatched through to_thread even though _build_client is cached: a
    # cache *hit* is a near-instant dict lookup, but a cache *miss* (a key
    # this process hasn't seen, or one evicted since) still pays the full
    # ~473ms genai.Client() construction cost — see _build_client's
    # docstring. Running that synchronously here would put exactly the same
    # blocking-CPU-on-the-event-loop problem back for every new key.
    client = await asyncio.to_thread(_build_client, api_key)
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
    # Dispatched through to_thread even though _build_client is cached: a
    # cache *hit* is a near-instant dict lookup, but a cache *miss* (a key
    # this process hasn't seen, or one evicted since) still pays the full
    # ~473ms genai.Client() construction cost — see _build_client's
    # docstring. Running that synchronously here would put exactly the same
    # blocking-CPU-on-the-event-loop problem back for every new key.
    client = await asyncio.to_thread(_build_client, api_key)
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
    # Dispatched through to_thread even though _build_client is cached: a
    # cache *hit* is a near-instant dict lookup, but a cache *miss* (a key
    # this process hasn't seen, or one evicted since) still pays the full
    # ~473ms genai.Client() construction cost — see _build_client's
    # docstring. Running that synchronously here would put exactly the same
    # blocking-CPU-on-the-event-loop problem back for every new key.
    client = await asyncio.to_thread(_build_client, api_key)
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
    # Dispatched through to_thread even though _build_client is cached: a
    # cache *hit* is a near-instant dict lookup, but a cache *miss* (a key
    # this process hasn't seen, or one evicted since) still pays the full
    # ~473ms genai.Client() construction cost — see _build_client's
    # docstring. Running that synchronously here would put exactly the same
    # blocking-CPU-on-the-event-loop problem back for every new key.
    client = await asyncio.to_thread(_build_client, api_key)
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
