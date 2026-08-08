"""Async Token-Bucket Rate Limiter for Gemini API."""

import asyncio
import time
from collections import deque
import logging
from google.genai.errors import APIError

logger = logging.getLogger(__name__)


def _is_quota_error(exc: BaseException) -> bool:
    """True for a 429 / quota-exhausted response from the Gemini SDK.

    `google-generativeai` surfaced quota exhaustion as google.api_core's
    ResourceExhausted, and this module used to catch exactly that.
    `google-genai` (Task 1.3) never raises it — it raises
    google.genai.errors.ClientError, a subclass of APIError, carrying the HTTP
    status in `.code`. Matching on ResourceExhausted alone after the migration
    would have silently dropped every 429 into the generic-error branch, so a
    real quota failure would surface as a raw SDK error instead of the friendly
    "temporarily busy" message.

    The old ResourceExhausted arm is deliberately gone rather than kept for the
    transition. It is unreachable: this limiter's only production consumer is
    shared/llm.py, which is entirely on google-genai, and google-genai does not
    depend on google-api-core at all (that package reaches this venv solely
    through google-generativeai). Keeping the arm would also have meant keeping
    `from google.api_core.exceptions import ResourceExhausted` at module scope —
    a hard import of a package that exists only because of the legacy SDK. When
    Phase 1.4 drops google-generativeai, that line would have become an
    ImportError taking down every LLM path and app boot, not merely the RAG path
    Phase 1.4 expects to touch.
    """
    return isinstance(exc, APIError) and getattr(exc, "code", None) == 429


class GeminiRateLimiter:
    """Token-bucket rate limiter enforcing MAX_RPM."""
    
    def __init__(self, max_rpm: int):
        self._max_rpm = max_rpm
        self._timestamps: deque = deque()
        self._lock = asyncio.Lock()

    async def acquire(self):
        """Wait until we have capacity within the RPM window."""
        async with self._lock:
            now = time.time()
            # Purge timestamps older than 60s
            while self._timestamps and now - self._timestamps[0] > 60:
                self._timestamps.popleft()
                
            if len(self._timestamps) >= self._max_rpm:
                # Need to wait until the oldest slot expires
                wait_time = 60 - (now - self._timestamps[0])
                if wait_time > 0:
                    logger.info(f"Rate limit reached ({self._max_rpm} RPM). Waiting {wait_time:.1f}s...")
                    await asyncio.sleep(wait_time)
                
                # After waiting, the oldest slot is definitely expired
                self._timestamps.popleft()
                
            self._timestamps.append(time.time())

    async def call_with_rate_limit(self, func, *args, max_retries: int = 3, base_delay: float = 4.0, **kwargs):
        """Execute func with rate-limiting and exponential backoff retry."""
        for attempt in range(max_retries):
            # Always acquire a token before generating content
            await self.acquire()

            try:
                # If func is async, await it. Otherwise run in executor to avoid blocking the loop
                if asyncio.iscoroutinefunction(func):
                    return await func(*args, **kwargs)
                else:
                    return await asyncio.to_thread(func, *args, **kwargs)

            except Exception as e:
                is_quota = _is_quota_error(e)  # 429 Quota Exceeded

                if attempt == max_retries - 1:
                    if is_quota:
                        logger.error(f"Gemini API rate limit exceeded after {max_retries} attempts.")
                        raise RuntimeError("AI service is temporarily busy. Please try again in ~30 seconds.") from e
                    logger.error(f"Gemini API call failed: {e}")
                    raise e

                delay = base_delay * (2 ** attempt)
                if is_quota:
                    logger.warning(f"ResourceExhausted (429). Retry {attempt + 1}/{max_retries} after {delay}s...")
                else:
                    logger.warning(f"API Error: {e}. Retry {attempt + 1}/{max_retries} after {delay}s...")
                await asyncio.sleep(delay)

# Registry of limiters, keyed by an arbitrary string identifier chosen by the
# caller (e.g. a user_id in Phase 1.3) so different callers get independent
# token buckets instead of sharing one process-wide global. The key must
# never be a secret (e.g. an API key) — it identifies a bucket, not a
# credential, and may end up in logs or process state.
_limiters: dict[str, GeminiRateLimiter] = {}

def get_limiter(key: str, max_rpm: int) -> GeminiRateLimiter:
    if key not in _limiters:
        _limiters[key] = GeminiRateLimiter(max_rpm)
    return _limiters[key]
