import pytest
import asyncio
import time
import uuid

from google.genai.errors import ClientError, ServerError

from shared.rate_limiter import GeminiRateLimiter, get_limiter, _is_quota_error

@pytest.mark.asyncio
async def test_rate_limiter_acquires_tokens():
    # Allow 5 requests per minute
    limiter = GeminiRateLimiter(max_rpm=5)
    
    start = time.time()
    
    # Should acquire 5 tokens immediately
    for _ in range(5):
        await limiter.acquire()
        
    duration = time.time() - start
    assert duration < 1.0, "First 5 tokens should be acquired immediately without waiting"

@pytest.mark.asyncio
async def test_call_with_rate_limit_success():
    limiter = GeminiRateLimiter(max_rpm=10)
    
    async def mock_llm_call():
        return {"response": "success"}
        
    result = await limiter.call_with_rate_limit(mock_llm_call)
    assert result == {"response": "success"}

@pytest.mark.asyncio
async def test_call_with_rate_limit_retries_on_error():
    limiter = GeminiRateLimiter(max_rpm=10)
    
    attempts = 0
    async def mock_failing_llm_call():
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise Exception("Temporary failure")
        return {"response": "success after retry"}
        
    # Use small delay for test
    result = await limiter.call_with_rate_limit(mock_failing_llm_call, max_retries=3, base_delay=0.1)
    
    assert attempts == 3
    assert result == {"response": "success after retry"}


# ---------------------------------------------------------------------------
# Quota (429) discrimination — Task 1.3
#
# These pin the one behaviour the google-genai migration could have silently
# regressed. The old SDK raised google.api_core's ResourceExhausted on quota
# exhaustion and this module caught exactly that type; google-genai never
# raises it, and signals 429 as google.genai.errors.ClientError with .code ==
# 429 instead. Without _is_quota_error every 429 would fall into the generic
# branch and the caller would get a raw SDK error instead of the friendly
# "temporarily busy" message.
#
# Phase 1.4 removes google-generativeai, which is exactly the kind of change
# that disturbs this invariant — hence pinning it here rather than relying on
# a live 429 to notice. No network is involved: ClientError constructs offline
# from a status code and a response body.
# ---------------------------------------------------------------------------


def _client_error(code: int, status: str, message: str) -> ClientError:
    """Build a google-genai error exactly as the SDK does, without a request."""
    return ClientError(code, {"error": {"code": code, "status": status, "message": message}})


def test_is_quota_error_true_for_genai_429():
    assert _is_quota_error(_client_error(429, "RESOURCE_EXHAUSTED", "quota exceeded")) is True


@pytest.mark.parametrize(
    "exc",
    [
        pytest.param(_client_error(400, "INVALID_ARGUMENT", "bad request"), id="client_error_400"),
        pytest.param(_client_error(403, "PERMISSION_DENIED", "bad key"), id="client_error_403"),
        pytest.param(
            ServerError(503, {"error": {"code": 503, "status": "UNAVAILABLE", "message": "down"}}),
            id="server_error_503",
        ),
        pytest.param(Exception("something else"), id="plain_exception"),
    ],
)
def test_is_quota_error_false_for_everything_else(exc):
    """Only a 429 counts. A 400/403 is a bad request or a bad key — retrying it
    is pointless and calling it "temporarily busy" would be a lie."""
    assert _is_quota_error(exc) is False


@pytest.mark.asyncio
async def test_429_exhausts_retries_then_raises_friendly_runtime_error():
    """A persistent 429 is retried, then converted to the user-facing message
    rather than leaking the SDK's own exception."""
    limiter = GeminiRateLimiter(max_rpm=100)
    attempts = 0

    async def always_429():
        nonlocal attempts
        attempts += 1
        raise _client_error(429, "RESOURCE_EXHAUSTED", "quota exceeded")

    with pytest.raises(RuntimeError) as exc_info:
        await limiter.call_with_rate_limit(always_429, max_retries=3, base_delay=0.01)

    assert attempts == 3
    assert "temporarily busy" in str(exc_info.value)
    # The original SDK error is preserved as __cause__ (raise ... from e), so
    # the real reason is still available to logs/debuggers.
    assert isinstance(exc_info.value.__cause__, ClientError)


@pytest.mark.asyncio
async def test_429_that_recovers_returns_normally():
    """A transient 429 is retried and the eventual success is returned — the
    friendly RuntimeError is only for the exhausted case."""
    limiter = GeminiRateLimiter(max_rpm=100)
    attempts = 0

    async def flaky():
        nonlocal attempts
        attempts += 1
        if attempts < 2:
            raise _client_error(429, "RESOURCE_EXHAUSTED", "quota exceeded")
        return {"ok": True}

    result = await limiter.call_with_rate_limit(flaky, max_retries=3, base_delay=0.01)
    assert attempts == 2
    assert result == {"ok": True}


@pytest.mark.asyncio
async def test_non_429_client_error_is_reraised_not_converted():
    """A 400 must reach the caller as itself. Converting it to "temporarily
    busy" would tell the user to wait for a request that will never succeed."""
    limiter = GeminiRateLimiter(max_rpm=100)

    async def always_400():
        raise _client_error(400, "INVALID_ARGUMENT", "bad request")

    with pytest.raises(ClientError) as exc_info:
        await limiter.call_with_rate_limit(always_400, max_retries=2, base_delay=0.01)

    assert exc_info.value.code == 400


def test_get_limiter_registry_is_keyed_not_a_single_global():
    """get_limiter() must be addressable by key: different keys get their own
    independent limiter (with their own max_rpm), and the same key returns the
    same cached instance on subsequent calls.

    Uses uuid-unique keys so this test is independent of execution order and
    never pollutes the module-level registry for other tests.
    """
    key_a = f"test-key-a-{uuid.uuid4()}"
    key_b = f"test-key-b-{uuid.uuid4()}"

    limiter_a_first = get_limiter(key_a, 5)
    limiter_a_second = get_limiter(key_a, 999)  # same key: max_rpm here must be ignored
    limiter_b = get_limiter(key_b, 10)

    # Same key -> same cached instance (the token bucket is genuinely shared).
    assert limiter_a_first is limiter_a_second

    # Different keys -> different instances, not the one global singleton.
    assert limiter_a_first is not limiter_b

    # Each key's limiter keeps the max_rpm it was FIRST created with.
    assert limiter_a_first._max_rpm == 5
    assert limiter_b._max_rpm == 10
