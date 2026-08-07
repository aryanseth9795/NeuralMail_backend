import pytest
import asyncio
import time
import uuid
from shared.rate_limiter import GeminiRateLimiter, get_limiter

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
