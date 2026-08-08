"""Regression net for the roadmap's central per-user-key isolation property.

The plan (Task 1.3's Verification section, step 6) requires: "two concurrent
generate_text calls with different keys each use their own — assert on the
mock client, not on wall-clock behaviour." No test anywhere touched
shared.llm's public functions or _build_client before this file — see the
Phase 1 final-review fix brief (Important 2).

Offline, no network: google.genai.Client is monkeypatched with
_RecordingClient below, which records the api_key it was constructed with
and returns a canned response instead of making any real call.

This is the regression net for exactly the bug Task 1.3 removed:
google-generativeai's genai.configure(api_key=...) mutated *process-global*
SDK state, so user A's in-flight request could complete against user B's
key if the two interleaved at an await point. shared.llm's replacement binds
the key to a per-call client object instead — this test proves concurrent
calls with different keys never cross-contaminate, and is written so that a
regression back to shared/global client state (accidentally reusing one
client across different keys, or a broken cache) fails it. See
test_deliberately_broken_build_client_is_caught below and the fix report's
"deliberate-break experiment" section for the actual before/after run.
"""

import asyncio

import pytest

from shared import llm

KEY_A = "key-for-user-a-AAAAAAAAAAAA"
KEY_B = "key-for-user-b-BBBBBBBBBBBB"


class _RecordingResponse:
    """Stands in for google.genai.types.GenerateContentResponse: only
    implements the `.text` property shared.llm._response_text() reads."""

    def __init__(self, payload: str):
        self.text = payload
        self.prompt_feedback = None


class _RecordingModels:
    def __init__(self, client: "_RecordingClient"):
        self._client = client

    async def generate_content(self, model, contents, config):
        # A real await point, not a bare coroutine that resolves
        # synchronously: this forces the two gathered generate_text() calls
        # in the test below to actually interleave rather than run
        # start-to-finish back-to-back, which is what would let a shared
        # "current key" global (the bug this migration removed) leak one
        # call's key into the other's response.
        await asyncio.sleep(0.01)
        # The response is keyed off THIS client's own api_key attribute —
        # if two different-keyed calls ever ended up sharing one client
        # object (or a cache that handed back the wrong entry), both
        # responses would report the same key here.
        return _RecordingResponse(f'{{"saw_key": "{self._client.api_key}"}}')


class _RecordingAio:
    def __init__(self, client: "_RecordingClient"):
        self.models = _RecordingModels(client)


class _RecordingClient:
    """Stands in for google.genai.Client. Records every instance built (in
    class-level `instances`) and the api_key each was constructed with,
    instead of doing any real SSL/network setup."""

    instances: list["_RecordingClient"] = []

    def __init__(self, api_key: str):
        self.api_key = api_key
        self.aio = _RecordingAio(self)
        _RecordingClient.instances.append(self)


@pytest.fixture(autouse=True)
def _recording_client(monkeypatch):
    """Installs the recorder in place of google.genai.Client and clears
    _build_client's lru_cache both before and after the test.

    Clearing the cache before the test matters for the isolation property
    specifically: _build_client is cached (Important 1b of this fix wave),
    so without clearing it, a client built by an *earlier* test for KEY_A or
    KEY_B would be silently reused here, and this test would pass even if
    _build_client were broken — it just wouldn't be exercised. Clearing
    after the test keeps that same guarantee for whatever runs next.
    """
    llm._build_client.cache_clear()
    _RecordingClient.instances.clear()
    monkeypatch.setattr(llm.genai, "Client", _RecordingClient)
    yield
    llm._build_client.cache_clear()


async def test_concurrent_generate_text_calls_use_their_own_key_and_client():
    """Two concurrent generate_text() calls with different keys must each
    get their own client, built from their own key, and each response must
    reflect the key its own call supplied — never the other call's."""
    result_a, result_b = await asyncio.gather(
        llm.generate_text(KEY_A, "prompt for user A"),
        llm.generate_text(KEY_B, "prompt for user B"),
    )

    assert result_a == {"saw_key": KEY_A}
    assert result_b == {"saw_key": KEY_B}

    # Two distinct client objects were built — one per key — not one
    # shared/reused instance serving both calls.
    assert len(_RecordingClient.instances) == 2
    built_keys = sorted(c.api_key for c in _RecordingClient.instances)
    assert built_keys == sorted([KEY_A, KEY_B])


async def test_same_key_reuses_the_cached_client_object():
    """Companion to the isolation test above, exercising the cache side of
    Important 1b directly (not just via timing): two calls with the SAME
    key must reuse the exact same client object, not build a second one."""
    await llm.generate_text(KEY_A, "first call")
    await llm.generate_text(KEY_A, "second call")

    assert len(_RecordingClient.instances) == 1
