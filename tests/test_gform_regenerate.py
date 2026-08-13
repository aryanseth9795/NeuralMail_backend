"""Coverage for POST /api/gform/regenerate-answer.

Same harness as tests/test_gform_isolation.py: real routes, real auth
dependencies, fake Mongo. The LLM and the vector store are stubbed — this
file is about the route's contract and its two gates, not about generation
quality.
"""

import asyncio

import pytest
from fastapi.testclient import TestClient

import main
from modules.auth import service
from modules.auth import store as auth_store
from modules.gform.routers import fill_form as fill_form_router
from tests.fake_mongo import install_fake_db

URL = "/api/gform/regenerate-answer"

PAYLOAD = {
    "question": {
        "index": 2,
        "question": "Why do you want this role?",
        "type": "long_text",
        "options": [],
    },
    "company": "Acme",
    "role": "Backend Engineer",
}


@pytest.fixture
def db(monkeypatch):
    return install_fake_db(monkeypatch, auth_store)


@pytest.fixture
def client(db):
    return TestClient(main.app)


def _make_user(email: str):
    user = asyncio.run(auth_store.create_user(email, b"$2b$12$not-a-real-hash"))
    user_id = str(user["_id"])
    return user_id, {"Authorization": f"Bearer {service.create_access_token(user_id)}"}


def test_requires_a_token(client):
    anonymous = client.post(URL, json=PAYLOAD)
    garbage = client.post(URL, json=PAYLOAD, headers={"Authorization": "Bearer nope"})

    assert anonymous.status_code == 401, f"POST {URL} is reachable without a token"
    assert garbage.status_code == 401


def test_un_onboarded_account_is_refused(client):
    _, headers = _make_user("fresh@example.com")

    response = client.post(URL, json=PAYLOAD, headers=headers)

    assert response.status_code == 403
    assert response.json()["detail"]["code"] == "onboarding_incomplete"


def test_returns_one_answer_for_the_given_index(client, monkeypatch):
    user_id, headers = _make_user("ready@example.com")

    # Wave the onboarding gate through — this test is about the handler body.
    monkeypatch.setitem(
        main.app.dependency_overrides,
        fill_form_router.require_onboarded,
        lambda: {"_id": "stub"},
    )
    monkeypatch.setattr(fill_form_router, "get_gemini_api_key", lambda: "test-key")

    # Capture the kwargs passed to query_profile to verify user_id is passed correctly
    captured_query_kwargs = {}

    def fake_query_profile(*a, **k):
        captured_query_kwargs.update(k)
        return ["Profile chunk."]

    monkeypatch.setattr(
        fill_form_router.vectorstore, "query_profile", fake_query_profile
    )

    # Capture the kwargs passed to generate_batch_field_answers
    captured_batch_kwargs = {}

    async def fake_batch(api_key, **kwargs):
        captured_batch_kwargs.update(kwargs)
        return [{"index": 2, "answer": "Because I like building things."}]

    monkeypatch.setattr(fill_form_router.agent_parser, "generate_batch_field_answers", fake_batch)

    response = client.post(URL, json=PAYLOAD, headers=headers)

    assert response.status_code == 200
    assert response.json() == {"index": 2, "answer": "Because I like building things."}

    # F1: Verify user_id is passed to query_profile (prevents cross-tenant leak)
    assert captured_query_kwargs.get("user_id") == user_id
    # F1: Verify batch function receives exactly one question with correct company/role
    assert len(captured_batch_kwargs.get("questions", [])) == 1
    assert captured_batch_kwargs.get("company") == "Acme"
    assert captured_batch_kwargs.get("role") == "Backend Engineer"


def test_raises_502_when_batch_is_empty(client, monkeypatch):
    _, headers = _make_user("ready@example.com")

    # Wave the onboarding gate through
    monkeypatch.setitem(
        main.app.dependency_overrides,
        fill_form_router.require_onboarded,
        lambda: {"_id": "stub"},
    )
    monkeypatch.setattr(fill_form_router, "get_gemini_api_key", lambda: "test-key")
    monkeypatch.setattr(
        fill_form_router.vectorstore, "query_profile", lambda *a, **k: ["Profile chunk."]
    )

    async def fake_batch_empty(api_key, **kwargs):
        return []

    monkeypatch.setattr(fill_form_router.agent_parser, "generate_batch_field_answers", fake_batch_empty)

    response = client.post(URL, json=PAYLOAD, headers=headers)

    assert response.status_code == 502
    assert "The model didn't return an answer" in response.json()["detail"]


def test_raises_502_when_index_does_not_match(client, monkeypatch):
    _, headers = _make_user("ready@example.com")

    # Wave the onboarding gate through
    monkeypatch.setitem(
        main.app.dependency_overrides,
        fill_form_router.require_onboarded,
        lambda: {"_id": "stub"},
    )
    monkeypatch.setattr(fill_form_router, "get_gemini_api_key", lambda: "test-key")
    monkeypatch.setattr(
        fill_form_router.vectorstore, "query_profile", lambda *a, **k: ["Profile chunk."]
    )

    async def fake_batch_wrong_index(api_key, **kwargs):
        # Return an answer but for a different question index
        return [{"index": 99, "answer": "Some answer for wrong index."}]

    monkeypatch.setattr(fill_form_router.agent_parser, "generate_batch_field_answers", fake_batch_wrong_index)

    response = client.post(URL, json=PAYLOAD, headers=headers)

    assert response.status_code == 502
    assert "The model didn't return an answer" in response.json()["detail"]
