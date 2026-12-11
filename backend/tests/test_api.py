"""API tests. No real LLM calls: the Groq wrapper is replaced with a fake."""

import pytest
from fastapi.testclient import TestClient

from app.api import main
from app.llm.client import LLMConfigError, LLMResult


@pytest.fixture
def client():
    return TestClient(main.app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert isinstance(body["llm_key_set"], bool)


def test_llm_test_reachable(client, monkeypatch):
    seen = {}

    def fake_complete(prompt, *, use_cache=True):
        seen.update(prompt=prompt, use_cache=use_cache)
        return LLMResult(text="pong", model="fake-model", cached=False, latency_ms=12.3)

    monkeypatch.setattr(main, "complete", fake_complete)
    r = client.get("/llm/test")
    assert r.status_code == 200
    assert r.json() == {"reachable": True, "model": "fake-model", "reply": "pong", "latency_ms": 12.3}
    assert seen == {"prompt": main.PING_PROMPT, "use_cache": False}  # must really call Groq


def test_llm_test_without_key_is_503(client, monkeypatch):
    def no_key(*args, **kwargs):
        raise LLMConfigError("GROQ_API_KEY is not set.")

    monkeypatch.setattr(main, "complete", no_key)
    r = client.get("/llm/test")
    assert r.status_code == 503
    assert "GROQ_API_KEY" in r.json()["detail"]


def test_llm_test_is_get_only(client):
    assert client.post("/llm/test").status_code == 405
