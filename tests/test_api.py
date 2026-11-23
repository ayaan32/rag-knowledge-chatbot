import pytest
from fastapi.testclient import TestClient

from ragbot import api


@pytest.fixture
def client(service):
    api.app.dependency_overrides[api.get_service] = lambda: service
    yield TestClient(api.app)
    api.app.dependency_overrides.clear()


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["chunks"] > 0


def test_chat(client):
    r = client.post("/chat", json={"question": "How many days of annual leave do full-time employees get?"})
    assert r.status_code == 200
    body = r.json()
    assert "twenty-five" in body["answer"].lower()
    assert body["citations"][0]["source"] == "leave_policy.md"


def test_chat_validation(client):
    assert client.post("/chat", json={"question": ""}).status_code == 422


def test_search(client):
    body = client.post("/search", json={"query": "hotel cap London", "k": 3}).json()
    assert body["results"][0]["source"] == "travel_expense.md"
    assert body["latency_ms"] < 2000


def test_ingest_missing_path(client):
    assert client.post("/ingest", json={"path": "/does/not/exist"}).status_code == 404
