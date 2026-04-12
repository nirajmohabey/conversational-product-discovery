"""API tests using FastAPI TestClient (no manual port binding)."""
import pytest
from fastapi.testclient import TestClient

from backend.api.main import app
from backend.database.database import init_db


@pytest.fixture(scope="module")
def client():
    init_db()
    with TestClient(app) as c:
        yield c


def test_health(client: TestClient):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json().get("status") == "ok"


def test_root(client: TestClient):
    r = client.get("/")
    assert r.status_code == 200
    assert "service" in r.json()


def test_search_empty_catalog(client: TestClient):
    r = client.post("/api/search", json={"query": "laptop", "limit": 5})
    assert r.status_code == 200
    body = r.json()
    assert body["total_results"] == 0
    assert body["products"] == []


def test_metrics_evaluation(client: TestClient):
    r = client.get("/api/metrics/evaluation")
    assert r.status_code == 200
    data = r.json()
    assert "embedding_stats" in data
    assert "recommendation_overlap" in data
    assert "ranking_sanity" in data


