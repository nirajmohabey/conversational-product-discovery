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




def test_anonymous_chat_is_local_and_ephemeral(client):
    from backend.database.database import get_db_context
    from backend.database.models import Product, User, Conversation

    greeting = client.post("/api/conversation", json={"message": "Hello"})
    assert greeting.status_code == 200
    assert not greeting.json()["products"]
    result = client.post("/api/conversation", json={"message": "Find a laptop", "user_id": "demo"})
    assert result.status_code == 200
    rows = result.json()["products"]
    assert 1 <= len(rows) <= 5
    assert all(row["generated"] for row in rows)
    with get_db_context() as db:
        for model in (Product, User, Conversation):
            assert db.query(model).count() == 0


def test_conversation_limits():
    from fastapi import HTTPException
    from backend.api.main import ConversationBudget

    budget = ConversationBudget()
    budget.admit("first")
    budget.admit("second")
    with pytest.raises(HTTPException) as error:
        budget.admit("third")
    assert error.value.status_code == 429
    budget.active = 0
    budget.calls *= 12
    with pytest.raises(HTTPException):
        budget.admit("first")
    budget.calls *= 3
    with pytest.raises(HTTPException):
        budget.admit("fourth")


def test_interactions_have_no_public_writer(client):
    from backend.database.database import get_db_context
    from backend.database.models import UserInteraction

    result = client.post("/api/interactions", json={"user_id": "demo", "product_id": "sample", "interaction_type": "view"})
    assert result.status_code == 403
    with get_db_context() as db:
        assert db.query(UserInteraction).count() == 0


def test_only_valid_operator_events_train_the_snapshot(client, monkeypatch):
    from sqlalchemy import text
    from scipy.sparse import issparse
    from backend.api.schemas import InteractionRequest
    from backend.database.database import get_db_context
    from backend.database.models import Product, User, UserInteraction
    from backend.services import training_events
    from backend.services.advanced_recommendation_engine import AdvancedRecommendationEngine

    def record(user="customer", product="p1", kind="view"):
        event = InteractionRequest(user_id=user, product_id=product, interaction_type=kind)
        training_events.record_interaction(event)

    with get_db_context() as db:
        assert db.scalar(text("PRAGMA foreign_keys")) == 1
        db.add_all([User(id=name, username=name, email=name+"@example.invalid")
                    for name in ("customer", "neighbor", "legacy")])
        db.add_all([Product(id=key, title="Laptop "+key, price=10, rating=4, category="Computers")
                    for key in ("p1", "p2", "p3")])
        db.flush()
        db.add(UserInteraction(user_id="legacy", product_id="p3", interaction_type="click", source="operator"))
    for bad in [{"kind": "other"}, {"user": "unknown"}, {"product": "missing"}]:
        with pytest.raises(ValueError):
            record(**bad)
    record()
    record()
    record("neighbor")
    record("neighbor", "p2")
    with get_db_context() as db:
        assert training_events.operator_events(db).count() == 3
    monkeypatch.setattr(training_events, "MAX_PER_USER", 1)
    with pytest.raises(ValueError):
        record(kind="purchase")

    engine = AdvancedRecommendationEngine()
    engine.prepare_snapshot()
    assert issparse(engine.user_item_matrix) and engine.user_item_matrix.shape == (2, 2)
    assert issparse(engine.item_similarity_matrix) and issparse(engine.user_similarity_matrix)
    assert "legacy" not in engine.user_list and "p3" not in engine.item_list
    for recommend in [engine.collaborative_filtering_item_based, engine.collaborative_filtering_user_based,
                      engine.matrix_factorization_recommendations]:
        assert recommend("customer", 1)[0]["id"] == "p2"
    assert engine.content_based_filtering("legacy")[0]["recommendation_type"] == "popular"
    assert engine.hybrid_recommendations("customer")
    response = client.post("/api/conversation", json={"message": "Find a laptop"})
    assert response.status_code == 200
    assert response.json()["products"] and not response.json()["products"][0]["generated"]
