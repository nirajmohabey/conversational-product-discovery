"""Seen products never use up recommendation slots."""
import pytest
from sqlalchemy import event

from backend.api.schemas import InteractionRequest
from backend.database.database import get_db_context, get_engine, init_db
from backend.database.models import Product, User, UserInteraction
from backend.services import training_events
from backend.services.advanced_recommendation_engine import AdvancedRecommendationEngine

MODELS = (UserInteraction, Product, User)
METHODS = (
    "collaborative_filtering_item_based",
    "collaborative_filtering_user_based",
    "matrix_factorization_recommendations",
)


@pytest.fixture
def catalog():
    init_db()

    def clear():
        with get_db_context() as db:
            for model in MODELS:
                db.query(model).delete()

    def build(events, products=6):
        with get_db_context() as db:
            for user in {user for user, _, _ in events}:
                db.add(User(id=user, username=user, email=user + "@example.invalid"))
            for i in range(products):
                db.add(Product(id=f"p{i}", title=f"Product {i}", price=10, rating=4, category="Books"))
        for user, product, kind in events:
            training_events.record_interaction(
                InteractionRequest(user_id=user, product_id=product, interaction_type=kind)
            )
        engine = AdvancedRecommendationEngine()
        engine.prepare_snapshot()
        return engine

    clear()
    yield build
    clear()


def ids(rows):
    return [row["id"] for row in rows]


@pytest.mark.parametrize("method", METHODS)
def test_all_but_one_seen_returns_only_the_unseen_product(catalog, method):
    seen = [("ada", f"p{i}", "view") for i in range(5)]
    engine = catalog(seen + [("bob", f"p{i}", "view") for i in range(6)])
    for limit in (1, 4, 10):
        assert ids(getattr(engine, method)("ada", limit)) == ["p5"]
    assert ids(engine.content_based_filtering("ada")) == ["p5"]
    assert ids(engine.hybrid_recommendations("ada")) == ["p5"]


@pytest.mark.parametrize("method", METHODS)
def test_everything_seen_returns_an_empty_list(catalog, method):
    engine = catalog([(user, f"p{i}", "view") for user in ("ada", "bob") for i in range(6)])
    assert getattr(engine, method)("bob", 5) == []
    assert engine.hybrid_recommendations("bob") == []


def test_scores_reflect_the_evidence_and_order(catalog):
    engine = catalog([
        ("ada", "p0", "view"),
        ("bob", "p0", "view"), ("bob", "p1", "purchase"), ("bob", "p2", "view"),
        ("cat", "p3", "view"), ("cat", "p4", "view"),
    ])
    rows = engine.collaborative_filtering_user_based("ada", 10)
    # Cat shares nothing with Ada, so p3 and p4 have no evidence.
    assert ids(rows) == ["p1", "p2"]
    assert [row["score"] for row in rows] == pytest.approx([1.0, 0.2])
    hybrid = engine.hybrid_recommendations("ada", 10)
    assert ids(hybrid)[0] == "p1" and "p0" not in ids(hybrid)


@pytest.mark.parametrize("method", METHODS + ("hybrid_recommendations",))
def test_query_count_does_not_grow_with_results(catalog, method):
    engine = catalog([("ada", "p0", "view")] + [("bob", f"p{i}", "view") for i in range(30)], products=30)
    queries = []

    def count(conn, cursor, statement, *args):
        queries.append(statement)

    event.listen(get_engine(), "before_cursor_execute", count)
    try:
        def cost(limit):
            queries.clear()
            assert len(getattr(engine, method)("ada", limit)) == limit
            return len(queries)

        assert cost(2) == cost(20)
    finally:
        event.remove(get_engine(), "before_cursor_execute", count)
