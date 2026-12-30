"""Chat limits: price, topic, small talk and ratings."""
import asyncio
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from backend.api.schemas import InteractionRequest
from backend.database.database import get_db_context, init_db
from backend.database.models import Product, User, UserInteraction
from backend.services import training_events
from backend.services.advanced_recommendation_engine import AdvancedRecommendationEngine, rating_factor
from backend.services.enhanced_conversational_ai import EnhancedConversationalAI
from backend.services.query_parsing import find_topics, price_limits, small_talk
from backend.services.semantic_search import get_semantic_search


@pytest.mark.parametrize("message, limits", [
    ("headphones under $50", {"price_max": 50}),
    ("laptop below $1,200", {"price_max": 1200}),
    ("budget of 1,500 for a laptop", {"price_max": 1500}),
    ("a laptop, max 2k", {"price_max": 2000}),
    ("shoes for $80 or less", {"price_max": 80}),
    ("perfume over $30", {"price_min": 30}),
    ("no more than $40", {"price_max": 40}),
    ("jackets over $50 but under $100", {"price_min": 50, "price_max": 100}),
    ("between 20 and 40 dollars", {"price_min": 20, "price_max": 40}),
    ("$20-$40 books", {"price_min": 20, "price_max": 40}),
    ("around $100", {"price_min": 80, "price_max": 120}),
    ("a $500 laptop", {"price_min": 400, "price_max": 600}),
    ("under 27 inch monitor", {}),
    ("laptop with more than 16 GB", {}),
    ("power bank under 10,000 mah", {}),
    ("find a laptop", {}),
])
def test_price_limits(message, limits):
    assert price_limits(message) == pytest.approx(limits)


@pytest.mark.parametrize("message, topics", [
    ("show me headphones", ["Audio"]),
    ("a lightweight laptop", ["Computer"]),
    ("running shoes", ["Sports", "Shoes"]),
    ("smartphones", ["Phone"]),
    ("a cookbook", ["Books"]),
    ("something nice", []),
])
def test_topics_match_whole_words(message, topics):
    assert find_topics(message) == topics


@pytest.mark.parametrize("message, intent", [
    ("Hello", "greeting"), ("Good morning!", "greeting"), ("hey, how are you?", "greeting"),
    ("thanks, that is great", "thanks"),
    ("hi, show me headphones", None), ("thanks, now a laptop", None), ("hello kitty backpack", None),
])
def test_small_talk_needs_nothing_else(message, intent):
    assert small_talk(message) == intent


def use_model(monkeypatch, get_embedding_service):
    # CI installs no embedding model, so replace the module that loads it.
    monkeypatch.setitem(sys.modules, "backend.services.embedding_service",
                        SimpleNamespace(get_embedding_service=get_embedding_service))


@pytest.fixture
def shop(monkeypatch):
    """A small catalog with word-count embeddings in place of the model."""
    init_db()
    words = ["headphones", "laptop", "perfume", "novel"]
    rows = [
        ("h1", "Premium Headphones", "Electronics", 300), ("h2", "Compact Headphones", "Electronics", 45),
        ("h3", "Durable Headphones", "Electronics", 20), ("l1", "Durable Laptop", "Electronics", 700),
        ("p1", "Premium Perfume", "Beauty", 30), ("b1", "Durable Novel", "Books", 15),
        ("h4", "Unpriced Headphones", "Electronics", None),
    ]

    def embed(text):
        return [float(word in text.lower()) for word in words] + [0.1]

    class Model:
        def encode(self, text):
            return np.array([embed(text)])

    def clear():
        with get_db_context() as db:
            for model in (UserInteraction, Product, User):
                db.query(model).delete()
        get_semantic_search().invalidate_cache()

    clear()
    with get_db_context() as db:
        for key, title, category, price in rows:
            db.add(Product(id=key, title=title, description="", category=category, price=price,
                           rating=4, embedding_vector=embed(title)))
    use_model(monkeypatch, lambda **_: Model())
    yield lambda message: asyncio.run(EnhancedConversationalAI().process_message_enhanced("u", "c", message))
    clear()


def test_chat_respects_the_price_limit(shop):
    result = shop("headphones under $50")
    assert {row["id"] for row in result["products"]} == {"h2", "h3"}
    assert all(row["price"] <= 50 for row in result["products"])


def test_keyword_search_respects_the_price_limit(shop, monkeypatch):
    def offline(**_):
        raise OSError("model not cached")

    use_model(monkeypatch, offline)
    result = shop("show me headphones under $50")
    assert {row["id"] for row in result["products"]} == {"h2", "h3"}


def test_nothing_in_budget_says_so(shop):
    result = shop("headphones under $5")
    assert result["products"] == [] and "at that price" in result["response"]


@pytest.mark.parametrize("message, first", [
    ("show me headphones", "h"), ("hi, show me headphones", "h"), ("perfume", "p1"), ("a novel", "b1"),
])
def test_topic_reaches_semantic_search(shop, message, first):
    categories = {"h": {"Electronics"}, "p1": {"Beauty"}, "b1": {"Books"}}[first]
    products = shop(message)["products"]
    assert products[0]["id"].startswith(first)
    assert {row["category"] for row in products} == categories


def test_unknown_category_names_do_not_hide_the_catalog(shop):
    with get_db_context() as db:
        db.query(Product).update({"category": "Misc"})
    get_semantic_search().invalidate_cache()
    assert shop("show me headphones")["products"][0]["title"].endswith("Headphones")


def test_low_rating_lowers_interest(shop):
    assert rating_factor(1) < rating_factor(None) == rating_factor(3) < rating_factor(5)
    with get_db_context() as db:
        db.add(User(id="ada", username="ada", email="ada@example.invalid"))
    for product, kind, rating in [("h1", "purchase", None), ("h1", "rating", 1), ("b1", "purchase", 5)]:
        training_events.record_interaction(InteractionRequest(
            user_id="ada", product_id=product, interaction_type=kind, rating=rating))
    engine = AdvancedRecommendationEngine()
    matrix, _, items = engine._build_user_item_matrix()
    score = dict(zip(items, matrix.toarray()[0]))
    assert score["h1"] == pytest.approx(1.0) and score["b1"] == pytest.approx(9.0)
    with get_db_context() as db:
        liked = engine._analyze_user_preferences(db.query(UserInteraction).all())["categories"]
        disliked = engine._analyze_user_preferences(
            db.query(UserInteraction).filter_by(product_id="h1").all())["categories"]
    assert liked["Books"] > liked["Electronics"]
    assert disliked["Electronics"] == pytest.approx(0.2)
