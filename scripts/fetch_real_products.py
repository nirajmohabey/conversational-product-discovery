"""
Build the demo product catalog.

Data is explicitly **mixed**:
  1. A small set from public JSON APIs (FakeStore, DummyJSON) — real HTTP responses, demo-grade.
  2. The rest (if any) are **synthetic**: templated titles/descriptions and placeholder images
     (picsum.photos), not merchant inventory.

Target size is controlled with env var CATALOG_TARGET (default: 2500).
"""
from __future__ import annotations

import os
import random
import sys
import uuid
from pathlib import Path
from typing import Dict, List

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.database.database import get_db_context, init_db
from backend.database.models import Product, Recommendation, Review, UserInteraction
from backend.services.embedding_service import get_embedding_service
from backend.services.semantic_search import get_semantic_search

DEFAULT_CATALOG_TARGET = 2500


def _catalog_target() -> int:
    raw = os.environ.get("CATALOG_TARGET", str(DEFAULT_CATALOG_TARGET))
    try:
        n = int(raw)
        return max(50, min(n, 50_000))
    except ValueError:
        return DEFAULT_CATALOG_TARGET


def fetch_fake_store_products() -> List[Dict]:
    try:
        response = requests.get("https://fakestoreapi.com/products", timeout=30)
        response.raise_for_status()
        products = response.json()
        out: List[Dict] = []
        for product in products:
            out.append(
                {
                    "product_id": str(uuid.uuid4()),
                    "title": product["title"],
                    "category": product["category"].title(),
                    "subcategory": "General",
                    "description": product.get(
                        "description",
                        f"{product['title']} — {product['category']} (FakeStore API).",
                    ),
                    "price": float(product["price"]),
                    "brand": "Unknown",
                    "image_url": product["image"],
                    "rating": float(product["rating"]["rate"]),
                    "review_count": int(product["rating"]["count"]),
                    "metadata_json": {"source": "fakestoreapi"},
                }
            )
        return out
    except Exception as e:
        print(f"Fake Store API: {e}")
        return []


def fetch_dummy_json_products() -> List[Dict]:
    try:
        response = requests.get("https://dummyjson.com/products?limit=100", timeout=30)
        response.raise_for_status()
        data = response.json()
        products = data.get("products", [])
        out: List[Dict] = []
        for product in products:
            image_url = product.get("thumbnail", "")
            if product.get("images"):
                image_url = product["images"][0]
            out.append(
                {
                    "product_id": str(uuid.uuid4()),
                    "title": product["title"],
                    "category": str(product["category"]).title(),
                    "subcategory": str(product.get("brand") or "General"),
                    "description": product.get(
                        "description",
                        f"{product['title']} — DummyJSON sample.",
                    ),
                    "price": float(product["price"]),
                    "brand": str(product.get("brand") or "Generic"),
                    "image_url": image_url,
                    "rating": float(product.get("rating", 4.0)),
                    "review_count": int(product.get("stock", 100) or 100),
                    "metadata_json": {"source": "dummyjson"},
                }
            )
        return out
    except Exception as e:
        print(f"DummyJSON: {e}")
        return []


def create_synthetic_products(num_products: int) -> List[Dict]:
    """Templated catalog rows; images are placeholders (picsum), not product photos."""
    categories = {
        "Electronics": (["Laptop", "Headphones", "Monitor", "Keyboard"], ["TechMax", "ElectroPro"]),
        "Sports": (["Running Shoes", "Yoga Mat", "Dumbbells"], ["FitLife", "SportMaster"]),
        "Home": (["Desk Lamp", "Coffee Maker", "Storage Box"], ["HomeStyle", "ComfortZone"]),
        "Fashion": (["Jacket", "Sneakers", "Backpack"], ["StyleCo", "TrendyWear"]),
        "Beauty": (["Face Cream", "Shampoo", "Perfume"], ["GlowSkin", "BeautyPro"]),
        "Books": (["Novel", "Cookbook", "Textbook"], ["BookWorld", "EduBooks"]),
    }
    adjectives = ["Premium", "Compact", "Ergonomic", "Lightweight", "Durable"]
    products: List[Dict] = []
    for i in range(num_products):
        cat = random.choice(list(categories.keys()))
        types, brands = categories[cat]
        ptype = random.choice(types)
        brand = random.choice(brands)
        adj = random.choice(adjectives)
        title = f"{adj} {ptype}"
        price = round(random.uniform(15.0, 900.0), 2)
        rating = round(random.uniform(3.5, 5.0), 1)
        reviews = random.randint(5, 2000)
        desc = (
            f"{title} by {brand}. Demo synthetic row for local retrieval testing; "
            f"not affiliated with any retailer."
        )
        pic_id = (i % 1000)
        products.append(
            {
                "product_id": str(uuid.uuid4()),
                "title": title,
                "category": cat,
                "subcategory": ptype,
                "description": desc,
                "price": price,
                "brand": brand,
                "image_url": f"https://picsum.photos/id/{pic_id}/400/400",
                "rating": rating,
                "review_count": reviews,
                "metadata_json": {"source": "synthetic_template"},
            }
        )
    return products


def _embedding_text(p: Dict) -> str:
    t = f"{p['title']} {p['title']}"
    if p.get("category"):
        t += f" {p['category']}"
    if p.get("description"):
        t += f" {p['description']}"
    return t


def ingest_products() -> None:
    target = _catalog_target()
    print(f"Catalog target: {target} products (set CATALOG_TARGET to change).")

    rows: List[Dict] = []
    rows.extend(fetch_fake_store_products())
    rows.extend(fetch_dummy_json_products())
    print(f"Fetched {len(rows)} API-sourced sample products.")

    if len(rows) < target:
        need = target - len(rows)
        print(f"Adding {need} synthetic placeholder products to reach target.")
        rows.extend(create_synthetic_products(need))

    print(f"Encoding {len(rows)} product texts (sentence-transformers)...")
    embedder = get_embedding_service()
    texts = [_embedding_text(p) for p in rows]
    emb = embedder.encode(texts)

    print("Writing to SQLite (replacing existing products and dependent rows)...")
    with get_db_context() as db:
        db.query(UserInteraction).delete()
        db.query(Review).delete()
        db.query(Recommendation).delete()
        db.query(Product).delete()
        for i, p in enumerate(rows):
            if i % 500 == 0:
                print(f"  {i}/{len(rows)}")
            vec = emb[i].astype(float).tolist()
            product = Product(
                id=p["product_id"],
                title=p["title"],
                category=p["category"],
                subcategory=p["subcategory"],
                description=p["description"],
                price=p["price"],
                brand=p["brand"],
                image_url=p["image_url"],
                rating=p["rating"],
                review_count=p["review_count"],
                metadata_json=p["metadata_json"],
                embedding_vector=vec,
            )
            db.add(product)

    get_semantic_search().invalidate_cache()
    print(f"Done. {len(rows)} products with stored embeddings.")


if __name__ == "__main__":
    init_db()
    ingest_products()
