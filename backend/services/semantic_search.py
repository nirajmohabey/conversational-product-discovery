"""
Semantic product search using precomputed text embeddings stored in SQLite.

Cosine similarity is computed in-process against a normalized embedding matrix.
This replaces an external vector database for a small, honest local deployment.
"""
from __future__ import annotations

from typing import Collection, Dict, List, Optional, Tuple, Union

import numpy as np
from sqlalchemy.orm import Session

from backend.database.database import SessionLocal
from backend.database.models import Product


class SemanticSearchService:
    """In-process semantic search over product embeddings in the database."""

    def __init__(self) -> None:
        self._matrix: Optional[np.ndarray] = None
        self._product_ids: Optional[List[str]] = None
        self._categories: Optional[List[Optional[str]]] = None
        self._prices: Optional[np.ndarray] = None
        self._cache_valid = False

    def invalidate_cache(self) -> None:
        self._cache_valid = False
        self._matrix = None
        self._product_ids = None
        self._categories = None
        self._prices = None

    def _load_cache(
        self, db: Session
    ) -> Tuple[Optional[np.ndarray], List[str], List[Optional[str]], np.ndarray]:
        rows = (
            db.query(Product.id, Product.category, Product.price, Product.embedding_vector)
            .filter(Product.embedding_vector.is_not(None))
            .all()
        )
        if not rows:
            return None, [], [], np.array([])

        ids: List[str] = []
        cats: List[Optional[str]] = []
        prices: List[float] = []
        vectors: List[np.ndarray] = []
        for pid, category, price, emb in rows:
            if emb is None:
                continue
            try:
                vec = np.asarray(emb, dtype=np.float32)
            except (TypeError, ValueError):
                continue
            if vec.size == 0:
                continue
            ids.append(str(pid))
            cats.append(category)
            prices.append(np.nan if price is None else price)
            vectors.append(vec)

        if not vectors:
            return None, [], [], np.array([])

        mat = np.vstack(vectors)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        mat = mat / np.clip(norms, 1e-12, None)
        return mat, ids, cats, np.asarray(prices, dtype=float)

    def _ensure_cache(self) -> None:
        if self._cache_valid and self._matrix is not None:
            return
        db = SessionLocal()
        try:
            self._matrix, self._product_ids, self._categories, self._prices = self._load_cache(db)
            self._cache_valid = True
        finally:
            db.close()

    def known_categories(self, names: Collection[str]) -> List[str]:
        """Keep the names this catalog uses, so an unknown name never hides every product."""
        self._ensure_cache()
        used = {(category or "").lower() for category in self._categories or []}
        return sorted(used & {name.lower() for name in names})

    def search(
        self,
        query: str,
        limit: int = 10,
        category_filter: Union[str, Collection[str], None] = None,
        price_min: Optional[float] = None,
        price_max: Optional[float] = None,
    ) -> List[Dict]:
        """
        Return top products by cosine similarity to the query text embedding.
        A product without a price never matches a price limit.
        """
        self._ensure_cache()
        if self._matrix is None or not self._product_ids:
            return []

        from backend.services.embedding_service import get_embedding_service

        query_emb = get_embedding_service(local_only=True).encode(query)[0].astype(np.float32)
        qn = np.linalg.norm(query_emb)
        if qn < 1e-12:
            return []
        query_emb = query_emb / qn

        sims = self._matrix @ query_emb

        keep = np.ones(len(sims), dtype=bool)
        if category_filter and self._categories:
            names = [category_filter] if isinstance(category_filter, str) else category_filter
            wanted = {name.lower() for name in names}
            keep &= np.array([(c or "").lower() in wanted for c in self._categories], dtype=bool)
        if price_min is not None:
            keep &= self._prices >= price_min
        if price_max is not None:
            keep &= self._prices <= price_max
        sims = np.where(keep, sims, -np.inf)

        top_idx = np.argsort(sims)[::-1][: max(limit * 4, limit)]

        db = SessionLocal()
        try:
            results: List[Dict] = []
            for idx in top_idx:
                if sims[idx] == -np.inf or not np.isfinite(sims[idx]):
                    continue
                pid = self._product_ids[idx]
                product = db.query(Product).filter(Product.id == pid).first()
                if not product:
                    continue
                score = float(max(0.0, min(1.0, (float(sims[idx]) + 1.0) / 2.0)))
                results.append(
                    {
                        "id": str(product.id),
                        "title": product.title,
                        "description": product.description,
                        "category": product.category,
                        "price": product.price,
                        "rating": product.rating,
                        "score": score,
                    }
                )
                if len(results) >= limit:
                    break
            return results
        finally:
            db.close()


_semantic_search_instance: Optional[SemanticSearchService] = None


def get_semantic_search() -> SemanticSearchService:
    global _semantic_search_instance
    if _semantic_search_instance is None:
        _semantic_search_instance = SemanticSearchService()
    return _semantic_search_instance
