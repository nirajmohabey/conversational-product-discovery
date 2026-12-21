"""
Minimal evaluation layer: distributional checks on embeddings, overlap between
recommendation modes, and basic list sanity. Not a substitute for A/B tests or
offline replay on real traffic.
"""
from __future__ import annotations

import random
from typing import Any, Dict, List, Set

import numpy as np

from backend.database.database import SessionLocal
from backend.database.models import Product


def _sample_product_embeddings(n: int = 40) -> List[np.ndarray]:
    db = SessionLocal()
    try:
        rows = (
            db.query(Product.embedding_vector)
            .filter(Product.embedding_vector.is_not(None))
            .limit(500)
            .all()
        )
        vecs: List[np.ndarray] = []
        for (emb,) in rows:
            if emb is None:
                continue
            try:
                vecs.append(np.asarray(emb, dtype=np.float32))
            except (TypeError, ValueError):
                continue
        if len(vecs) < 2:
            return vecs
        random.shuffle(vecs)
        return vecs[: min(n, len(vecs))]
    finally:
        db.close()


def _embedding_stats() -> Dict[str, Any]:
    vectors = _sample_product_embeddings(48)
    if len(vectors) < 2:
        return {
            "note": "Need at least 2 embedded products for similarity stats (skips loading the embedding model).",
            "pairwise_cosine_mean": None,
            "pairwise_cosine_std": None,
            "self_similarity_probe": None,
        }

    from backend.services.embedding_service import get_embedding_service

    emb = get_embedding_service(local_only=True)
    normed = []
    for v in vectors:
        n = np.linalg.norm(v)
        if n < 1e-12:
            continue
        normed.append(v / n)

    sims: List[float] = []
    for i in range(len(normed)):
        for j in range(i + 1, min(i + 6, len(normed))):
            sims.append(float(np.dot(normed[i], normed[j])))

    probe = "wireless headphones for travel"
    a = emb.encode(probe)[0]
    b = emb.encode(probe)[0]
    self_sim = float(np.dot(a / np.linalg.norm(a), b / np.linalg.norm(b)))

    return {
        "sample_pairs": len(sims),
        "pairwise_cosine_mean": float(np.mean(sims)) if sims else None,
        "pairwise_cosine_std": float(np.std(sims)) if sims else None,
        "self_similarity_probe": self_sim,
    }


def _recommendation_overlap(user_id: str = "demo_user_123", k: int = 10) -> Dict[str, Any]:
    from backend.services.advanced_recommendation_engine import get_advanced_recommendation_engine

    engine = get_advanced_recommendation_engine()
    hybrid = engine.hybrid_recommendations(user_id, limit=k)
    content = engine.content_based_filtering(user_id, limit=k)

    def ids(recs: List[Dict]) -> Set[str]:
        return {r["id"] for r in recs if r.get("id")}

    h_ids, c_ids = ids(hybrid), ids(content)
    inter = h_ids & c_ids
    union = h_ids | c_ids
    jaccard = len(inter) / len(union) if union else 0.0

    return {
        "user_id": user_id,
        "top_k": k,
        "hybrid_count": len(hybrid),
        "content_based_count": len(content),
        "jaccard_overlap": round(jaccard, 4),
        "interpretation": "Higher overlap means hybrid and content lists agree more for this user/cold-start state.",
    }


def _ranking_sanity(user_id: str = "demo_user_123", k: int = 15) -> Dict[str, Any]:
    from backend.services.advanced_recommendation_engine import get_advanced_recommendation_engine

    engine = get_advanced_recommendation_engine()
    recs = engine.hybrid_recommendations(user_id, limit=k)
    scores = [float(r.get("score", 0.0)) for r in recs]
    ids_list = [r.get("id") for r in recs]

    monotonic_non_increasing = all(
        scores[i] >= scores[i + 1] for i in range(len(scores) - 1)
    ) if len(scores) > 1 else True

    return {
        "user_id": user_id,
        "result_count": len(recs),
        "unique_ids": len(set(ids_list)),
        "duplicate_ids": len(ids_list) - len(set(ids_list)),
        "scores_finite": all(np.isfinite(s) for s in scores),
        "hybrid_sorted_by_score": monotonic_non_increasing,
        "note": "hybrid_sorted_by_score is False if merge weights produce unsorted hybrid scores (expected for this demo).",
    }


def compute_evaluation_metrics() -> Dict[str, Any]:
    return {
        "embedding_stats": _embedding_stats(),
        "recommendation_overlap": _recommendation_overlap(),
        "ranking_sanity": _ranking_sanity(),
    }
