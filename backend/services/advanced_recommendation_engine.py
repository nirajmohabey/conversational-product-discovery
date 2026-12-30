"""
Advanced Recommendation Engine implementing algorithms like Amazon, Flipkart, Walmart.
Implements Collaborative Filtering, Content-Based Filtering, and Hybrid Systems.
"""
import numpy as np
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits
from typing import Dict, List, Optional, Tuple
from collections import defaultdict
from datetime import datetime
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import NMF

from backend.database.database import get_db_context
from backend.database.models import Product, UserInteraction
from backend.services.training_events import (
    MAX_EVENTS, MAX_PER_USER, MAX_PRODUCTS, MAX_USERS, RETENTION, operator_events,
)


def rating_factor(rating: Optional[float]) -> float:
    """Scale interest by a 1-5 rating: 3 is neutral, 1 means little interest, 5 means more."""
    return 1.0 if rating is None else max(0.2, 1 + 0.4 * (rating - 3))


class AdvancedRecommendationEngine:
    """Advanced recommendation engine with multiple algorithms."""
    
    def __init__(self):
        self.user_item_matrix = csr_matrix((0, 0))
        self.user_list = []
        self.item_list = []
        self.item_features = None
        self.user_features = None
        self.item_similarity_matrix = None
        self.user_similarity_matrix = None
        
    def _build_user_item_matrix(self) -> Tuple[csr_matrix, List[str], List[str]]:
        """Build user-item interaction matrix for collaborative filtering."""
        with get_db_context() as db:
            interactions = operator_events(db).filter(
                UserInteraction.timestamp >= datetime.utcnow() - RETENTION
            ).order_by(UserInteraction.timestamp.desc()).limit(MAX_EVENTS).all()
            
            if not interactions:
                return csr_matrix((0, 0)), [], []
            
            # Create interaction scores based on interaction type and rating
            interaction_weights = {
                'view': 1.0,
                'click': 2.0,
                'add_to_cart': 3.0,
                'wishlist': 4.0,
                'purchase': 5.0,
                'search': 1.5
            }
            
            # Build user-item matrix
            user_items = defaultdict(lambda: defaultdict(float))
            ratings = {}
            user_ids = set()
            item_ids = set()
            
            for interaction in interactions:
                user_id = interaction.user_id
                product_id = interaction.product_id
                if user_id not in user_ids and len(user_ids) >= MAX_USERS:
                    continue
                if product_id not in item_ids and len(item_ids) >= MAX_PRODUCTS:
                    continue
                
                # Calculate score based on interaction type and rating
                base_score = interaction_weights.get(interaction.interaction_type, 1.0)
                
                # Interactions are newest first, so this keeps the latest rating
                if interaction.rating is not None:
                    ratings.setdefault((user_id, product_id), interaction.rating)
                
                # Boost score with duration (longer viewing = more interest)
                if interaction.duration_seconds:
                    duration_boost = min(interaction.duration_seconds / 60.0, 2.0)  # Max 2x boost
                    base_score *= (1 + duration_boost * 0.1)
                
                user_items[user_id][product_id] = max(user_items[user_id][product_id], base_score)
                user_ids.add(user_id)
                item_ids.add(product_id)
            
            # Convert to matrix
            user_list = sorted(list(user_ids))
            item_list = sorted(list(item_ids))
            
            user_to_idx = {key: i for i, key in enumerate(user_list)}
            item_to_idx = {key: i for i, key in enumerate(item_list)}
            rows, columns, values = [], [], []
            for user_id, items in user_items.items():
                for product_id, score in items.items():
                    rows.append(user_to_idx[user_id])
                    columns.append(item_to_idx[product_id])
                    values.append(score * rating_factor(ratings.get((user_id, product_id))))
            matrix = csr_matrix((values, (rows, columns)), shape=(len(user_list), len(item_list)))
            return matrix, user_list, item_list

    @staticmethod
    def _similarity(matrix: csr_matrix) -> csr_matrix:
        similarities = cosine_similarity(matrix, dense_output=False)
        similarities.setdiag(0)
        similarities.eliminate_zeros()
        return similarities

    def prepare_snapshot(self):
        """Build once during startup, with bounded rows, dimensions and native threads."""
        matrix, self.user_list, self.item_list = self._build_user_item_matrix()
        self.user_item_matrix = matrix
        if not matrix.nnz:
            return
        with threadpool_limits(limits=1):
            self.item_similarity_matrix = self._similarity(matrix.T)
            self.user_similarity_matrix = self._similarity(matrix)
            model = NMF(n_components=min(50, *matrix.shape), max_iter=100, random_state=42)
            self.user_features = model.fit_transform(matrix)
            self.item_features = model.components_.T

    @staticmethod
    def _rank_unseen(scores: np.ndarray, seen: np.ndarray, limit: int) -> List[Tuple[int, float]]:
        """
        Best unseen items with some evidence, highest first. Can be shorter than the limit.
        Scores are relative to the best one, so the hybrid list can combine methods.
        """
        candidates = np.setdiff1d(np.flatnonzero(scores > 0), seen)
        order = candidates[np.argsort(-scores[candidates], kind="stable")][:limit]
        return [(int(i), float(scores[i] / scores[order[0]])) for i in order]

    @staticmethod
    def _products_by_id(db, product_ids) -> Dict[str, Product]:
        """Load all the products with one query."""
        if not product_ids:
            return {}
        rows = db.query(Product).filter(Product.id.in_(list(product_ids))).all()
        return {product.id: product for product in rows}

    def collaborative_filtering_item_based(self, user_id: str, limit: int = 10) -> List[Dict]:
        """Item-based collaborative filtering (like Amazon's 'Customers who bought this also bought')."""
        if self.user_item_matrix.size == 0 or user_id not in self.user_list:
            return self._get_popular_products(limit)
        
        user_idx = self.user_list.index(user_id)
        user_vector = self.user_item_matrix.getrow(user_idx).toarray().ravel()
        
        # Find items user has interacted with
        interacted_items = np.where(user_vector > 0)[0]
        
        if len(interacted_items) == 0:
            return self._get_popular_products(limit)
        
        # Calculate scores for all items
        item_scores = np.zeros(self.user_item_matrix.shape[1])
        
        for item_idx in interacted_items:
            # Get similarity scores for this item
            similarities = self.item_similarity_matrix.getrow(item_idx).toarray().ravel()
            
            # Weight by user's interaction strength
            interaction_weight = user_vector[item_idx]
            
            # Add weighted similarities
            item_scores += similarities * interaction_weight
        
        # Exclude items user has already interacted with
        ranked = self._rank_unseen(item_scores, interacted_items, limit)
        
        return self._get_products_by_indices(ranked, "Item-based collaborative filtering")
    
    def collaborative_filtering_user_based(self, user_id: str, limit: int = 10) -> List[Dict]:
        """User-based collaborative filtering (like Netflix's 'Users like you also liked')."""
        if self.user_item_matrix.size == 0 or user_id not in self.user_list:
            return self._get_popular_products(limit)
        
        user_idx = self.user_list.index(user_id)
        user_vector = self.user_item_matrix.getrow(user_idx).toarray().ravel()
        
        # Find similar users
        user_similarities = self.user_similarity_matrix.getrow(user_idx).toarray().ravel()
        
        # Get top similar users (excluding self)
        top_similar_users = np.argsort(user_similarities)[::-1][:20]
        
        # Calculate item scores based on similar users' preferences
        item_scores = np.zeros(self.user_item_matrix.shape[1])
        
        for similar_user_idx in top_similar_users:
            similarity = user_similarities[similar_user_idx]
            similar_user_vector = self.user_item_matrix.getrow(similar_user_idx).toarray().ravel()
            
            # Weight by similarity and add to scores
            item_scores += similar_user_vector * similarity
        
        # Exclude items user has already interacted with
        interacted_items = np.where(user_vector > 0)[0]
        ranked = self._rank_unseen(item_scores, interacted_items, limit)
        
        return self._get_products_by_indices(ranked, "User-based collaborative filtering")
    
    def matrix_factorization_recommendations(self, user_id: str, limit: int = 10) -> List[Dict]:
        """Matrix factorization recommendations (like Netflix's algorithm)."""
        if self.user_item_matrix.size == 0 or user_id not in self.user_list:
            return self._get_popular_products(limit)
        
        user_idx = self.user_list.index(user_id)
        
        # Get user features and compute predicted ratings
        user_feature = self.user_features[user_idx]
        predicted_scores = np.dot(user_feature, self.item_features.T)
        
        # Exclude items user has already interacted with
        user_vector = self.user_item_matrix.getrow(user_idx).toarray().ravel()
        interacted_items = np.where(user_vector > 0)[0]
        ranked = self._rank_unseen(predicted_scores, interacted_items, limit)
        
        return self._get_products_by_indices(ranked, "Matrix factorization")
    
    def content_based_filtering(self, user_id: str, limit: int = 10) -> List[Dict]:
        """Content-based filtering using product attributes and user preferences."""
        with get_db_context() as db:
            # Get user's interaction history
            interactions = operator_events(db).filter(
                UserInteraction.user_id == user_id,
                UserInteraction.timestamp >= datetime.utcnow() - RETENTION,
            ).order_by(UserInteraction.timestamp.desc()).limit(MAX_PER_USER).all()
            
            if not interactions:
                return self._get_popular_products(limit)
            
            # Analyze user preferences from interactions
            user_preferences = self._analyze_user_preferences(interactions)
            
            # Get all products
            all_products = db.query(Product).all()
            
            # Score products based on user preferences
            product_scores = []
            seen = {interaction.product_id for interaction in interactions}
            
            for product in all_products:
                if product.id in seen:
                    continue
                score = self._calculate_content_score(product, user_preferences)
                product_scores.append((product, score))
            
            # Sort by score and return top recommendations
            product_scores.sort(key=lambda x: x[1], reverse=True)
            
            recommendations = []
            for product, score in product_scores[:limit]:
                recommendations.append({
                    "id": str(product.id),
                    "title": product.title,
                    "description": product.description,
                    "category": product.category,
                    "price": product.price,
                    "rating": product.rating,
                    "score": score,
                    "explanation": "Recommended based on your preferences and similar products",
                    "recommendation_type": "content_based"
                })
            
            return recommendations
    
    def _analyze_user_preferences(self, interactions: List[UserInteraction]) -> Dict:
        """Analyze user preferences from interaction history."""
        preferences = {
            "categories": defaultdict(float),
            "brands": defaultdict(float),
            "price_range": {"min": float('inf'), "max": 0},
            "rating_preference": 0,
            "features": defaultdict(float)
        }
        
        total_weight = liked_weight = 0
        
        with get_db_context() as db:
            products = self._products_by_id(db, {i.product_id for i in interactions})
            ratings = {}
            for interaction in sorted(interactions, key=lambda i: i.timestamp):
                if interaction.rating is not None:
                    ratings[interaction.product_id] = interaction.rating
            for interaction in interactions:
                product = products.get(interaction.product_id)
                if not product:
                    continue
                
                weight = 1.0
                if interaction.interaction_type == 'purchase':
                    weight *= 2.0
                elif interaction.interaction_type == 'add_to_cart':
                    weight *= 1.5
                
                # Divide by the unrated total, so a shop full of low ratings stays unattractive
                total_weight += weight
                weight *= rating_factor(ratings.get(interaction.product_id))
                liked_weight += weight
                
                # Category preferences
                if product.category:
                    preferences["categories"][product.category] += weight
                
                # Brand preferences
                if product.brand:
                    preferences["brands"][product.brand] += weight
                
                # Price range
                if product.price:
                    preferences["price_range"]["min"] = min(preferences["price_range"]["min"], product.price)
                    preferences["price_range"]["max"] = max(preferences["price_range"]["max"], product.price)
                
                # Rating preference
                if product.rating:
                    preferences["rating_preference"] += product.rating * weight
        
        # Normalize preferences
        if total_weight > 0:
            for category in preferences["categories"]:
                preferences["categories"][category] /= total_weight
            for brand in preferences["brands"]:
                preferences["brands"][brand] /= total_weight
            preferences["rating_preference"] /= liked_weight
        
        return preferences
    
    def _calculate_content_score(self, product: Product, user_preferences: Dict) -> float:
        """Calculate content-based score for a product."""
        score = 0.5  # Base score
        
        # Category preference
        if product.category and product.category in user_preferences["categories"]:
            score += user_preferences["categories"][product.category] * 0.3
        
        # Brand preference
        if product.brand and product.brand in user_preferences["brands"]:
            score += user_preferences["brands"][product.brand] * 0.2
        
        # Price preference (within user's preferred range)
        if product.price and user_preferences["price_range"]["max"] > 0:
            price_min = user_preferences["price_range"]["min"] * 0.8
            price_max = user_preferences["price_range"]["max"] * 1.2
            
            if price_min <= product.price <= price_max:
                score += 0.2
        
        # Rating preference (products with ratings similar to user's preference)
        if product.rating and user_preferences["rating_preference"] > 0:
            rating_diff = abs(product.rating - user_preferences["rating_preference"])
            score += max(0, 0.1 - rating_diff * 0.02)
        
        # Boost for high-rated products
        if product.rating and product.rating > 4.0:
            score += 0.1
        
        return min(score, 1.0)
    
    def popular_products(self, limit: int = 10) -> List[Dict]:
        """Rating/review-count popularity baseline (no personalization)."""
        return self._get_popular_products(limit)

    def hybrid_recommendations(self, user_id: str, limit: int = 10) -> List[Dict]:
        """Hybrid recommendations combining multiple approaches."""
        # Get recommendations from different methods
        cf_item_recs = self.collaborative_filtering_item_based(user_id, limit * 2)
        cf_user_recs = self.collaborative_filtering_user_based(user_id, limit * 2)
        mf_recs = self.matrix_factorization_recommendations(user_id, limit * 2)
        content_recs = self.content_based_filtering(user_id, limit * 2)
        
        # Combine and re-rank
        combined_scores = defaultdict(float)
        
        # Weight different methods
        weights = {
            'cf_item': 0.25,
            'cf_user': 0.25,
            'mf': 0.25,
            'content': 0.25
        }
        
        for rec in cf_item_recs:
            combined_scores[rec['id']] += rec['score'] * weights['cf_item']
        
        for rec in cf_user_recs:
            combined_scores[rec['id']] += rec['score'] * weights['cf_user']
        
        for rec in mf_recs:
            combined_scores[rec['id']] += rec['score'] * weights['mf']
        
        for rec in content_recs:
            combined_scores[rec['id']] += rec['score'] * weights['content']
        
        # Get top recommendations
        top_items = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)[:limit]
        
        # Get product details
        recommendations = []
        with get_db_context() as db:
            products = self._products_by_id(db, [product_id for product_id, _ in top_items])
            for product_id, score in top_items:
                product = products.get(product_id)
                if product:
                    recommendations.append({
                        "id": str(product.id),
                        "title": product.title,
                        "description": product.description,
                        "category": product.category,
                        "price": product.price,
                        "rating": product.rating,
                        "score": score,
                        "explanation": "Hybrid recommendation combining multiple algorithms",
                        "recommendation_type": "hybrid"
                    })
        
        return recommendations
    
    def _get_products_by_indices(self, ranked: List[Tuple[int, float]], explanation: str) -> List[Dict]:
        """Get product details for ranked matrix indices, keeping their order and scores."""
        recommendations = []
        with get_db_context() as db:
            products = self._products_by_id(db, [self.item_list[idx] for idx, _ in ranked])
            for idx, score in ranked:
                product = products.get(self.item_list[idx])
                if product:
                    recommendations.append({
                        "id": str(product.id),
                        "title": product.title,
                        "description": product.description,
                        "category": product.category,
                        "price": product.price,
                        "rating": product.rating,
                        "score": score,
                        "explanation": explanation,
                        "recommendation_type": "collaborative"
                    })
        
        return recommendations
    
    def _get_popular_products(self, limit: int = 10) -> List[Dict]:
        """Get popular products as fallback."""
        with get_db_context() as db:
            products = db.query(Product).order_by(
                Product.rating.desc(),
                Product.review_count.desc()
            ).limit(limit).all()
            
            return [{
                "id": str(product.id),
                "title": product.title,
                "description": product.description,
                "category": product.category,
                "price": product.price,
                "rating": product.rating,
                "score": 0.7,
                "explanation": "Popular choice among other users",
                "recommendation_type": "popular"
            } for product in products]


# Singleton instance
_advanced_recommendation_engine_instance = None

def get_advanced_recommendation_engine() -> AdvancedRecommendationEngine:
    """Get singleton instance of advanced recommendation engine."""
    global _advanced_recommendation_engine_instance
    if _advanced_recommendation_engine_instance is None:
        _advanced_recommendation_engine_instance = AdvancedRecommendationEngine()
    return _advanced_recommendation_engine_instance
