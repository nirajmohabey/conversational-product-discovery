"""
Advanced Recommendation Engine implementing algorithms like Amazon, Flipkart, Walmart.
Implements Collaborative Filtering, Content-Based Filtering, and Hybrid Systems.
"""
import numpy as np
import pandas as pd
from typing import List, Dict, Optional, Tuple
from collections import defaultdict
from datetime import datetime, timedelta
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer
import math

from backend.database.database import get_db_context
from backend.database.models import Product, UserInteraction, User
class AdvancedRecommendationEngine:
    """Advanced recommendation engine with multiple algorithms."""
    
    def __init__(self):
        self.user_item_matrix = None
        self.item_features = None
        self.user_features = None
        self.item_similarity_matrix = None
        self.user_similarity_matrix = None
        self._last_update = None
        
    def _build_user_item_matrix(self, days_back: int = 90) -> Tuple[np.ndarray, List[str], List[str]]:
        """Build user-item interaction matrix for collaborative filtering."""
        with get_db_context() as db:
            # Get interactions from last N days
            cutoff_date = datetime.utcnow() - timedelta(days=days_back)
            interactions = db.query(UserInteraction).filter(
                UserInteraction.timestamp >= cutoff_date
            ).all()
            
            if not interactions:
                return np.array([]), [], []
            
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
            user_ids = set()
            item_ids = set()
            
            for interaction in interactions:
                user_id = interaction.user_id
                product_id = interaction.product_id
                
                # Calculate score based on interaction type and rating
                base_score = interaction_weights.get(interaction.interaction_type, 1.0)
                
                # Boost score with user rating if available
                if interaction.rating:
                    base_score *= (1 + interaction.rating / 5.0)
                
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
            
            matrix = np.zeros((len(user_list), len(item_list)))
            user_to_idx = {user_id: idx for idx, user_id in enumerate(user_list)}
            item_to_idx = {item_id: idx for idx, item_id in enumerate(item_list)}
            
            for user_id, items in user_items.items():
                for product_id, score in items.items():
                    matrix[user_to_idx[user_id]][item_to_idx[product_id]] = score
            
            return matrix, user_list, item_list
    
    def _compute_item_similarity(self, matrix: np.ndarray) -> np.ndarray:
        """Compute item-to-item similarity matrix using cosine similarity."""
        if matrix.size == 0:
            return np.array([])
        
        # Transpose to get item-user matrix
        item_user_matrix = matrix.T
        
        # Compute cosine similarity
        similarity_matrix = cosine_similarity(item_user_matrix)
        
        # Remove self-similarity (set diagonal to 0)
        np.fill_diagonal(similarity_matrix, 0)
        
        return similarity_matrix
    
    def _compute_user_similarity(self, matrix: np.ndarray) -> np.ndarray:
        """Compute user-to-user similarity matrix using cosine similarity."""
        if matrix.size == 0:
            return np.array([])
        
        # Compute cosine similarity
        similarity_matrix = cosine_similarity(matrix)
        
        # Remove self-similarity (set diagonal to 0)
        np.fill_diagonal(similarity_matrix, 0)
        
        return similarity_matrix
    
    def _matrix_factorization(self, matrix: np.ndarray, n_factors: int = 50, 
                            iterations: int = 100, learning_rate: float = 0.01,
                            regularization: float = 0.01) -> Tuple[np.ndarray, np.ndarray]:
        """Matrix factorization using NMF (Non-negative Matrix Factorization)."""
        if matrix.size == 0:
            return np.array([]), np.array([])
        
        # Use sklearn NMF for matrix factorization
        nmf = NMF(n_components=n_factors, max_iter=iterations, random_state=42)
        user_features = nmf.fit_transform(matrix)
        item_features = nmf.components_.T
        
        return user_features, item_features
    
    def _update_matrices(self):
        """Update all matrices if data has changed."""
        current_time = datetime.utcnow()
        
        # Update every 10 minutes or if matrices don't exist
        if (self._last_update is None or 
            (current_time - self._last_update).seconds > 600):
            
            # Updating recommendation matrices...
            
            # Build user-item matrix
            self.user_item_matrix, self.user_list, self.item_list = self._build_user_item_matrix()
            
            if self.user_item_matrix.size > 0:
                # Compute similarity matrices
                self.item_similarity_matrix = self._compute_item_similarity(self.user_item_matrix)
                self.user_similarity_matrix = self._compute_user_similarity(self.user_item_matrix)
                
                # Matrix factorization
                self.user_features, self.item_features = self._matrix_factorization(self.user_item_matrix)
            
            self._last_update = current_time
            if self.user_item_matrix.size > 0:
                # Matrices updated successfully
                pass
            else:
                # No user interactions found for matrix update
                pass
    
    def collaborative_filtering_item_based(self, user_id: str, limit: int = 10) -> List[Dict]:
        """Item-based collaborative filtering (like Amazon's 'Customers who bought this also bought')."""
        self._update_matrices()
        
        if self.user_item_matrix.size == 0 or user_id not in self.user_list:
            return self._get_popular_products(limit)
        
        user_idx = self.user_list.index(user_id)
        user_vector = self.user_item_matrix[user_idx]
        
        # Find items user has interacted with
        interacted_items = np.where(user_vector > 0)[0]
        
        if len(interacted_items) == 0:
            return self._get_popular_products(limit)
        
        # Calculate scores for all items
        item_scores = np.zeros(self.user_item_matrix.shape[1])
        
        for item_idx in interacted_items:
            # Get similarity scores for this item
            similarities = self.item_similarity_matrix[item_idx]
            
            # Weight by user's interaction strength
            interaction_weight = user_vector[item_idx]
            
            # Add weighted similarities
            item_scores += similarities * interaction_weight
        
        # Exclude items user has already interacted with
        item_scores[interacted_items] = -np.inf
        
        # Get top recommendations
        top_items = np.argsort(item_scores)[::-1][:limit]
        
        return self._get_products_by_indices(top_items, "Item-based collaborative filtering")
    
    def collaborative_filtering_user_based(self, user_id: str, limit: int = 10) -> List[Dict]:
        """User-based collaborative filtering (like Netflix's 'Users like you also liked')."""
        self._update_matrices()
        
        if self.user_item_matrix.size == 0 or user_id not in self.user_list:
            return self._get_popular_products(limit)
        
        user_idx = self.user_list.index(user_id)
        user_vector = self.user_item_matrix[user_idx]
        
        # Find similar users
        user_similarities = self.user_similarity_matrix[user_idx]
        
        # Get top similar users (excluding self)
        top_similar_users = np.argsort(user_similarities)[::-1][1:21]  # Top 20 similar users
        
        # Calculate item scores based on similar users' preferences
        item_scores = np.zeros(self.user_item_matrix.shape[1])
        
        for similar_user_idx in top_similar_users:
            similarity = user_similarities[similar_user_idx]
            similar_user_vector = self.user_item_matrix[similar_user_idx]
            
            # Weight by similarity and add to scores
            item_scores += similar_user_vector * similarity
        
        # Exclude items user has already interacted with
        interacted_items = np.where(user_vector > 0)[0]
        item_scores[interacted_items] = -np.inf
        
        # Get top recommendations
        top_items = np.argsort(item_scores)[::-1][:limit]
        
        return self._get_products_by_indices(top_items, "User-based collaborative filtering")
    
    def matrix_factorization_recommendations(self, user_id: str, limit: int = 10) -> List[Dict]:
        """Matrix factorization recommendations (like Netflix's algorithm)."""
        self._update_matrices()
        
        if self.user_item_matrix.size == 0 or user_id not in self.user_list:
            return self._get_popular_products(limit)
        
        user_idx = self.user_list.index(user_id)
        
        # Get user features and compute predicted ratings
        user_feature = self.user_features[user_idx]
        predicted_scores = np.dot(user_feature, self.item_features.T)
        
        # Exclude items user has already interacted with
        user_vector = self.user_item_matrix[user_idx]
        interacted_items = np.where(user_vector > 0)[0]
        predicted_scores[interacted_items] = -np.inf
        
        # Get top recommendations
        top_items = np.argsort(predicted_scores)[::-1][:limit]
        
        return self._get_products_by_indices(top_items, "Matrix factorization")
    
    def content_based_filtering(self, user_id: str, limit: int = 10) -> List[Dict]:
        """Content-based filtering using product attributes and user preferences."""
        with get_db_context() as db:
            # Get user's interaction history
            interactions = db.query(UserInteraction).filter(
                UserInteraction.user_id == user_id,
                UserInteraction.timestamp >= datetime.utcnow() - timedelta(days=90)
            ).all()
            
            if not interactions:
                return self._get_popular_products(limit)
            
            # Analyze user preferences from interactions
            user_preferences = self._analyze_user_preferences(interactions)
            
            # Get all products
            all_products = db.query(Product).all()
            
            # Score products based on user preferences
            product_scores = []
            
            for product in all_products:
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
        
        total_weight = 0
        
        with get_db_context() as db:
            for interaction in interactions:
                product = db.query(Product).filter(Product.id == interaction.product_id).first()
                if not product:
                    continue
                
                # Calculate weight based on interaction type and rating
                weight = 1.0
                if interaction.rating:
                    weight *= (1 + interaction.rating / 5.0)
                if interaction.interaction_type == 'purchase':
                    weight *= 2.0
                elif interaction.interaction_type == 'add_to_cart':
                    weight *= 1.5
                
                total_weight += weight
                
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
            preferences["rating_preference"] /= total_weight
        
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
            for product_id, score in top_items:
                product = db.query(Product).filter(Product.id == product_id).first()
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
    
    def _get_products_by_indices(self, indices: np.ndarray, explanation: str) -> List[Dict]:
        """Get product details by matrix indices."""
        if len(indices) == 0:
            return []
        
        recommendations = []
        with get_db_context() as db:
            for idx in indices:
                if idx < len(self.item_list):
                    product_id = self.item_list[idx]
                    product = db.query(Product).filter(Product.id == product_id).first()
                    if product:
                        recommendations.append({
                            "id": str(product.id),
                            "title": product.title,
                            "description": product.description,
                            "category": product.category,
                            "price": product.price,
                            "rating": product.rating,
                            "score": 0.8,  # Default score for matrix-based recommendations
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
    
    def track_interaction(self, user_id: str, product_id: str, interaction_type: str,
                         rating: Optional[float] = None, duration_seconds: Optional[int] = None,
                         session_id: Optional[str] = None, source: Optional[str] = None):
        """Track user interaction for learning."""
        with get_db_context() as db:
            interaction = UserInteraction(
                user_id=user_id,
                product_id=product_id,
                interaction_type=interaction_type,
                rating=rating,
                duration_seconds=duration_seconds,
                session_id=session_id,
                source=source
            )
            db.add(interaction)
            db.commit()
            
            # Invalidate cached matrices for real-time learning
            self._last_update = None


# Singleton instance
_advanced_recommendation_engine_instance = None

def get_advanced_recommendation_engine() -> AdvancedRecommendationEngine:
    """Get singleton instance of advanced recommendation engine."""
    global _advanced_recommendation_engine_instance
    if _advanced_recommendation_engine_instance is None:
        _advanced_recommendation_engine_instance = AdvancedRecommendationEngine()
    return _advanced_recommendation_engine_instance
