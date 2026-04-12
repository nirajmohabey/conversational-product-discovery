"""
Pydantic schemas for API request/response validation.
"""
from pydantic import BaseModel, Field, ConfigDict, field_validator
from typing import List, Optional, Dict, Any


class ConversationRequest(BaseModel):
    """Request schema for conversation endpoint."""
    message: str = Field(..., min_length=1, max_length=10000, description="User message")
    conversation_id: Optional[str] = Field(None, max_length=100, description="Conversation ID for context")
    user_id: Optional[str] = Field(None, max_length=100, description="User ID")


class ProductResult(BaseModel):
    """Product result schema."""
    model_config = ConfigDict(from_attributes=True)
    
    id: str
    title: str
    description: Optional[str] = None
    category: Optional[str] = None
    price: Optional[float] = None
    rating: Optional[float] = None
    score: Optional[float] = None


class ConversationResponse(BaseModel):
    """Response schema for conversation endpoint."""
    id: str
    response: str
    products: List[ProductResult] = []
    intent: Optional[str] = None
    entities: Dict[str, Any] = {}


class ProductSearchRequest(BaseModel):
    """Request schema for product search."""
    query: str = Field(..., min_length=0, max_length=1000, description="Search query")
    limit: int = Field(10, ge=1, le=100, description="Maximum number of results")
    category_filter: Optional[str] = Field(None, max_length=200, description="Filter by category")


class ProductSearchResponse(BaseModel):
    """Response schema for product search."""
    query: str
    total_results: int
    products: List[ProductResult]


class RecommendationRequest(BaseModel):
    """Request schema for recommendations."""
    user_id: str = Field(..., max_length=100, description="User ID")
    recommendation_type: str = Field("hybrid", max_length=50, description="Type: collaborative, content_based, or hybrid")
    context_product_id: Optional[str] = Field(None, max_length=100, description="Product ID for context")
    limit: int = Field(10, ge=1, le=100, description="Maximum number of recommendations")
    
    @field_validator('recommendation_type')
    @classmethod
    def validate_recommendation_type(cls, v):
        allowed_types = ['collaborative', 'content_based', 'hybrid', 'popular', 'matrix_factorization', 'user_based']
        if v not in allowed_types:
            raise ValueError(f'recommendation_type must be one of: {", ".join(allowed_types)}')
        return v


class RecommendationResult(BaseModel):
    """Recommendation result with explanation."""
    model_config = ConfigDict(from_attributes=True)
    
    id: str
    title: str
    description: Optional[str] = None
    category: Optional[str] = None
    price: Optional[float] = None
    rating: Optional[float] = None
    score: float
    explanation: str
    recommendation_type: str


class RecommendationResponse(BaseModel):
    """Response schema for recommendations."""
    user_id: str
    recommendations: List[RecommendationResult]
    recommendation_type: str


class InteractionRequest(BaseModel):
    """Request schema for tracking user interactions."""
    user_id: str = Field(..., max_length=100, description="User ID")
    product_id: str = Field(..., max_length=100, description="Product ID")
    interaction_type: str = Field(..., max_length=50, description="Type: view, click, add_to_cart, purchase, rating")
    rating: Optional[float] = Field(None, ge=0, le=5, description="User rating (1-5)")
    duration_seconds: Optional[int] = Field(None, ge=0, le=86400, description="Time spent viewing")
    session_id: Optional[str] = Field(None, max_length=100, description="Session ID")
    source: Optional[str] = Field(None, max_length=50, description="Source: search, recommendation, browse")


class InteractionResponse(BaseModel):
    """Response schema for interaction tracking."""
    success: bool
    message: str


class EvaluationMetricsResponse(BaseModel):
    """Offline evaluation summary (sanity checks, not production benchmarks)."""

    embedding_stats: Dict[str, Any]
    recommendation_overlap: Dict[str, Any]
    ranking_sanity: Dict[str, Any]

