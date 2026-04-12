"""
FastAPI application — conversational product discovery API.

Heavy dependencies (sentence-transformers / torch) are imported inside route
handlers so lightweight checks (e.g. pytest health tests) work without them.
"""
import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session

from backend.api.schemas import (
    ConversationRequest,
    ConversationResponse,
    EvaluationMetricsResponse,
    InteractionRequest,
    InteractionResponse,
    ProductSearchRequest,
    ProductSearchResponse,
    RecommendationRequest,
    RecommendationResponse,
)
from backend.config import get_settings
from backend.database.database import get_db, init_db

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="Conversational Product Discovery API",
    description="Local demo: semantic search, hybrid recommendations, conversational UI.",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:8501",
        "http://localhost:8501",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    return {
        "service": "conversational-product-discovery",
        "version": "2.0.0",
        "docs": "/docs",
        "flow": "query -> /api/search (embeddings) -> /api/recommendations -> /api/conversation",
    }


@app.get("/health")
async def health_check():
    return {"status": "ok", "service": "product-discovery-api"}


@app.get("/api/metrics/evaluation", response_model=EvaluationMetricsResponse)
async def evaluation_metrics():
    from backend.evaluation.metrics import compute_evaluation_metrics

    try:
        return compute_evaluation_metrics()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.post("/api/conversation", response_model=ConversationResponse)
async def conversation(request: ConversationRequest):
    from backend.services.enhanced_conversational_ai import get_enhanced_conversational_ai

    try:
        conversation_id = request.conversation_id or str(uuid.uuid4())
        user_id = request.user_id or "anonymous"
        conversational_ai = get_enhanced_conversational_ai()
        result = await conversational_ai.process_message_enhanced(
            user_id=user_id,
            conversation_id=conversation_id,
            message=request.message,
        )
        return ConversationResponse(
            id=conversation_id,
            response=result["response"],
            products=result["products"],
            intent=result["intent"],
            entities=result.get("entities", {}),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.post("/api/search", response_model=ProductSearchResponse)
async def search_products(request: ProductSearchRequest):
    from backend.services.semantic_search import get_semantic_search

    try:
        semantic = get_semantic_search()
        results = semantic.search(
            request.query,
            limit=request.limit,
            category_filter=request.category_filter,
        )
        return ProductSearchResponse(
            query=request.query,
            total_results=len(results),
            products=results,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.post("/api/recommendations", response_model=RecommendationResponse)
async def get_recommendations(request: RecommendationRequest):
    from backend.services.advanced_recommendation_engine import get_advanced_recommendation_engine

    try:
        engine = get_advanced_recommendation_engine()
        if request.recommendation_type == "collaborative":
            recommendations = engine.collaborative_filtering_item_based(
                user_id=str(request.user_id), limit=request.limit
            )
        elif request.recommendation_type == "content_based":
            recommendations = engine.content_based_filtering(
                user_id=str(request.user_id), limit=request.limit
            )
        elif request.recommendation_type == "user_based":
            recommendations = engine.collaborative_filtering_user_based(
                user_id=str(request.user_id), limit=request.limit
            )
        elif request.recommendation_type == "matrix_factorization":
            recommendations = engine.matrix_factorization_recommendations(
                user_id=str(request.user_id), limit=request.limit
            )
        elif request.recommendation_type == "popular":
            recommendations = engine.popular_products(limit=request.limit)
        else:
            recommendations = engine.hybrid_recommendations(
                user_id=str(request.user_id), limit=request.limit
            )
        return RecommendationResponse(
            user_id=request.user_id,
            recommendations=recommendations,
            recommendation_type=request.recommendation_type,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.post("/api/interactions", response_model=InteractionResponse)
async def track_interaction(request: InteractionRequest):
    from backend.services.advanced_recommendation_engine import get_advanced_recommendation_engine

    try:
        engine = get_advanced_recommendation_engine()
        engine.track_interaction(
            user_id=request.user_id,
            product_id=request.product_id,
            interaction_type=request.interaction_type,
            rating=request.rating,
            duration_seconds=request.duration_seconds,
            session_id=request.session_id,
            source=request.source,
        )
        return InteractionResponse(success=True, message="Interaction recorded")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.get("/api/products/{product_id}")
async def get_product(product_id: str, db: Session = Depends(get_db)):
    from backend.database.models import Product

    product = db.query(Product).filter(Product.id == product_id).first()
    if not product:
        raise HTTPException(status_code=404, detail="Product not found")
    return {
        "id": product.id,
        "title": product.title,
        "description": product.description,
        "category": product.category,
        "price": product.price,
        "rating": product.rating,
        "review_count": product.review_count,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=settings.api_host, port=settings.api_port)
