"""
SQLAlchemy database models.
"""
from sqlalchemy import Column, Integer, String, Float, Text, DateTime, ForeignKey, JSON, Index
from sqlalchemy.orm import relationship, declarative_base
from datetime import datetime
import uuid

Base = declarative_base()


class Product(Base):
    """Product catalog table."""
    __tablename__ = "products"
    
    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()), index=True)
    title = Column(String(500), nullable=False)
    category = Column(String(200), index=True)
    subcategory = Column(String(200))
    description = Column(Text)
    price = Column(Float)
    brand = Column(String(200))
    image_url = Column(String(500))
    rating = Column(Float)
    review_count = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Precomputed text embedding (same model as query encoding); list[float] in JSON
    embedding_vector = Column(JSON)

    # Additional metadata
    metadata_json = Column(JSON)
    
    # Relationships
    reviews = relationship("Review", back_populates="product")
    recommendations = relationship("Recommendation", back_populates="product")
    
    # Indexes
    __table_args__ = (
        Index('idx_product_category_price', 'category', 'price'),
        Index('idx_product_rating', 'rating'),
    )


class User(Base):
    """User table for tracking preferences and history."""
    __tablename__ = "users"
    
    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()), index=True)
    username = Column(String(100), unique=True, nullable=False, index=True)
    email = Column(String(200), unique=True, nullable=False, index=True)
    preferences = Column(JSON)  # Store user preferences as JSON
    created_at = Column(DateTime, default=datetime.utcnow)
    last_active = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    conversations = relationship("Conversation", back_populates="user")
    interactions = relationship("UserInteraction", back_populates="user")


class Conversation(Base):
    """Conversation history table."""
    __tablename__ = "conversations"
    
    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()), index=True)
    user_id = Column(String(36), ForeignKey("users.id"), nullable=False)
    started_at = Column(DateTime, default=datetime.utcnow)
    last_message_at = Column(DateTime, default=datetime.utcnow)
    context = Column(JSON)  # Store conversation context
    is_active = Column(Integer, default=1)  # SQLite compatible boolean
    
    # Relationships
    user = relationship("User", back_populates="conversations")
    messages = relationship("Message", back_populates="conversation")


class Message(Base):
    """Individual messages in conversations."""
    __tablename__ = "messages"
    
    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()), index=True)
    conversation_id = Column(String(36), ForeignKey("conversations.id"), nullable=False)
    role = Column(String(20))  # 'user' or 'assistant'
    content = Column(Text, nullable=False)
    timestamp = Column(DateTime, default=datetime.utcnow)
    metadata_json = Column(JSON)  # Store any additional metadata
    
    # Relationships
    conversation = relationship("Conversation", back_populates="messages")


class Review(Base):
    """Product reviews table."""
    __tablename__ = "reviews"
    
    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()), index=True)
    product_id = Column(String(36), ForeignKey("products.id"), nullable=False)
    reviewer_name = Column(String(200))
    rating = Column(Float)
    review_text = Column(Text)
    helpful_count = Column(Integer, default=0)
    review_date = Column(DateTime)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    product = relationship("Product", back_populates="reviews")


class UserInteraction(Base):
    """Track user interactions with products."""
    __tablename__ = "user_interactions"
    
    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()), index=True)
    user_id = Column(String(36), ForeignKey("users.id"), nullable=False)
    product_id = Column(String(36), ForeignKey("products.id"), nullable=False)
    interaction_type = Column(String(50))  # 'view', 'click', 'search', 'purchase', 'add_to_cart', 'wishlist'
    rating = Column(Float)  # User rating for the product (1-5)
    duration_seconds = Column(Integer)  # Time spent viewing/interacting
    session_id = Column(String(36))  # Session tracking
    source = Column(String(50))  # 'search', 'recommendation', 'browse', 'direct'
    timestamp = Column(DateTime, default=datetime.utcnow)
    metadata_json = Column(JSON)
    
    # Relationships
    user = relationship("User", back_populates="interactions")
    
    # Indexes
    __table_args__ = (
        Index('idx_user_product_interaction', 'user_id', 'product_id'),
        Index('idx_interaction_type_time', 'interaction_type', 'timestamp'),
        Index('idx_session_interactions', 'session_id', 'timestamp'),
    )


class Recommendation(Base):
    """Store recommendation explanations."""
    __tablename__ = "recommendations"
    
    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()), index=True)
    product_id = Column(String(36), ForeignKey("products.id"), nullable=False)
    recommended_for_user = Column(String(36), ForeignKey("users.id"))
    recommendation_type = Column(String(50))  # 'semantic', 'collaborative', 'visual'
    explanation = Column(Text)
    score = Column(Float)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    product = relationship("Product", back_populates="recommendations")

