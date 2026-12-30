"""Local-only conversation and ephemeral examples for the public demo."""

import asyncio
import re
from typing import Any, Dict, List

from backend.services.conversational_ai import ConversationalAI
from backend.services.intelligent_product_generator import intelligent_generator
from backend.services.query_parsing import (
    find_topics, in_price_range, price_limits, search_words, small_talk,
)


class EnhancedConversationalAI(ConversationalAI):
    """Enhanced conversational AI with intelligent product generation and parallel processing."""
    
    def __init__(self):
        super().__init__()
        self.intent_patterns = {
            "search": [
                r"\b(find|search|show|get|need|want|looking for|seeking)\b",
                r"\b(i want|i need|can you find|help me find)\b"
            ],
            "recommendation": [
                r"\b(recommend|suggest|what should|what would|best|top|popular)\b",
                r"\b(recommendation|suggestion|advice|opinion)\b"
            ],
            "comparison": [
                r"\b(compare|vs|versus|difference|better|best|which)\b"
            ],
            "price": [
                r"\b(price|cost|expensive|cheap|budget|affordable|under|below)\b"
            ],
            "specifications": [
                r"\b(specs|specifications|features|details|technical|how|what)\b"
            ]
        }

    async def process_message_enhanced(self, user_id: str, conversation_id: str, message: str) -> Dict[str, Any]:
        """Anonymous identifiers are presentation hints, never write principals."""
        intent = await self._analyze_intent_enhanced(message)
        entities = await self._extract_entities_enhanced(message)
        products = []
        if intent == "greeting":
            response = "Hello! What are you looking for today?"
        elif intent == "thanks":
            response = "You're welcome! Is there another product you'd like to see?"
        else:
            products = await self._search_products_enhanced(message, entities)
            if products:
                response = f"I found {len(products)} matching products in the catalog."
            else:
                products = [
                    product for product in await intelligent_generator.generate_products_for_query(message)
                    if in_price_range(product["price"], entities)
                ]
                if products:
                    response = "No catalog matches. These sample products and prices are fictional."
                elif "price_min" in entities or "price_max" in entities:
                    response = "No catalog matches at that price. Try a wider price range."
                else:
                    response = "No catalog matches. Try another category or a shorter search."

        return {"response": response, "products": products, "intent": intent, "entities": entities}

    async def _analyze_intent_enhanced(self, message: str) -> str:
        """Small talk counts only when the message asks for nothing else."""
        chat = small_talk(message)
        if chat:
            return chat
        message_lower = message.lower()
        
        # Score each intent
        intent_scores = {}
        for intent, patterns in self.intent_patterns.items():
            score = 0
            for pattern in patterns:
                matches = len(re.findall(pattern, message_lower))
                score += matches
            intent_scores[intent] = score
        
        # Return highest scoring intent
        if any(intent_scores.values()):
            return max(intent_scores, key=intent_scores.get)
        return "search"  # Default to search
    
    async def _extract_entities_enhanced(self, message: str) -> Dict[str, Any]:
        """Read the topics, price limits and brand from a message."""
        entities: Dict[str, Any] = {}
        message_lower = message.lower()

        topics = find_topics(message)
        if topics:
            entities["category"] = topics[0]
            entities["topics"] = topics
        entities.update(price_limits(message))

        # Brand extraction
        brand_patterns = [
            r'\b(apple|samsung|sony|lg|nike|adidas|gucci|louis vuitton|chanel|dior)\b',
            r'\b(philips|ge|bosch|whirlpool|kitchenaid|cuisinart)\b',
            r'\b(dell|hp|lenovo|asus|acer|msi)\b'
        ]
        
        for pattern in brand_patterns:
            matches = re.findall(pattern, message_lower)
            if matches:
                entities["brand"] = matches[0].title()
                break
        
        return entities

    async def _search_products_enhanced(self, message: str, entities: Dict) -> List[Dict]:
        try:
            products = await asyncio.to_thread(self._hybrid_product_search, message, entities, limit=10)
        except (ImportError, OSError):
            # A fresh installation may not yet have the embedding model cached.
            products = await asyncio.to_thread(self._simple_effective_search, message, entities, limit=10)
        return products or await asyncio.to_thread(self._broader_search, message, entities)

    def _broader_search(self, message: str, entities: Dict) -> List[Dict]:
        """Match any word of the message when the specific search finds nothing."""
        from sqlalchemy import or_

        from backend.database.database import get_db_context
        from backend.database.models import Product

        words = [word for word in search_words(message)[:24] if len(word) > 2]
        if not words:
            return []
        matches = [field.ilike(f"%{word}%") for word in words for field in (Product.title, Product.description)]
        try:
            with get_db_context() as db:
                rows = self._within_price(db.query(Product), entities).filter(or_(*matches)).limit(10).all()
                return [
                    {
                        "id": str(product.id),
                        "title": product.title,
                        "description": product.description,
                        "category": product.category,
                        "price": product.price,
                        "rating": product.rating,
                        "score": 0.5,  # Lower score for broader search
                    }
                    for product in rows
                ]
        except Exception as e:
            print(f"Error in broader search: {e}")
            return []


def get_enhanced_conversational_ai() -> EnhancedConversationalAI:
    """Get enhanced conversational AI instance."""
    return EnhancedConversationalAI()
