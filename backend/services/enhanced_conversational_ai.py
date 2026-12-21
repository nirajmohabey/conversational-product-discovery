"""Local-only conversation and ephemeral examples for the public demo."""

import asyncio
import re
from typing import Any, Dict, List

from backend.services.conversational_ai import ConversationalAI
from backend.services.intelligent_product_generator import intelligent_generator


class EnhancedConversationalAI(ConversationalAI):
    """Enhanced conversational AI with intelligent product generation and parallel processing."""
    
    def __init__(self):
        super().__init__()
        self.intent_patterns = {
            "greeting": [
                r"\b(hi|hello|hey|good morning|good afternoon|good evening)\b",
                r"\b(how are you|what's up|howdy)\b"
            ],
            "thanks": [
                r"\b(thank you|thanks|appreciate|grateful)\b"
            ],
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
                products = await intelligent_generator.generate_products_for_query(message)
                response = (
                    "No catalog matches. These sample products and prices are fictional."
                    if products else "No catalog matches. Try another category or a shorter search."
                )

        return {"response": response, "products": products, "intent": intent, "entities": entities}

    async def _analyze_intent_enhanced(self, message: str) -> str:
        """Enhanced intent analysis with multiple patterns."""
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
        """Enhanced entity extraction with intelligent mapping."""
        entities = {}
        message_lower = message.lower()
        
        # Enhanced category mapping
        category_mappings = {
            # Electronics
            "electronics": ["electronics", "electronic", "tech", "technology", "gadget", "device"],
            "audio": ["earphone", "headphone", "earbud", "speaker", "audio", "sound", "music"],
            "computer": ["laptop", "computer", "pc", "notebook", "desktop", "macbook"],
            "phone": ["phone", "smartphone", "mobile", "iphone", "android", "cell"],
            "camera": ["camera", "photo", "photography", "dslr", "mirrorless", "lens"],
            
            # Home & Living
            "home": ["home", "house", "living", "furniture", "decoration", "interior"],
            "lighting": ["light", "bulb", "lamp", "lighting", "led", "fixture"],
            "kitchen": ["kitchen", "cooking", "appliance", "utensil", "cutlery"],
            
            # Beauty & Personal Care
            "beauty": ["beauty", "makeup", "cosmetic", "skincare", "skin", "beauty"],
            "fragrance": ["perfume", "fragrance", "cologne", "scent", "aroma", "eau"],
            
            # Fashion & Clothing
            "fashion": ["fashion", "clothing", "clothes", "apparel", "wear", "outfit"],
            "shoes": ["shoe", "shoes", "footwear", "sneaker", "boot", "sandal"],
            "clothing": ["shirt", "pants", "dress", "jacket", "coat", "sweater"],
            
            # Sports & Fitness
            "sports": ["sports", "sport", "fitness", "gym", "exercise", "workout"],
            "running": ["running", "jogging", "marathon", "athletic", "runner"],
            
            # Books & Media
            "books": ["book", "books", "novel", "literature", "reading", "ebook"],
            "media": ["movie", "music", "game", "entertainment", "media"],
            
            # Health & Wellness
            "health": ["health", "medical", "wellness", "supplement", "vitamin"],
            "fitness": ["fitness", "exercise", "gym", "workout", "training"]
        }
        
        # Find category matches
        for category, keywords in category_mappings.items():
            for keyword in keywords:
                if keyword in message_lower:
                    entities["category"] = category.title()
                    break
        
        # Price extraction
        price_patterns = [
            r'\$(\d+(?:\.\d{2})?)',
            r'(\d+(?:\.\d{2})?)\s*dollars?',
            r'under\s*\$?(\d+)',
            r'below\s*\$?(\d+)',
            r'budget\s*\$?(\d+)',
            r'around\s*\$?(\d+)'
        ]
        
        for pattern in price_patterns:
            matches = re.findall(pattern, message_lower)
            if matches:
                try:
                    price = float(matches[0])
                    if "under" in message_lower or "below" in message_lower or "budget" in message_lower:
                        entities["price_max"] = price
                    elif "around" in message_lower:
                        entities["price_min"] = price * 0.8
                        entities["price_max"] = price * 1.2
                    else:
                        entities["price_target"] = price
                    break
                except ValueError:
                    continue
        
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
        return products or await asyncio.to_thread(self._broader_search, message)

    def _broader_search(self, message: str) -> List[Dict]:
        """Perform broader search when specific search fails."""
        try:
            from backend.database.database import get_db_context
            from backend.database.models import Product
            from sqlalchemy import or_
            
            with get_db_context() as db:
                # Extract individual words and search broadly
                words = message.lower().split()[:24]
                conditions = []
                
                for word in words:
                    if len(word) > 2:  # Skip short words
                        conditions.append(Product.title.ilike(f'%{word}%'))
                        conditions.append(Product.description.ilike(f'%{word}%'))
                
                if conditions:
                    products = db.query(Product).filter(or_(*conditions)).limit(10).all()
                    
                    results = []
                    for product in products:
                        results.append({
                            "id": str(product.id),
                            "title": product.title,
                            "description": product.description,
                            "category": product.category,
                            "price": product.price,
                            "rating": product.rating,
                            "score": 0.5  # Lower score for broader search
                        })
                    
                    return results
            
            return []
            
        except Exception as e:
            print(f"Error in broader search: {e}")
            return []


def get_enhanced_conversational_ai() -> EnhancedConversationalAI:
    """Get enhanced conversational AI instance."""
    return EnhancedConversationalAI()
