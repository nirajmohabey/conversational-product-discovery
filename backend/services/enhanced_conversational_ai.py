#!/usr/bin/env python3
"""
Enhanced Conversational AI with Intelligent Product Generation
Integrates free LLM capabilities and parallel processing
"""

import asyncio
import re
from typing import Dict, List, Optional, Any
from datetime import datetime
import concurrent.futures
from threading import Lock

from backend.services.conversational_ai import ConversationalAI
from backend.services.intelligent_product_generator import intelligent_generator
from backend.services.free_cloud_llm import free_cloud_llm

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
        
        # Thread pool for parallel processing
        self.thread_pool = concurrent.futures.ThreadPoolExecutor(max_workers=4)
        self.lock = Lock()
    
    async def process_message_enhanced(self, user_id: str, conversation_id: str, message: str) -> Dict[str, Any]:
        """Enhanced message processing with intelligent product generation."""
        try:
            # Parallel processing of different components
            tasks = [
                self._analyze_intent_enhanced(message),
                self._extract_entities_enhanced(message),
                self._search_products_enhanced(message),
                self._generate_contextual_response(message)
            ]
            
            # Execute all tasks in parallel
            intent, entities, search_results, contextual_response = await asyncio.gather(*tasks)
            
            # If no products found, generate intelligent products
            if not search_results:
                search_results = await self._generate_intelligent_products(message, entities)
            
            # Generate intelligent response
            response = await self._generate_intelligent_response(
                message, intent, entities, search_results, contextual_response
            )
            
            # Save conversation in parallel (non-blocking)
            asyncio.create_task(self._save_conversation_async(
                conversation_id, user_id, message, response, intent, entities, search_results
            ))
            
            return {
                "response": response,
                "products": search_results,
                "intent": intent,
                "entities": entities,
                "enhanced": True
            }
            
        except Exception as e:
            print(f"Error in enhanced processing: {e}")
            # Fallback to basic processing
            return await super().process_message(user_id, conversation_id, message)
    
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
        if intent_scores:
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
    
    async def _search_products_enhanced(self, message: str) -> List[Dict]:
        """Enhanced product search with intelligent fallback."""
        try:
            # Use the enhanced search from parent class
            entities = await self._extract_entities_enhanced(message)
            search_results = self._hybrid_product_search(message, entities, limit=10)
            
            # If still no results, try broader search
            if not search_results:
                search_results = await self._broader_search(message)
            
            return search_results
            
        except Exception as e:
            print(f"Error in enhanced search: {e}")
            return []
    
    async def _generate_intelligent_products(self, message: str, entities: Dict) -> List[Dict]:
        """Generate intelligent products when none are found."""
        try:
            print(f"Generating intelligent products for: {message}")
            
            # Generate products based on query
            generated_products = await intelligent_generator.generate_products_for_query(message, count=5)
            
            # Save generated products to database for future searches
            if generated_products:
                await intelligent_generator.save_generated_products(generated_products)
            
            return generated_products
            
        except Exception as e:
            print(f"Error generating intelligent products: {e}")
            return []
    
    async def _broader_search(self, message: str) -> List[Dict]:
        """Perform broader search when specific search fails."""
        try:
            from backend.database.database import get_db_context
            from backend.database.models import Product
            from sqlalchemy import or_
            
            with get_db_context() as db:
                # Extract individual words and search broadly
                words = message.lower().split()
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
    
    async def _generate_contextual_response(self, message: str) -> str:
        """Generate contextual response using free cloud LLM."""
        try:
            # Use free cloud LLM for intelligent response generation
            response = await free_cloud_llm.generate_smart_response(
                message, [], "search"
            )
            
            if response and len(response.strip()) > 10:
                return response.strip()
            else:
                # Fallback to simple contextual response
                message_lower = message.lower()
                
                if any(word in message_lower for word in ['light', 'bulb', 'lamp']):
                    return "I understand you're looking for lighting solutions. Let me find the best options for you."
                elif any(word in message_lower for word in ['perfume', 'fragrance', 'cologne']):
                    return "I'll help you discover some amazing fragrances that match your preferences."
                elif any(word in message_lower for word in ['earphone', 'headphone', 'audio']):
                    return "Let me find the perfect audio equipment for your needs."
                elif any(word in message_lower for word in ['laptop', 'computer']):
                    return "I'll help you find the ideal computer that fits your requirements."
                else:
                    return "I'll search for products that match what you're looking for."
                
        except Exception as e:
            return "Let me help you find what you need."
    
    async def _generate_intelligent_response(self, message: str, intent: str, entities: Dict, 
                                           products: List[Dict], contextual: str) -> str:
        """Generate intelligent response based on analysis."""
        try:
            if intent == "greeting":
                return "Hello! I'm here to help you discover amazing products. What are you looking for today?"
            
            elif intent == "thanks":
                return "You're welcome! I'm happy to help. Is there anything else you'd like to know about these products?"
            
            elif products:
                if len(products) == 1:
                    return f"Perfect! I found exactly what you're looking for: {products[0]['title']}. {contextual}"
                else:
                    return f"Great! I found {len(products)} excellent options for you. {contextual} Here are the best matches:"
            
            else:
                return f"I understand you're looking for {message}. While I don't have exact matches right now, I've generated some intelligent options that might interest you."
                
        except Exception as e:
            return "I found some products that might interest you!"
    
    async def _save_conversation_async(self, conversation_id: str, user_id: str, 
                                     user_message: str, ai_response: str, intent: str, 
                                     entities: Dict, products: List[Dict]):
        """Save conversation asynchronously without blocking."""
        try:
            self._save_message(
                conversation_id, user_id, user_message, ai_response, 
                intent, entities, products
            )
        except Exception as e:
            print(f"Error saving conversation: {e}")

# Global enhanced instance
def get_enhanced_conversational_ai() -> EnhancedConversationalAI:
    """Get enhanced conversational AI instance."""
    return EnhancedConversationalAI()
