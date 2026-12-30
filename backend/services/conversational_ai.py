"""
Conversational AI service for natural language product discovery.
"""
from typing import List, Dict, Optional
import re
from datetime import datetime

from backend.services.semantic_search import get_semantic_search
from backend.database.database import get_db_context
from backend.database.models import Conversation, Message, User
from backend.config import get_settings
from backend.services.query_parsing import search_words, topic_categories

settings = get_settings()


class ConversationalAI:
    """Conversational AI for product discovery."""
    
    def __init__(self):
        self.semantic_search = get_semantic_search()
        self.intent_patterns = self._initialize_intent_patterns()
    
    def _initialize_intent_patterns(self) -> Dict:
        """Initialize regex patterns for intent detection."""
        return {
            "search": [
                r"(looking for|find|search|show me|need|want)",
                r"(do you have|any|where can i find)"
            ],
            "price_query": [
                r"(how much|price|cost|cheap|expensive|budget|under \$?\d+)",
            ],
            "recommendation": [
                r"(recommend|suggest|what should|best|top|popular)",
            ],
            "comparison": [
                r"(compare|difference|versus|vs|better|which one)",
            ],
            "greeting": [
                r"(hello|hi|hey|greetings|good morning|good evening)",
            ],
            "thanks": [
                r"(thank|thanks|appreciate|great|perfect)",
            ]
        }
    
    def detect_intent(self, message: str) -> str:
        """
        Detect user intent from message.
        
        Args:
            message: User message
            
        Returns:
            Intent type
        """
        message_lower = message.lower()
        
        for intent, patterns in self.intent_patterns.items():
            for pattern in patterns:
                if re.search(pattern, message_lower):
                    return intent
        
        return "search"  # Default to search
    
    def extract_entities(self, message: str) -> Dict:
        """
        Extract entities like price range, category, etc.
        
        Args:
            message: User message
            
        Returns:
            Dictionary of extracted entities
        """
        entities = {}
        message_lower = message.lower()
        
        # Extract price range
        price_match = re.search(r'\$?(\d+(?:,\d+)?(?:\.\d+)?)\s*(?:to|-)\s*\$?(\d+(?:,\d+)?(?:\.\d+)?)', message)
        if price_match:
            entities["price_min"] = float(price_match.group(1).replace(",", ""))
            entities["price_max"] = float(price_match.group(2).replace(",", ""))
        else:
            under_match = re.search(r'under\s*\$?(\d+(?:,\d+)?(?:\.\d+)?)', message_lower)
            if under_match:
                entities["price_max"] = float(under_match.group(1).replace(",", ""))
        
        # Extract common categories - removed shoes mapping to prevent incorrect filtering
        categories = {
            "electronics": "Electronics",
            "clothing": "Fashion", 
            "books": "Books",
            "home": "Home",
            "sports": "Sports",
            "toys": "Toys",
            "beauty": "Beauty",
            "jewelry": "Jewelery",
            "watches": "Fashion",
            "phones": "Electronics",
            "laptops": "Electronics"
            # Note: "shoes" mapping removed to allow cross-category search
        }
        for keyword, category in categories.items():
            if keyword in message_lower:
                entities["category"] = category
                # Mapped keyword to category for better search results
                break
        
        return entities
    
    def generate_response(self, message: str, search_results: List[Dict], 
                         intent: str) -> str:
        """
        Generate natural language response.
        
        Args:
            message: User message
            search_results: Product search results
            intent: Detected intent
            
        Returns:
            AI response
        """
        if intent == "greeting":
            return ("Hello! I'm your AI shopping assistant. I can help you find products, "
                   "compare options, and give recommendations. What are you looking for today?")
        
        if intent == "thanks":
            return "You're welcome! Is there anything else I can help you find?"
        
        if not search_results:
            # Provide more helpful fallback responses
            message_lower = message.lower()
            
            # Check for specific product types and suggest alternatives
            if any(word in message_lower for word in ["headphone", "earphone", "audio"]):
                return ("I don't see any headphones in our current inventory, but I can help you find "
                       "other audio products or electronics. Would you like to see our electronics "
                       "category or try a different search?")
            
            elif any(word in message_lower for word in ["laptop", "computer", "pc"]):
                return ("I don't have laptops in stock right now, but I can show you other electronics "
                       "like smart watches, cameras, or gaming equipment. What type of device are you "
                       "most interested in?")
            
            elif any(word in message_lower for word in ["yoga", "fitness", "exercise"]):
                return ("I don't see yoga equipment in our current selection, but I have great sports "
                       "products like running shoes and fitness accessories. Would you like to see "
                       "what's available in our sports category?")
            
            elif any(word in message_lower for word in ["cheap", "cheapest", "budget", "under"]):
                return ("I understand you're looking for budget-friendly options. While I don't have "
                       "exact matches for your price range, I can show you our most affordable products "
                       "across different categories. Would you like to see our best deals?")
            
            else:
                return ("I don't have products matching that exact description, but I'd be happy to "
                       "show you our available products. You can browse by category or try searching "
                       "for something similar. What type of product interests you most?")
        
        # Generate response based on results
        num_results = len(search_results)
        response = f"I found {num_results} product{'s' if num_results != 1 else ''} for you:\n\n"
        
        for i, product in enumerate(search_results[:5], 1):
            title = product.get("title", "Unknown")
            price = product.get("price", 0)
            rating = product.get("rating", 0)
            score = product.get("score", 0)
            
            response += f"{i}. **{title}**\n"
            if price:
                response += f"   💰 Price: ${price:.2f}\n"
            if rating:
                response += f"   ⭐ Rating: {rating:.1f}/5.0\n"
            response += f"   📊 Match: {score*100:.0f}%\n\n"
        
        if num_results > 5:
            response += f"... and {num_results - 5} more results.\n\n"
        
        response += "Would you like more details on any of these products?"
        
        return response
    
    def process_message(self, user_id: str, conversation_id: str, 
                       message: str) -> Dict:
        """
        Process user message and generate response.
        
        Args:
            user_id: User ID
            conversation_id: Conversation ID
            message: User message
            
        Returns:
            Response dictionary with AI reply and products
        """
        # Processing user message for intent and entities
        # Detect intent and extract entities
        intent = self.detect_intent(message)
        entities = self.extract_entities(message)
        # Intent detected and entities extracted
        
        # Get conversation context
        context = self._get_conversation_context(conversation_id)
        
        # Handle greeting
        if intent == "greeting":
            response_text = self.generate_response(message, [], intent)
            self._save_message(conversation_id, user_id, message, response_text, intent, entities, [])
            return {
                "response": response_text,
                "products": [],
                "intent": intent
            }
        
        # Handle thanks
        if intent == "thanks":
            response_text = self.generate_response(message, [], intent)
            self._save_message(conversation_id, user_id, message, response_text, intent, entities, [])
            return {
                "response": response_text,
                "products": [],
                "intent": intent
            }
        
        search_results = self._hybrid_product_search(message, entities, limit=10)
        
        # Filter by price if specified
        if "price_min" in entities or "price_max" in entities:
            search_results = self._filter_by_price(
                search_results,
                entities.get("price_min"),
                entities.get("price_max")
            )
        
        # Generate response
        response_text = self.generate_response(message, search_results, intent)
        
        # Save conversation
        self._save_message(conversation_id, user_id, message, response_text, intent, entities, search_results)
        
        return {
            "response": response_text,
            "products": search_results,
            "intent": intent,
            "entities": entities
        }
    
    def _direct_database_search(self, query: str, entities: Dict, limit: int = 10) -> List[Dict]:
        """Direct database search using keyword matching when vector search fails."""
        try:
            from backend.database.database import get_db_context
            from backend.database.models import Product
            from sqlalchemy import func, or_
            
            with get_db_context() as db:
                # Build search query
                search_query = self._within_price(db.query(Product), entities)
                
                # Extract keywords from query
                keywords = query.lower().split()
                
                # Filter by the topic's categories if any were named
                categories = topic_categories(entities.get("topics", []))
                if categories:
                    search_query = search_query.filter(func.lower(Product.category).in_(categories))
                
                # Search in title and description
                conditions = []
                for keyword in keywords:
                    conditions.append(Product.title.ilike(f'%{keyword}%'))
                    conditions.append(Product.description.ilike(f'%{keyword}%'))
                    conditions.append(Product.category.ilike(f'%{keyword}%'))
                
                if conditions:
                    search_query = search_query.filter(or_(*conditions))
                
                # Order by rating and review count for relevance
                products = search_query.order_by(
                    Product.rating.desc(),
                    Product.review_count.desc()
                ).limit(limit).all()
                
                # Convert to result format
                results = []
                for product in products:
                    # Calculate relevance score - prioritize title matches heavily
                    score = 0.0  # Start with zero
                    
                    title_lower = product.title.lower()
                    description_lower = (product.description or "").lower()
                    category_lower = (product.category or "").lower()
                    
                    has_title_match = False
                    
                    for keyword in keywords:
                        # TITLE MATCHES (highest priority - 10x more important than description)
                        if keyword in title_lower:
                            has_title_match = True
                            if keyword == title_lower.strip():  # Exact full match
                                score += 1.0
                            elif title_lower.startswith(keyword) or title_lower.endswith(keyword):
                                score += 0.8
                            else:  # Contains keyword
                                score += 0.6
                        
                        # DESCRIPTION MATCHES (low priority - only if found in title too)
                        elif keyword in description_lower:
                            score += 0.05  # Very low score for description-only matches
                        
                        # CATEGORY MATCHES (medium priority)
                        if keyword in category_lower:
                            score += 0.3
                    
                    # Only boost for category if there's a title match
                    if has_title_match and entities.get("category") and product.category == entities["category"]:
                        score += 0.1
                    
                    # Small boost for high ratings (only if there's a title match)
                    if has_title_match and product.rating and product.rating > 4.0:
                        score += 0.05
                    
                    results.append({
                        "id": str(product.id),
                        "title": product.title,
                        "description": product.description,
                        "category": product.category,
                        "price": product.price,
                        "rating": product.rating,
                        "score": min(score, 1.0)
                    })
                
                # Sort results by score (highest first)
                results.sort(key=lambda x: x["score"], reverse=True)
                
                return results
                
        except Exception as e:
            # Error in direct database search - using empty results
            return []
    
    def _improved_database_search(self, query: str, entities: Dict, limit: int = 10) -> List[Dict]:
        """Improved search with intelligent keyword mapping and better scoring."""
        try:
            from backend.database.database import get_db_context
            from backend.database.models import Product
            from sqlalchemy import or_, and_
            
            with get_db_context() as db:
                # Extract keywords from query
                keywords = query.lower().split()
                
                # Map common search terms to product categories and synonyms
                search_mappings = {
                    # Electronics and Audio
                    "earphones": ["Electronics", "earphone", "headphone", "earbud", "audio"],
                    "headphones": ["Electronics", "headphone", "earphone", "audio"],
                    "earbuds": ["Electronics", "earbud", "earphone", "audio"],
                    "speakers": ["Electronics", "speaker", "audio"],
                    "phones": ["Electronics", "phone", "smartphone", "mobile"],
                    "smartphones": ["Electronics", "smartphone", "phone", "mobile"],
                    "laptops": ["Electronics", "laptop", "notebook", "computer"],
                    "computers": ["Electronics", "computer", "laptop", "pc"],
                    "cameras": ["Electronics", "camera", "photo", "photography"],
                    
                    # Beauty and Fragrance
                    "perfumes": ["Fragrances", "perfume", "fragrance", "cologne", "scent"],
                    "fragrances": ["Fragrances", "fragrance", "perfume", "scent"],
                    "cologne": ["Fragrances", "cologne", "perfume", "fragrance"],
                    "makeup": ["Beauty", "makeup", "cosmetics", "beauty"],
                    "lipstick": ["Beauty", "lipstick", "makeup", "cosmetics"],
                    "skincare": ["Beauty", "skincare", "skin", "beauty"],
                    
                    # Home and Lighting
                    "light": ["Home", "light", "lighting", "lamp"],
                    "bulbs": ["Home", "bulb", "light", "lighting"],
                    "lamps": ["Home", "lamp", "light", "lighting"],
                    "lights": ["Home", "light", "lighting", "lamp"],
                    "lighting": ["Home", "lighting", "light", "lamp"],
                    "lightbulb": ["Home", "bulb", "light", "lighting"],
                    "lightbulbs": ["Home", "bulb", "light", "lighting"],
                    
                    # Clothing and Fashion
                    "shoes": ["Sports", "Fashion", "shoe", "footwear", "sneaker"],
                    "clothing": ["Fashion", "clothing", "clothes", "apparel"],
                    "dresses": ["Fashion", "dress", "clothing"],
                    "shirt": ["Fashion", "Men'S Clothing", "Mens-Shirts", "Women'S Clothing", "shirt", "shirts", "clothing", "top", "dress shirt", "casual shirt", "formal shirt"],
                    "shirts": ["Fashion", "Men'S Clothing", "Mens-Shirts", "Women'S Clothing", "shirt", "shirts", "clothing", "top", "dress shirt", "casual shirt", "formal shirt"],
                    "pants": ["Fashion", "pant", "trouser", "clothing"],
                    
                    # Sports and Fitness
                    "running": ["Sports", "running", "athletic", "sport"],
                    "gym": ["Sports", "gym", "fitness", "workout"],
                    "fitness": ["Sports", "fitness", "gym", "workout"],
                    
                    # Books and Media
                    "books": ["Books", "book", "reading", "literature"],
                    "novels": ["Books", "novel", "book", "fiction"],
                    
                    # Furniture
                    "chairs": ["Furniture", "chair", "seating"],
                    "tables": ["Furniture", "table", "dining"],
                    "sofas": ["Furniture", "sofa", "couch", "seating"],
                }
                
                # Determine target categories and search terms
                target_categories = []
                search_terms = []
                
                # Check if any keyword matches our mappings
                for keyword in keywords:
                    if keyword in search_mappings:
                        mapping = search_mappings[keyword]
                        target_categories.extend(mapping[1:])  # Skip first element (main category)
                        search_terms.extend(mapping[1:])
                    else:
                        search_terms.append(keyword)
                
                # If no mappings found, use original keywords
                if not search_terms:
                    search_terms = keywords
                
                # Build search query with OR logic for broader matching
                search_query = db.query(Product)
                
                # Create search conditions - use OR logic for better recall
                all_conditions = []
                
                for term in search_terms:
                    term_conditions = []
                    term_conditions.append(Product.title.ilike(f'%{term}%'))
                    term_conditions.append(Product.description.ilike(f'%{term}%'))
                    all_conditions.append(or_(*term_conditions))
                
                # Apply search conditions with OR logic for better recall
                if all_conditions:
                    search_query = search_query.filter(or_(*all_conditions))
                
                # Also search in target categories if we have them
                if target_categories:
                    category_conditions = []
                    for cat in target_categories:
                        category_conditions.append(Product.category == cat)
                    # Use OR with the main search conditions
                    search_query = search_query.filter(or_(*category_conditions))
                
                # Get products
                products = search_query.order_by(
                    Product.rating.desc(),
                    Product.review_count.desc()
                ).limit(limit * 5).all()  # Get more to filter better
                
                # Score and filter results
                results = []
                for product in products:
                    score = self._calculate_improved_search_score(product, search_terms, target_categories, keywords)
                    
                    # Only include products with meaningful scores
                    if score > 0.05:  # Lower threshold for better recall
                        results.append({
                            "id": str(product.id),
                            "title": product.title,
                            "description": product.description,
                            "category": product.category,
                            "price": product.price,
                            "rating": product.rating,
                            "score": score
                        })
                
                # Sort by score and return top results
                results.sort(key=lambda x: x["score"], reverse=True)
                return results[:limit]
                
        except Exception as e:
            # Error in improved search - fallback to basic search
            return self._direct_database_search(query, entities, limit)
    
    def _calculate_improved_search_score(self, product, search_terms, target_categories, original_keywords):
        """Calculate relevance score for a product using improved algorithm."""
        score = 0.0
        title_lower = product.title.lower()
        description_lower = (product.description or "").lower()
        category_lower = (product.category or "").lower()
        
        # Special handling for shirt searches - prioritize actual shirts over t-shirts
        if any(keyword in ["shirt", "shirts"] for keyword in original_keywords):
            # Boost for actual shirt types (dress shirt, casual shirt, formal shirt)
            if any(shirt_type in title_lower for shirt_type in ["dress shirt", "casual shirt", "formal shirt", "button-up", "button down", "oxford", "business shirt", "polo shirt", "flannel shirt", "denim shirt", "hawaiian shirt", "work shirt"]):
                score += 5.0  # Very high score for real shirts
            # Lower score for t-shirts when searching for "shirt"
            elif "t-shirt" in title_lower or "tee" in title_lower:
                score += 0.1  # Very low score for t-shirts
            # Regular shirt matches (not t-shirts)
            elif "shirt" in title_lower and "t-shirt" not in title_lower and "tee" not in title_lower:
                score += 3.0  # Good score for regular shirts
        
        # Check for exact phrase matches in title (highest score)
        full_query = " ".join(original_keywords).lower()
        if full_query in title_lower:
            score += 2.0
        
        # Check for individual term matches in title
        for term in search_terms:
            if term in title_lower:
                # Exact word match
                if f" {term} " in f" {title_lower} " or title_lower.startswith(f"{term} ") or title_lower.endswith(f" {term}"):
                    score += 1.0
                else:
                    score += 0.5  # Partial match
        
        # Check for original keyword matches in title (boost)
        for keyword in original_keywords:
            if keyword in title_lower:
                score += 0.3
        
        # Check for category relevance
        if target_categories:
            for cat in target_categories:
                if cat.lower() in category_lower:
                    score += 0.3
        
        # Check for term matches in description (lower weight)
        for term in search_terms:
            if term in description_lower:
                score += 0.1
        
        # Boost for high ratings
        if product.rating and product.rating > 4.0:
            score += 0.2
        
        return min(score, 2.0)  # Cap at 2.0

    def _hybrid_product_search(self, query: str, entities: Dict, limit: int = 10) -> List[Dict]:
        """
        Primary: semantic search over stored embeddings.
        Fallback / supplement: keyword scoring when the catalog has few or no embeddings.
        """
        limits = {key: entities.get(key) for key in ("price_min", "price_max")}
        semantic_results = self.semantic_search.search(
            query,
            limit=limit,
            category_filter=self.semantic_search.known_categories(
                topic_categories(entities.get("topics", []))
            ),
            **limits,
        )
        if len(semantic_results) >= limit:
            return semantic_results[:limit]

        keyword_results = self._simple_effective_search(query, entities, limit=limit * 2)
        seen = {r["id"] for r in semantic_results}
        merged = list(semantic_results)
        for item in keyword_results:
            if item["id"] in seen:
                continue
            adjusted = dict(item)
            raw = float(adjusted.get("score") or 0.0)
            adjusted["score"] = max(0.0, min(1.0, raw / 3.0))
            merged.append(adjusted)
            seen.add(item["id"])
            if len(merged) >= limit:
                break
        merged.sort(key=lambda x: x.get("score", 0.0), reverse=True)
        return merged[:limit]

    def _simple_effective_search(self, query: str, entities: Dict, limit: int = 10) -> List[Dict]:
        """Simple but effective search with direct keyword matching and smart scoring."""
        try:
            from backend.database.database import get_db_context
            from backend.database.models import Product
            from sqlalchemy import func, or_
            
            with get_db_context() as db:
                keywords = search_words(query)
                if not keywords:
                    return []
                
                # Map specific search terms to categories and search terms
                search_mappings = {
                    "perfumes": ("Fragrances", ["perfume", "fragrance", "cologne", "scent"]),
                    "fragrances": ("Fragrances", ["perfume", "fragrance", "cologne", "scent"]),
                    "cologne": ("Fragrances", ["perfume", "fragrance", "cologne", "scent"]),
                    "earphones": ("Electronics", ["earphone", "headphone", "earbud", "audio"]),
                    "headphones": ("Electronics", ["headphone", "earphone", "earbud", "audio"]),
                    "earbuds": ("Electronics", ["earbud", "earphone", "headphone", "audio"]),
                    "speakers": ("Electronics", ["speaker", "audio"]),
                    "phones": ("Electronics", ["phone", "smartphone", "mobile"]),
                    "smartphones": ("Electronics", ["smartphone", "phone", "mobile"]),
                    "laptops": ("Electronics", ["laptop", "notebook", "computer"]),
                    "computers": ("Electronics", ["computer", "laptop", "pc"]),
                    "cameras": ("Electronics", ["camera", "photo", "photography"]),
                    "light": ("Home", ["light", "lighting", "lamp"]),
                    "bulbs": ("Home", ["bulb", "light", "lighting"]),
                    "lamps": ("Home", ["lamp", "light", "lighting"]),
                    "lighting": ("Home", ["lighting", "light", "lamp"]),
                    "shoes": ("Sports", ["shoe", "footwear", "sneaker"]),
                    "shirt": ("Fashion", ["dress shirt", "casual shirt", "formal shirt", "button-down", "oxford", "business shirt", "polo shirt", "flannel shirt", "denim shirt", "hawaiian shirt", "work shirt", "shirt", "shirts"]),
                    "shirts": ("Fashion", ["dress shirt", "casual shirt", "formal shirt", "button-down", "oxford", "business shirt", "polo shirt", "flannel shirt", "denim shirt", "hawaiian shirt", "work shirt", "shirt", "shirts"]),
                    "running": ("Sports", ["running", "athletic", "sport"]),
                    "books": ("Books", ["book", "reading", "literature"]),
                    "makeup": ("Beauty", ["makeup", "cosmetics"]),
                    "skincare": ("Beauty", ["skincare", "skin"])
                }
                
                # Check if any keyword maps to a specific category and get search terms
                target_category = None
                search_terms = []
                
                for keyword in keywords:
                    if keyword in search_mappings:
                        target_category, terms = search_mappings[keyword]
                        search_terms.extend(terms)
                        break
                    else:
                        search_terms.append(keyword)
                
                # If no mappings found, use original keywords
                if not search_terms:
                    search_terms = keywords
                
                # Enhanced search with intelligent keyword mapping
                
                # Use only the most important search terms to avoid complex OR queries
                key_terms = search_terms[:5]
                conditions = []
                for term in key_terms:
                    conditions.append(Product.title.ilike(f'%{term}%'))
                    conditions.append(Product.description.ilike(f'%{term}%'))
                search_query = self._within_price(db.query(Product), entities).filter(or_(*conditions))

                def top_rated(rows):
                    return rows.order_by(
                        Product.rating.desc(),
                        Product.review_count.desc()
                    ).limit(limit * 3).all()

                # Prefer the topic's categories, but only if the catalog uses their names
                categories = topic_categories(entities.get("topics", []))
                products = top_rated(
                    search_query.filter(func.lower(Product.category).in_(categories))
                ) if categories else []
                if not products:
                    products = top_rated(search_query)
                
                # Score results based on relevance
                results = []
                for product in products:
                    score = self._calculate_simple_search_score(product, search_terms, target_category)
                    
                    if score > 0.1:  # Only include relevant results
                        results.append({
                            "id": str(product.id),
                            "title": product.title,
                            "description": product.description,
                            "category": product.category,
                            "price": product.price,
                            "rating": product.rating,
                            "score": score
                        })
                
                # Sort by score and return top results
                results.sort(key=lambda x: x["score"], reverse=True)
                return results[:limit]
                
        except Exception as e:
            # Error in simple search - fallback to basic search
            return self._direct_database_search(query, entities, limit)
    
    def _calculate_simple_search_score(self, product, keywords, target_category):
        """Calculate simple relevance score."""
        score = 0.0
        title_lower = product.title.lower()
        description_lower = (product.description or "").lower()
        
        # Special handling for shirt searches - prioritize actual shirts over t-shirts
        if any(keyword in ["shirt", "shirts"] for keyword in keywords):
            # Boost for actual shirt types (dress shirt, casual shirt, formal shirt)
            if any(shirt_type in title_lower for shirt_type in ["dress shirt", "casual shirt", "formal shirt", "button-down", "oxford", "business shirt", "polo shirt", "flannel shirt", "denim shirt", "hawaiian shirt", "work shirt", "linen casual shirt"]):
                score += 10.0  # Very high score for real shirts
            # Lower score for t-shirts when searching for "shirt"
            elif "t-shirt" in title_lower or "tee" in title_lower or "tshirt" in title_lower:
                score += 0.01  # Very very low score for t-shirts
            # Regular shirt matches (not t-shirts)
            elif "shirt" in title_lower and "t-shirt" not in title_lower and "tee" not in title_lower and "tshirt" not in title_lower:
                score += 5.0  # Good score for regular shirts
        
        # Check for exact keyword matches in title (highest score)
        for keyword in keywords:
            if keyword in title_lower:
                # Exact word match
                if f" {keyword} " in f" {title_lower} " or title_lower.startswith(f"{keyword} ") or title_lower.endswith(f" {keyword}"):
                    score += 2.0
                else:
                    score += 1.0  # Partial match
        
        # Check for keyword matches in description
        for keyword in keywords:
            if keyword in description_lower:
                score += 0.3
        
        # Boost for target category match
        if target_category and product.category == target_category:
            score += 1.0
        
        # Boost for high ratings
        if product.rating and product.rating > 4.0:
            score += 0.5
        
        return min(score, 3.0)  # Cap at 3.0
    
    @staticmethod
    def _within_price(query, entities: Dict):
        """Limit a product query to the stated prices, before any row limit applies."""
        from backend.database.models import Product

        if entities.get("price_min") is not None:
            query = query.filter(Product.price >= entities["price_min"])
        if entities.get("price_max") is not None:
            query = query.filter(Product.price <= entities["price_max"])
        return query

    def _filter_by_price(self, products: List[Dict], 
                        price_min: Optional[float] = None,
                        price_max: Optional[float] = None) -> List[Dict]:
        """Filter products by price range."""
        filtered = []
        for product in products:
            price = product.get("price", 0)
            if price:
                if price_min and price < price_min:
                    continue
                if price_max and price > price_max:
                    continue
            filtered.append(product)
        return filtered
    
    def _get_conversation_context(self, conversation_id: str) -> List[Dict]:
        """Get conversation history for context."""
        with get_db_context() as db:
            conversation = db.query(Conversation).filter(
                Conversation.id == conversation_id
            ).first()
            
            if not conversation:
                return []
            
            messages = db.query(Message).filter(
                Message.conversation_id == conversation.id
            ).order_by(Message.timestamp.desc()).limit(settings.max_conversation_history).all()
            
            return [{"role": msg.role, "content": msg.content} for msg in reversed(messages)]
    
    def _save_message(self, conversation_id: str, user_id: str, 
                     user_message: str, ai_response: str, 
                     intent: str = "unknown", entities: Dict = None, 
                     search_results: List = None, metadata: Optional[Dict] = None):
        """Save messages to database."""
        try:
            # Set defaults
            if entities is None:
                entities = {}
            if search_results is None:
                search_results = []
                
            with get_db_context() as db:
                # Get or create user
                user = db.query(User).filter(User.username == user_id).first()
                if not user:
                    user = User(username=user_id, email=f"{user_id}@example.com")
                    db.add(user)
                    db.flush()
                
                # Get or create conversation
                conversation = None
                if conversation_id:
                    conversation = db.query(Conversation).filter(
                        Conversation.id == conversation_id
                    ).first()
                
                if not conversation:
                    conversation = Conversation(
                        user_id=user.id
                    )
                    db.add(conversation)
                    db.flush()
                    conversation_id = conversation.id
                
                # Save user message
                user_msg = Message(
                    conversation_id=conversation.id,
                    role="user",
                    content=user_message,
                    metadata_json=metadata or {}
                )
                db.add(user_msg)
                
                # Save AI response with context
                ai_metadata = {
                    "intent": intent,
                    "entities": entities,
                    "products_found": len(search_results) if search_results else 0
                }
                ai_msg = Message(
                    conversation_id=conversation.id,
                    role="assistant",
                    content=ai_response,
                    metadata_json=ai_metadata
                )
                db.add(ai_msg)
                
                # Update conversation timestamp and context
                conversation.last_message_at = datetime.utcnow()
                conversation.context = {
                    "last_intent": intent,
                    "last_entities": entities,
                    "products_found": len(search_results) if search_results else 0,
                    "conversation_turn": len(conversation.messages) + 1
                }
                
        except Exception as e:
            # Error saving message - continuing without saving
            pass


def get_conversational_ai() -> ConversationalAI:
    """Create a fresh instance of conversational AI (no caching)."""
    import datetime
    # Creating new ConversationalAI instance for fresh state
    return ConversationalAI()

# Force reload