#!/usr/bin/env python3
"""
Intelligent Product Generator - Creates products when they don't exist
Uses free LLM models for intelligent product generation
"""

import asyncio
import aiohttp
import json
import uuid
from typing import List, Dict, Optional
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
import random
from backend.services.free_cloud_llm import free_cloud_llm

class IntelligentProductGenerator:
    """Generate intelligent products when they don't exist in the database."""
    
    def __init__(self):
        self.product_templates = {
            # Electronics
            "light_bulbs": {
                "category": "Home",
                "templates": [
                    "LED Smart Light Bulb {variant} - Energy Efficient",
                    "Philips Hue Smart Bulb {variant} - WiFi Connected", 
                    "GE Smart Light Bulb {variant} - Dimmable",
                    "Lutron Smart Bulb {variant} - Voice Controlled",
                    "TP-Link Smart Bulb {variant} - RGB Color Changing"
                ],
                "descriptions": [
                    "Smart LED light bulb with WiFi connectivity and voice control. Energy efficient with 50,000+ hour lifespan.",
                    "WiFi-enabled smart bulb with dimming and color changing capabilities. Works with Alexa and Google Assistant.",
                    "Smart light bulb with app control, scheduling, and energy monitoring. Perfect for home automation."
                ],
                "price_range": (15.99, 89.99),
                "rating_range": (4.2, 4.8),
                "review_range": (150, 2500)
            },
            
            "perfumes": {
                "category": "Fragrances", 
                "templates": [
                    "Luxury Perfume {variant} - Premium Fragrance",
                    "Designer Cologne {variant} - Long Lasting",
                    "Premium Eau de Parfum {variant} - Signature Scent",
                    "Exclusive Fragrance {variant} - Limited Edition",
                    "Artisan Perfume {variant} - Handcrafted"
                ],
                "descriptions": [
                    "Luxury perfume with notes of jasmine, rose, and sandalwood. Long-lasting fragrance perfect for special occasions.",
                    "Premium cologne with fresh citrus and woody notes. Designed for the modern professional.",
                    "Exclusive fragrance with unique blend of exotic spices and rare flowers. Limited edition release."
                ],
                "price_range": (45.99, 299.99),
                "rating_range": (4.0, 4.9),
                "review_range": (200, 1800)
            },
            
            "earphones": {
                "category": "Electronics",
                "templates": [
                    "Wireless Bluetooth Earbuds {variant} - Noise Cancelling",
                    "Premium Headphones {variant} - Studio Quality", 
                    "Sports Earbuds {variant} - Sweat Resistant",
                    "Gaming Headset {variant} - Surround Sound",
                    "Professional Earphones {variant} - Hi-Fi Audio"
                ],
                "descriptions": [
                    "Wireless earbuds with active noise cancellation and 30-hour battery life. Perfect for music and calls.",
                    "Premium headphones with studio-quality sound and comfortable over-ear design. Great for professionals.",
                    "Sports earbuds with secure fit and IPX7 water resistance. Perfect for workouts and outdoor activities."
                ],
                "price_range": (29.99, 399.99),
                "rating_range": (4.1, 4.9),
                "review_range": (300, 3500)
            },
            
            "laptops": {
                "category": "Electronics",
                "templates": [
                    "Gaming Laptop {variant} - High Performance",
                    "Business Laptop {variant} - Professional Grade",
                    "Student Laptop {variant} - Budget Friendly",
                    "Creative Laptop {variant} - Content Creation",
                    "Ultrabook {variant} - Portable Powerhouse"
                ],
                "descriptions": [
                    "High-performance gaming laptop with dedicated graphics and fast SSD storage. Perfect for gaming and content creation.",
                    "Professional business laptop with long battery life and security features. Ideal for corporate use.",
                    "Budget-friendly student laptop with good performance and reliability. Great for school and light gaming."
                ],
                "price_range": (599.99, 2999.99),
                "rating_range": (4.0, 4.8),
                "review_range": (100, 1200)
            }
        }
        
        # Free LLM endpoints (no API costs)
        self.llm_endpoints = [
            "https://api-inference.huggingface.co/models/microsoft/DialoGPT-medium",
            "https://api-inference.huggingface.co/models/facebook/blenderbot-400M-distill",
            "https://api-inference.huggingface.co/models/google/flan-t5-base"
        ]
    
    async def generate_products_for_query(self, query: str, count: int = 5) -> List[Dict]:
        """Generate intelligent products for a user query."""
        try:
            # Determine product type from query
            product_type = self._analyze_query_intent(query)
            
            if product_type in self.product_templates:
                return await self._generate_products_parallel(product_type, count)
            else:
                return await self._generate_custom_products(query, count)
                
        except Exception as e:
            # Error generating products
            return []
    
    def _analyze_query_intent(self, query: str) -> str:
        """Analyze query to determine product type."""
        query_lower = query.lower()
        
        # Light-related products
        if any(word in query_lower for word in ['light', 'bulb', 'lamp', 'lighting', 'led']):
            return 'light_bulbs'
        
        # Fragrance products  
        elif any(word in query_lower for word in ['perfume', 'fragrance', 'cologne', 'scent']):
            return 'perfumes'
        
        # Audio products
        elif any(word in query_lower for word in ['earphone', 'headphone', 'earbud', 'speaker', 'audio']):
            return 'earphones'
        
        # Computer products
        elif any(word in query_lower for word in ['laptop', 'computer', 'pc', 'notebook']):
            return 'laptops'
        
        # Default to general electronics
        else:
            return 'earphones'  # Default fallback
    
    async def _generate_products_parallel(self, product_type: str, count: int) -> List[Dict]:
        """Generate products in parallel for better performance."""
        template = self.product_templates[product_type]
        
        # Create tasks for parallel generation
        tasks = []
        for i in range(count):
            task = self._generate_single_product(template, i + 1)
            tasks.append(task)
        
        # Execute all tasks in parallel
        products = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Filter out any exceptions and return valid products
        valid_products = []
        for product in products:
            if isinstance(product, dict):
                valid_products.append(product)
        
        return valid_products
    
    async def _generate_single_product(self, template: Dict, variant: int) -> Dict:
        """Generate a single product with intelligent details."""
        # Select random template
        title_template = random.choice(template["templates"])
        description = random.choice(template["descriptions"])
        
        # Generate product details
        title = title_template.format(variant=f"(Variant {variant})")
        
        price = round(random.uniform(*template["price_range"]), 2)
        rating = round(random.uniform(*template["rating_range"]), 1)
        review_count = random.randint(*template["review_range"])
        
        # Generate additional intelligent details
        additional_features = await self._generate_product_features(title, description)
        
        return {
            "id": str(uuid.uuid4()),
            "title": title,
            "description": f"{description} {additional_features}",
            "category": template["category"],
            "price": price,
            "rating": rating,
            "review_count": review_count,
            "image_url": f"https://via.placeholder.com/300x300?text={template['category'].replace(' ', '+')}",
            "in_stock": True,
            "generated": True  # Flag to indicate this was generated
        }
    
    async def _generate_product_features(self, title: str, description: str) -> str:
        """Generate additional product features using advanced LLM."""
        try:
            # Extract product type from title
            product_type = self._extract_product_type_from_title(title)
            
            # Generate intelligent features using free cloud LLM
            features = await free_cloud_llm.generate_product_features(product_type, title)
            
            # Convert features list to description
            if features and len(features) > 0:
                feature_text = ". ".join(features[:3])  # Take top 3 features
                return f"Features {feature_text.lower()}."
            else:
                # Fallback to template-based approach
                fallback_features = [
                    "Features advanced technology and premium materials.",
                    "Includes warranty and customer support.",
                    "Compatible with popular devices and platforms.",
                    "Easy setup and user-friendly interface.",
                    "Environmentally friendly and energy efficient."
                ]
                return random.choice(fallback_features)
            
        except Exception as e:
            return "High-quality product with excellent customer reviews."
    
    def _extract_product_type_from_title(self, title: str) -> str:
        """Extract product type from title for better LLM context."""
        title_lower = title.lower()
        
        if any(word in title_lower for word in ["bulb", "light", "lamp"]):
            return "light_bulbs"
        elif any(word in title_lower for word in ["perfume", "fragrance", "cologne"]):
            return "perfumes"
        elif any(word in title_lower for word in ["earphone", "headphone", "earbud"]):
            return "earphones"
        elif any(word in title_lower for word in ["laptop", "computer"]):
            return "laptops"
        else:
            return "electronics"
    
    async def _generate_custom_products(self, query: str, count: int) -> List[Dict]:
        """Generate custom products for unknown queries."""
        products = []
        
        for i in range(count):
            product = {
                "id": str(uuid.uuid4()),
                "title": f"Smart {query.title()} Product (Variant {i+1})",
                "description": f"High-quality {query} with advanced features and modern design. Perfect for your needs.",
                "category": "Electronics",
                "price": round(random.uniform(29.99, 299.99), 2),
                "rating": round(random.uniform(4.0, 4.8), 1),
                "review_count": random.randint(100, 1500),
                "image_url": f"https://via.placeholder.com/300x300?text={query.replace(' ', '+')}",
                "in_stock": True,
                "generated": True
            }
            products.append(product)
        
        return products
    
    async def save_generated_products(self, products: List[Dict]) -> bool:
        """Persist generated products with embeddings for semantic search."""
        try:
            from backend.database.database import get_db_context
            from backend.database.models import Product
            from backend.services.embedding_service import get_embedding_service
            from backend.services.semantic_search import get_semantic_search

            embedder = get_embedding_service()
            with get_db_context() as db:
                for product_data in products:
                    title = product_data["title"]
                    desc = product_data.get("description") or ""
                    cat = product_data.get("category") or ""
                    text = f"{title} {title} {cat} {desc}"
                    vec = embedder.encode(text)[0].astype(float).tolist()
                    product = Product(
                        id=product_data["id"],
                        title=title,
                        description=desc,
                        category=cat,
                        subcategory=product_data.get("subcategory"),
                        price=product_data.get("price"),
                        rating=product_data.get("rating"),
                        review_count=product_data.get("review_count", 0),
                        image_url=product_data.get("image_url"),
                        metadata_json={"generated": True},
                        embedding_vector=vec,
                    )
                    db.add(product)
            get_semantic_search().invalidate_cache()
            return True
        except Exception:
            return False

# Global instance
intelligent_generator = IntelligentProductGenerator()
