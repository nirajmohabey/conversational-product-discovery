"""Ephemeral product examples drawn from local templates."""

import random
import uuid
from typing import Dict, List, Optional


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

    async def generate_products_for_query(self, query: str, count: int = 5) -> List[Dict]:
        """Return examples for recognized categories only. There is no persistence path."""
        template = self.product_templates.get(self._analyze_query_intent(query))
        if not template:
            return []
        return [self._generate_single_product(template, i + 1) for i in range(min(count, 5))]

    def _analyze_query_intent(self, query: str) -> Optional[str]:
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
        return None

    def _generate_single_product(self, template: Dict, variant: int) -> Dict:
        """Generate a single product with intelligent details."""
        # Select random template
        title_template = random.choice(template["templates"])
        description = random.choice(template["descriptions"])
        
        # Generate product details
        title = title_template.format(variant=f"(Variant {variant})")
        
        price = round(random.uniform(*template["price_range"]), 2)
        rating = round(random.uniform(*template["rating_range"]), 1)
        review_count = random.randint(*template["review_range"])
        
        return {
            "id": str(uuid.uuid4()),
            "title": f"Example · {title}",
            "description": description,
            "category": template["category"],
            "price": price,
            "rating": rating,
            "review_count": review_count,
            "generated": True  # Flag to indicate this was generated
        }


intelligent_generator = IntelligentProductGenerator()
