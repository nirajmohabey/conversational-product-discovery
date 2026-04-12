#!/usr/bin/env python3
"""
Optional remote text generation via Hugging Face Inference API.

- No API keys are embedded in the repo.
- Set HUGGINGFACE_API_TOKEN (or HF_TOKEN) for more reliable HF access.
- Set DEEPAI_API_KEY only if you want DeepAI in the fallback chain.
"""

import asyncio
import json
import os
import time
from typing import Any, Dict, List, Optional

import aiohttp


class FreeCloudLLMService:
    """Best-effort HTTP calls to public inference endpoints; templates used on failure."""

    def __init__(self) -> None:
        hf_headers: Dict[str, str] = {"Content-Type": "application/json"}
        token = (os.getenv("HUGGINGFACE_API_TOKEN") or os.getenv("HF_TOKEN") or "").strip()
        if token:
            hf_headers["Authorization"] = f"Bearer {token}"

        self.free_models: Dict[str, Dict] = {
            "huggingface_dialo": {
                "endpoint": "https://api-inference.huggingface.co/models/microsoft/DialoGPT-large",
                "headers": dict(hf_headers),
            },
            "huggingface_blenderbot": {
                "endpoint": "https://api-inference.huggingface.co/models/facebook/blenderbot-400M-distill",
                "headers": dict(hf_headers),
            },
            "huggingface_flan": {
                "endpoint": "https://api-inference.huggingface.co/models/google/flan-t5-large",
                "headers": dict(hf_headers),
            },
            "huggingface_gpt2": {
                "endpoint": "https://api-inference.huggingface.co/models/gpt2-large",
                "headers": dict(hf_headers),
            },
        }

        deepai_key = (os.getenv("DEEPAI_API_KEY") or "").strip()
        if deepai_key:
            self.free_models["deepai_text"] = {
                "endpoint": "https://api.deepai.org/api/text-generator",
                "headers": {"Api-Key": deepai_key},
            }

        self.fallback_chain: List[str] = [
            "huggingface_flan",
            "huggingface_blenderbot",
            "huggingface_dialo",
            "huggingface_gpt2",
        ]
        if "deepai_text" in self.free_models:
            self.fallback_chain.append("deepai_text")
        
        # Rate limiting to respect free tiers
        self.last_request_time = {}
        self.min_request_interval = 1.0  # 1 second between requests
    
    async def generate_product_description(self, product_type: str, features: List[str]) -> str:
        """Generate intelligent product description using best free cloud model."""
        prompt = f"""Create a compelling product description for a {product_type} with features: {', '.join(features)}.
        
Requirements:
- Professional and marketing-focused
- Highlight key benefits
- Include technical specifications
- Make it appealing to customers
- Keep it under 100 words

Product Description:"""
        
        response = await self._generate_with_fallback(prompt, "product_description")
        
        # Clean up response
        if response:
            # Remove any extra text and clean up
            lines = response.split('\n')
            for line in lines:
                line = line.strip()
                if line and len(line) > 20 and not line.startswith('#'):
                    return line[:200] + "..." if len(line) > 200 else line
        
        # Fallback description
        return f"Premium {product_type} featuring {', '.join(features[:2])}. High-quality construction with modern design and excellent performance."
    
    async def generate_product_features(self, product_type: str, query: str) -> List[str]:
        """Generate relevant product features using cloud LLM."""
        prompt = f"""User searching for: "{query}"
Product type: {product_type}

Generate 5 technical features that would appeal to this user:

Features:"""
        
        response = await self._generate_with_fallback(prompt, "features")
        
        # Parse features from response
        features = []
        if response:
            lines = response.split('\n')
            for line in lines:
                line = line.strip()
                if line and len(line) > 10 and not line.startswith('#'):
                    # Clean up the line
                    if line.startswith('-') or line.startswith('•') or line.startswith('*'):
                        line = line[1:].strip()
                    if line.startswith('1.') or line.startswith('2.') or line.startswith('3.'):
                        line = line[2:].strip()
                    features.append(line)
        
        return features[:5] if features else self._get_default_features(product_type)
    
    async def analyze_user_intent(self, query: str) -> Dict[str, Any]:
        """Analyze user intent using cloud LLM."""
        prompt = f"""Analyze this product search query: "{query}"

Extract:
- Primary intent (search/recommendation/comparison)
- Product category
- Key features mentioned
- Price range if any

Format as JSON:"""
        
        response = await self._generate_with_fallback(prompt, "intent_analysis")
        
        try:
            # Try to extract JSON from response
            if response and '{' in response:
                json_start = response.find('{')
                json_end = response.rfind('}') + 1
                if json_start >= 0 and json_end > json_start:
                    json_str = response[json_start:json_end]
                    return json.loads(json_str)
        except:
            pass
        
        # Fallback analysis
        return self._fallback_intent_analysis(query)
    
    async def generate_smart_response(self, query: str, products: List[Dict], intent: str) -> str:
        """Generate intelligent conversational response using cloud LLM."""
        product_summary = ""
        if products:
            product_summary = f"Found {len(products)} products: " + ", ".join([p.get('title', '')[:20] for p in products[:2]])
        
        prompt = f"""User asked: "{query}"
Intent: {intent}
{product_summary}

Generate a helpful, engaging response that:
1. Acknowledges their request
2. Shows understanding
3. Highlights best products
4. Offers more help

Keep under 80 words.

Response:"""
        
        response = await self._generate_with_fallback(prompt, "conversational_response")
        
        if response and len(response.strip()) > 10:
            return response.strip()
        else:
            return f"I found {len(products)} great products that match your request for '{query}'. Here are the best options for you!"
    
    async def _generate_with_fallback(self, prompt: str, task_type: str) -> str:
        """Generate response using fallback chain for reliability."""
        
        for model_name in self.fallback_chain:
            try:
                # Rate limiting
                if model_name in self.last_request_time:
                    time_since_last = time.time() - self.last_request_time[model_name]
                    if time_since_last < self.min_request_interval:
                        await asyncio.sleep(self.min_request_interval - time_since_last)
                
                model = self.free_models[model_name]
                response = await self._call_model(model, prompt)
                
                if response and len(response.strip()) > 5:
                    self.last_request_time[model_name] = time.time()
                    return response.strip()
                    
            except Exception as e:
                # Model failed, trying next in fallback chain
                continue
        
        # Ultimate fallback
        return self._template_fallback(task_type)
    
    async def _call_model(self, model: Dict, prompt: str) -> str:
        """Call a specific cloud model."""
        
        if "huggingface" in model["endpoint"]:
            return await self._call_huggingface_model(model, prompt)
        elif "deepai" in model["endpoint"]:
            return await self._call_deepai_model(model, prompt)
        else:
            return ""
    
    async def _call_huggingface_model(self, model: Dict, prompt: str) -> str:
        """Call Hugging Face free inference API."""
        payload = {
            "inputs": prompt,
            "parameters": {
                "max_new_tokens": 150,
                "temperature": 0.7,
                "do_sample": True,
                "return_full_text": False
            }
        }
        
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    model["endpoint"],
                    headers=model["headers"],
                    json=payload,
                    timeout=30
                ) as response:
                    if response.status == 200:
                        result = await response.json()
                        if isinstance(result, list) and len(result) > 0:
                            return result[0].get("generated_text", "")
                        elif isinstance(result, dict):
                            return result.get("generated_text", "")
                    elif response.status == 503:
                        # Model is loading, wait and retry
                        await asyncio.sleep(5)
                        return ""
        except Exception as e:
            # Hugging Face API error
            pass
        
        return ""
    
    async def _call_deepai_model(self, model: Dict, prompt: str) -> str:
        """Call DeepAI free API."""
        payload = {
            "text": prompt
        }
        
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    model["endpoint"],
                    headers=model["headers"],
                    data=payload,
                    timeout=30
                ) as response:
                    if response.status == 200:
                        result = await response.json()
                        return result.get("output", "")
        except Exception as e:
            # DeepAI API error
            pass
        
        return ""
    
    def _template_fallback(self, task_type: str) -> str:
        """Template-based fallback when all cloud models fail."""
        
        if task_type == "product_description":
            return "High-quality product with excellent performance and modern design. Features advanced technology for superior user experience."
        
        elif task_type == "features":
            return "Advanced technology, Premium materials, User-friendly design, Energy efficient, Long-lasting durability"
        
        elif task_type == "intent_analysis":
            return json.dumps({
                "intent": "search",
                "product_category": "Electronics", 
                "key_features": ["quality", "performance"],
                "price_range": None
            })
        
        elif task_type == "conversational_response":
            return "I found some great products that match your needs! Let me show you the best options available."
        
        return "I'm here to help you find the perfect products!"
    
    def _get_default_features(self, product_type: str) -> List[str]:
        """Get default features for product type."""
        feature_map = {
            "light_bulbs": ["WiFi connectivity", "Voice control", "Energy efficient", "Dimmable", "Long lifespan"],
            "perfumes": ["Long-lasting fragrance", "Premium ingredients", "Elegant packaging", "Signature scent", "All-day wear"],
            "earphones": ["Noise cancellation", "Wireless connectivity", "High-quality audio", "Comfortable fit", "Long battery life"],
            "laptops": ["High performance", "Fast SSD storage", "Long battery life", "Premium display", "Reliable build quality"]
        }
        
        return feature_map.get(product_type, ["High quality", "Modern design", "Reliable performance", "Great value", "Customer favorite"])
    
    def _fallback_intent_analysis(self, query: str) -> Dict[str, Any]:
        """Fallback intent analysis using rule-based approach."""
        query_lower = query.lower()
        
        intent = "search"
        if any(word in query_lower for word in ["recommend", "suggest", "best"]):
            intent = "recommendation"
        elif any(word in query_lower for word in ["compare", "vs", "difference"]):
            intent = "comparison"
        elif any(word in query_lower for word in ["price", "cost", "budget"]):
            intent = "price_inquiry"
        
        return {
            "intent": intent,
            "product_category": "Electronics",
            "key_features": [],
            "price_range": None
        }

# Global instance
free_cloud_llm = FreeCloudLLMService()
