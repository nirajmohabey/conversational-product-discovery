"""
Service for generating embeddings using SentenceTransformers.
"""
from sentence_transformers import SentenceTransformer
from pathlib import Path
from typing import List, Union
import numpy as np
from functools import lru_cache

from backend.config import get_settings

settings = get_settings()


class EmbeddingService:
    """Service for generating text embeddings."""
    
    def __init__(self, *, local_only: bool = False):
        self.model = None
        self._load_model(local_only)
    
    def _load_model(self, local_only):
        """Load the embedding model."""
        if self.model is None:
            model = settings.embedding_model
            if local_only and not Path(model).is_dir():
                from huggingface_hub import snapshot_download

                model = snapshot_download(model, local_files_only=True)
            self.model = SentenceTransformer(model)
    
    def encode(self, texts: Union[str, List[str]], batch_size: int = 32) -> np.ndarray:
        """
        Generate embeddings for text(s).
        
        Args:
            texts: Single text or list of texts
            batch_size: Batch size for encoding
            
        Returns:
            Numpy array of embeddings
        """
        if isinstance(texts, str):
            texts = [texts]
        
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=len(texts) > 100,
            convert_to_numpy=True
        )
        
        return embeddings
    
    def encode_product(self, title: str, description: str = "", category: str = "") -> np.ndarray:
        """
        Generate embedding for a product by combining its attributes.
        
        Args:
            title: Product title
            description: Product description
            category: Product category
            
        Returns:
            Product embedding
        """
        # Combine product attributes with weights
        text = f"{title} {title}"  # Title weighted 2x
        if category:
            text += f" {category}"
        if description:
            text += f" {description}"
        
        return self.encode(text)[0]
    
    def compute_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """
        Compute cosine similarity between two embeddings.
        
        Args:
            embedding1: First embedding
            embedding2: Second embedding
            
        Returns:
            Similarity score (0-1)
        """
        return np.dot(embedding1, embedding2) / (
            np.linalg.norm(embedding1) * np.linalg.norm(embedding2)
        )


@lru_cache()
def get_embedding_service(*, local_only: bool = False) -> EmbeddingService:
    """Get singleton instance of embedding service."""
    return EmbeddingService(local_only=local_only)

