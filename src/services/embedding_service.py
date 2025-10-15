"""
Embedding service for converting text to vectors.
"""

import logging

from langchain_community.embeddings import HuggingFaceEmbeddings
from ..core.config_manager import ConfigManager


logger = logging.getLogger(__name__)


class EmbeddingService:
    """Handles text embedding generation."""
    
    def __init__(self, config_manager: ConfigManager) -> None:
        """Initialize embedding service."""
        embed_config = config_manager.get('embeddings', {})
        self.model_name = embed_config.get('model_name', 'all-MiniLM-L6-v2')
        self.device = embed_config.get('device', 'cpu')
        
        try:
            self.embeddings = HuggingFaceEmbeddings(
                model_name=self.model_name,
                model_kwargs={'device': self.device}
            )
            logger.info(f"Embedding service initialized with model: {self.model_name}")
        except Exception as e:
            logger.error(f"Failed to initialize embeddings: {e}")
            raise
    
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of documents."""
        try:
            embeddings = self.embeddings.embed_documents(texts)
            logger.info(f"Generated embeddings for {len(texts)} documents")
            return embeddings
        except Exception as e:
            logger.error(f"Failed to embed documents: {e}")
            raise
    
    def embed_query(self, text: str) -> list[float]:
        """Embed a single query text."""
        try:
            embedding = self.embeddings.embed_query(text)
            logger.debug(f"Generated embedding for query: {text[:50]}...")
            return embedding
        except Exception as e:
            logger.error(f"Failed to embed query: {e}")
            raise
    
    def get_embedding_function(self) -> HuggingFaceEmbeddings:
        """Get the embedding function for vector store."""
        return self.embeddings