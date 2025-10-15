"""
Vector store manager for document storage and retrieval.
"""

import logging
from pathlib import Path

from langchain_community.vectorstores import Chroma
from langchain.schema import Document
from ..core.config_manager import ConfigManager


logger = logging.getLogger(__name__)


class VectorStoreManager:
    """Manages vector database operations."""
    
    def __init__(self, config_manager: ConfigManager) -> None:
        """Initialize vector store manager."""
        from .embedding_service import EmbeddingService
        
        embedding_service = EmbeddingService(config_manager)
        self.embedding_function = embedding_service.get_embedding_function()
        
        # Get config values
        vector_config = config_manager.get('vector_store', {})
        self.persist_directory = Path(vector_config.get('persist_directory', './data/chroma_db'))
        self.collection_name = vector_config.get('collection_name', 'documents')
        
        # Create directory if it doesn't exist
        self.persist_directory.parent.mkdir(parents=True, exist_ok=True)
        
        try:
            self.vector_store = Chroma(
                persist_directory=str(self.persist_directory),
                embedding_function=self.embedding_function,
                collection_name=self.collection_name
            )
            
            if self.persist_directory.exists():
                logger.info("Loaded existing vector store")
            else:
                logger.info("Created new vector store")
                
        except Exception as e:
            logger.error(f"Failed to initialize vector store: {e}")
            raise
    
    def add_documents(self, documents: list[Document]) -> bool:
        """Add documents to the vector store."""
        if not documents:
            logger.warning("No documents to add")
            return False
        
        try:
            self.vector_store.add_documents(documents)
            logger.info(f"Added {len(documents)} documents to vector store")
            return True
        except Exception as e:
            logger.error(f"Failed to add documents: {e}")
            raise
    
    def similarity_search(self, query: str, k: int = 4) -> list[Document]:
        """Search for similar documents."""
        try:
            docs = self.vector_store.similarity_search(query, k=k)
            logger.info(f"Retrieved {len(docs)} documents for query: '{query[:50]}...'")
            return docs
        except Exception as e:
            logger.error(f"Failed to search documents: {e}")
            raise
    
    def similarity_search_with_score(self, query: str, k: int = 4) -> list[tuple[Document, float]]:
        """Search for similar documents with relevance scores."""
        try:
            results = self.vector_store.similarity_search_with_score(query, k=k)
            logger.info(f"Retrieved {len(results)} documents with scores")
            return results
        except Exception as e:
            logger.error(f"Failed to search with scores: {e}")
            raise
    
    def get_collection_info(self) -> dict[str, any]:
        """Get information about the vector store collection."""
        try:
            collection = self.vector_store._collection
            return {
                "count": collection.count(),
                "name": collection.name,
                "metadata": collection.metadata or {}
            }
        except Exception as e:
            logger.error(f"Failed to get collection info: {e}")
            raise
    
    def delete_collection(self) -> bool:
        """Delete the entire collection."""
        try:
            self.vector_store.delete_collection()
            logger.info("Deleted vector store collection")
            return True
        except Exception as e:
            logger.error(f"Failed to delete collection: {e}")
            raise