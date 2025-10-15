"""
Multi-Agent RAG Orchestrator - Coordinates specialized agents.
"""

import logging
import time
from pathlib import Path
from enum import Enum

from .config_manager import ConfigManager
from ..services.document_loader import DocumentLoader
from ..services.text_processor import TextProcessor
from ..services.embedding_service import EmbeddingService
from ..services.vector_store_manager import VectorStoreManager
from ..services.llm_service import LLMService
from ..agents.langchain_retrieval_agent import LangChainRetrievalAgent
from ..agents.langchain_summarizer_agent import LangChainSummarizerAgent
from ..services.cache_service import CacheService
from ..services.structured_logger import StructuredLogger


class MultiAgentRAGOrchestrator:
    """Advanced RAG orchestrator with specialized agents."""
    
    def __init__(self, config_path: str = "config.json") -> None:
        """Initialize the multi-agent RAG orchestrator."""
        self.config_manager = ConfigManager(config_path)
        self.structured_logger = StructuredLogger(self.config_manager)
        self.logger = logging.getLogger(__name__)
        
        with self.structured_logger.agent_context("orchestrator", "initialization"):
            self.logger.info("Multi-agent RAG system initialization started")
            self.cache_service = CacheService(self.config_manager)
            self.document_loader = DocumentLoader(self.config_manager)
            self.text_processor = TextProcessor(self.config_manager)
            self.embedding_service = EmbeddingService(self.config_manager)
            self.vector_store = VectorStoreManager(self.config_manager)
            self.llm_service = LLMService(self.config_manager)
            
            # Initialize LangChain agents
            self.retrieval_agent = LangChainRetrievalAgent(self.config_manager)
            self.summarizer_agent = LangChainSummarizerAgent(self.config_manager)
            
            self.logger.info("Multi-agent RAG system initialization completed")
    
    def initialize_with_documents(self, data_path: str) -> dict[str, any]:
        """
        Initialize the system with documents from a directory.
        
        Args:
            data_path: Path to directory containing documents
            
        Returns:
            Dictionary with loading results and metadata
        """
        with self.structured_logger.agent_context("orchestrator", "document_initialization", data_path=data_path):
            try:
                start_time = time.time()
                
                # Load documents
                documents = self.document_loader.load_from_directory(Path(data_path))
                
                if not documents:
                    return {"error": "No documents found", "documents_loaded": 0}
                
                # Process documents into chunks
                chunks = self.text_processor.split_documents(documents)
                
                # Add to vector store
                self.vector_store.add_documents(chunks)
                
                duration = time.time() - start_time
                self.structured_logger.log_performance("document_initialization", duration, {
                    'documents_loaded': len(documents),
                    'chunks_created': len(chunks)
                })
                
                return {
                    "success": True,
                    "documents_loaded": len(documents),
                    "chunks_created": len(chunks),
                    "processing_time": duration
                }
                
            except Exception as e:
                self.structured_logger.log_error(e, {"data_path": data_path}, "orchestrator")
                return {"error": str(e), "documents_loaded": 0}
    
    def query(
        self, 
        question: str, 
        k: int = 4,
        use_cache: bool = True
    ) -> dict[str, any]:
        """
        Process a user query using specialized agents.
        
        Args:
            question: User's question
            k: Number of documents to retrieve
            use_cache: Whether to use caching
            
        Returns:
            Query result with answer, sources, and metadata
        """
        request_id = self.structured_logger.start_request(question, {
            'k': k,
            'use_cache': use_cache
        })
        
        try:
            total_start_time = time.time()
            
            # Check cache first
            if use_cache:
                cached_result = self.cache_service.get_cached_query_result(question, k)
                if cached_result is not None:
                    self.structured_logger.log_cache_event(True, "query", 
                        self.cache_service.get_query_key(question, k))
                    cached_result['from_cache'] = True
                    cached_result['request_id'] = request_id
                    self.structured_logger.end_request(True)
                    return cached_result
                else:
                    self.structured_logger.log_cache_event(False, "query",
                        self.cache_service.get_query_key(question, k))
            
            # Use LangChain retrieval agent
            with self.structured_logger.agent_context("langchain_retrieval_agent", "retrieve_documents"):
                retrieval_result = self.retrieval_agent.retrieve_documents(
                    query=question,
                    k=k
                )
                
                self.structured_logger.log_retrieval(
                    question,
                    retrieval_result.num_results,
                    retrieval_result.retrieval_time,
                    retrieval_result.scores
                )
            
            if retrieval_result.num_results == 0:
                result = {
                    "answer": "No relevant documents found for your question.",
                    "sources": [],
                    "num_sources": 0,
                    "request_id": request_id,
                    "from_cache": False
                }
                self.structured_logger.end_request(True)
                return result
            
            # Use LangChain summarizer agent
            with self.structured_logger.agent_context("langchain_summarizer_agent", "generate_summary"):
                summary_result = self.summarizer_agent.generate_summary(
                    documents=retrieval_result.documents,
                    query=question
                )
                
                total_input_length = sum(len(doc['content']) for doc in retrieval_result.documents)
                self.structured_logger.log_summarization(
                    "summary",
                    total_input_length,
                    len(summary_result.summary),
                    summary_result.processing_time,
                    summary_result.source_count
                )
            
            # Prepare result
            result = {
                "answer": summary_result.summary,
                "sources": retrieval_result.documents,
                "num_sources": retrieval_result.num_results,
                "request_id": request_id,
                "performance": {
                    "retrieval_time": retrieval_result.retrieval_time,
                    "summarization_time": summary_result.processing_time,
                    "total_time": time.time() - total_start_time
                },
                "from_cache": False
            }
            
            # Cache the result
            if use_cache:
                self.cache_service.cache_query_result(question, result, k)
            
            # Log performance
            total_duration = time.time() - total_start_time
            self.structured_logger.log_performance("complete_query", total_duration, {
                'num_sources': retrieval_result.num_results
            })
            
            self.structured_logger.end_request(True)
            return result
            
        except Exception as e:
            self.structured_logger.log_error(e, {"question": question}, "orchestrator")
            self.structured_logger.end_request(False, str(e))
            
            return {
                "answer": f"Error processing query: {str(e)}",
                "sources": [],
                "num_sources": 0,
                "request_id": request_id,
                "error": str(e),
                "from_cache": False
            }
    
    def get_system_stats(self) -> dict[str, any]:
        """Get comprehensive system statistics."""
        return {
            'agent_configuration': {
                'active_agent_type': 'langchain',
                'use_langchain_agents': True
            },
            'retrieval_agent': self.retrieval_agent.get_retrieval_stats(),
            'summarizer_agent': self.summarizer_agent.get_summarization_stats(),
            'cache_service': self.cache_service.get_cache_stats(),
            'vector_store': self.vector_store.get_collection_info()
        }
    
    def clear_cache(self) -> None:
        """Clear all cached data."""
        self.cache_service.clear()
        self.logger.info("System cache cleared")