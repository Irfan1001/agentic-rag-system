"""
LangChain-based Retrieval Agent with ReAct framework.
"""

import logging
import time
from typing import Any

from langchain.agents import Tool, AgentExecutor, create_react_agent
from langchain.prompts import PromptTemplate
from langchain_core.callbacks import BaseCallbackHandler

from ..core.config_manager import ConfigManager
from ..services.vector_store_manager import VectorStoreManager
from ..services.llm_service import LLMService


class RetrievalResult:
    """Result object for retrieval operations."""
    def __init__(self, documents: list[dict[str, any]], num_results: int, retrieval_time: float, 
                 scores: list[float], metadata: dict[str, any]):
        self.documents = documents
        self.num_results = num_results  
        self.retrieval_time = retrieval_time
        self.scores = scores
        self.metadata = metadata


class RetrievalCallbackHandler(BaseCallbackHandler):
    """Callback handler to track agent actions."""
    
    def __init__(self) -> None:
        self.logger = logging.getLogger(__name__)
        self.actions_taken: list[str] = []
    
    def on_agent_action(self, action: any, **kwargs) -> None:
        """Track agent tool usage."""
        tool_name = getattr(action, 'tool', 'unknown')
        self.actions_taken.append(tool_name)
        self.logger.info(f"Agent using tool: {tool_name}")


class LangChainRetrievalAgent:
    """LangChain-based retrieval agent using ReAct pattern."""
    
    def __init__(self, config_manager: ConfigManager) -> None:
        """Initialize the LangChain retrieval agent."""
        self.config = config_manager
        self.logger = logging.getLogger(__name__)
        
        self.vector_store = VectorStoreManager(config_manager)
        self.llm_service = LLMService(config_manager)
        
        retrieval_config = self.config.get('retrieval', {})
        self.default_k = retrieval_config.get('default_k', 4)
        self.score_threshold = retrieval_config.get('score_threshold', 0.3)
        
        self.callback_handler = RetrievalCallbackHandler()
        self._agent_documents = []
        
        self._init_agent()
        self.logger.info(f"LangChain Retrieval Agent initialized (k={self.default_k})")
    
    def _init_agent(self) -> None:
        """Initialize the LangChain agent with retrieval tools."""
        tools = [
            Tool(
                name="search_documents",
                func=self._search_documents,
                description="Search for relevant documents. Input should be the search query as a string."
            ),
            Tool(
                name="get_collection_info",
                func=self._get_collection_info,
                description="Get information about the document collection. No input required."
            )
        ]
        
        # Create agent prompt using standard ReAct format with required variables
        agent_prompt = PromptTemplate.from_template("""Answer the following questions as best you can. You have access to the following tools:

{tools}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {input}
Thought:{agent_scratchpad}""")
        
        # Create the ReAct agent
        self.agent = create_react_agent(
            llm=self.llm_service.llm,
            tools=tools,
            prompt=agent_prompt
        )
        
        # Create agent executor
        self.agent_executor = AgentExecutor(
            agent=self.agent,
            tools=tools,
            verbose=False,
            max_iterations=3,
            callbacks=[self.callback_handler],
            handle_parsing_errors=True
        )
    
    def retrieve_documents(self, query: str, k: int | None = None) -> RetrievalResult:
        """
        Execute document retrieval using the LangChain agent.
        
        Args:
            query: Search query
            k: Number of documents to retrieve
            
        Returns:
            Structured retrieval result with agent insights
        """
        start_time = time.time()
        self.callback_handler.actions_taken = []
        
        k = k or self.default_k
        
        try:
            self.logger.info(f"LangChain agent retrieving documents for: '{query[:50]}...'")
            
            # Store k for tools to access and clear previous results
            self._current_k = k
            self._agent_documents = []
            
            # Let the agent decide how to handle the query using proper ReAct pattern
            result = self.agent_executor.invoke({"input": f"Find relevant documents for: {query}"})
            
            # Use documents collected by agent tools directly
            documents = self._agent_documents[:k]
            
            processing_time = time.time() - start_time
            
            # Create retrieval result with agent metadata
            metadata = {
                'k_requested': k,
                'agent_response': result.get('output', ''),
                'tools_used': self.callback_handler.actions_taken,
                'agent_type': 'langchain_react'
            }
            
            scores = [doc.get('relevance_score', 0.0) for doc in documents]
            
            retrieval_result = RetrievalResult(
                documents=documents,
                num_results=len(documents),
                retrieval_time=processing_time,
                scores=scores,
                metadata=metadata
            )
            
            self.logger.info(
                f"Agent retrieved {len(documents)} documents in {processing_time:.3f}s "
                f"using tools: {self.callback_handler.actions_taken}"
            )
            
            return retrieval_result
            
        except Exception as e:
            self.logger.error(f"LangChain retrieval agent failed: {e}")
            raise
    
    def _search_documents(self, query: str) -> str:
        """Tool function for semantic document search."""
        try:
            k_to_use = getattr(self, '_current_k', self.default_k)
            results = self.vector_store.similarity_search_with_score(query=query, k=k_to_use)
            
            if not results:
                return "No documents found for the query."
            
            for doc, score in results:
                self._agent_documents.append({
                    'content': doc.page_content,
                    'metadata': doc.metadata,
                    'relevance_score': score
                })
            
            formatted_results = []
            for i, (doc, score) in enumerate(results[:3], 1):
                content_preview = doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content
                formatted_results.append(
                    f"Document {i} (score: {score:.3f}):\n{content_preview}\n"
                )
            
            return f"Found {len(results)} relevant documents:\n\n" + "\n".join(formatted_results)
            
        except Exception as e:
            self.logger.error(f"Document search failed: {e}")
            raise
    
    def _get_collection_info(self, _: str = "") -> str:
        """Tool function to get collection information."""
        try:
            info = self.vector_store.get_collection_info()
            count = info.get('count', 0)
            collection_name = info.get('name', 'documents')
            
            return f"Document collection '{collection_name}' contains {count} document chunks."
            
        except Exception as e:
            self.logger.error(f"Failed to get collection info: {e}")
            raise
    
    def get_retrieval_stats(self) -> dict[str, any]:
        """Get retrieval agent statistics."""
        collection_info = self.vector_store.get_collection_info()
        return {
            'agent_type': 'langchain_react',
            'total_documents': collection_info.get('count', 0),
            'default_k': self.default_k,
            'score_threshold': self.score_threshold,
            'tools_available': ['search_documents', 'get_collection_info'],
            'llm_model': self.llm_service.model_name
        }