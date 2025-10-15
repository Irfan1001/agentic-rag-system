"""
LangChain-based Summarizer Agent with ReAct framework.
"""

import logging
import time
from enum import Enum

from langchain.agents import Tool, AgentExecutor, create_react_agent
from langchain.prompts import PromptTemplate
from langchain_core.callbacks import BaseCallbackHandler

from ..core.config_manager import ConfigManager
from ..services.llm_service import LLMService


class SummaryResult:
    """Result object for summarization operations."""
    
    def __init__(self, summary_dict: dict[str, object]):
        for key, value in summary_dict.items():
            setattr(self, key, value)


class SummarizerCallbackHandler(BaseCallbackHandler):
    """Callback handler to track summarizer agent actions."""
    
    def __init__(self) -> None:
        self.logger = logging.getLogger(__name__)
        self.tools_used: list[str] = []
    
    def on_agent_action(self, action: object, **kwargs) -> None:
        """Track agent tool usage."""
        tool_name = getattr(action, 'tool', 'unknown')
        self.tools_used.append(tool_name)
        self.logger.info(f"Summarizer using tool: {tool_name}")


class LangChainSummarizerAgent:
    """LangChain-based summarizer agent using ReAct pattern."""
    
    def __init__(self, config_manager: ConfigManager) -> None:
        """Initialize the LangChain summarizer agent."""
        self.config = config_manager
        self.logger = logging.getLogger(__name__)
        
        self.llm_service = LLMService(config_manager)
        
        summary_config = self.config.get('summarization', {})
        self.max_tokens = summary_config.get('max_tokens', 500)
        self.include_sources = summary_config.get('include_sources', True)
        
        self.callback_handler = SummarizerCallbackHandler()
        self._init_agent()
        
        self.logger.info(f"LangChain Summarizer Agent initialized (max_tokens={self.max_tokens})")
    
    def _init_agent(self) -> None:
        """Initialize the LangChain agent with summarization tools."""
        tools = [
            Tool(
                name="generate_summary",
                func=self._generate_summary_tool,
                description="Generate a comprehensive summary of the provided content. Input should be the content to summarize."
            )
        ]
        
        agent_prompt = PromptTemplate.from_template("""You are a content summarization expert. Use the available tools to analyze and summarize content.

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
    
    def generate_summary(
        self,
        documents: list[dict[str, object]],
        query: str
    ) -> SummaryResult:
        """
        Generate summary using the LangChain agent.
        
        Args:
            documents: Retrieved documents with content and metadata
            query: Original user query
            
        Returns:
            Structured summarization result
        """
        start_time = time.time()
        self.callback_handler.tools_used = []
        
        # Store the current query for use in the tool
        self._current_query = query
        
        if not documents:
            return self._create_empty_result(query, start_time)
        
        try:
            # Prepare content for agent analysis
            content = self._prepare_content(documents)
            
            self.logger.info(f"LangChain agent generating summary for {len(documents)} documents")
            
            # Let the agent decide how to handle the summarization using proper ReAct pattern
            agent_input = f"Generate a comprehensive summary for the following content to answer: {query}\n\nContent:\n{content}"
            result = self.agent_executor.invoke({"input": agent_input})
            
            processing_time = time.time() - start_time
            
            # Structure the summary result
            summary_result = {
                'summary': result.get('output', ''),
                'source_count': len(documents),
                'processing_time': processing_time,
                'metadata': {
                    'query': query,
                    'avg_relevance': sum(doc.get('relevance_score', 0) for doc in documents) / len(documents),
                    'total_content_length': sum(len(doc.get('content', '')) for doc in documents),
                    'sources': [doc.get('metadata', {}).get('filename', 'unknown') for doc in documents],
                    'tools_used': self.callback_handler.tools_used,
                    'agent_type': 'langchain_react'
                }
            }
            
            self.logger.info(
                f"Generated summary in {processing_time:.3f}s "
                f"({len(result.get('output', ''))} characters)"
            )
            
            return SummaryResult(summary_result)
            
        except Exception as e:
            self.logger.error(f"LangChain summarization failed: {e}")
            raise
    
    def _prepare_content(self, documents: list[dict[str, object]]) -> str:
        """Prepare content string from documents for agent analysis."""
        content_parts = []
        
        for i, doc in enumerate(documents, 1):
            filename = doc.get('metadata', {}).get('filename', f'Document {i}')
            content = doc.get('content', '')
            relevance = doc.get('relevance_score', 0)
            
            # Limit individual document content to prevent overflow
            max_content_length = 800
            if len(content) > max_content_length:
                content = content[:max_content_length] + "... [truncated]"
            
            content_parts.append(f"""
Document {i}: {filename} (Relevance: {relevance:.3f})
{content}
            """)
        
        return "\n---\n".join(content_parts)
    
    def _generate_summary_tool(self, content: str) -> str:
        """Tool function for generating summaries."""
        try:
            # Limit content length for processing
            limited_content = content[:2000] if len(content) > 2000 else content
            
            # Use the actual user query instead of generic summary request
            # This ensures the LLM answers the specific question rather than giving meta-descriptions
            user_question = getattr(self, '_current_query', "Provide a comprehensive summary of the key information")
            
            # Use the LLM service to generate summary
            summary = self.llm_service.generate_response(
                context=limited_content,
                question=user_question
            )
            
            return summary
            
        except Exception as e:
            self.logger.error(f"Summary generation failed: {e}")
            raise
    
    def _create_empty_result(self, query: str, start_time: float) -> SummaryResult:
        """Create result for when no documents are available."""
        empty_dict = {
            'summary': "No relevant documents found to generate a summary.",
            'source_count': 0,
            'processing_time': time.time() - start_time,
            'metadata': {'query': query, 'error': 'no_documents'}
        }
        return SummaryResult(empty_dict)

    def get_summarization_stats(self) -> dict[str, object]:
        """Get summarization agent statistics."""
        return {
            'agent_type': 'langchain_react',
            'max_tokens': self.max_tokens,
            'include_sources': self.include_sources,
            'tools_available': ['generate_summary'],
            'llm_model': self.llm_service.model_name
        }