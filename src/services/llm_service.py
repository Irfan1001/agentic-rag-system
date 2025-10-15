"""
LLM service for text generation and analysis.
"""

import logging
import os

from langchain_ollama import OllamaLLM
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
from ..core.config_manager import ConfigManager


logger = logging.getLogger(__name__)


class LLMService:
    """Handles LLM operations and prompt generation."""
    
    def __init__(self, config_manager: ConfigManager) -> None:
        """Initialize LLM service."""
        self.config_manager = config_manager
        llm_config = config_manager.get('llm', {})
        
        self.provider = llm_config.get('provider', 'openai')
        self.model_name = llm_config.get('model_name', 'gpt-3.5-turbo')
        self.temperature = llm_config.get('temperature', 0.1)
        self.max_tokens = llm_config.get('max_tokens', 2048)
        self.timeout = llm_config.get('timeout', 30)
        
        # Initialize LLM based on provider
        if self.provider.lower() == 'openai':
            self.llm = self._initialize_openai_llm(llm_config)
        else:
            self.llm = self._initialize_ollama_llm(llm_config)
        
        logger.info(f"LLM service initialized with {self.provider} provider, model: {self.model_name}")
        
        self._setup_prompts()
    
    def _initialize_openai_llm(self, llm_config: dict) -> ChatOpenAI:
        """Initialize OpenAI LLM."""
        api_key = llm_config.get('openai_api_key') or os.getenv('OPENAI_API_KEY')
        if not api_key or api_key == 'your-openai-api-key-here':
            raise ValueError("OpenAI API key not provided. Set 'openai_api_key' in config or OPENAI_API_KEY environment variable.")
        
        return ChatOpenAI(
            model=self.model_name,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            api_key=api_key,
            timeout=self.timeout
        )
    
    def _initialize_ollama_llm(self, llm_config: dict) -> OllamaLLM:
        """Initialize Ollama LLM."""
        base_url = llm_config.get('base_url', 'http://127.0.0.1:11434')
        return OllamaLLM(
            model=self.model_name,
            temperature=self.temperature,
            num_predict=self.max_tokens,
            base_url=base_url,
            timeout=self.timeout
        )
    
    def _setup_prompts(self) -> None:
        """prompt template."""
        self.main_prompt = PromptTemplate(
            input_variables=["context", "question"],
            template="""Based on the following information, provide a comprehensive response to the question.

Information:
{context}

Question: {question}

Provide a clear, well-structured response that:
• Directly addresses the question
• Highlights key insights from the retrieved information
• Uses factual, accurate information only
• Is organized and easy to understand

Response:"""
        )
    
    def generate_response(self, context: str, question: str) -> str:
        """Generate a response using the main prompt template."""
        try:
            prompt = self.main_prompt.format(context=context, question=question)
            response = self.llm.invoke(prompt)
            logger.info("Generated LLM response")
            return response
        except Exception as e:
            logger.error(f"Failed to generate response: {e}")
            raise
    
    def generate_custom_response(self, prompt: str) -> str:
        """Generate a response from a custom prompt."""
        try:
            response = self.llm.invoke(prompt)
            logger.info("Generated custom response")
            return response
        except Exception as e:
            logger.error(f"Failed to generate custom response: {e}")
            raise