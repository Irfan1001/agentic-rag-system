"""
Structured Logging Service for comprehensive system monitoring.
"""

import logging
import json
import time
import uuid
from dataclasses import dataclass
from contextlib import contextmanager
from threading import local
from enum import Enum

from ..core.config_manager import ConfigManager


class LogLevel(Enum):
    """Log severity levels."""
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class EventType(Enum):
    """Types of events to log."""
    QUERY_START = "query_start"
    QUERY_END = "query_end"
    RETRIEVAL_START = "retrieval_start"
    RETRIEVAL_END = "retrieval_end"
    SUMMARIZATION_START = "summarization_start"
    SUMMARIZATION_END = "summarization_end"
    CACHE_HIT = "cache_hit"
    CACHE_MISS = "cache_miss"
    ERROR = "error"
    PERFORMANCE = "performance"
    AGENT_ACTION = "agent_action"


@dataclass
class LogContext:
    """Context information for request tracing."""
    request_id: str
    user_query: str
    start_time: float
    agent_stack: list[str]
    metadata: dict[str, any]


class StructuredLogger:
    """
    Enhanced logging service with structured output and request tracing.
    
    Provides comprehensive logging for debugging, monitoring, and
    performance analysis of the multi-agent RAG system.
    """
    
    def __init__(self, config_manager: ConfigManager) -> None:
        """Initialize the structured logger."""
        self.config = config_manager
        
        # Logging configuration
        log_config = self.config.get('logging', {})
        self.log_level = log_config.get('level', 'INFO')
        self.log_format = log_config.get('format', 'json')
        self.include_performance = log_config.get('include_performance', True)
        self.include_agent_trace = log_config.get('include_agent_trace', True)
        
        # Thread-local storage for context
        self._local = local()
        
        # Setup structured logging
        self._setup_logging()
        self.logger = logging.getLogger('rag_system')
        
        self.logger.info(f"Structured logger initialized (level={self.log_level}, format={self.log_format})")
    
    def _setup_logging(self) -> None:
        """Configure structured logging format."""
        
        class StructuredFormatter(logging.Formatter):
            """Custom formatter for structured JSON logs."""
            
            def format(self, record):
                log_entry = {
                    'timestamp': time.time(),
                    'level': record.levelname,
                    'logger': record.name,
                    'message': record.getMessage(),
                }
                
                # Add structured data if present
                if hasattr(record, 'structured_data'):
                    log_entry.update(record.structured_data)
                
                # Add exception info
                if record.exc_info:
                    log_entry['exception'] = self.formatException(record.exc_info)
                
                return json.dumps(log_entry, default=str)
        
        # Configure root logger
        root_logger = logging.getLogger()
        root_logger.setLevel(getattr(logging, self.log_level))
        
        # Remove existing handlers
        for handler in root_logger.handlers[:]:
            root_logger.removeHandler(handler)
        
        # Add structured handler
        if self.log_format == 'json':
            handler = logging.StreamHandler()
            handler.setFormatter(StructuredFormatter())
            root_logger.addHandler(handler)
        else:
            # Fall back to standard formatting
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            root_logger.addHandler(handler)
    
    def start_request(self, user_query: str, metadata: dict[str, any] | None = None) -> str:
        """
        Start a new request context for tracing.
        
        Args:
            user_query: User's original query
            metadata: Additional context metadata
            
        Returns:
            Request ID for correlation
        """
        request_id = str(uuid.uuid4())
        
        context = LogContext(
            request_id=request_id,
            user_query=user_query,
            start_time=time.time(),
            agent_stack=[],
            metadata=metadata or {}
        )
        
        self._local.context = context
        
        self.log_event(
            EventType.QUERY_START,
            message=f"Started processing query: {user_query[:100]}...",
            data={
                'request_id': request_id,
                'query_length': len(user_query),
                'metadata': metadata
            }
        )
        
        return request_id
    
    def end_request(self, success: bool = True, error: str | None = None) -> None:
        """
        End the current request context.
        
        Args:
            success: Whether the request completed successfully
            error: Error message if failed
        """
        context = getattr(self._local, 'context', None)
        if not context:
            return
        
        duration = time.time() - context.start_time
        
        self.log_event(
            EventType.QUERY_END,
            message=f"Completed query processing (success={success})",
            data={
                'request_id': context.request_id,
                'duration': duration,
                'success': success,
                'error': error,
                'agents_used': context.agent_stack
            }
        )
        
        # Clear context
        self._local.context = None
    
    @contextmanager
    def agent_context(self, agent_name: str, action: str, **kwargs):
        """
        Context manager for tracking agent actions.
        
        Args:
            agent_name: Name of the agent
            action: Action being performed
            **kwargs: Additional context
        """
        context = getattr(self._local, 'context', None)
        if context:
            context.agent_stack.append(f"{agent_name}.{action}")
        
        start_time = time.time()
        
        self.log_event(
            EventType.AGENT_ACTION,
            message=f"{agent_name} starting {action}",
            data={
                'agent': agent_name,
                'action': action,
                'context': kwargs
            }
        )
        
        try:
            yield
            
            duration = time.time() - start_time
            self.log_event(
                EventType.AGENT_ACTION,
                message=f"{agent_name} completed {action}",
                data={
                    'agent': agent_name,
                    'action': action,
                    'duration': duration,
                    'success': True
                }
            )
            
        except Exception as e:
            duration = time.time() - start_time
            self.log_event(
                EventType.ERROR,
                message=f"{agent_name} failed {action}: {str(e)}",
                data={
                    'agent': agent_name,
                    'action': action,
                    'duration': duration,
                    'error': str(e),
                    'success': False
                },
                level=LogLevel.ERROR
            )
            raise
        finally:
            if context and context.agent_stack:
                context.agent_stack.pop()
    
    def log_event(
        self,
        event_type: EventType,
        message: str,
        data: dict[str, any] | None = None,
        level: LogLevel = LogLevel.INFO
    ) -> None:
        """
        Log a structured event.
        
        Args:
            event_type: Type of event
            message: Human-readable message
            data: Structured event data
            level: Log level
        """
        context = getattr(self._local, 'context', None)
        
        structured_data = {
            'event_type': event_type.value,
            'data': data or {}
        }
        
        # Add request context if available
        if context:
            structured_data['request_id'] = context.request_id
            structured_data['query'] = context.user_query[:100]
            structured_data['request_duration'] = time.time() - context.start_time
            structured_data['agent_stack'] = context.agent_stack.copy()
        
        # Create log record with structured data
        logger = logging.getLogger('rag_system')
        record = logger.makeRecord(
            name='rag_system',
            level=getattr(logging, level.value),
            fn='',
            lno=0,
            msg=message,
            args=(),
            exc_info=None
        )
        record.structured_data = structured_data
        
        logger.handle(record)
    
    def log_performance(
        self,
        operation: str,
        duration: float,
        metadata: dict[str, any] | None = None
    ) -> None:
        """
        Log performance metrics.
        
        Args:
            operation: Name of the operation
            duration: Time taken in seconds
            metadata: Additional performance data
        """
        if not self.include_performance:
            return
        
        self.log_event(
            EventType.PERFORMANCE,
            message=f"Performance: {operation} took {duration:.3f}s",
            data={
                'operation': operation,
                'duration': duration,
                'metadata': metadata or {}
            }
        )
    
    def log_cache_event(self, hit: bool, cache_type: str, key: str) -> None:
        """
        Log cache hit/miss events.
        
        Args:
            hit: Whether it was a cache hit
            cache_type: Type of cache (query, embedding, llm)
            key: Cache key (truncated for privacy)
        """
        event_type = EventType.CACHE_HIT if hit else EventType.CACHE_MISS
        
        self.log_event(
            event_type,
            message=f"Cache {'hit' if hit else 'miss'} for {cache_type}",
            data={
                'cache_type': cache_type,
                'cache_key': key[:16] + '...' if len(key) > 16 else key,
                'hit': hit
            }
        )
    
    def log_retrieval(
        self,
        query: str,
        num_results: int,
        duration: float,
        scores: list[float]
    ) -> None:
        """
        Log retrieval operation details.
        
        Args:
            query: Search query
            num_results: Number of documents retrieved
            duration: Retrieval time
            scores: Relevance scores
        """
        self.log_event(
            EventType.RETRIEVAL_END,
            message=f"Retrieved {num_results} documents in {duration:.3f}s",
            data={
                'query_length': len(query),
                'num_results': num_results,
                'duration': duration,
                'avg_score': sum(scores) / len(scores) if scores else 0,
                'min_score': min(scores) if scores else 0,
                'max_score': max(scores) if scores else 0
            }
        )
    
    def log_summarization(
        self,
        summary_type: str,
        input_length: int,
        output_length: int,
        duration: float,
        num_sources: int
    ) -> None:
        """
        Log summarization operation details.
        
        Args:
            summary_type: Type of summary generated
            input_length: Length of input text
            output_length: Length of generated summary
            duration: Processing time
            num_sources: Number of source documents
        """
        self.log_event(
            EventType.SUMMARIZATION_END,
            message=f"Generated {summary_type} summary in {duration:.3f}s",
            data={
                'summary_type': summary_type,
                'input_length': input_length,
                'output_length': output_length,
                'duration': duration,
                'num_sources': num_sources,
                'compression_ratio': output_length / input_length if input_length > 0 else 0
            }
        )
    
    def log_error(
        self,
        error: Exception,
        context: dict[str, any] | None = None,
        agent: str | None = None
    ) -> None:
        """
        Log error with context information.
        
        Args:
            error: Exception that occurred
            context: Additional context
            agent: Agent where error occurred
        """
        self.log_event(
            EventType.ERROR,
            message=f"Error in {agent or 'system'}: {str(error)}",
            data={
                'error_type': type(error).__name__,
                'error_message': str(error),
                'agent': agent,
                'context': context or {}
            },
            level=LogLevel.ERROR
        )
    
    def get_request_context(self) -> LogContext | None:
        """Get the current request context."""
        return getattr(self._local, 'context', None)
    
    def get_logger_stats(self) -> dict[str, any]:
        """Get logging statistics."""
        return {
            'log_level': self.log_level,
            'log_format': self.log_format,
            'include_performance': self.include_performance,
            'include_agent_trace': self.include_agent_trace,
            'active_requests': 1 if hasattr(self._local, 'context') else 0
        }