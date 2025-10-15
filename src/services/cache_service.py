"""
Caching Service for RAG system performance optimization.
"""

import logging
import time
import hashlib
import json
from dataclasses import dataclass
from threading import Lock
from collections import OrderedDict

from ..core.config_manager import ConfigManager


@dataclass
class CacheEntry:
    """Represents a cached item with metadata."""
    key: str
    value: object
    created_at: float
    ttl: float
    access_count: int
    last_accessed: float
    
    def is_expired(self) -> bool:
        """Check if the cache entry has expired."""
        return (time.time() - self.created_at) > self.ttl
    
    def access(self) -> None:
        """Record an access to this cache entry."""
        self.access_count += 1
        self.last_accessed = time.time()


class CacheService:
    """In-memory caching service with TTL and LRU eviction."""
    
    def __init__(self, config_manager: ConfigManager) -> None:
        """Initialize the cache service."""
        self.config = config_manager
        self.logger = logging.getLogger(__name__)
        
        cache_config = self.config.get('caching', {})
        self.max_size = cache_config.get('max_size', 1000)
        self.default_ttl = cache_config.get('default_ttl', 3600)
        self.cleanup_interval = cache_config.get('cleanup_interval', 300)
        
        self._cache: OrderedDict[str, CacheEntry] = OrderedDict()
        self._lock = Lock()
        self._last_cleanup = time.time()
        
        self.stats = {
            'hits': 0,
            'misses': 0,
            'evictions': 0,
            'expired': 0,
            'size': 0
        }
        
        self.logger.info(f"Cache service initialized (max_size={self.max_size}, ttl={self.default_ttl}s)")
    
    def get(self, key: str) -> object | None:
        """
        Retrieve an item from cache.
        
        Args:
            key: Cache key
            
        Returns:
            Cached value or None if not found/expired
        """
        with self._lock:
            self._cleanup_if_needed()
            
            if key not in self._cache:
                self.stats['misses'] += 1
                return None
            
            entry = self._cache[key]
            
            # Check if expired
            if entry.is_expired():
                del self._cache[key]
                self.stats['expired'] += 1
                self.stats['misses'] += 1
                return None
            
            # Update access and move to end (LRU)
            entry.access()
            self._cache.move_to_end(key)
            
            self.stats['hits'] += 1
            return entry.value
    
    def set(self, key: str, value: object, ttl: float | None = None) -> bool:
        """
        Store an item in cache.
        
        Args:
            key: Cache key
            value: Value to cache
            ttl: Time-to-live in seconds
            
        Returns:
            True if stored successfully
        """
        ttl = ttl or self.default_ttl
        
        with self._lock:
            self._cleanup_if_needed()
            
            # Create cache entry
            entry = CacheEntry(
                key=key,
                value=value,
                created_at=time.time(),
                ttl=ttl,
                access_count=1,
                last_accessed=time.time()
            )
            
            # Remove if exists (update)
            if key in self._cache:
                del self._cache[key]
            
            # Evict oldest if at capacity
            while len(self._cache) >= self.max_size:
                oldest_key = next(iter(self._cache))
                del self._cache[oldest_key]
                self.stats['evictions'] += 1
            
            # Store new entry
            self._cache[key] = entry
            self.stats['size'] = len(self._cache)
            
            return True
    
    def delete(self, key: str) -> bool:
        """
        Remove an item from cache.
        
        Args:
            key: Cache key
            
        Returns:
            True if item was removed
        """
        with self._lock:
            if key in self._cache:
                del self._cache[key]
                self.stats['size'] = len(self._cache)
                return True
            return False
    
    def clear(self) -> None:
        """Clear all cache entries."""
        with self._lock:
            self._cache.clear()
            self.stats['size'] = 0
            self.logger.info("Cache cleared")
    
    def get_query_key(self, query: str, k: int = 4, **kwargs) -> str:
        """
        Generate cache key for query results.
        
        Args:
            query: Search query
            k: Number of results
            **kwargs: Additional parameters
            
        Returns:
            Cache key string
        """
        # Create deterministic key from query parameters
        key_data = {
            'type': 'query',
            'query': query.strip().lower(),
            'k': k,
            **kwargs
        }
        
        key_string = json.dumps(key_data, sort_keys=True)
        return f"query_{hashlib.md5(key_string.encode()).hexdigest()}"
    
    def get_embedding_key(self, text: str, model: str) -> str:
        """
        Generate cache key for embeddings.
        
        Args:
            text: Input text
            model: Embedding model name
            
        Returns:
            Cache key string
        """
        key_string = f"embedding_{model}_{text.strip()}"
        return f"embed_{hashlib.md5(key_string.encode()).hexdigest()}"
    
    def get_llm_key(self, prompt: str, model: str, **kwargs) -> str:
        """
        Generate cache key for LLM responses.
        
        Args:
            prompt: LLM prompt
            model: Model name
            **kwargs: Additional parameters
            
        Returns:
            Cache key string
        """
        key_data = {
            'type': 'llm',
            'prompt': prompt.strip(),
            'model': model,
            **kwargs
        }
        
        key_string = json.dumps(key_data, sort_keys=True)
        return f"llm_{hashlib.md5(key_string.encode()).hexdigest()}"
    
    def cache_query_result(
        self, 
        query: str, 
        results: object, 
        k: int = 4, 
        ttl: float | None = None,
        **kwargs
    ) -> str:
        """
        Cache query results.
        
        Args:
            query: Original query
            results: Query results to cache
            k: Number of results
            ttl: Time-to-live
            **kwargs: Additional query parameters
            
        Returns:
            Cache key used
        """
        cache_key = self.get_query_key(query, k, **kwargs)
        self.set(cache_key, results, ttl)
        
        self.logger.debug(f"Cached query result: {cache_key[:16]}...")
        return cache_key
    
    def get_cached_query_result(
        self, 
        query: str, 
        k: int = 4, 
        **kwargs
    ) -> object | None:
        """
        Retrieve cached query results.
        
        Args:
            query: Search query
            k: Number of results
            **kwargs: Additional parameters
            
        Returns:
            Cached results or None
        """
        cache_key = self.get_query_key(query, k, **kwargs)
        result = self.get(cache_key)
        
        if result is not None:
            self.logger.debug(f"Cache hit for query: {cache_key[:16]}...")
        
        return result
    
    def cache_embedding(
        self, 
        text: str, 
        embedding: object, 
        model: str,
        ttl: float | None = None
    ) -> str:
        """
        Cache text embedding.
        
        Args:
            text: Input text
            embedding: Computed embedding
            model: Model name
            ttl: Time-to-live
            
        Returns:
            Cache key used
        """
        cache_key = self.get_embedding_key(text, model)
        # Use longer TTL for embeddings (they don't change often)
        ttl = ttl or (self.default_ttl * 24)  # 24 hours
        self.set(cache_key, embedding, ttl)
        
        self.logger.debug(f"Cached embedding: {cache_key[:16]}...")
        return cache_key
    
    def get_cached_embedding(self, text: str, model: str) -> object | None:
        """
        Retrieve cached embedding.
        
        Args:
            text: Input text
            model: Model name
            
        Returns:
            Cached embedding or None
        """
        cache_key = self.get_embedding_key(text, model)
        result = self.get(cache_key)
        
        if result is not None:
            self.logger.debug(f"Cache hit for embedding: {cache_key[:16]}...")
        
        return result
    
    def cache_llm_response(
        self,
        prompt: str,
        response: str,
        model: str,
        ttl: float | None = None,
        **kwargs
    ) -> str:
        """
        Cache LLM response.
        
        Args:
            prompt: LLM prompt
            response: Generated response
            model: Model name
            ttl: Time-to-live
            **kwargs: Additional parameters
            
        Returns:
            Cache key used
        """
        cache_key = self.get_llm_key(prompt, model, **kwargs)
        self.set(cache_key, response, ttl)
        
        self.logger.debug(f"Cached LLM response: {cache_key[:16]}...")
        return cache_key
    
    def get_cached_llm_response(
        self,
        prompt: str,
        model: str,
        **kwargs
    ) -> str | None:
        """
        Retrieve cached LLM response.
        
        Args:
            prompt: LLM prompt
            model: Model name
            **kwargs: Additional parameters
            
        Returns:
            Cached response or None
        """
        cache_key = self.get_llm_key(prompt, model, **kwargs)
        result = self.get(cache_key)
        
        if result is not None:
            self.logger.debug(f"Cache hit for LLM: {cache_key[:16]}...")
        
        return result
    
    def _cleanup_if_needed(self) -> None:
        """Clean up expired entries if cleanup interval has passed."""
        now = time.time()
        
        if (now - self._last_cleanup) > self.cleanup_interval:
            self._cleanup_expired()
            self._last_cleanup = now
    
    def _cleanup_expired(self) -> None:
        """Remove expired cache entries."""
        expired_keys = []
        
        for key, entry in self._cache.items():
            if entry.is_expired():
                expired_keys.append(key)
        
        for key in expired_keys:
            del self._cache[key]
            self.stats['expired'] += 1
        
        self.stats['size'] = len(self._cache)
        
        if expired_keys:
            self.logger.debug(f"Cleaned up {len(expired_keys)} expired cache entries")
    
    def get_cache_stats(self) -> dict[str, object]:
        """Get cache statistics."""
        with self._lock:
            hit_rate = (
                self.stats['hits'] / (self.stats['hits'] + self.stats['misses'])
                if (self.stats['hits'] + self.stats['misses']) > 0
                else 0.0
            )
            
            return {
                **self.stats,
                'hit_rate': hit_rate,
                'max_size': self.max_size,
                'default_ttl': self.default_ttl,
                'current_size': len(self._cache)
            }
    
    def get_cache_info(self) -> dict[str, object]:
        """Get detailed cache information."""
        with self._lock:
            entries_info = []
            
            for key, entry in list(self._cache.items())[:10]:  # Top 10 entries
                entries_info.append({
                    'key': key[:32] + '...' if len(key) > 32 else key,
                    'created_at': entry.created_at,
                    'ttl': entry.ttl,
                    'access_count': entry.access_count,
                    'last_accessed': entry.last_accessed,
                    'expired': entry.is_expired()
                })
            
            return {
                'stats': self.get_cache_stats(),
                'sample_entries': entries_info,
                'config': {
                    'max_size': self.max_size,
                    'default_ttl': self.default_ttl,
                    'cleanup_interval': self.cleanup_interval
                }
            }