"""Semantic caching for TRM.

Caches sub-answers with similarity-based retrieval.
"""

import math
from datetime import datetime

from trm.models import CacheEntry
from trm.protocols import EmbeddingServiceProtocol


class SubAnswerCache:
    """Semantic cache for sub-query answers.
    
    Uses embedding similarity for cache lookups, allowing
    semantically similar queries to share cached answers.
    
    Attributes:
        embedding_service: Service for generating embeddings
        similarity_threshold: Minimum similarity for cache hits
        ttl_hours: Time-to-live for cache entries
    """
    
    def __init__(
        self,
        embedding_service: EmbeddingServiceProtocol,
        similarity_threshold: float = 0.85,
        ttl_hours: float = 1.0,
        max_entries: int = 1000,
    ):
        """Initialize cache.
        
        Args:
            embedding_service: Service for embeddings
            similarity_threshold: Minimum similarity (0.0-1.0)
            ttl_hours: Entry TTL in hours
            max_entries: Maximum cache entries
        """
        self.embedding_service = embedding_service
        self.similarity_threshold = similarity_threshold
        self.ttl_hours = ttl_hours
        self.max_entries = max_entries
        self._cache: list[CacheEntry] = []
    
    async def get(self, query: str) -> str | None:
        """Get cached answer for query.
        
        Args:
            query: Query to look up
            
        Returns:
            Cached answer if found, None otherwise
        """
        # Clean expired entries
        self._clean_expired()
        
        if not self._cache:
            return None
        
        # Get query embedding
        query_embedding = await self.embedding_service.embed(query)
        
        # Find best match
        best_match: CacheEntry | None = None
        best_similarity = 0.0
        
        for entry in self._cache:
            similarity = self._cosine_similarity(
                query_embedding, entry.query_embedding
            )
            if similarity > best_similarity and similarity >= self.similarity_threshold:
                best_similarity = similarity
                best_match = entry
        
        if best_match:
            best_match.hit_count += 1
            return best_match.answer
        
        return None
    
    async def set(self, query: str, answer: str) -> None:
        """Cache answer for query.
        
        Args:
            query: Query text
            answer: Answer to cache
        """
        # Enforce max entries
        if len(self._cache) >= self.max_entries:
            self._evict_oldest()
        
        # Get embedding for query
        query_embedding = await self.embedding_service.embed(query)
        
        # Check if similar entry exists (update instead of duplicate)
        for entry in self._cache:
            similarity = self._cosine_similarity(
                query_embedding, entry.query_embedding
            )
            if similarity >= self.similarity_threshold:
                entry.answer = answer
                entry.created_at = datetime.utcnow()
                return
        
        # Add new entry
        self._cache.append(CacheEntry(
            query=query,
            query_embedding=query_embedding,
            answer=answer,
            ttl_hours=self.ttl_hours,
        ))
    
    def clear(self) -> None:
        """Clear all cache entries."""
        self._cache.clear()
    
    def _clean_expired(self) -> None:
        """Remove expired cache entries."""
        self._cache = [e for e in self._cache if not e.is_expired]
    
    def _evict_oldest(self) -> None:
        """Evict oldest/least used entries."""
        if self._cache:
            # Sort by hit count (ascending) then by created_at (ascending)
            self._cache.sort(key=lambda e: (e.hit_count, e.created_at))
            # Remove 10% oldest
            remove_count = max(1, len(self._cache) // 10)
            self._cache = self._cache[remove_count:]
    
    @staticmethod
    def _cosine_similarity(vec1: list[float], vec2: list[float]) -> float:
        """Calculate cosine similarity between vectors.
        
        Args:
            vec1: First vector
            vec2: Second vector
            
        Returns:
            Cosine similarity (0.0-1.0)
        """
        if len(vec1) != len(vec2):
            return 0.0
        
        dot_product = sum(a * b for a, b in zip(vec1, vec2))
        norm1 = math.sqrt(sum(a * a for a in vec1))
        norm2 = math.sqrt(sum(b * b for b in vec2))
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2)
    
    @property
    def size(self) -> int:
        """Get current cache size."""
        return len(self._cache)
    
    @property
    def stats(self) -> dict:
        """Get cache statistics."""
        total_hits = sum(e.hit_count for e in self._cache)
        return {
            "size": len(self._cache),
            "total_hits": total_hits,
            "max_entries": self.max_entries,
            "ttl_hours": self.ttl_hours,
            "similarity_threshold": self.similarity_threshold,
        }
