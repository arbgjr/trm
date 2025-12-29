"""Data models for TRM.

Defines core data structures for query decomposition and aggregation.
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any
from uuid import UUID, uuid4


class QueryComplexity(Enum):
    """Complexity levels for queries."""
    
    SIMPLE = "simple"           # Direct factual question
    MODERATE = "moderate"       # Requires some reasoning
    COMPLEX = "complex"         # Multi-step reasoning
    MULTI_HOP = "multi_hop"     # Requires multiple knowledge sources


class AggregationStrategy(Enum):
    """Strategies for aggregating sub-answers."""
    
    SIMPLE = "simple"           # Concatenate with basic formatting
    HIERARCHICAL = "hierarchical"  # Build structured response
    WEIGHTED = "weighted"       # Weight by confidence scores


@dataclass
class SubQuery:
    """A sub-query derived from decomposition."""
    
    query_id: UUID = field(default_factory=uuid4)
    text: str = ""
    parent_id: UUID | None = None
    depth: int = 0
    order: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SubResult:
    """Result for a sub-query."""
    
    query: SubQuery
    answer: str = ""
    confidence: float = 0.0
    sources: list[str] = field(default_factory=list)
    from_cache: bool = False
    latency_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class DecompositionResult:
    """Result of query decomposition."""
    
    original_query: str
    complexity: QueryComplexity
    sub_queries: list[SubQuery] = field(default_factory=list)
    requires_decomposition: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ReasoningResult:
    """Final result of recursive reasoning."""
    
    result_id: UUID = field(default_factory=uuid4)
    original_query: str = ""
    final_answer: str = ""
    complexity: QueryComplexity = QueryComplexity.SIMPLE
    sub_results: list[SubResult] = field(default_factory=list)
    cache_hits: int = 0
    total_latency_ms: float = 0.0
    created_at: datetime = field(default_factory=datetime.utcnow)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CacheEntry:
    """Entry in the sub-answer cache."""
    
    query: str
    query_embedding: list[float]
    answer: str
    created_at: datetime = field(default_factory=datetime.utcnow)
    ttl_hours: float = 1.0
    hit_count: int = 0
    
    @property
    def is_expired(self) -> bool:
        """Check if cache entry has expired."""
        from datetime import timedelta
        expiry = self.created_at + timedelta(hours=self.ttl_hours)
        return datetime.utcnow() > expiry
