"""Configuration for TRM.

Defines configuration options for recursive reasoning.
"""

from dataclasses import dataclass


@dataclass
class TRMConfig:
    """Configuration for TRM recursive reasoning.
    
    Attributes:
        max_depth: Maximum recursion depth for decomposition
        max_sub_queries: Maximum sub-queries per decomposition
        cache_enabled: Enable semantic caching
        cache_ttl_hours: Cache entry time-to-live in hours
        similarity_threshold: Minimum similarity for cache hits (0.0-1.0)
        aggregation_strategy: Strategy for combining sub-answers
        min_complexity_for_decomposition: Minimum complexity to trigger decomposition
        temperature: LLM temperature for generation
        max_tokens: Maximum tokens for generation
    """
    
    # Decomposition settings
    max_depth: int = 3
    max_sub_queries: int = 5
    
    # Cache settings
    cache_enabled: bool = True
    cache_ttl_hours: float = 1.0
    similarity_threshold: float = 0.85
    
    # Aggregation settings
    aggregation_strategy: str = "hierarchical"
    
    # Complexity thresholds
    min_complexity_for_decomposition: str = "moderate"
    
    # LLM settings
    temperature: float = 0.7
    max_tokens: int = 2048
    
    def should_decompose(self, complexity: str) -> bool:
        """Check if query should be decomposed based on complexity.
        
        Args:
            complexity: Complexity level string
            
        Returns:
            True if decomposition should be triggered
        """
        complexity_order = ["simple", "moderate", "complex", "multi_hop"]
        min_idx = complexity_order.index(self.min_complexity_for_decomposition)
        current_idx = complexity_order.index(complexity)
        return current_idx >= min_idx
