"""TRM (Tiny Recursive Reasoning Model).

Recursive query decomposition framework for RAG systems.

Example:
    from trm import RecursiveReasoner, TRMConfig
    
    reasoner = RecursiveReasoner(
        llm_provider=your_llm,
        embedding_service=your_embeddings,
        config=TRMConfig(max_depth=3),
    )
    
    result = await reasoner.process(
        "How does photosynthesis affect climate?"
    )
"""

from trm.aggregator import ResponseAggregator
from trm.cache import SubAnswerCache
from trm.complexity import QueryComplexityClassifier
from trm.config import TRMConfig
from trm.decomposer import QueryDecomposer
from trm.models import (
    AggregationStrategy,
    CacheEntry,
    DecompositionResult,
    QueryComplexity,
    ReasoningResult,
    SubQuery,
    SubResult,
)
from trm.protocols import EmbeddingServiceProtocol, LLMProviderProtocol
from trm.reasoner import RecursiveReasoner

__version__ = "0.1.0"

__all__ = [
    # Main classes
    "RecursiveReasoner",
    "QueryComplexityClassifier",
    "QueryDecomposer",
    "SubAnswerCache",
    "ResponseAggregator",
    # Configuration
    "TRMConfig",
    # Models
    "QueryComplexity",
    "AggregationStrategy",
    "SubQuery",
    "SubResult",
    "DecompositionResult",
    "ReasoningResult",
    "CacheEntry",
    # Protocols
    "LLMProviderProtocol",
    "EmbeddingServiceProtocol",
]
