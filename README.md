# TRM (Tiny Recursive Reasoning Model)

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**TRM** is a recursive query decomposition framework for RAG systems. It breaks down complex queries into simpler sub-queries, processes them independently, and aggregates results into coherent answers.

## Key Features

- **Recursive Decomposition**: Automatically breaks complex queries into manageable sub-queries
- **Complexity Classification**: Routes queries based on complexity (SIMPLE, MODERATE, COMPLEX, MULTI_HOP)
- **Semantic Caching**: Caches sub-answers with semantic similarity matching
- **Hierarchical Aggregation**: Combines sub-answers into coherent final responses
- **Protocol-Based DI**: Framework-agnostic design with injectable providers

## Installation

```bash
pip install git+https://github.com/arbgjr/trm.git@main
```

## Quick Start

```python
from trm import RecursiveReasoner, TRMConfig

# Create reasoner with your LLM and embedding providers
reasoner = RecursiveReasoner(
    llm_provider=your_llm_provider,      # Implements LLMProviderProtocol
    embedding_service=your_embeddings,    # Implements EmbeddingServiceProtocol
    config=TRMConfig(
        max_depth=3,
        max_sub_queries=5,
        cache_enabled=True,
    )
)

# Process a complex query
result = await reasoner.process(
    query="How does photosynthesis work and what are its effects on climate?"
)

print(result.final_answer)
print(f"Sub-queries processed: {len(result.sub_results)}")
print(f"Cache hits: {result.cache_hits}")
```

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    RecursiveReasoner                        │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│   ┌───────────────┐    ┌───────────────┐                   │
│   │   Complexity  │───▶│   Decomposer  │                   │
│   │   Classifier  │    │               │                   │
│   └───────────────┘    └───────┬───────┘                   │
│                                │                            │
│                    ┌───────────┴───────────┐               │
│                    ▼                       ▼               │
│            ┌─────────────┐         ┌─────────────┐         │
│            │ SubAnswer   │         │ SubAnswer   │         │
│            │ Cache       │         │ Cache       │         │
│            └──────┬──────┘         └──────┬──────┘         │
│                   │                       │                │
│                   └───────────┬───────────┘                │
│                               ▼                            │
│                       ┌─────────────┐                      │
│                       │ Aggregator  │                      │
│                       └─────────────┘                      │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

## Components

### QueryComplexityClassifier

Classifies queries into complexity levels:

```python
from trm import QueryComplexityClassifier, QueryComplexity

classifier = QueryComplexityClassifier(llm_provider=llm)
complexity = await classifier.classify("What is the capital of France?")
# complexity == QueryComplexity.SIMPLE
```

### QueryDecomposer

Breaks complex queries into sub-queries:

```python
from trm import QueryDecomposer

decomposer = QueryDecomposer(llm_provider=llm)
sub_queries = await decomposer.decompose(
    "Compare the economic policies of the US and EU"
)
# ["What are the main economic policies of the US?",
#  "What are the main economic policies of the EU?",
#  "What are the key differences between US and EU economic policies?"]
```

### SubAnswerCache

Semantic caching for sub-answers:

```python
from trm import SubAnswerCache

cache = SubAnswerCache(
    embedding_service=embeddings,
    similarity_threshold=0.85,
    ttl_hours=1.0
)

# Check cache
cached = await cache.get("What is photosynthesis?")
if not cached:
    answer = await generate_answer(...)
    await cache.set("What is photosynthesis?", answer)
```

### ResponseAggregator

Combines sub-answers into coherent response:

```python
from trm import ResponseAggregator, AggregationStrategy

aggregator = ResponseAggregator(
    llm_provider=llm,
    strategy=AggregationStrategy.HIERARCHICAL
)

final = await aggregator.aggregate(
    original_query="How does climate change affect oceans?",
    sub_results=[...]
)
```

## Protocol Interfaces

TRM uses protocol-based dependency injection for maximum flexibility:

```python
from typing import Protocol, runtime_checkable

@runtime_checkable
class LLMProviderProtocol(Protocol):
    """Protocol for LLM providers."""
    async def generate(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> str: ...

@runtime_checkable
class EmbeddingServiceProtocol(Protocol):
    """Protocol for embedding services."""
    async def embed(self, text: str) -> list[float]: ...
    async def embed_batch(self, texts: list[str]) -> list[list[float]]: ...
```

## Configuration

```python
from trm import TRMConfig

config = TRMConfig(
    # Decomposition settings
    max_depth=3,              # Maximum recursion depth
    max_sub_queries=5,        # Max sub-queries per decomposition
    
    # Cache settings
    cache_enabled=True,
    cache_ttl_hours=1.0,
    similarity_threshold=0.85,
    
    # Aggregation settings
    aggregation_strategy="hierarchical",  # "simple", "hierarchical", "weighted"
    
    # Complexity thresholds
    min_complexity_for_decomposition="moderate",  # "simple", "moderate", "complex"
)
```

## Deep-Thought Integration

TRM is designed to integrate with Deep-Thought via an adapter:

```python
# src/products/trm.py (in Deep-Thought)
from trm import (
    RecursiveReasoner,
    QueryComplexityClassifier,
    QueryDecomposer,
    SubAnswerCache,
    ResponseAggregator,
    TRMConfig,
    QueryComplexity,
    AggregationStrategy,
    LLMProviderProtocol,
    EmbeddingServiceProtocol,
)

__all__ = [
    "RecursiveReasoner",
    "QueryComplexityClassifier",
    "QueryDecomposer",
    "SubAnswerCache",
    "ResponseAggregator",
    "TRMConfig",
    "QueryComplexity",
    "AggregationStrategy",
    "LLMProviderProtocol",
    "EmbeddingServiceProtocol",
]
```

## License

MIT License - see [LICENSE](LICENSE) for details.

## Related Projects

- [Deep-Thought](https://github.com/arbgjr/deep-thought) - Intelligent knowledge processing system
- [SEAL](https://github.com/arbgjr/seal) - Self-Adapting Language Models
