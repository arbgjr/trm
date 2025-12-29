"""Recursive reasoner for TRM.

Main orchestrator for recursive query decomposition and reasoning.
"""

import time
from typing import Any, Callable, Awaitable

from trm.aggregator import ResponseAggregator
from trm.cache import SubAnswerCache
from trm.complexity import QueryComplexityClassifier
from trm.config import TRMConfig
from trm.decomposer import QueryDecomposer
from trm.models import (
    AggregationStrategy,
    QueryComplexity,
    ReasoningResult,
    SubQuery,
    SubResult,
)
from trm.protocols import EmbeddingServiceProtocol, LLMProviderProtocol


class RecursiveReasoner:
    """Main orchestrator for recursive reasoning.
    
    Coordinates query classification, decomposition, caching,
    answer generation, and aggregation.
    
    Attributes:
        llm_provider: LLM provider for generation
        embedding_service: Service for embeddings (optional, for caching)
        config: TRM configuration
    """
    
    def __init__(
        self,
        llm_provider: LLMProviderProtocol,
        embedding_service: EmbeddingServiceProtocol | None = None,
        config: TRMConfig | None = None,
        answer_generator: Callable[[str], Awaitable[str]] | None = None,
    ):
        """Initialize reasoner.
        
        Args:
            llm_provider: LLM provider for generation
            embedding_service: Embedding service (required if caching enabled)
            config: TRM configuration
            answer_generator: Custom answer generator function (optional)
        """
        self.llm_provider = llm_provider
        self.embedding_service = embedding_service
        self.config = config or TRMConfig()
        self._answer_generator = answer_generator
        
        # Initialize components
        self.classifier = QueryComplexityClassifier(
            llm_provider=llm_provider,
            use_llm=False,  # Use heuristics by default for speed
        )
        
        self.decomposer = QueryDecomposer(
            llm_provider=llm_provider,
            max_sub_queries=self.config.max_sub_queries,
        )
        
        self.aggregator = ResponseAggregator(
            llm_provider=llm_provider,
            strategy=AggregationStrategy(self.config.aggregation_strategy),
        )
        
        # Initialize cache if enabled and embedding service provided
        self.cache: SubAnswerCache | None = None
        if self.config.cache_enabled and embedding_service:
            self.cache = SubAnswerCache(
                embedding_service=embedding_service,
                similarity_threshold=self.config.similarity_threshold,
                ttl_hours=self.config.cache_ttl_hours,
            )
    
    async def process(
        self,
        query: str,
        context: dict[str, Any] | None = None,
    ) -> ReasoningResult:
        """Process query with recursive reasoning.
        
        Main entry point for query processing. Handles classification,
        decomposition, caching, generation, and aggregation.
        
        Args:
            query: User query
            context: Optional context for processing
            
        Returns:
            ReasoningResult with final answer and metadata
        """
        start_time = time.time()
        cache_hits = 0
        
        # 1. Classify query complexity
        complexity = await self.classifier.classify(query, context)
        
        # 2. Check if decomposition needed
        if not self.config.should_decompose(complexity.value):
            # Simple query - direct answer
            answer = await self._generate_answer(query)
            return ReasoningResult(
                original_query=query,
                final_answer=answer,
                complexity=complexity,
                sub_results=[],
                cache_hits=0,
                total_latency_ms=(time.time() - start_time) * 1000,
            )
        
        # 3. Decompose query
        decomposition = await self.decomposer.decompose(
            query=query,
            complexity=complexity,
        )
        
        if not decomposition.requires_decomposition:
            answer = await self._generate_answer(query)
            return ReasoningResult(
                original_query=query,
                final_answer=answer,
                complexity=complexity,
                sub_results=[],
                cache_hits=0,
                total_latency_ms=(time.time() - start_time) * 1000,
            )
        
        # 4. Process sub-queries
        sub_results = []
        for sub_query in decomposition.sub_queries:
            result = await self._process_sub_query(sub_query)
            if result.from_cache:
                cache_hits += 1
            sub_results.append(result)
        
        # 5. Aggregate results
        final_answer = await self.aggregator.aggregate(
            original_query=query,
            sub_results=sub_results,
        )
        
        return ReasoningResult(
            original_query=query,
            final_answer=final_answer,
            complexity=complexity,
            sub_results=sub_results,
            cache_hits=cache_hits,
            total_latency_ms=(time.time() - start_time) * 1000,
            metadata={
                "decomposition_count": len(decomposition.sub_queries),
            },
        )
    
    async def _process_sub_query(self, sub_query: SubQuery) -> SubResult:
        """Process individual sub-query.
        
        Args:
            sub_query: Sub-query to process
            
        Returns:
            SubResult with answer
        """
        start_time = time.time()
        from_cache = False
        
        # Check cache first
        if self.cache:
            cached_answer = await self.cache.get(sub_query.text)
            if cached_answer:
                return SubResult(
                    query=sub_query,
                    answer=cached_answer,
                    from_cache=True,
                    latency_ms=(time.time() - start_time) * 1000,
                )
        
        # Generate answer
        answer = await self._generate_answer(sub_query.text)
        
        # Cache result
        if self.cache:
            await self.cache.set(sub_query.text, answer)
        
        return SubResult(
            query=sub_query,
            answer=answer,
            from_cache=from_cache,
            latency_ms=(time.time() - start_time) * 1000,
        )
    
    async def _generate_answer(self, query: str) -> str:
        """Generate answer for query.
        
        Uses custom answer generator if provided, otherwise uses LLM directly.
        
        Args:
            query: Query to answer
            
        Returns:
            Generated answer
        """
        if self._answer_generator:
            return await self._answer_generator(query)
        
        prompt = f"Answer this question clearly and concisely:\n\n{query}"
        return await self.llm_provider.generate(
            prompt=prompt,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )
    
    def get_cache_stats(self) -> dict[str, Any] | None:
        """Get cache statistics.
        
        Returns:
            Cache stats dictionary or None if caching disabled
        """
        if self.cache:
            return self.cache.stats
        return None
    
    def clear_cache(self) -> None:
        """Clear the answer cache."""
        if self.cache:
            self.cache.clear()
