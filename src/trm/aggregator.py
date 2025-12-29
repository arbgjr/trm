"""Response aggregation for TRM.

Combines sub-answers into coherent final responses.
"""

from trm.models import AggregationStrategy, SubResult
from trm.protocols import LLMProviderProtocol


class ResponseAggregator:
    """Aggregates sub-answers into final response.
    
    Supports multiple aggregation strategies for different use cases.
    
    Attributes:
        llm_provider: LLM provider for synthesis
        strategy: Aggregation strategy to use
    """
    
    HIERARCHICAL_PROMPT = """Synthesize these sub-answers into a coherent, comprehensive response to the original query.

Original Query: {original_query}

Sub-Answers:
{sub_answers}

Instructions:
1. Create a unified response that addresses the original query
2. Integrate information from all sub-answers logically
3. Maintain consistent tone and style
4. Avoid redundancy while preserving important details
5. Structure the response clearly

Synthesized Response:"""

    WEIGHTED_PROMPT = """Synthesize these sub-answers into a response, prioritizing higher-confidence answers.

Original Query: {original_query}

Sub-Answers (with confidence scores):
{sub_answers}

Instructions:
1. Prioritize information from higher-confidence answers
2. Note any conflicts between sources
3. Create a balanced, comprehensive response

Synthesized Response:"""

    def __init__(
        self,
        llm_provider: LLMProviderProtocol,
        strategy: AggregationStrategy = AggregationStrategy.HIERARCHICAL,
    ):
        """Initialize aggregator.
        
        Args:
            llm_provider: LLM provider for synthesis
            strategy: Aggregation strategy
        """
        self.llm_provider = llm_provider
        self.strategy = strategy
    
    async def aggregate(
        self,
        original_query: str,
        sub_results: list[SubResult],
    ) -> str:
        """Aggregate sub-results into final answer.
        
        Args:
            original_query: Original query text
            sub_results: List of sub-query results
            
        Returns:
            Aggregated final answer
        """
        if not sub_results:
            return ""
        
        if len(sub_results) == 1:
            return sub_results[0].answer
        
        if self.strategy == AggregationStrategy.SIMPLE:
            return self._aggregate_simple(sub_results)
        elif self.strategy == AggregationStrategy.WEIGHTED:
            return await self._aggregate_weighted(original_query, sub_results)
        else:
            return await self._aggregate_hierarchical(original_query, sub_results)
    
    def _aggregate_simple(self, sub_results: list[SubResult]) -> str:
        """Simple concatenation with formatting.
        
        Args:
            sub_results: Sub-query results
            
        Returns:
            Formatted concatenation
        """
        parts = []
        for result in sub_results:
            query_text = result.query.text
            answer = result.answer.strip()
            parts.append(f"**{query_text}**\n{answer}")
        
        return "\n\n".join(parts)
    
    async def _aggregate_hierarchical(
        self,
        original_query: str,
        sub_results: list[SubResult],
    ) -> str:
        """Hierarchical LLM-based synthesis.
        
        Args:
            original_query: Original query
            sub_results: Sub-query results
            
        Returns:
            Synthesized response
        """
        sub_answers = "\n\n".join([
            f"Q{i+1}: {r.query.text}\nA{i+1}: {r.answer}"
            for i, r in enumerate(sub_results)
        ])
        
        prompt = self.HIERARCHICAL_PROMPT.format(
            original_query=original_query,
            sub_answers=sub_answers,
        )
        
        return await self.llm_provider.generate(
            prompt=prompt,
            temperature=0.5,
            max_tokens=2048,
        )
    
    async def _aggregate_weighted(
        self,
        original_query: str,
        sub_results: list[SubResult],
    ) -> str:
        """Confidence-weighted synthesis.
        
        Args:
            original_query: Original query
            sub_results: Sub-query results
            
        Returns:
            Synthesized response with confidence weighting
        """
        # Sort by confidence (highest first)
        sorted_results = sorted(
            sub_results, key=lambda r: r.confidence, reverse=True
        )
        
        sub_answers = "\n\n".join([
            f"Q{i+1} (confidence: {r.confidence:.2f}): {r.query.text}\nA{i+1}: {r.answer}"
            for i, r in enumerate(sorted_results)
        ])
        
        prompt = self.WEIGHTED_PROMPT.format(
            original_query=original_query,
            sub_answers=sub_answers,
        )
        
        return await self.llm_provider.generate(
            prompt=prompt,
            temperature=0.5,
            max_tokens=2048,
        )
