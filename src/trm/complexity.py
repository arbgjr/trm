"""Query complexity classification for TRM.

Classifies queries into complexity levels for routing decisions.
"""

import re
from typing import Any

from trm.models import QueryComplexity
from trm.protocols import LLMProviderProtocol


class QueryComplexityClassifier:
    """Classifies query complexity for decomposition decisions.
    
    Uses heuristics and optional LLM-based classification to determine
    query complexity levels.
    
    Attributes:
        llm_provider: LLM provider for classification (optional)
        use_llm: Whether to use LLM for classification
    """
    
    # Heuristic indicators
    MULTI_HOP_INDICATORS = [
        "compare", "contrast", "analyze", "evaluate", "relationship between",
        "how does .* affect", "what are the differences", "explain the connection",
        "both .* and", "impact of .* on"
    ]
    
    COMPLEX_INDICATORS = [
        "how does", "why does", "explain how", "describe the process",
        "what causes", "what are the steps", "in detail", "elaborate on"
    ]
    
    MODERATE_INDICATORS = [
        "what is", "who is", "when did", "where is", "which",
        "define", "list", "name"
    ]
    
    def __init__(
        self,
        llm_provider: LLMProviderProtocol | None = None,
        use_llm: bool = False,
    ):
        """Initialize classifier.
        
        Args:
            llm_provider: LLM provider for classification
            use_llm: Whether to use LLM (requires llm_provider)
        """
        self.llm_provider = llm_provider
        self.use_llm = use_llm and llm_provider is not None
    
    async def classify(self, query: str, context: dict[str, Any] | None = None) -> QueryComplexity:
        """Classify query complexity.
        
        Args:
            query: Query text to classify
            context: Optional context for classification
            
        Returns:
            QueryComplexity level
        """
        if self.use_llm and self.llm_provider:
            return await self._classify_with_llm(query, context)
        return self._classify_with_heuristics(query)
    
    def _classify_with_heuristics(self, query: str) -> QueryComplexity:
        """Classify using rule-based heuristics.
        
        Args:
            query: Query text
            
        Returns:
            QueryComplexity based on pattern matching
        """
        query_lower = query.lower()
        
        # Check multi-hop indicators
        for pattern in self.MULTI_HOP_INDICATORS:
            if re.search(pattern, query_lower):
                return QueryComplexity.MULTI_HOP
        
        # Check complex indicators
        for pattern in self.COMPLEX_INDICATORS:
            if re.search(pattern, query_lower):
                return QueryComplexity.COMPLEX
        
        # Check moderate indicators
        for pattern in self.MODERATE_INDICATORS:
            if re.search(pattern, query_lower):
                return QueryComplexity.MODERATE
        
        # Check query length and structure
        word_count = len(query.split())
        if word_count > 20:
            return QueryComplexity.COMPLEX
        if word_count > 10:
            return QueryComplexity.MODERATE
        
        # Check for multiple questions
        question_marks = query.count("?")
        if question_marks > 1:
            return QueryComplexity.COMPLEX
        
        return QueryComplexity.SIMPLE
    
    async def _classify_with_llm(
        self, query: str, context: dict[str, Any] | None = None
    ) -> QueryComplexity:
        """Classify using LLM.
        
        Args:
            query: Query text
            context: Optional context
            
        Returns:
            QueryComplexity from LLM classification
        """
        prompt = f"""Classify the complexity of this query into one of these categories:
- SIMPLE: Direct factual question with a single answer
- MODERATE: Requires some reasoning but straightforward
- COMPLEX: Multi-step reasoning, analysis, or explanation
- MULTI_HOP: Requires combining information from multiple sources

Query: {query}

Respond with ONLY one word: SIMPLE, MODERATE, COMPLEX, or MULTI_HOP"""

        if not self.llm_provider:
            return self._classify_with_heuristics(query)
            
        response = await self.llm_provider.generate(
            prompt=prompt,
            temperature=0.0,
            max_tokens=10,
        )
        
        response_upper = response.strip().upper()
        
        if "MULTI_HOP" in response_upper:
            return QueryComplexity.MULTI_HOP
        if "COMPLEX" in response_upper:
            return QueryComplexity.COMPLEX
        if "MODERATE" in response_upper:
            return QueryComplexity.MODERATE
        
        return QueryComplexity.SIMPLE
