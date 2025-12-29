"""Query decomposition for TRM.

Breaks complex queries into simpler sub-queries.
"""

import json
import re
from typing import Any
from uuid import UUID

from trm.models import DecompositionResult, QueryComplexity, SubQuery
from trm.protocols import LLMProviderProtocol


class QueryDecomposer:
    """Decomposes complex queries into sub-queries.
    
    Uses LLM-based decomposition with structured output parsing.
    
    Attributes:
        llm_provider: LLM provider for decomposition
        max_sub_queries: Maximum sub-queries to generate
    """
    
    DECOMPOSITION_PROMPT = """You are a query decomposition expert. Break down this complex query into simpler sub-queries that, when answered together, will provide a complete answer.

Original Query: {query}

Rules:
1. Generate 2-{max_queries} sub-queries
2. Each sub-query should be self-contained
3. Sub-queries should cover all aspects of the original query
4. Order sub-queries logically (foundational first)
5. Avoid redundant or overlapping sub-queries

Respond in JSON format:
{{
    "sub_queries": [
        "First sub-query here",
        "Second sub-query here"
    ],
    "reasoning": "Brief explanation of decomposition strategy"
}}"""

    def __init__(
        self,
        llm_provider: LLMProviderProtocol,
        max_sub_queries: int = 5,
    ):
        """Initialize decomposer.
        
        Args:
            llm_provider: LLM provider for decomposition
            max_sub_queries: Maximum sub-queries per decomposition
        """
        self.llm_provider = llm_provider
        self.max_sub_queries = max_sub_queries
    
    async def decompose(
        self,
        query: str,
        complexity: QueryComplexity,
        parent_id: UUID | None = None,
        depth: int = 0,
    ) -> DecompositionResult:
        """Decompose query into sub-queries.
        
        Args:
            query: Original query text
            complexity: Query complexity level
            parent_id: Parent query ID for recursive decomposition
            depth: Current recursion depth
            
        Returns:
            DecompositionResult with sub-queries
        """
        # Simple queries don't need decomposition
        if complexity == QueryComplexity.SIMPLE:
            return DecompositionResult(
                original_query=query,
                complexity=complexity,
                sub_queries=[],
                requires_decomposition=False,
            )
        
        prompt = self.DECOMPOSITION_PROMPT.format(
            query=query,
            max_queries=self.max_sub_queries,
        )
        
        response = await self.llm_provider.generate(
            prompt=prompt,
            temperature=0.3,
            max_tokens=1024,
        )
        
        sub_queries = self._parse_response(response, query, parent_id, depth)
        
        return DecompositionResult(
            original_query=query,
            complexity=complexity,
            sub_queries=sub_queries,
            requires_decomposition=len(sub_queries) > 0,
            metadata={"raw_response": response},
        )
    
    def _parse_response(
        self,
        response: str,
        original_query: str,
        parent_id: UUID | None,
        depth: int,
    ) -> list[SubQuery]:
        """Parse LLM response into SubQuery objects.
        
        Args:
            response: Raw LLM response
            original_query: Original query for fallback
            parent_id: Parent query ID
            depth: Current depth
            
        Returns:
            List of SubQuery objects
        """
        sub_queries = []
        
        try:
            # Try to parse JSON response
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group())
                query_texts = data.get("sub_queries", [])
                
                for i, text in enumerate(query_texts[:self.max_sub_queries]):
                    sub_queries.append(SubQuery(
                        text=text.strip(),
                        parent_id=parent_id,
                        depth=depth + 1,
                        order=i,
                    ))
        except (json.JSONDecodeError, AttributeError):
            # Fallback: Extract numbered items
            lines = response.split("\n")
            for i, line in enumerate(lines):
                # Match patterns like "1.", "1)", "- "
                match = re.match(r'^[\d\-\*\)\.]+\s*(.+)', line.strip())
                if match:
                    text = match.group(1).strip()
                    if text and len(text) > 5:
                        sub_queries.append(SubQuery(
                            text=text,
                            parent_id=parent_id,
                            depth=depth + 1,
                            order=len(sub_queries),
                        ))
                        if len(sub_queries) >= self.max_sub_queries:
                            break
        
        return sub_queries
