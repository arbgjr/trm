"""Tests for QueryComplexityClassifier."""

import pytest
from trm import QueryComplexityClassifier, QueryComplexity


class TestQueryComplexityClassifier:
    """Tests for complexity classification."""
    
    @pytest.fixture
    def classifier(self):
        """Create classifier without LLM (heuristics only)."""
        return QueryComplexityClassifier()
    
    def test_simple_query(self, classifier):
        """Test: Given simple factual query, when classified, then returns SIMPLE."""
        import asyncio
        result = asyncio.get_event_loop().run_until_complete(
            classifier.classify("What is the capital of France?")
        )
        assert result == QueryComplexity.SIMPLE
    
    def test_moderate_query(self, classifier):
        """Test: Given definitional query, when classified, then returns MODERATE."""
        import asyncio
        result = asyncio.get_event_loop().run_until_complete(
            classifier.classify("What is photosynthesis?")
        )
        assert result == QueryComplexity.MODERATE
    
    def test_complex_query(self, classifier):
        """Test: Given explanatory query, when classified, then returns COMPLEX."""
        import asyncio
        result = asyncio.get_event_loop().run_until_complete(
            classifier.classify("How does machine learning work in detail?")
        )
        assert result == QueryComplexity.COMPLEX
    
    def test_multi_hop_query(self, classifier):
        """Test: Given comparative query, when classified, then returns MULTI_HOP."""
        import asyncio
        result = asyncio.get_event_loop().run_until_complete(
            classifier.classify("Compare and contrast the economic policies of the US and EU")
        )
        assert result == QueryComplexity.MULTI_HOP
    
    def test_long_query_is_complex(self, classifier):
        """Test: Given long query, when classified, then at least COMPLEX."""
        import asyncio
        long_query = "I need to understand how the " + " ".join(["word"] * 25) + " works"
        result = asyncio.get_event_loop().run_until_complete(
            classifier.classify(long_query)
        )
        assert result in [QueryComplexity.COMPLEX, QueryComplexity.MULTI_HOP]
    
    def test_multiple_questions(self, classifier):
        """Test: Given multiple questions, when classified, then at least COMPLEX."""
        import asyncio
        result = asyncio.get_event_loop().run_until_complete(
            classifier.classify("What is AI? How does it work?")
        )
        assert result in [QueryComplexity.COMPLEX, QueryComplexity.MULTI_HOP]
