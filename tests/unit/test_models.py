"""Tests for TRM models."""

import pytest
from datetime import datetime, timedelta
from trm.models import (
    QueryComplexity,
    AggregationStrategy,
    SubQuery,
    SubResult,
    CacheEntry,
    ReasoningResult,
)


class TestQueryComplexity:
    """Tests for QueryComplexity enum."""
    
    def test_values(self):
        """Test: Given enum, when accessed, then has expected values."""
        assert QueryComplexity.SIMPLE.value == "simple"
        assert QueryComplexity.MODERATE.value == "moderate"
        assert QueryComplexity.COMPLEX.value == "complex"
        assert QueryComplexity.MULTI_HOP.value == "multi_hop"


class TestSubQuery:
    """Tests for SubQuery dataclass."""
    
    def test_creation(self):
        """Test: Given text, when created, then has default values."""
        sq = SubQuery(text="What is AI?")
        assert sq.text == "What is AI?"
        assert sq.depth == 0
        assert sq.order == 0
        assert sq.parent_id is None


class TestCacheEntry:
    """Tests for CacheEntry dataclass."""
    
    def test_not_expired(self):
        """Test: Given new entry, when checked, then not expired."""
        entry = CacheEntry(
            query="test",
            query_embedding=[0.1, 0.2],
            answer="answer",
            ttl_hours=1.0,
        )
        assert entry.is_expired is False
    
    def test_expired(self):
        """Test: Given old entry, when checked, then expired."""
        entry = CacheEntry(
            query="test",
            query_embedding=[0.1, 0.2],
            answer="answer",
            ttl_hours=0.0,  # Immediately expires
            created_at=datetime.utcnow() - timedelta(hours=1),
        )
        assert entry.is_expired is True
