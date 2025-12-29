"""Tests for TRMConfig."""

import pytest
from trm import TRMConfig


class TestTRMConfig:
    """Tests for TRM configuration."""
    
    def test_default_config(self):
        """Test: Given no arguments, when created, then uses defaults."""
        config = TRMConfig()
        assert config.max_depth == 3
        assert config.max_sub_queries == 5
        assert config.cache_enabled is True
        assert config.similarity_threshold == 0.85
    
    def test_custom_config(self):
        """Test: Given custom values, when created, then uses custom values."""
        config = TRMConfig(
            max_depth=5,
            max_sub_queries=10,
            cache_enabled=False,
        )
        assert config.max_depth == 5
        assert config.max_sub_queries == 10
        assert config.cache_enabled is False
    
    def test_should_decompose_simple(self):
        """Test: Given simple complexity, when checked, then returns False by default."""
        config = TRMConfig(min_complexity_for_decomposition="moderate")
        assert config.should_decompose("simple") is False
    
    def test_should_decompose_moderate(self):
        """Test: Given moderate complexity, when checked, then returns True."""
        config = TRMConfig(min_complexity_for_decomposition="moderate")
        assert config.should_decompose("moderate") is True
    
    def test_should_decompose_complex(self):
        """Test: Given complex complexity, when checked, then returns True."""
        config = TRMConfig(min_complexity_for_decomposition="simple")
        assert config.should_decompose("complex") is True
