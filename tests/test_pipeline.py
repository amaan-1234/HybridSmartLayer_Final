"""
Tests for the Hybrid Pipeline.

Run with: pytest tests/test_pipeline.py -v
"""

import asyncio
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))


# =============================================================================
# Test Fixtures
# =============================================================================

@pytest.fixture
def mock_settings():
    """Mock settings for testing."""
    with patch("config.settings.get_settings") as mock:
        settings = MagicMock()
        settings.groq_api_key = "test_api_key"
        settings.small_model = "test-small"
        settings.large_model = "test-large"
        settings.cache_similarity_threshold = 0.9
        settings.cache_db_path = Path("/tmp/test_cache")
        settings.router_complexity_threshold = 0.6
        settings.router_uncertainty_low = 0.3
        settings.router_uncertainty_high = 0.7
        settings.router_model_path = Path("/tmp/test_router")
        settings.shadow_sample_rate = 0.1
        settings.shadow_agreement_threshold = 0.7
        settings.trust_score_initial = 1.0
        settings.trust_score_decay = 0.05
        settings.trust_score_recovery = 0.01
        settings.trust_score_min = 0.5
        mock.return_value = settings
        yield settings


# =============================================================================
# Unit Tests
# =============================================================================

class TestLLMClient:
    """Tests for LLM Client."""
    
    def test_model_type_enum(self):
        """Test ModelType enum values."""
        from src.inference.llm_client import ModelType
        
        assert ModelType.SMALL.value == "small"
        assert ModelType.LARGE.value == "large"
    
    def test_inference_result_to_dict(self):
        """Test InferenceResult serialization."""
        from src.inference.llm_client import InferenceResult, ModelType
        
        result = InferenceResult(
            response="Test response",
            model_used="test-model",
            model_type=ModelType.SMALL,
            prompt_tokens=10,
            completion_tokens=20,
            total_tokens=30,
            latency_ms=100.0,
            estimated_cost=0.001,
        )
        
        d = result.to_dict()
        assert d["response"] == "Test response"
        assert d["model_type"] == "small"
        assert d["total_tokens"] == 30


class TestSemanticCache:
    """Tests for Semantic Cache."""
    
    def test_cache_hit_initialization(self):
        """Test CacheHit dataclass."""
        from src.cache.semantic_cache import CacheHit
        
        hit = CacheHit(found=False, similarity=0.0, lookup_time_ms=1.0)
        assert hit.found is False
        assert hit.similarity == 0.0
    
    def test_cache_stats_to_dict(self):
        """Test CacheStats serialization."""
        from src.cache.semantic_cache import CacheStats
        
        stats = CacheStats(
            total_lookups=100,
            cache_hits=30,
            cache_misses=70,
        )
        
        d = stats.to_dict()
        assert d["hit_rate"] == 0.3
        assert d["total_lookups"] == 100


class TestRouter:
    """Tests for Calibrated Router."""
    
    def test_routing_decision_initialization(self):
        """Test RoutingDecision dataclass."""
        from src.router.calibrated_router import RoutingDecision
        
        decision = RoutingDecision(
            route_to_large=True,
            raw_probability=0.8,
            calibrated_probability=0.75,
            in_uncertainty_zone=False,
            effective_threshold=0.6,
            reason="Test reason",
        )
        
        assert decision.route_to_large is True
        assert decision.calibrated_probability == 0.75
    
    def test_router_metrics(self):
        """Test RouterMetrics calculations."""
        from src.router.calibrated_router import RouterMetrics
        
        metrics = RouterMetrics(
            total_queries=100,
            routed_to_small=60,
            routed_to_large=40,
        )
        
        assert metrics.small_model_rate == 0.6
        assert metrics.large_model_rate == 0.4


class TestDriftDetector:
    """Tests for Drift Detector."""
    
    def test_trust_score_decay(self):
        """Test TrustScore decay mechanism."""
        from src.shadow.drift_detector import TrustScore
        
        trust = TrustScore(value=1.0, decay_rate=0.1, min_value=0.5)
        
        trust.decay()
        assert trust.value == 0.9
        
        trust.decay()
        assert trust.value == 0.8
    
    def test_trust_score_recovery(self):
        """Test TrustScore recovery mechanism."""
        from src.shadow.drift_detector import TrustScore
        
        trust = TrustScore(value=0.7, recovery_rate=0.1, max_value=1.0)
        
        trust.recover()
        assert trust.value == 0.8
        
        trust.recover()
        assert trust.value == 0.9
    
    def test_trust_score_bounds(self):
        """Test TrustScore min/max bounds."""
        from src.shadow.drift_detector import TrustScore
        
        trust = TrustScore(value=0.55, decay_rate=0.1, min_value=0.5)
        trust.decay()
        assert trust.value == 0.5  # Should not go below min
        
        trust = TrustScore(value=0.95, recovery_rate=0.1, max_value=1.0)
        trust.recover()
        assert trust.value == 1.0  # Should not go above max


class TestPipeline:
    """Tests for Hybrid Pipeline."""
    
    def test_pipeline_result_initialization(self):
        """Test PipelineResult dataclass."""
        from src.pipeline.hybrid_pipeline import PipelineResult
        
        result = PipelineResult(
            response="Test",
            model_used="test-model",
            model_type="small",
            cache_hit=False,
            routing_decision=None,
            latency_ms=100.0,
            estimated_cost=0.001,
        )
        
        assert result.response == "Test"
        assert result.model_type == "small"
    
    def test_pipeline_metrics_cost_savings(self):
        """Test PipelineMetrics cost savings calculation."""
        from src.pipeline.hybrid_pipeline import PipelineMetrics
        
        # All small model calls should show high savings
        metrics = PipelineMetrics(
            total_queries=100,
            cache_hits=0,
            small_model_calls=100,
            large_model_calls=0,
        )
        
        assert metrics.cost_savings_rate > 0.8  # Should be ~90% savings
        
        # All large model calls should show no savings
        metrics = PipelineMetrics(
            total_queries=100,
            cache_hits=0,
            small_model_calls=0,
            large_model_calls=100,
        )
        
        assert metrics.cost_savings_rate == 0.0


# =============================================================================
# Integration Tests (require mocking)
# =============================================================================

class TestIntegration:
    """Integration tests with mocked components."""
    
    @pytest.mark.asyncio
    async def test_pipeline_cache_hit(self):
        """Test pipeline returns cached response."""
        from src.cache.semantic_cache import CacheHit, CacheEntry
        from src.pipeline.hybrid_pipeline import HybridPipeline
        
        # Mock all components
        mock_cache = MagicMock()
        mock_cache.get.return_value = CacheHit(
            found=True,
            entry=CacheEntry(
                query="test",
                response="cached response",
                model_used="test-model",
                timestamp=MagicMock(),
                query_hash="abc123",
            ),
            similarity=0.95,
            lookup_time_ms=1.0,
        )
        
        mock_llm = MagicMock()
        mock_router = MagicMock()
        mock_detector = MagicMock()
        mock_detector.trust_score = MagicMock(value=1.0)
        
        pipeline = HybridPipeline(
            llm_client=mock_llm,
            cache=mock_cache,
            router=mock_router,
            drift_detector=mock_detector,
        )
        
        result = await pipeline.query("test query")
        
        assert result.cache_hit is True
        assert result.response == "cached response"
        assert result.model_type == "cache"


# =============================================================================
# Run Tests
# =============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
