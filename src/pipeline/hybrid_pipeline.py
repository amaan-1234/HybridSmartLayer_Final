"""
Hybrid Inference Pipeline.

This module provides the main orchestration layer that combines
semantic caching, calibrated routing, LLM inference, and shadow mode
drift detection into a unified inference pipeline.
"""

import asyncio
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, AsyncIterator, Optional

from config.settings import get_settings
from src.cache.semantic_cache import SemanticCache
from src.inference.llm_client import InferenceResult, LLMClient, ModelType
from src.observability.metrics_logger import get_metrics_logger
from src.router.calibrated_router import CalibratedRouter, QueryRejectedError, RoutingDecision
from src.shadow.drift_detector import DriftDetector
from src.tools.math_executor import MathExecutor, get_math_executor
from src.session.session_store import SessionStore, get_session_store

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    """Complete result from the hybrid pipeline."""
    response: str
    model_used: str
    model_type: str  # "small", "large", or "cache"
    cache_hit: bool
    routing_decision: Optional[RoutingDecision]
    latency_ms: float
    estimated_cost: float
    timestamp: datetime = field(default_factory=datetime.now)
    
    # Optional detailed metrics
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cache_similarity: float = 0.0
    complexity_score: float = 0.0
    trust_score: float = 1.0
    shadow_audit_triggered: bool = False
    tool_used: bool = False  # True if math tool was used for answer
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "response": self.response,
            "model_used": self.model_used,
            "model_type": self.model_type,
            "cache_hit": self.cache_hit,
            "routing_decision": self.routing_decision.to_dict() if self.routing_decision else None,
            "latency_ms": self.latency_ms,
            "estimated_cost": self.estimated_cost,
            "timestamp": self.timestamp.isoformat(),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cache_similarity": self.cache_similarity,
            "complexity_score": self.complexity_score,
            "trust_score": self.trust_score,
            "shadow_audit_triggered": self.shadow_audit_triggered,
            "tool_used": self.tool_used,
        }


@dataclass
class PipelineMetrics:
    """Metrics for the hybrid pipeline."""
    total_queries: int = 0
    cache_hits: int = 0
    small_model_calls: int = 0
    large_model_calls: int = 0
    shadow_audits: int = 0
    total_latency_ms: float = 0.0
    total_cost: float = 0.0
    errors: int = 0
    
    @property
    def cache_hit_rate(self) -> float:
        """Calculate cache hit rate."""
        if self.total_queries == 0:
            return 0.0
        return self.cache_hits / self.total_queries
    
    @property
    def small_model_rate(self) -> float:
        """Calculate small model usage rate (excluding cache hits)."""
        inference_calls = self.small_model_calls + self.large_model_calls
        if inference_calls == 0:
            return 0.0
        return self.small_model_calls / inference_calls
    
    @property
    def avg_latency_ms(self) -> float:
        """Calculate average latency."""
        if self.total_queries == 0:
            return 0.0
        return self.total_latency_ms / self.total_queries
    
    @property
    def cost_savings_rate(self) -> float:
        """
        Estimate cost savings compared to large-model-only baseline.
        
        Assumes large model is ~10x more expensive than small model.
        """
        if self.total_queries == 0:
            return 0.0
        
        # Baseline: all queries to large model
        baseline_calls = self.total_queries - self.cache_hits
        
        # Actual: mix of small and large
        actual_weighted = self.small_model_calls + (self.large_model_calls * 10)
        baseline_weighted = baseline_calls * 10
        
        if baseline_weighted == 0:
            return 1.0  # All cache hits = 100% savings
        
        return 1.0 - (actual_weighted / baseline_weighted)
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "total_queries": self.total_queries,
            "cache_hits": self.cache_hits,
            "cache_hit_rate": self.cache_hit_rate,
            "small_model_calls": self.small_model_calls,
            "large_model_calls": self.large_model_calls,
            "small_model_rate": self.small_model_rate,
            "shadow_audits": self.shadow_audits,
            "avg_latency_ms": self.avg_latency_ms,
            "total_cost": self.total_cost,
            "cost_savings_rate": self.cost_savings_rate,
            "errors": self.errors,
        }


class HybridPipeline:
    """
    Main hybrid inference pipeline.
    
    This class orchestrates the complete inference flow:
    1. Check semantic cache for similar queries
    2. Route query through calibrated router
    3. Call appropriate LLM (small or large)
    4. Optionally trigger shadow mode audit
    5. Update cache with response
    
    Features:
    - Zero-latency cache retrieval
    - Calibrated probabilistic routing
    - Async shadow mode verification
    - Dynamic threshold adjustment based on trust score
    - Comprehensive metrics tracking
    
    Example:
        ```python
        pipeline = HybridPipeline()
        
        result = await pipeline.query("What is the capital of France?")
        print(result.response)  # "Paris"
        print(result.model_used)  # "llama-3.1-8b-instant"
        print(result.cache_hit)  # False
        ```
    """
    
    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        cache: Optional[SemanticCache] = None,
        router: Optional[CalibratedRouter] = None,
        drift_detector: Optional[DriftDetector] = None,
        session_store: Optional[SessionStore] = None,
    ):
        """
        Initialize the hybrid pipeline.
        
        Args:
            llm_client: LLM client instance (creates default if None)
            cache: Semantic cache instance (creates default if None)
            router: Calibrated router instance (creates default if None)
            drift_detector: Drift detector instance (creates default if None)
            session_store: Session store instance (creates default if None)
        """
        self.settings = get_settings()
        
        # Initialize components
        self.llm_client = llm_client or LLMClient()
        self.cache = cache or SemanticCache()
        self.router = router or CalibratedRouter()
        self.drift_detector = drift_detector or DriftDetector()
        self.math_executor = get_math_executor()  # Deterministic math tool
        self.metrics_logger = get_metrics_logger()
        self.session_store = session_store or get_session_store()
        
        # Connect drift detector to router's trust score
        self._connect_trust_score()
        
        # Metrics
        self.metrics = PipelineMetrics()
        self.metrics_tool_calls = 0  # Track math tool usage
        
        logger.info("Hybrid pipeline initialized with math tool and session support")
    
    def _connect_trust_score(self) -> None:
        """Connect drift detector's trust score to router."""
        def on_drift(audit_result):
            # Update router's trust score when drift is detected
            self.router.trust_score = self.drift_detector.trust_score.value
            logger.warning(
                f"Drift detected! Router trust score updated to: "
                f"{self.router.trust_score:.3f}"
            )
        
        self.drift_detector.on_drift_detected = on_drift
    
    async def _get_large_response(self, query: str) -> str:
        """Helper to get large model response for shadow auditing."""
        result = await self.llm_client.generate(query, model_type=ModelType.LARGE)
        return result.response
    
    async def query(
        self,
        user_query: str,
        session_id: Optional[str] = None,
        force_model: Optional[str] = None,
        skip_cache: bool = False,
        system_prompt: Optional[str] = None,
    ) -> PipelineResult:
        """
        Process a query through the hybrid pipeline.
        
        Args:
            user_query: The user's query
            session_id: Optional session ID for conversation context
            force_model: Force specific model ("small" or "large")
            skip_cache: Skip cache lookup
            system_prompt: Optional system prompt for LLM
            
        Returns:
            PipelineResult with response and metadata
        """
        start_time = time.perf_counter()
        self.metrics.total_queries += 1
        
        cache_hit = False
        routing_decision = None
        shadow_audit_triggered = False
        inference_result = None
        tokens = 0
        
        # Get conversation history if session provided
        message_history = None
        if session_id and self.session_store.session_exists(session_id):
            history_messages = self.session_store.get_history(
                session_id, 
                max_tokens=self.settings.max_context_tokens
            )
            if history_messages:
                message_history = [m.to_llm_format() for m in history_messages]
        
        try:
            # Step 1: Check semantic cache
            if not skip_cache:
                cache_result = self.cache.get(user_query)
                
                if cache_result.found:
                    self.metrics.cache_hits += 1
                    latency_ms = (time.perf_counter() - start_time) * 1000
                    
                    self.metrics_logger.log_query(
                        query=user_query,
                        model_type="cache",
                        model_used=cache_result.entry.model_used,
                        latency_ms=latency_ms,
                        cache_hit=True,
                        trust_score=self.drift_detector.trust_score.value,
                    )

                    return PipelineResult(
                        response=cache_result.entry.response,
                        model_used=cache_result.entry.model_used,
                        model_type="cache",
                        cache_hit=True,
                        routing_decision=None,
                        latency_ms=latency_ms,
                        estimated_cost=0.0,
                        cache_similarity=cache_result.similarity,
                        trust_score=self.drift_detector.trust_score.value,
                    )
            
            # Step 1.5: Check if math tool can handle this query deterministically
            if self.math_executor.is_math_eligible(user_query):
                math_result = self.math_executor.execute_from_query(user_query)
                if math_result.success:
                    latency_ms = (time.perf_counter() - start_time) * 1000
                    self.metrics_tool_calls += 1
                    
                    # Format response with context
                    response = f"The answer is **{math_result.result}**."
                    if math_result.numeric_result is not None and math_result.result != str(int(math_result.numeric_result)):
                        response += f" (approximately {math_result.numeric_result:.6g})"
                    
                    # Cache the tool result
                    self.cache.put(
                        query=user_query,
                        response=response,
                        model_used="math_tool",
                        latency_ms=latency_ms,
                    )
                    
                    self.metrics_logger.log_query(
                        query=user_query,
                        model_type="tool",
                        model_used="math_tool",
                        latency_ms=latency_ms,
                        tool_used=True,
                        trust_score=self.drift_detector.trust_score.value,
                    )
                    
                    logger.info(f"Math tool solved: {math_result.expression} = {math_result.result}")
                    
                    return PipelineResult(
                        response=response,
                        model_used="math_tool",
                        model_type="tool",
                        cache_hit=False,
                        routing_decision=None,
                        latency_ms=latency_ms,
                        estimated_cost=0.0,  # No API cost
                        trust_score=self.drift_detector.trust_score.value,
                        tool_used=True,
                    )
            
            # Step 2: Determine model to use
            if force_model == "small":
                use_large_model = False
                routing_decision = None
            elif force_model == "large":
                use_large_model = True
                routing_decision = None
            else:
                # Use calibrated router
                routing_decision = self.router.route(user_query)
                use_large_model = routing_decision.route_to_large
            
            # Step 3: Call appropriate model
            model_type = ModelType.LARGE if use_large_model else ModelType.SMALL
            
            inference_result = await self.llm_client.generate(
                prompt=user_query,
                model_type=model_type,
                system_prompt=system_prompt,
                message_history=message_history,
            )
            
            # Update metrics
            if model_type == ModelType.LARGE:
                self.metrics.large_model_calls += 1
            else:
                self.metrics.small_model_calls += 1
            
            self.metrics.total_cost += inference_result.estimated_cost
            tokens = inference_result.prompt_tokens + inference_result.completion_tokens
            
            # Step 4: Shadow mode (only for small model responses)
            if (
                model_type == ModelType.SMALL
                and self.drift_detector.should_audit()
            ):
                shadow_audit_triggered = True
                self.metrics.shadow_audits += 1
                
                # Fire-and-forget audit
                asyncio.create_task(
                    self.drift_detector.audit_fire_and_forget(
                        user_query,
                        inference_result.response,
                        self._get_large_response,
                    )
                )
            
            # Step 5: Update cache
            self.cache.put(
                query=user_query,
                response=inference_result.response,
                model_used=inference_result.model_used,
                latency_ms=inference_result.latency_ms,
            )
            
            # Build result
            latency_ms = (time.perf_counter() - start_time) * 1000
            self.metrics.total_latency_ms += latency_ms
            
            self.metrics_logger.log_query(
                query=user_query,
                model_type="large" if use_large_model else "small",
                model_used=inference_result.model_used,
                latency_ms=latency_ms,
                tokens=tokens,
                estimated_cost=inference_result.estimated_cost,
                routing_decision=routing_decision.reason if routing_decision else f"forced_{force_model}" if force_model else "default",
                complexity_score=routing_decision.calibrated_probability if routing_decision else None,
                trust_score=self.drift_detector.trust_score.value,
            )
            
            # Store messages in session if session_id provided
            if session_id:
                try:
                    self.session_store.add_message(session_id, "user", user_query)
                    self.session_store.add_message(session_id, "assistant", inference_result.response)
                except Exception as e:
                    logger.warning(f"Failed to store session message: {e}")
            
            return PipelineResult(
                response=inference_result.response,
                model_used=inference_result.model_used,
                model_type="large" if use_large_model else "small",
                cache_hit=False,
                routing_decision=routing_decision,
                latency_ms=latency_ms,
                estimated_cost=inference_result.estimated_cost,
                prompt_tokens=inference_result.prompt_tokens,
                completion_tokens=inference_result.completion_tokens,
                complexity_score=routing_decision.calibrated_probability if routing_decision else 0.0,
                trust_score=self.drift_detector.trust_score.value,
                shadow_audit_triggered=shadow_audit_triggered,
            )
            
        except Exception as e:
            self.metrics.errors += 1
            latency_ms = (time.perf_counter() - start_time) * 1000
            
            logger.error(f"Pipeline error: {e}")
            self.metrics_logger.log_error(str(e), user_query)
            
            return PipelineResult(
                response=f"Error: {str(e)}",
                model_used="error",
                model_type="error",
                cache_hit=False,
                routing_decision=routing_decision,
                latency_ms=latency_ms,
                estimated_cost=0.0,
                trust_score=self.drift_detector.trust_score.value,
            )
    
    async def query_stream(
        self,
        user_query: str,
        session_id: Optional[str] = None,
        force_model: Optional[str] = None,
        skip_cache: bool = False,
        system_prompt: Optional[str] = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """
        Stream a response through the hybrid pipeline.
        
        Yields tokens as they arrive from the LLM, enabling real-time streaming
        responses in the UI. Also yields metadata events at start and end.
        
        Args:
            user_query: The user's query
            session_id: Optional session ID for conversation context
            force_model: Force specific model ("small" or "large")
            skip_cache: Skip cache lookup
            system_prompt: Optional system prompt for LLM
            
        Yields:
            dict with event type and data:
            - {"event": "start", "model": "...", "cache_hit": bool}
            - {"event": "token", "data": "..."}
            - {"event": "done", "latency_ms": float, "model_type": str}
        """
        start_time = time.perf_counter()
        self.metrics.total_queries += 1
        
        # Get conversation history if session provided
        message_history = None
        if session_id and self.session_store.session_exists(session_id):
            history_messages = self.session_store.get_history(
                session_id, 
                max_tokens=self.settings.max_context_tokens
            )
            if history_messages:
                message_history = [m.to_llm_format() for m in history_messages]
        
        try:
            # Step 1: Check semantic cache
            if not skip_cache:
                cache_result = self.cache.get(user_query)
                
                if cache_result.found:
                    self.metrics.cache_hits += 1
                    latency_ms = (time.perf_counter() - start_time) * 1000
                    
                    self.metrics_logger.log_query(
                        query=user_query,
                        model_type="cache",
                        model_used=cache_result.entry.model_used,
                        latency_ms=latency_ms,
                        cache_hit=True,
                        trust_score=self.drift_detector.trust_score.value,
                    )
                    
                    # Yield start event
                    yield {
                        "event": "start",
                        "model": cache_result.entry.model_used,
                        "model_type": "cache",
                        "cache_hit": True,
                    }
                    
                    # Stream cached response token by token (simulate streaming)
                    words = cache_result.entry.response.split()
                    for i, word in enumerate(words):
                        yield {"event": "token", "data": word + (" " if i < len(words) - 1 else "")}
                    
                    # Yield done event
                    yield {
                        "event": "done",
                        "latency_ms": latency_ms,
                        "model_type": "cache",
                    }
                    return
            
            # Step 2: Determine model to use
            if force_model == "small":
                use_large_model = False
            elif force_model == "large":
                use_large_model = True
            else:
                # Use calibrated router
                routing_decision = self.router.route(user_query)
                use_large_model = routing_decision.route_to_large
            
            model_type = ModelType.LARGE if use_large_model else ModelType.SMALL
            model_name = self.llm_client._get_model_name(model_type)
            
            # Yield start event
            yield {
                "event": "start",
                "model": model_name,
                "model_type": "large" if use_large_model else "small",
                "cache_hit": False,
            }
            
            # Update metrics
            if model_type == ModelType.LARGE:
                self.metrics.large_model_calls += 1
            else:
                self.metrics.small_model_calls += 1
            
            # Step 3: Stream from LLM
            full_response = ""
            async for token in self.llm_client.generate_stream(
                prompt=user_query,
                model_type=model_type,
                system_prompt=system_prompt,
                message_history=message_history,
            ):
                full_response += token
                yield {"event": "token", "data": token}
            
            # Step 4: Update cache with full response
            latency_ms = (time.perf_counter() - start_time) * 1000
            self.metrics.total_latency_ms += latency_ms
            
            self.cache.put(
                query=user_query,
                response=full_response,
                model_used=model_name,
                latency_ms=latency_ms,
            )
            
            self.metrics_logger.log_query(
                query=user_query,
                model_type="large" if use_large_model else "small",
                model_used=model_name,
                latency_ms=latency_ms,
                # Cost is harder to estimate in streaming without token counts, 
                # effectively 0 or we'd need to count tokens manually
                estimated_cost=0.0, 
                routing_decision=routing_decision.reason if 'routing_decision' in locals() and routing_decision else "default",
                complexity_score=routing_decision.calibrated_probability if 'routing_decision' in locals() and routing_decision else None,
                trust_score=self.drift_detector.trust_score.value,
            )
            
            # Store messages in session if session_id provided
            if session_id:
                try:
                    self.session_store.add_message(session_id, "user", user_query)
                    self.session_store.add_message(session_id, "assistant", full_response)
                except Exception as e:
                    logger.warning(f"Failed to store session message: {e}")
            
            # Yield done event
            yield {
                "event": "done",
                "latency_ms": latency_ms,
                "model_type": "large" if use_large_model else "small",
            }
            
        except Exception as e:
            self.metrics.errors += 1
            latency_ms = (time.perf_counter() - start_time) * 1000
            logger.error(f"Pipeline stream error: {e}")
            self.metrics_logger.log_error(str(e), user_query)
            
            yield {
                "event": "error",
                "error": str(e),
                "latency_ms": latency_ms,
            }
    
    async def query_batch(
        self,
        queries: list[str],
        **kwargs,
    ) -> list[PipelineResult]:
        """
        Process a batch of queries.
        
        Args:
            queries: List of queries
            **kwargs: Additional arguments passed to query()
            
        Returns:
            List of PipelineResults
        """
        tasks = [self.query(q, **kwargs) for q in queries]
        return await asyncio.gather(*tasks)
    
    def get_metrics(self) -> dict[str, Any]:
        """
        Get comprehensive pipeline metrics.
        
        Returns:
            Dictionary with all metrics
        """
        return {
            "pipeline": self.metrics.to_dict(),
            "cache": self.cache.get_stats(),
            "router": self.router.get_metrics(),
            "drift_detector": self.drift_detector.get_statistics(),
            "llm_client": self.llm_client.get_metrics_summary(),
        }
    
    def reset_metrics(self) -> None:
        """Reset all metrics."""
        self.metrics = PipelineMetrics()
        self.cache.reset_stats()
        self.router.reset_metrics()
        self.llm_client.reset_metrics()
        logger.info("Pipeline metrics reset")
    
    async def health_check(self) -> dict[str, Any]:
        """
        Perform a health check on all components.
        
        Returns:
            Dictionary with health status of each component
        """
        health = {
            "status": "healthy",
            "components": {},
            "timestamp": datetime.now().isoformat(),
        }
        
        # Check LLM client
        try:
            result = await self.llm_client.generate(
                "Say 'ok'",
                model_type=ModelType.SMALL,
                max_tokens=10,
            )
            health["components"]["llm_client"] = {
                "status": "healthy",
                "latency_ms": result.latency_ms,
            }
        except Exception as e:
            health["components"]["llm_client"] = {
                "status": "unhealthy",
                "error": str(e),
            }
            health["status"] = "degraded"
        
        # Check cache
        try:
            cache_stats = self.cache.get_stats()
            health["components"]["cache"] = {
                "status": "healthy",
                "entries": cache_stats["total_entries"],
            }
        except Exception as e:
            health["components"]["cache"] = {
                "status": "unhealthy",
                "error": str(e),
            }
            health["status"] = "degraded"
        
        # Check router
        try:
            _ = self.router.route("Test query")
            health["components"]["router"] = {
                "status": "healthy",
                "trust_score": self.router.trust_score,
            }
        except Exception as e:
            health["components"]["router"] = {
                "status": "unhealthy",
                "error": str(e),
            }
            health["status"] = "degraded"
        
        return health
    
    async def close(self) -> None:
        """Clean up resources."""
        await self.llm_client.close()
        logger.info("Pipeline closed")


# Convenience function for quick access
_default_pipeline: Optional[HybridPipeline] = None


def get_hybrid_pipeline() -> HybridPipeline:
    """
    Get or create the default hybrid pipeline.
    
    Returns:
        The default HybridPipeline instance
    """
    global _default_pipeline
    if _default_pipeline is None:
        _default_pipeline = HybridPipeline()
    return _default_pipeline


async def main():
    """Main entry point for testing the pipeline."""
    import sys
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s"
    )
    
    # Test queries
    test_queries = [
        "What is the capital of France?",
        "Explain quantum computing in simple terms.",
        "What is 15 + 27?",
        "Prove that there are infinitely many prime numbers.",
        "What is the capital of France?",  # Should be cached
    ]
    
    pipeline = HybridPipeline()
    
    print("\n" + "=" * 60)
    print("Hybrid Pipeline Test")
    print("=" * 60)
    
    for query in test_queries:
        print(f"\nQuery: {query[:50]}...")
        result = await pipeline.query(query)
        print(f"  Model: {result.model_used}")
        print(f"  Type: {result.model_type}")
        print(f"  Cache hit: {result.cache_hit}")
        print(f"  Latency: {result.latency_ms:.2f}ms")
        print(f"  Response: {result.response[:100]}...")
    
    print("\n" + "=" * 60)
    print("Metrics")
    print("=" * 60)
    
    metrics = pipeline.get_metrics()
    print(f"Total queries: {metrics['pipeline']['total_queries']}")
    print(f"Cache hit rate: {metrics['pipeline']['cache_hit_rate']:.2%}")
    print(f"Small model rate: {metrics['pipeline']['small_model_rate']:.2%}")
    print(f"Cost savings: {metrics['pipeline']['cost_savings_rate']:.2%}")
    
    await pipeline.close()


if __name__ == "__main__":
    asyncio.run(main())
