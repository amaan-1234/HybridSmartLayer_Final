"""
Async LLM Client for Groq API.

This module provides an asynchronous client for interacting with Groq's LLM API,
featuring retry logic, rate limiting, and fallback support.
"""

import asyncio
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, AsyncIterator, Optional

from groq import AsyncGroq, Groq
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from config.settings import get_settings

logger = logging.getLogger(__name__)


class ModelType(Enum):
    """Enum for model types."""
    SMALL = "small"
    LARGE = "large"


@dataclass
class InferenceResult:
    """Result from an LLM inference call."""
    response: str
    model_used: str
    model_type: ModelType
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float
    estimated_cost: float
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "response": self.response,
            "model_used": self.model_used,
            "model_type": self.model_type.value,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "latency_ms": self.latency_ms,
            "estimated_cost": self.estimated_cost,
        }


@dataclass
class ModelMetrics:
    """Metrics for model usage tracking."""
    total_calls: int = 0
    total_tokens: int = 0
    total_latency_ms: float = 0.0
    total_cost: float = 0.0
    errors: int = 0
    
    def record(self, result: InferenceResult) -> None:
        """Record metrics from an inference result."""
        self.total_calls += 1
        self.total_tokens += result.total_tokens
        self.total_latency_ms += result.latency_ms
        self.total_cost += result.estimated_cost
    
    def record_error(self) -> None:
        """Record an error."""
        self.errors += 1
    
    @property
    def avg_latency_ms(self) -> float:
        """Calculate average latency."""
        return self.total_latency_ms / self.total_calls if self.total_calls > 0 else 0.0
    
    @property
    def avg_tokens_per_call(self) -> float:
        """Calculate average tokens per call."""
        return self.total_tokens / self.total_calls if self.total_calls > 0 else 0.0


class LLMClient:
    """
    Async LLM client for Groq API with retry logic and metrics tracking.
    
    Features:
    - Asynchronous API calls
    - Automatic retry with exponential backoff
    - Rate limiting awareness
    - Cost estimation
    - Metrics tracking
    
    Example:
        ```python
        client = LLMClient()
        result = await client.generate("What is 2+2?", model_type=ModelType.SMALL)
        print(result.response)
        ```
    """
    
    # Cost per 1M tokens (approximate for Groq - they're mostly free but tracking for comparison)
    COST_PER_1M_TOKENS = {
        "llama-3.1-8b-instant": {"input": 0.05, "output": 0.08},
        "llama-3.3-70b-versatile": {"input": 0.59, "output": 0.79},
    }
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        small_model: Optional[str] = None,
        large_model: Optional[str] = None,
    ):
        """
        Initialize the LLM client.
        
        Args:
            api_key: Groq API key. Defaults to settings value.
            small_model: Small model identifier. Defaults to settings value.
            large_model: Large model identifier. Defaults to settings value.
        """
        self.settings = get_settings()
        self.api_key = api_key or self.settings.groq_api_key
        self.small_model = small_model or self.settings.small_model
        self.large_model = large_model or self.settings.large_model
        
        if not self.api_key:
            raise ValueError(
                "Groq API key not configured. "
                "Set GROQ_API_KEY environment variable or pass api_key parameter."
            )
        
        # Initialize clients
        self._async_client: Optional[AsyncGroq] = None
        self._sync_client: Optional[Groq] = None
        
        # Metrics tracking
        self.metrics = {
            ModelType.SMALL: ModelMetrics(),
            ModelType.LARGE: ModelMetrics(),
        }
        
        # Rate limiting state
        self._last_request_time: float = 0.0
        self._min_request_interval: float = 0.05  # 50ms between requests
        
        logger.info(
            f"LLM Client initialized with models: "
            f"small={self.small_model}, large={self.large_model}"
        )
    
    @property
    def async_client(self) -> AsyncGroq:
        """Lazy initialization of async client."""
        if self._async_client is None:
            self._async_client = AsyncGroq(api_key=self.api_key)
        return self._async_client
    
    @property
    def sync_client(self) -> Groq:
        """Lazy initialization of sync client."""
        if self._sync_client is None:
            self._sync_client = Groq(api_key=self.api_key)
        return self._sync_client
    
    def _get_model_name(self, model_type: ModelType) -> str:
        """Get model name for model type."""
        return self.small_model if model_type == ModelType.SMALL else self.large_model
    
    def _estimate_cost(
        self,
        model: str,
        prompt_tokens: int,
        completion_tokens: int
    ) -> float:
        """
        Estimate cost for a request.
        
        Args:
            model: Model identifier
            prompt_tokens: Number of input tokens
            completion_tokens: Number of output tokens
            
        Returns:
            Estimated cost in USD
        """
        costs = self.COST_PER_1M_TOKENS.get(model, {"input": 0.0, "output": 0.0})
        input_cost = (prompt_tokens / 1_000_000) * costs["input"]
        output_cost = (completion_tokens / 1_000_000) * costs["output"]
        return input_cost + output_cost
    
    async def _apply_rate_limit(self) -> None:
        """Apply rate limiting between requests."""
        now = time.time()
        elapsed = now - self._last_request_time
        if elapsed < self._min_request_interval:
            await asyncio.sleep(self._min_request_interval - elapsed)
        self._last_request_time = time.time()
    
    @retry(
        retry=retry_if_exception_type((Exception,)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        reraise=True,
    )
    async def generate(
        self,
        prompt: str,
        model_type: ModelType = ModelType.SMALL,
        system_prompt: Optional[str] = None,
        message_history: Optional[list[dict[str, str]]] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> InferenceResult:
        """
        Generate a response from the LLM.
        
        Args:
            prompt: The user prompt
            model_type: Which model to use (SMALL or LARGE)
            system_prompt: Optional system prompt
            message_history: Optional list of prior messages for context
            temperature: Sampling temperature (0.0-2.0)
            max_tokens: Maximum tokens to generate
            
        Returns:
            InferenceResult with response and metadata
            
        Raises:
            Exception: If all retries fail
        """
        await self._apply_rate_limit()
        
        model = self._get_model_name(model_type)
        messages = []
        
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        
        # Add conversation history if provided
        if message_history:
            messages.extend(message_history)
        
        messages.append({"role": "user", "content": prompt})
        
        start_time = time.perf_counter()
        
        try:
            response = await self.async_client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            
            latency_ms = (time.perf_counter() - start_time) * 1000
            
            # Extract response data
            content = response.choices[0].message.content or ""
            usage = response.usage
            prompt_tokens = usage.prompt_tokens if usage else 0
            completion_tokens = usage.completion_tokens if usage else 0
            total_tokens = usage.total_tokens if usage else 0
            
            # Calculate cost
            estimated_cost = self._estimate_cost(model, prompt_tokens, completion_tokens)
            
            result = InferenceResult(
                response=content,
                model_used=model,
                model_type=model_type,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                latency_ms=latency_ms,
                estimated_cost=estimated_cost,
            )
            
            # Record metrics
            self.metrics[model_type].record(result)
            
            logger.debug(
                f"Generated response: model={model}, tokens={total_tokens}, "
                f"latency={latency_ms:.2f}ms, cost=${estimated_cost:.6f}"
            )
            
            return result
            
        except Exception as e:
            self.metrics[model_type].record_error()
            logger.error(f"LLM generation failed: {e}")
            raise
    
    async def generate_stream(
        self,
        prompt: str,
        model_type: ModelType = ModelType.SMALL,
        system_prompt: Optional[str] = None,
        message_history: Optional[list[dict[str, str]]] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> AsyncIterator[str]:
        """
        Stream tokens from the LLM as they are generated.
        
        This method yields tokens one-by-one as they arrive from the API,
        enabling real-time streaming responses in the UI.
        
        Args:
            prompt: The user prompt
            model_type: Which model to use (SMALL or LARGE)
            system_prompt: Optional system prompt
            message_history: Optional list of prior messages for context
            temperature: Sampling temperature (0.0-2.0)
            max_tokens: Maximum tokens to generate
            
        Yields:
            str: Individual tokens as they arrive
            
        Example:
            ```python
            async for token in client.generate_stream("What is AI?"):
                print(token, end="", flush=True)
            ```
        """
        await self._apply_rate_limit()
        
        model = self._get_model_name(model_type)
        messages = []
        
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        
        # Add conversation history if provided
        if message_history:
            messages.extend(message_history)
        
        messages.append({"role": "user", "content": prompt})
        
        start_time = time.perf_counter()
        total_tokens = 0
        
        try:
            response = await self.async_client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,  # Enable streaming
            )
            
            async for chunk in response:
                if chunk.choices and chunk.choices[0].delta.content:
                    token = chunk.choices[0].delta.content
                    total_tokens += 1
                    yield token
            
            latency_ms = (time.perf_counter() - start_time) * 1000
            
            # Record metrics for streaming call (estimate cost based on token count)
            # Note: Streaming doesn't give us exact prompt tokens, so we estimate
            estimated_prompt_tokens = len(prompt.split()) * 2  # rough estimate
            estimated_cost = self._estimate_cost(model, estimated_prompt_tokens, total_tokens)
            
            # Build a minimal result for metrics recording
            streaming_result = InferenceResult(
                response="",  # Not needed for metrics
                model_used=model,
                model_type=model_type,
                prompt_tokens=estimated_prompt_tokens,
                completion_tokens=total_tokens,
                total_tokens=estimated_prompt_tokens + total_tokens,
                latency_ms=latency_ms,
                estimated_cost=estimated_cost,
            )
            self.metrics[model_type].record(streaming_result)
            
            logger.debug(
                f"Streamed response: model={model}, tokens~={total_tokens}, "
                f"latency={latency_ms:.2f}ms, cost=${estimated_cost:.6f}"
            )
            
        except Exception as e:
            self.metrics[model_type].record_error()
            logger.error(f"LLM streaming failed: {e}")
            raise
    
    def generate_sync(
        self,
        prompt: str,
        model_type: ModelType = ModelType.SMALL,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> InferenceResult:
        """
        Synchronous version of generate().
        
        Use this for non-async contexts like training scripts.
        """
        model = self._get_model_name(model_type)
        messages = []
        
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        start_time = time.perf_counter()
        
        try:
            response = self.sync_client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            
            latency_ms = (time.perf_counter() - start_time) * 1000
            
            content = response.choices[0].message.content or ""
            usage = response.usage
            prompt_tokens = usage.prompt_tokens if usage else 0
            completion_tokens = usage.completion_tokens if usage else 0
            total_tokens = usage.total_tokens if usage else 0
            
            estimated_cost = self._estimate_cost(model, prompt_tokens, completion_tokens)
            
            result = InferenceResult(
                response=content,
                model_used=model,
                model_type=model_type,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                latency_ms=latency_ms,
                estimated_cost=estimated_cost,
            )
            
            self.metrics[model_type].record(result)
            return result
            
        except Exception as e:
            self.metrics[model_type].record_error()
            logger.error(f"LLM generation failed: {e}")
            raise
    
    async def generate_small(
        self,
        prompt: str,
        **kwargs
    ) -> InferenceResult:
        """Convenience method to generate with small model."""
        return await self.generate(prompt, model_type=ModelType.SMALL, **kwargs)
    
    async def generate_large(
        self,
        prompt: str,
        **kwargs
    ) -> InferenceResult:
        """Convenience method to generate with large model."""
        return await self.generate(prompt, model_type=ModelType.LARGE, **kwargs)
    
    def get_metrics_summary(self) -> dict[str, Any]:
        """
        Get a summary of all metrics.
        
        Returns:
            Dictionary with metrics for each model type
        """
        return {
            "small_model": {
                "model": self.small_model,
                "total_calls": self.metrics[ModelType.SMALL].total_calls,
                "total_tokens": self.metrics[ModelType.SMALL].total_tokens,
                "avg_latency_ms": self.metrics[ModelType.SMALL].avg_latency_ms,
                "total_cost": self.metrics[ModelType.SMALL].total_cost,
                "errors": self.metrics[ModelType.SMALL].errors,
            },
            "large_model": {
                "model": self.large_model,
                "total_calls": self.metrics[ModelType.LARGE].total_calls,
                "total_tokens": self.metrics[ModelType.LARGE].total_tokens,
                "avg_latency_ms": self.metrics[ModelType.LARGE].avg_latency_ms,
                "total_cost": self.metrics[ModelType.LARGE].total_cost,
                "errors": self.metrics[ModelType.LARGE].errors,
            },
            "total": {
                "total_calls": (
                    self.metrics[ModelType.SMALL].total_calls +
                    self.metrics[ModelType.LARGE].total_calls
                ),
                "total_cost": (
                    self.metrics[ModelType.SMALL].total_cost +
                    self.metrics[ModelType.LARGE].total_cost
                ),
            }
        }
    
    def reset_metrics(self) -> None:
        """Reset all metrics to zero."""
        self.metrics = {
            ModelType.SMALL: ModelMetrics(),
            ModelType.LARGE: ModelMetrics(),
        }
        logger.info("Metrics reset")
    
    async def close(self) -> None:
        """Close the async client connection."""
        if self._async_client is not None:
            await self._async_client.close()
            self._async_client = None
        logger.info("LLM Client closed")
    
    async def __aenter__(self) -> "LLMClient":
        """Async context manager entry."""
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        """Async context manager exit."""
        await self.close()


# Convenience function for quick access
_default_client: Optional[LLMClient] = None


def get_llm_client() -> LLMClient:
    """
    Get or create the default LLM client.
    
    Returns:
        The default LLMClient instance
    """
    global _default_client
    if _default_client is None:
        _default_client = LLMClient()
    return _default_client
