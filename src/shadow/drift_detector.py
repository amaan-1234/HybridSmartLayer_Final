"""
Shadow Mode Drift Detector using Cross-Encoders.

This module provides asynchronous monitoring of the small model's performance
by comparing its outputs against the large model (the "truth").
"""

import asyncio
import logging
import random
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Optional

import numpy as np
from sentence_transformers import CrossEncoder

from config.settings import get_settings

logger = logging.getLogger(__name__)


@dataclass
class AuditResult:
    """Result of a shadow audit."""
    query: str
    small_model_response: str
    large_model_response: str
    similarity_score: float
    is_agreement: bool
    audit_time_ms: float
    timestamp: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "query": self.query,
            "small_model_response": self.small_model_response[:200] + "...",
            "large_model_response": self.large_model_response[:200] + "...",
            "similarity_score": self.similarity_score,
            "is_agreement": self.is_agreement,
            "audit_time_ms": self.audit_time_ms,
            "timestamp": self.timestamp.isoformat(),
        }


@dataclass
class TrustScore:
    """
    Trust score with decay and recovery mechanics.
    
    The trust score represents confidence in the small model's performance.
    It decreases when shadow audits detect disagreements and slowly
    recovers when audits pass.
    """
    value: float = 1.0
    decay_rate: float = 0.05
    recovery_rate: float = 0.01
    min_value: float = 0.50
    max_value: float = 1.0
    
    # Statistics
    total_audits: int = 0
    agreements: int = 0
    disagreements: int = 0
    
    def decay(self) -> float:
        """Apply decay (penalty) to the trust score."""
        old_value = self.value
        self.value = max(self.min_value, self.value - self.decay_rate)
        self.disagreements += 1
        self.total_audits += 1
        logger.warning(
            f"Trust score decayed: {old_value:.3f} -> {self.value:.3f}"
        )
        return self.value
    
    def recover(self) -> float:
        """Apply recovery to the trust score."""
        old_value = self.value
        self.value = min(self.max_value, self.value + self.recovery_rate)
        self.agreements += 1
        self.total_audits += 1
        logger.debug(
            f"Trust score recovered: {old_value:.3f} -> {self.value:.3f}"
        )
        return self.value
    
    @property
    def agreement_rate(self) -> float:
        """Calculate agreement rate."""
        if self.total_audits == 0:
            return 1.0
        return self.agreements / self.total_audits
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "value": self.value,
            "total_audits": self.total_audits,
            "agreements": self.agreements,
            "disagreements": self.disagreements,
            "agreement_rate": self.agreement_rate,
        }


class DriftDetector:
    """
    Shadow mode drift detector using Cross-Encoder comparison.
    
    This component silently audits a sample of queries that were routed
    to the small model by also sending them to the large model and
    comparing the responses.
    
    Features:
    - Asynchronous fire-and-forget auditing
    - Cross-encoder semantic similarity comparison
    - Trust score with automatic decay/recovery
    - Callback support for routing threshold adjustment
    
    Example:
        ```python
        detector = DriftDetector()
        
        # Fire-and-forget shadow audit
        asyncio.create_task(
            detector.audit(query, small_response, large_model_fn)
        )
        
        # Check trust score
        print(detector.trust_score.value)
        ```
    """
    
    CROSS_ENCODER_MODEL = "cross-encoder/stsb-distilroberta-base"
    
    def __init__(
        self,
        sample_rate: Optional[float] = None,
        agreement_threshold: Optional[float] = None,
        on_drift_detected: Optional[Callable[[AuditResult], None]] = None,
    ):
        """
        Initialize the drift detector.
        
        Args:
            sample_rate: Fraction of queries to audit (0.0-1.0)
            agreement_threshold: Minimum similarity for agreement
            on_drift_detected: Callback when drift is detected
        """
        self.settings = get_settings()
        
        self.sample_rate = sample_rate or self.settings.shadow_sample_rate
        self.agreement_threshold = agreement_threshold or self.settings.shadow_agreement_threshold
        self.on_drift_detected = on_drift_detected
        
        # Initialize cross-encoder lazily
        self._cross_encoder: Optional[CrossEncoder] = None
        
        # Trust score
        self.trust_score = TrustScore(
            value=self.settings.trust_score_initial,
            decay_rate=self.settings.trust_score_decay,
            recovery_rate=self.settings.trust_score_recovery,
            min_value=self.settings.trust_score_min,
        )
        
        # Audit history (keep last N audits)
        self.audit_history: list[AuditResult] = []
        self.max_history_size = 1000
        
        # Lock for thread-safe trust score updates
        self._lock = asyncio.Lock()
        
        logger.info(
            f"Drift detector initialized: "
            f"sample_rate={self.sample_rate}, "
            f"threshold={self.agreement_threshold}"
        )
    
    @property
    def cross_encoder(self) -> CrossEncoder:
        """Lazy load cross-encoder model."""
        if self._cross_encoder is None:
            logger.info(f"Loading cross-encoder: {self.CROSS_ENCODER_MODEL}")
            self._cross_encoder = CrossEncoder(self.CROSS_ENCODER_MODEL)
        return self._cross_encoder
    
    def should_audit(self) -> bool:
        """
        Determine if the current query should be audited.
        
        Returns:
            True if should audit, False otherwise
        """
        return random.random() < self.sample_rate
    
    def compute_similarity(
        self,
        response_a: str,
        response_b: str,
    ) -> float:
        """
        Compute semantic similarity between two responses.
        
        Args:
            response_a: First response
            response_b: Second response
            
        Returns:
            Similarity score (0.0-1.0)
        """
        # Handle edge cases
        if not response_a or not response_b:
            return 0.0
        
        if response_a.strip() == response_b.strip():
            return 1.0
        
        # Use cross-encoder for semantic comparison
        score = self.cross_encoder.predict([(response_a, response_b)])[0]
        
        # Cross-encoder outputs can be negative, normalize to 0-1
        # The model is trained on STS-B which has scores 0-5
        normalized_score = max(0.0, min(1.0, (score + 1) / 2))
        
        return float(normalized_score)
    
    async def audit(
        self,
        query: str,
        small_model_response: str,
        get_large_response: Callable,
    ) -> AuditResult:
        """
        Perform a shadow audit.
        
        This compares the small model's response against the large model's
        response and updates the trust score accordingly.
        
        Args:
            query: The original query
            small_model_response: Response from the small model
            get_large_response: Async function to get large model response
            
        Returns:
            AuditResult with comparison details
        """
        start_time = time.perf_counter()
        
        try:
            # Get large model response (the "truth")
            large_model_response = await get_large_response(query)
            
            # Compute similarity
            similarity = self.compute_similarity(
                small_model_response,
                large_model_response,
            )
            
            is_agreement = similarity >= self.agreement_threshold
            
            # Create audit result
            audit_result = AuditResult(
                query=query,
                small_model_response=small_model_response,
                large_model_response=large_model_response,
                similarity_score=similarity,
                is_agreement=is_agreement,
                audit_time_ms=(time.perf_counter() - start_time) * 1000,
            )
            
            # Update trust score (thread-safe)
            async with self._lock:
                if is_agreement:
                    self.trust_score.recover()
                else:
                    self.trust_score.decay()
                    
                    # Trigger callback if provided
                    if self.on_drift_detected:
                        try:
                            self.on_drift_detected(audit_result)
                        except Exception as e:
                            logger.error(f"Drift callback error: {e}")
                
                # Add to history
                self.audit_history.append(audit_result)
                if len(self.audit_history) > self.max_history_size:
                    self.audit_history = self.audit_history[-self.max_history_size:]
            
            logger.info(
                f"Shadow audit: similarity={similarity:.3f}, "
                f"agreement={is_agreement}, "
                f"trust_score={self.trust_score.value:.3f}"
            )
            
            return audit_result
            
        except Exception as e:
            logger.error(f"Shadow audit failed: {e}")
            
            # Return a failed audit result
            return AuditResult(
                query=query,
                small_model_response=small_model_response,
                large_model_response=f"ERROR: {str(e)}",
                similarity_score=0.0,
                is_agreement=False,
                audit_time_ms=(time.perf_counter() - start_time) * 1000,
            )
    
    async def audit_fire_and_forget(
        self,
        query: str,
        small_model_response: str,
        get_large_response: Callable,
    ) -> None:
        """
        Fire-and-forget audit that doesn't block the main thread.
        
        This wraps the audit in exception handling so it never
        propagates errors to the caller.
        
        Args:
            query: The original query
            small_model_response: Response from the small model
            get_large_response: Async function to get large model response
        """
        try:
            await self.audit(query, small_model_response, get_large_response)
        except Exception as e:
            logger.error(f"Fire-and-forget audit error: {e}")
    
    def get_recent_audits(self, count: int = 10) -> list[dict]:
        """
        Get recent audit results.
        
        Args:
            count: Number of recent audits to return
            
        Returns:
            List of audit result dictionaries
        """
        recent = self.audit_history[-count:]
        return [audit.to_dict() for audit in recent]
    
    def get_statistics(self) -> dict[str, Any]:
        """
        Get drift detection statistics.
        
        Returns:
            Dictionary with statistics
        """
        if not self.audit_history:
            return {
                "trust_score": self.trust_score.to_dict(),
                "total_audits": 0,
                "avg_similarity": 0.0,
                "similarity_std": 0.0,
                "drift_rate": 0.0,
            }
        
        similarities = [a.similarity_score for a in self.audit_history]
        
        return {
            "trust_score": self.trust_score.to_dict(),
            "total_audits": len(self.audit_history),
            "avg_similarity": float(np.mean(similarities)),
            "similarity_std": float(np.std(similarities)),
            "drift_rate": 1.0 - self.trust_score.agreement_rate,
            "recent_audits": self.get_recent_audits(5),
        }
    
    def reset_trust_score(self) -> None:
        """Reset trust score to initial value."""
        self.trust_score = TrustScore(
            value=self.settings.trust_score_initial,
            decay_rate=self.settings.trust_score_decay,
            recovery_rate=self.settings.trust_score_recovery,
            min_value=self.settings.trust_score_min,
        )
        logger.info("Trust score reset to initial value")
    
    def clear_history(self) -> None:
        """Clear audit history."""
        self.audit_history = []
        logger.info("Audit history cleared")


# Convenience function for quick access
_default_detector: Optional[DriftDetector] = None


def get_drift_detector() -> DriftDetector:
    """
    Get or create the default drift detector.
    
    Returns:
        The default DriftDetector instance
    """
    global _default_detector
    if _default_detector is None:
        _default_detector = DriftDetector()
    return _default_detector
