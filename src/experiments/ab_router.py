"""
Simple A/B Router.

Provides hash-based percentage routing for A/B testing different
routing thresholds.
"""

import hashlib
import logging
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class ABVariant:
    """A/B test variant result."""
    variant: str  # "control" or "treatment"
    threshold: float  # Threshold used for this variant
    experiment_id: str


class ABRouter:
    """
    Simple A/B testing for router thresholds.
    
    Uses deterministic hashing to ensure:
    - Same query always gets same variant
    - Traffic split is approximately correct
    """
    
    def __init__(
        self,
        experiment_id: str = "default",
        control_threshold: float = 0.5,
        treatment_threshold: float = 0.4,
        treatment_percentage: float = 0.1,  # 10% treatment
    ):
        """
        Initialize A/B router.
        
        Args:
            experiment_id: Unique experiment identifier
            control_threshold: Threshold for control group
            treatment_threshold: Threshold for treatment group
            treatment_percentage: Fraction of traffic to treatment (0.0-1.0)
        """
        self.experiment_id = experiment_id
        self.control_threshold = control_threshold
        self.treatment_threshold = treatment_threshold
        self.treatment_percentage = treatment_percentage
        
        # Track metrics
        self.control_count = 0
        self.treatment_count = 0
        
        logger.info(
            f"A/B Router initialized: {experiment_id}, "
            f"treatment={treatment_percentage*100:.0f}%"
        )
    
    def _hash_query(self, query: str) -> float:
        """
        Hash query to a float in [0, 1).
        
        Uses SHA256 for uniform distribution.
        """
        combined = f"{self.experiment_id}:{query}"
        hash_bytes = hashlib.sha256(combined.encode()).digest()
        # Use first 8 bytes as integer, normalize to [0, 1)
        hash_int = int.from_bytes(hash_bytes[:8], 'big')
        return hash_int / (2**64)
    
    def get_variant(self, query: str) -> ABVariant:
        """
        Get the A/B variant for a query.
        
        Args:
            query: The user query
            
        Returns:
            ABVariant with variant name and threshold
        """
        hash_value = self._hash_query(query)
        
        if hash_value < self.treatment_percentage:
            self.treatment_count += 1
            return ABVariant(
                variant="treatment",
                threshold=self.treatment_threshold,
                experiment_id=self.experiment_id,
            )
        else:
            self.control_count += 1
            return ABVariant(
                variant="control",
                threshold=self.control_threshold,
                experiment_id=self.experiment_id,
            )
    
    def get_stats(self) -> dict:
        """Get A/B test statistics."""
        total = self.control_count + self.treatment_count
        return {
            "experiment_id": self.experiment_id,
            "control_count": self.control_count,
            "treatment_count": self.treatment_count,
            "actual_treatment_rate": self.treatment_count / total if total > 0 else 0,
            "target_treatment_rate": self.treatment_percentage,
        }


# Default instance
_default_ab_router: Optional[ABRouter] = None


def get_ab_router() -> ABRouter:
    """Get or create the default A/B router."""
    global _default_ab_router
    if _default_ab_router is None:
        _default_ab_router = ABRouter()
    return _default_ab_router
