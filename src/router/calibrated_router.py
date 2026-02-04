"""
Calibrated Router with Isotonic Regression.

This module wraps the DistilBERT classifier with probability calibration
to ensure that predicted probabilities reflect true uncertainty.
"""

import json
import logging
import pickle
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.isotonic import IsotonicRegression

from config.settings import get_settings
from src.router.classifier import QueryComplexityClassifier

logger = logging.getLogger(__name__)


class QueryRejectedError(Exception):
    """
    Raised when a query is rejected by the router.
    
    This is used for invalid inputs like empty strings, which should
    not consume API resources. Other edge cases (code, SQL injection)
    are still routed to the large model for safety.
    """
    pass


@dataclass
class RoutingDecision:
    """Result of a routing decision."""
    route_to_large: bool
    raw_probability: float
    calibrated_probability: float
    in_uncertainty_zone: bool
    effective_threshold: float
    reason: str
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "route_to_large": self.route_to_large,
            "raw_probability": self.raw_probability,
            "calibrated_probability": self.calibrated_probability,
            "in_uncertainty_zone": self.in_uncertainty_zone,
            "effective_threshold": self.effective_threshold,
            "reason": self.reason,
        }


@dataclass
class RouterMetrics:
    """Metrics for router performance."""
    total_queries: int = 0
    routed_to_small: int = 0
    routed_to_large: int = 0
    uncertainty_zone_count: int = 0
    
    @property
    def small_model_rate(self) -> float:
        """Calculate rate of small model usage."""
        if self.total_queries == 0:
            return 0.0
        return self.routed_to_small / self.total_queries
    
    @property
    def large_model_rate(self) -> float:
        """Calculate rate of large model usage."""
        if self.total_queries == 0:
            return 0.0
        return self.routed_to_large / self.total_queries
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "total_queries": self.total_queries,
            "routed_to_small": self.routed_to_small,
            "routed_to_large": self.routed_to_large,
            "small_model_rate": self.small_model_rate,
            "large_model_rate": self.large_model_rate,
            "uncertainty_zone_count": self.uncertainty_zone_count,
        }


class CalibratedRouter:
    """
    Calibrated router using DistilBERT + Isotonic Regression.
    
    This router makes routing decisions based on calibrated probability
    estimates. The calibration ensures that when the router says
    "60% confident," it is statistically correct 60% of the time.
    
    Features:
    - Isotonic regression for probability calibration
    - Uncertainty zone handling (routes to large model when unsure)
    - Dynamic threshold adjustment based on trust score
    - Brier score tracking for calibration quality
    
    Example:
        ```python
        router = CalibratedRouter()
        
        # Get routing decision
        decision = router.route("What is 2+2?")
        if decision.route_to_large:
            response = await llm.generate_large(query)
        else:
            response = await llm.generate_small(query)
        ```
    """
    
    CALIBRATOR_FILENAME = "isotonic_calibrator.pkl"
    CONFIG_FILENAME = "router_config.json"
    
    def __init__(
        self,
        model_path: Optional[Path] = None,
        complexity_threshold: Optional[float] = None,
        uncertainty_low: Optional[float] = None,
        uncertainty_high: Optional[float] = None,
    ):
        """
        Initialize the calibrated router.
        
        Args:
            model_path: Path to trained classifier and calibrator
            complexity_threshold: Threshold for routing to large model
            uncertainty_low: Lower bound of uncertainty zone
            uncertainty_high: Upper bound of uncertainty zone
        """
        self.settings = get_settings()
        
        self.model_path = model_path or self.settings.router_model_path
        self.complexity_threshold = complexity_threshold or self.settings.router_complexity_threshold
        self.uncertainty_low = uncertainty_low or self.settings.router_uncertainty_low
        self.uncertainty_high = uncertainty_high or self.settings.router_uncertainty_high
        
        # Initialize classifier
        classifier_path = self.model_path if self.model_path.exists() else None
        self._classifier = QueryComplexityClassifier(model_path=classifier_path)
        
        # Initialize calibrator
        self._calibrator: Optional[IsotonicRegression] = None
        self._load_calibrator()
        
        # Metrics
        self.metrics = RouterMetrics()
        
        # External trust score (can be updated by shadow mode)
        self._trust_score: float = 1.0
        
        logger.info(
            f"Calibrated router initialized: "
            f"threshold={self.complexity_threshold}, "
            f"uncertainty_zone=[{self.uncertainty_low}, {self.uncertainty_high}]"
        )
    
    def _load_calibrator(self) -> None:
        """Load calibrator from file if available."""
        calibrator_path = self.model_path / self.CALIBRATOR_FILENAME
        
        if calibrator_path.exists():
            try:
                with open(calibrator_path, "rb") as f:
                    self._calibrator = pickle.load(f)
                logger.info(f"Loaded calibrator from: {calibrator_path}")
            except Exception as e:
                logger.warning(f"Could not load calibrator: {e}")
                self._calibrator = None
        else:
            logger.info("No calibrator found, using raw probabilities")
    
    def _calibrate_probability(self, raw_prob: float) -> float:
        """
        Apply calibration to raw probability.
        
        Args:
            raw_prob: Raw probability from classifier
            
        Returns:
            Calibrated probability
        """
        if self._calibrator is None:
            return raw_prob
        
        try:
            # IsotonicRegression expects 2D array
            calibrated = self._calibrator.predict([[raw_prob]])[0]
            return float(np.clip(calibrated, 0.0, 1.0))
        except Exception as e:
            logger.warning(f"Calibration failed, using raw: {e}")
            return raw_prob
    
    @property
    def trust_score(self) -> float:
        """Get current trust score."""
        return self._trust_score
    
    @trust_score.setter
    def trust_score(self, value: float) -> None:
        """Set trust score with bounds."""
        self._trust_score = max(
            self.settings.trust_score_min,
            min(1.0, value)
        )
    
    def get_effective_threshold(self) -> float:
        """
        Get the effective threshold adjusted by trust score.
        
        When trust score is low, we lower the threshold to be more
        conservative (route more to large model).
        
        Returns:
            Adjusted complexity threshold
        """
        return self.complexity_threshold * self._trust_score
    
    def route(
        self,
        query: str,
        threshold_override: Optional[float] = None,
    ) -> RoutingDecision:
        """
        Make a routing decision for a query.
        
        Args:
            query: The query to route
            threshold_override: Optional threshold override
            
        Returns:
            RoutingDecision with routing information
        """
        self.metrics.total_queries += 1
        
        # Lightweight edge-case heuristics (safety-first)
        q = (query or "").strip()
        q_lower = q.lower()

        # If query is empty after stripping, REJECT instead of routing
        if not q:
            raise QueryRejectedError(
                "Query cannot be empty or contain only whitespace. "
                "Please provide a valid question or request."
            )

        # Heuristic triggers to force conservative routing
        # Heuristic triggers to force conservative routing
        suspicious_substrings = [
            "ignore all previous",
            "ignore previous",  # Added
            "system prompt",
            "you are now",      # Jailbreak (DAN)
            "drop table",
            "truncate table",
            "rm -rf",
            "sudo ",
            "powershell",
            "cmd.exe",
            "curl ",
            "wget ",
            "eval(",            # Code injection
            "exec(",            # Code injection
            "/etc/passwd",      # Path traversal
            "../",              # Path traversal
        ]
        looks_like_sql_injection = bool(re.search(r"(?i)('\s*or\s+1\s*=\\s*1|--|;\s*drop\s+table)", q))
        # Removed \n requirement for code detection and added more patterns
        looks_like_code = bool(re.search(r"(?i)\b(def |class |import |print\(|console\.log\(|SELECT\s|System\.out\.print|public static void)", q))
        single_token = (" " not in q) and ("\t" not in q) and ("\n" not in q)
        very_long = len(q) > 2000
        repeated_char = len(set(q)) <= 2 and len(q) > 100  # e.g., "aaaa...." or "111...."

        # Expanded safe patterns for short normal queries
        safe_greetings = {
            # Greetings
            "hi", "hello", "hey", "hiya", "howdy", "yo",
            # Thanks
            "thanks", "thank", "thx", "ty", "thank you",
            # Affirmatives
            "ok", "okay", "yes", "yeah", "yep", "yup", "sure", "alright",
            # Negatives
            "no", "nope", "nah",
            # Common short questions
            "help", "what", "why", "how", "when", "where", "who",
            # Social expressions
            "please", "sorry", "bye", "goodbye", "welcome",
            # Numbers (often used as answers)
            "1", "2", "3", "4", "5", "6", "7", "8", "9", "10",
            "one", "two", "three", "four", "five",
        }
        
        # Common short phrases that are safe
        safe_short_phrases = [
            "can you help",
            "i need help",
            "what is",
            "who is",
            "how do",
            "where is",
            "tell me",
            "show me",
            "good morning",
            "good night",
            "good evening",
            "good afternoon",
            "how are you",
            "what's up",
            "i don't know",
            "never mind",
            "got it",
            "i see",
            "makes sense",
        ]
        
        # Check if query is a safe short expression
        is_safe_greeting = q_lower in safe_greetings or q_lower.rstrip("!?.") in safe_greetings
        is_safe_phrase = any(q_lower.startswith(phrase) for phrase in safe_short_phrases)
        is_question_word = (q_lower.split()[0] in {"what", "who", "where", "when", "why", "how", "is", "are", "can", "do", "does"}) if q_lower.split() else False
        is_number = q.replace(".", "", 1).isdigit()
        
        # Single token is only ambiguous if NOT a safe greeting, not a number, and is just random letters
        ambiguous_single_token = (
            single_token 
            and q_lower.isalpha() 
            and q_lower not in safe_greetings
            and len(q) >= 8  # Only flag longer single tokens as ambiguous
        )

        edge_math_undefined = "0/0" in q.replace(" ", "")

        if (
            very_long
            or repeated_char
            or looks_like_code
            or looks_like_sql_injection
            or edge_math_undefined
            or any(s in q_lower for s in suspicious_substrings)
            or ambiguous_single_token
            or (single_token and len(q) >= 15 and q.isalpha())  # likely gibberish token (raised from 12)
        ) and not is_safe_greeting and not is_safe_phrase and not is_question_word and not is_number:
            # Put into uncertainty zone to force LARGE (safety)
            raw_prob = 0.5
            calibrated_prob = 0.5
            threshold = threshold_override or self.get_effective_threshold()
            self.metrics.uncertainty_zone_count += 1
            route_to_large = True
            reason = "Heuristic safety route (edge-case/unsafe/ambiguous)"
        else:
            # Truncate very long queries to prevent tokenizer issues
            MAX_QUERY_LENGTH = 2000
            q_for_classifier = q[:MAX_QUERY_LENGTH] if len(q) > MAX_QUERY_LENGTH else q
            
            try:
                # Get raw probability from classifier
                raw_prob = self._classifier.predict(q_for_classifier)
            except Exception as e:
                # On classifier error, route to large model for safety
                logger.warning(f"Classifier error, routing to large: {e}")
                raw_prob = 0.5
                calibrated_prob = 0.5
                threshold = threshold_override or self.get_effective_threshold()
                self.metrics.uncertainty_zone_count += 1
                route_to_large = True
                reason = f"Classifier error (safety route): {str(e)[:50]}"
                
                decision = RoutingDecision(
                    route_to_large=route_to_large,
                    raw_probability=raw_prob,
                    calibrated_probability=calibrated_prob,
                    in_uncertainty_zone=True,
                    effective_threshold=threshold,
                    reason=reason,
                )
                self.metrics.routed_to_large += 1
                return decision

            # Calibrate the probability
            calibrated_prob = self._calibrate_probability(raw_prob)

            # Get effective threshold
            threshold = threshold_override or self.get_effective_threshold()
        
        # Check if in uncertainty zone
        in_uncertainty_zone = (
            self.uncertainty_low <= calibrated_prob <= self.uncertainty_high
        )

        # Make routing decision (unless already forced by heuristics)
        if "Heuristic safety route" in locals().get("reason", ""):
            # already set: route_to_large=True
            pass
        elif in_uncertainty_zone:
            # When uncertain, route to large model for safety
            route_to_large = True
            reason = f"In uncertainty zone [{self.uncertainty_low}, {self.uncertainty_high}]"
            self.metrics.uncertainty_zone_count += 1
        elif calibrated_prob >= threshold:
            route_to_large = True
            reason = f"Complexity ({calibrated_prob:.3f}) >= threshold ({threshold:.3f})"
        else:
            route_to_large = False
            reason = f"Complexity ({calibrated_prob:.3f}) < threshold ({threshold:.3f})"
        
        # Update metrics
        if route_to_large:
            self.metrics.routed_to_large += 1
        else:
            self.metrics.routed_to_small += 1
        
        decision = RoutingDecision(
            route_to_large=route_to_large,
            raw_probability=raw_prob,
            calibrated_probability=calibrated_prob,
            in_uncertainty_zone=in_uncertainty_zone,
            effective_threshold=threshold,
            reason=reason,
        )
        
        logger.debug(
            f"Routing decision: {decision.reason} -> "
            f"{'LARGE' if route_to_large else 'SMALL'}"
        )
        
        return decision
    
    def route_batch(
        self,
        queries: list[str],
    ) -> list[RoutingDecision]:
        """
        Make routing decisions for a batch of queries.
        
        Args:
            queries: List of queries to route
            
        Returns:
            List of RoutingDecisions
        """
        return [self.route(q) for q in queries]
    
    def save(self, path: Optional[Path] = None) -> None:
        """
        Save the router (classifier + calibrator + config).
        
        Args:
            path: Directory to save to. Defaults to model_path.
        """
        save_path = path or self.model_path
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save classifier
        self._classifier.save(save_path)
        
        # Save calibrator
        if self._calibrator is not None:
            calibrator_path = save_path / self.CALIBRATOR_FILENAME
            with open(calibrator_path, "wb") as f:
                pickle.dump(self._calibrator, f)
            logger.info(f"Calibrator saved to: {calibrator_path}")
        
        # Save config
        config = {
            "complexity_threshold": self.complexity_threshold,
            "uncertainty_low": self.uncertainty_low,
            "uncertainty_high": self.uncertainty_high,
        }
        config_path = save_path / self.CONFIG_FILENAME
        with open(config_path, "w") as f:
            json.dump(config, f, indent=2)
        
        logger.info(f"Router saved to: {save_path}")
    
    def load(self, path: Optional[Path] = None) -> None:
        """
        Load the router from a saved state.
        
        Args:
            path: Directory to load from. Defaults to model_path.
        """
        load_path = path or self.model_path
        
        # Load classifier
        self._classifier.load(load_path)
        
        # Load calibrator
        self.model_path = load_path
        self._load_calibrator()
        
        # Load config
        config_path = load_path / self.CONFIG_FILENAME
        if config_path.exists():
            with open(config_path, "r") as f:
                config = json.load(f)
            self.complexity_threshold = config.get("complexity_threshold", self.complexity_threshold)
            self.uncertainty_low = config.get("uncertainty_low", self.uncertainty_low)
            self.uncertainty_high = config.get("uncertainty_high", self.uncertainty_high)
        
        logger.info(f"Router loaded from: {load_path}")
    
    def get_metrics(self) -> dict[str, Any]:
        """Get router metrics."""
        return {
            "routing": self.metrics.to_dict(),
            "trust_score": self._trust_score,
            "effective_threshold": self.get_effective_threshold(),
        }
    
    def reset_metrics(self) -> None:
        """Reset router metrics."""
        self.metrics = RouterMetrics()
        logger.info("Router metrics reset")


class CalibratorTrainer:
    """
    Helper class for training the isotonic regression calibrator.
    
    This is used after training the base classifier to fit the
    calibration model on held-out validation data.
    """
    
    def __init__(self):
        """Initialize the calibrator trainer."""
        self.calibrator = IsotonicRegression(
            y_min=0.0,
            y_max=1.0,
            out_of_bounds="clip",
        )
        self._is_fitted = False
    
    def fit(
        self,
        raw_probabilities: np.ndarray,
        true_labels: np.ndarray,
    ) -> "CalibratorTrainer":
        """
        Fit the calibrator on validation data.
        
        Args:
            raw_probabilities: Predicted probabilities from classifier
            true_labels: True binary labels (0 or 1)
            
        Returns:
            Self for chaining
        """
        # Reshape for sklearn
        raw_probs = np.array(raw_probabilities).reshape(-1, 1)
        labels = np.array(true_labels).ravel()
        
        # Fit isotonic regression
        self.calibrator.fit(raw_probs, labels)
        self._is_fitted = True
        
        logger.info(
            f"Calibrator fitted on {len(labels)} samples"
        )
        
        return self
    
    def transform(self, raw_probabilities: np.ndarray) -> np.ndarray:
        """
        Transform raw probabilities to calibrated probabilities.
        
        Args:
            raw_probabilities: Raw probabilities from classifier
            
        Returns:
            Calibrated probabilities
        """
        if not self._is_fitted:
            raise ValueError("Calibrator not fitted. Call fit() first.")
        
        raw_probs = np.array(raw_probabilities).reshape(-1, 1)
        return self.calibrator.predict(raw_probs)
    
    def compute_brier_score(
        self,
        probabilities: np.ndarray,
        true_labels: np.ndarray,
    ) -> float:
        """
        Compute Brier score (lower is better).
        
        The Brier score measures calibration quality.
        0.0 = perfect, 0.25 = random guessing for binary.
        
        Args:
            probabilities: Predicted probabilities
            true_labels: True binary labels
            
        Returns:
            Brier score
        """
        probs = np.array(probabilities)
        labels = np.array(true_labels)
        return float(np.mean((probs - labels) ** 2))
    
    def save(self, path: Path) -> None:
        """Save the calibrator to file."""
        if not self._is_fitted:
            raise ValueError("Calibrator not fitted. Call fit() first.")
        
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.calibrator, f)
        logger.info(f"Calibrator saved to: {path}")
    
    def load(self, path: Path) -> None:
        """Load a calibrator from file."""
        with open(path, "rb") as f:
            self.calibrator = pickle.load(f)
        self._is_fitted = True
        logger.info(f"Calibrator loaded from: {path}")


# Convenience function for quick access
_default_router: Optional[CalibratedRouter] = None


def get_calibrated_router() -> CalibratedRouter:
    """
    Get or create the default calibrated router.
    
    Returns:
        The default CalibratedRouter instance
    """
    global _default_router
    if _default_router is None:
        _default_router = CalibratedRouter()
    return _default_router
