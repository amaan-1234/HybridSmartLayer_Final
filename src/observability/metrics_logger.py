"""
Metrics Logger for Observability.

Simple file-based metrics logging that writes JSON lines
for later analysis by any log aggregator.
"""

import hashlib
import json
import logging
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


@dataclass
class QueryMetric:
    """A single query metric record."""
    timestamp: str
    query_hash: str
    model_type: str
    model_used: str
    latency_ms: float
    cache_hit: bool
    tool_used: bool
    tokens: int
    estimated_cost: float
    routing_decision: str
    complexity_score: Optional[float] = None
    trust_score: Optional[float] = None
    error: Optional[str] = None
    
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MetricsLogger:
    """
    File-based metrics logger.
    
    Logs metrics as JSON lines to a file that can be parsed
    by any log aggregator (Datadog, Prometheus, etc.)
    """
    
    def __init__(self, log_dir: Optional[Path] = None):
        """
        Initialize the metrics logger.
        
        Args:
            log_dir: Directory to store log files. Defaults to ./logs
        """
        self.log_dir = log_dir or Path("./logs")
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.metrics_file = self.log_dir / "metrics.jsonl"
        self.errors_file = self.log_dir / "errors.jsonl"
        
        # In-memory counters for quick stats
        self.counters = {
            "total_queries": 0,
            "cache_hits": 0,
            "tool_uses": 0,
            "small_model": 0,
            "large_model": 0,
            "errors": 0,
        }
        
        self.total_latency = 0.0
        self.total_cost = 0.0
        
        logger.info(f"MetricsLogger initialized. Logging to: {self.metrics_file}")
    
    def _hash_query(self, query: str) -> str:
        """Create a hash of the query for privacy."""
        return hashlib.sha256(query.encode()).hexdigest()[:16]
    
    def log_query(
        self,
        query: str,
        model_type: str,
        model_used: str,
        latency_ms: float,
        cache_hit: bool = False,
        tool_used: bool = False,
        tokens: int = 0,
        estimated_cost: float = 0.0,
        routing_decision: str = "",
        complexity_score: Optional[float] = None,
        trust_score: Optional[float] = None,
        error: Optional[str] = None,
    ) -> None:
        """
        Log a query metric.
        
        Args:
            query: The user query (will be hashed)
            model_type: Type of model used (small/large/tool/cache)
            model_used: Specific model name
            latency_ms: Request latency in milliseconds
            cache_hit: Whether this was a cache hit
            tool_used: Whether a tool was used
            tokens: Total tokens used
            estimated_cost: Estimated cost in USD
            routing_decision: Routing decision reason
            complexity_score: Query complexity score
            trust_score: Current trust score
            error: Error message if any
        """
        metric = QueryMetric(
            timestamp=datetime.utcnow().isoformat(),
            query_hash=self._hash_query(query),
            model_type=model_type,
            model_used=model_used,
            latency_ms=latency_ms,
            cache_hit=cache_hit,
            tool_used=tool_used,
            tokens=tokens,
            estimated_cost=estimated_cost,
            routing_decision=routing_decision,
            complexity_score=complexity_score,
            trust_score=trust_score,
            error=error,
        )
        
        # Write to file
        try:
            with open(self.metrics_file, "a") as f:
                f.write(json.dumps(metric.to_dict()) + "\n")
        except Exception as e:
            logger.error(f"Failed to write metric: {e}")
        
        # Update counters
        self.counters["total_queries"] += 1
        self.total_latency += latency_ms
        self.total_cost += estimated_cost
        
        if error:
            self.counters["errors"] += 1
        elif cache_hit:
            self.counters["cache_hits"] += 1
        elif tool_used:
            self.counters["tool_uses"] += 1
        elif model_type == "small":
            self.counters["small_model"] += 1
        elif model_type == "large":
            self.counters["large_model"] += 1
    
    def log_error(self, error: str, query: Optional[str] = None) -> None:
        """Log an error."""
        record = {
            "timestamp": datetime.utcnow().isoformat(),
            "error": error,
            "query_hash": self._hash_query(query) if query else None,
        }
        
        try:
            with open(self.errors_file, "a") as f:
                f.write(json.dumps(record) + "\n")
        except Exception as e:
            logger.error(f"Failed to write error log: {e}")
        
        self.counters["errors"] += 1
    
    def get_summary(self) -> dict[str, Any]:
        """Get summary statistics."""
        total = self.counters["total_queries"]
        
        return {
            "total_queries": total,
            "cache_hits": self.counters["cache_hits"],
            "cache_hit_rate": self.counters["cache_hits"] / total if total > 0 else 0,
            "tool_uses": self.counters["tool_uses"],
            "small_model_calls": self.counters["small_model"],
            "large_model_calls": self.counters["large_model"],
            "errors": self.counters["errors"],
            "avg_latency_ms": self.total_latency / total if total > 0 else 0,
            "total_cost": self.total_cost,
        }
    
    def reset_counters(self) -> None:
        """Reset in-memory counters."""
        for key in self.counters:
            self.counters[key] = 0
        self.total_latency = 0.0
        self.total_cost = 0.0


# Singleton instance
_metrics_logger: Optional[MetricsLogger] = None


def get_metrics_logger() -> MetricsLogger:
    """Get or create the metrics logger singleton."""
    global _metrics_logger
    if _metrics_logger is None:
        _metrics_logger = MetricsLogger()
    return _metrics_logger
