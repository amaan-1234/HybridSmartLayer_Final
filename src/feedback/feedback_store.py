"""
SQLite-based Feedback Storage for User Response Ratings.

This module provides persistent storage for user feedback (thumbs up/down)
on model responses, enabling future improvements through negative feedback
analysis and router retraining.
"""

import logging
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class FeedbackEntry:
    """Represents a single user feedback entry."""
    id: Optional[int] = None
    query: str = ""
    response: str = ""
    model_used: str = ""
    model_type: str = ""  # "small", "large", or "cache"
    is_positive: bool = True
    latency_ms: float = 0.0
    timestamp: Optional[datetime] = None
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "id": self.id,
            "query": self.query,
            "response": self.response,
            "model_used": self.model_used,
            "model_type": self.model_type,
            "is_positive": self.is_positive,
            "latency_ms": self.latency_ms,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
        }


class FeedbackStore:
    """
    SQLite-based storage for user feedback.
    
    Features:
    - Thread-safe database access
    - Automatic table creation
    - Feedback statistics and analytics
    - Export for router retraining
    
    Example:
        ```python
        store = FeedbackStore()
        
        # Add feedback
        store.add_feedback(
            query="What is the capital of France?",
            response="Paris is the capital of France.",
            model_used="llama-3.1-8b-instant",
            model_type="small",
            is_positive=True,
        )
        
        # Get statistics
        stats = store.get_feedback_stats()
        print(f"Positive rate: {stats['positive_rate']:.1%}")
        ```
    """
    
    def __init__(self, db_path: Optional[Path] = None):
        """
        Initialize the feedback store.
        
        Args:
            db_path: Path to SQLite database file. Defaults to ./data/feedback.db.
        """
        self.db_path = db_path or Path("./data/feedback.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        
        self._local = threading.local()
        self._create_table()
        
        logger.info(f"Feedback store initialized at: {self.db_path}")
    
    def _get_connection(self) -> sqlite3.Connection:
        """Get thread-local database connection."""
        if not hasattr(self._local, "conn") or self._local.conn is None:
            self._local.conn = sqlite3.connect(
                str(self.db_path),
                check_same_thread=False,
            )
            self._local.conn.row_factory = sqlite3.Row
        return self._local.conn
    
    def _create_table(self) -> None:
        """Create the feedback table if it doesn't exist."""
        conn = self._get_connection()
        conn.execute("""
            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                query TEXT NOT NULL,
                response TEXT NOT NULL,
                model_used TEXT NOT NULL,
                model_type TEXT NOT NULL,
                is_positive INTEGER NOT NULL,
                latency_ms REAL DEFAULT 0.0,
                timestamp TEXT NOT NULL
            )
        """)
        
        # Create indexes for faster queries
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_feedback_model_type 
            ON feedback(model_type)
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_feedback_is_positive 
            ON feedback(is_positive)
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_feedback_timestamp 
            ON feedback(timestamp)
        """)
        
        conn.commit()
    
    def add_feedback(
        self,
        query: str,
        response: str,
        model_used: str,
        model_type: str,
        is_positive: bool,
        latency_ms: float = 0.0,
    ) -> int:
        """
        Add a feedback entry.
        
        Args:
            query: The user's query
            response: The model's response
            model_used: Name of the model that generated the response
            model_type: Type of model ("small", "large", or "cache")
            is_positive: True for thumbs up, False for thumbs down
            latency_ms: Response latency in milliseconds
            
        Returns:
            The ID of the inserted feedback entry
        """
        conn = self._get_connection()
        cursor = conn.execute(
            """
            INSERT INTO feedback (query, response, model_used, model_type, is_positive, latency_ms, timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                query,
                response,
                model_used,
                model_type,
                1 if is_positive else 0,
                latency_ms,
                datetime.now().isoformat(),
            ),
        )
        conn.commit()
        
        feedback_id = cursor.lastrowid
        logger.debug(
            f"Feedback recorded: id={feedback_id}, "
            f"model_type={model_type}, is_positive={is_positive}"
        )
        
        return feedback_id
    
    def get_feedback_stats(self) -> dict[str, Any]:
        """
        Get comprehensive feedback statistics.
        
        Returns:
            Dictionary with feedback statistics
        """
        conn = self._get_connection()
        
        # Total counts
        total = conn.execute("SELECT COUNT(*) as count FROM feedback").fetchone()["count"]
        positive = conn.execute(
            "SELECT COUNT(*) as count FROM feedback WHERE is_positive = 1"
        ).fetchone()["count"]
        negative = total - positive
        
        # By model type
        model_stats = {}
        for model_type in ["small", "large", "cache"]:
            row = conn.execute(
                """
                SELECT 
                    COUNT(*) as total,
                    SUM(CASE WHEN is_positive = 1 THEN 1 ELSE 0 END) as positive
                FROM feedback 
                WHERE model_type = ?
                """,
                (model_type,),
            ).fetchone()
            
            model_total = row["total"]
            model_positive = row["positive"] or 0
            
            model_stats[model_type] = {
                "total": model_total,
                "positive": model_positive,
                "negative": model_total - model_positive,
                "positive_rate": model_positive / model_total if model_total > 0 else 0.0,
            }
        
        # Recent feedback summary (last 24 hours)
        recent_cutoff = datetime.now().replace(hour=0, minute=0, second=0).isoformat()
        recent = conn.execute(
            """
            SELECT 
                COUNT(*) as total,
                SUM(CASE WHEN is_positive = 1 THEN 1 ELSE 0 END) as positive
            FROM feedback 
            WHERE timestamp >= ?
            """,
            (recent_cutoff,),
        ).fetchone()
        
        return {
            "total_feedback": total,
            "positive_count": positive,
            "negative_count": negative,
            "positive_rate": positive / total if total > 0 else 0.0,
            "by_model_type": model_stats,
            "today": {
                "total": recent["total"],
                "positive": recent["positive"] or 0,
            },
        }
    
    def get_recent_feedback(
        self,
        count: int = 10,
        model_type: Optional[str] = None,
        is_positive: Optional[bool] = None,
    ) -> List[FeedbackEntry]:
        """
        Get recent feedback entries.
        
        Args:
            count: Maximum number of entries to return
            model_type: Filter by model type (optional)
            is_positive: Filter by positive/negative (optional)
            
        Returns:
            List of FeedbackEntry objects
        """
        conn = self._get_connection()
        
        query = "SELECT * FROM feedback WHERE 1=1"
        params = []
        
        if model_type is not None:
            query += " AND model_type = ?"
            params.append(model_type)
        
        if is_positive is not None:
            query += " AND is_positive = ?"
            params.append(1 if is_positive else 0)
        
        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(count)
        
        rows = conn.execute(query, params).fetchall()
        
        return [
            FeedbackEntry(
                id=row["id"],
                query=row["query"],
                response=row["response"],
                model_used=row["model_used"],
                model_type=row["model_type"],
                is_positive=bool(row["is_positive"]),
                latency_ms=row["latency_ms"],
                timestamp=datetime.fromisoformat(row["timestamp"]),
            )
            for row in rows
        ]
    
    def export_for_training(
        self,
        output_path: Optional[Path] = None,
        include_positive: bool = True,
        include_negative: bool = True,
    ) -> Path:
        """
        Export feedback data for router retraining.
        
        Creates a JSON file with queries labeled based on feedback.
        Negative feedback on small model responses suggests the query
        was more complex than the router predicted.
        
        Args:
            output_path: Path to save the export. Defaults to ./data/feedback_export.json.
            include_positive: Include positive feedback entries
            include_negative: Include negative feedback entries
            
        Returns:
            Path to the exported file
        """
        import json
        
        output_path = output_path or Path("./data/feedback_export.json")
        
        conn = self._get_connection()
        
        conditions = []
        if include_positive:
            conditions.append("is_positive = 1")
        if include_negative:
            conditions.append("is_positive = 0")
        
        where_clause = f"WHERE ({' OR '.join(conditions)})" if conditions else ""
        
        rows = conn.execute(
            f"SELECT * FROM feedback {where_clause} ORDER BY timestamp"
        ).fetchall()
        
        # Convert to training format
        # Negative feedback on small model = query should be labeled "complex"
        training_data = []
        for row in rows:
            entry = {
                "query": row["query"],
                "model_type": row["model_type"],
                "is_positive": bool(row["is_positive"]),
                "timestamp": row["timestamp"],
            }
            
            # Suggest label based on feedback
            if row["model_type"] == "small" and not row["is_positive"]:
                entry["suggested_label"] = "complex"  # Router mis-classified
            elif row["model_type"] == "large" and row["is_positive"]:
                entry["suggested_label"] = "complex"  # Correctly used large
            else:
                entry["suggested_label"] = "simple"
            
            training_data.append(entry)
        
        # Save to file
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(training_data, f, indent=2)
        
        logger.info(f"Exported {len(training_data)} feedback entries to {output_path}")
        
        return output_path
    
    def clear(self) -> int:
        """
        Clear all feedback entries.
        
        Returns:
            Number of entries deleted
        """
        conn = self._get_connection()
        cursor = conn.execute("DELETE FROM feedback")
        count = cursor.rowcount
        conn.commit()
        
        logger.info(f"Cleared {count} feedback entries")
        return count
    
    def close(self) -> None:
        """Close database connections."""
        if hasattr(self._local, "conn") and self._local.conn is not None:
            self._local.conn.close()
            self._local.conn = None


# Global instance
_default_store: Optional[FeedbackStore] = None


def get_feedback_store() -> FeedbackStore:
    """
    Get or create the default feedback store.
    
    Returns:
        The default FeedbackStore instance
    """
    global _default_store
    if _default_store is None:
        _default_store = FeedbackStore()
    return _default_store
