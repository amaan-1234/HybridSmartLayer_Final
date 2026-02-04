"""
Session Store for Conversation Memory.

This module provides SQLite-backed storage for conversation sessions,
enabling multi-turn context-aware LLM responses.
"""

import hashlib
import logging
import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from config.settings import get_settings

logger = logging.getLogger(__name__)


@dataclass
class Message:
    """A single message in a conversation."""
    role: str  # "user" or "assistant"
    content: str
    timestamp: datetime = field(default_factory=datetime.now)
    token_count: int = 0
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for API responses."""
        return {
            "role": self.role,
            "content": self.content,
            "timestamp": self.timestamp.isoformat(),
            "token_count": self.token_count,
        }
    
    def to_llm_format(self) -> dict[str, str]:
        """Convert to format expected by LLM API."""
        return {
            "role": self.role,
            "content": self.content,
        }


@dataclass
class ConversationSession:
    """A conversation session containing message history."""
    session_id: str
    messages: list[Message] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)
    last_updated: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for API responses."""
        return {
            "session_id": self.session_id,
            "messages": [m.to_dict() for m in self.messages],
            "created_at": self.created_at.isoformat(),
            "last_updated": self.last_updated.isoformat(),
            "message_count": len(self.messages),
            "total_tokens": sum(m.token_count for m in self.messages),
        }


def estimate_tokens(text: str) -> int:
    """
    Estimate token count for a text string.
    
    Uses a simple heuristic: ~4 characters per token on average.
    This is a rough approximation but works well enough for most cases.
    
    Args:
        text: The text to estimate tokens for
        
    Returns:
        Estimated token count
    """
    if not text:
        return 0
    # Rough estimate: 4 characters per token (common for English)
    return max(1, len(text) // 4)


class SessionStore:
    """
    SQLite-backed session storage for conversation memory.
    
    Provides persistent storage for conversation sessions, with
    token-based history retrieval to stay within LLM context limits.
    
    Example:
        ```python
        store = SessionStore()
        
        # Create a new session
        session_id = store.create_session()
        
        # Add messages
        store.add_message(session_id, "user", "What is Python?")
        store.add_message(session_id, "assistant", "Python is a programming language...")
        
        # Get history (respects token limit)
        history = store.get_history(session_id, max_tokens=4000)
        ```
    """
    
    def __init__(self, db_path: Optional[Path] = None):
        """
        Initialize the session store.
        
        Args:
            db_path: Path to SQLite database. Uses settings default if None.
        """
        self.settings = get_settings()
        self.db_path = db_path or self.settings.data_dir / "sessions.db"
        
        # Ensure directory exists
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Initialize database
        self._init_db()
        
        logger.info(f"Session store initialized: {self.db_path}")
    
    def _get_connection(self) -> sqlite3.Connection:
        """Get a database connection."""
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn
    
    def _init_db(self) -> None:
        """Initialize the database schema."""
        with self._get_connection() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    last_updated TEXT NOT NULL
                )
            """)
            
            conn.execute("""
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    token_count INTEGER NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id)
                        ON DELETE CASCADE
                )
            """)
            
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_messages_session 
                ON messages(session_id, id)
            """)
            
            conn.commit()
    
    def create_session(self) -> str:
        """
        Create a new conversation session.
        
        Returns:
            The new session ID (UUID)
        """
        session_id = str(uuid.uuid4())
        now = datetime.now().isoformat()
        
        with self._get_connection() as conn:
            conn.execute(
                "INSERT INTO sessions (session_id, created_at, last_updated) VALUES (?, ?, ?)",
                (session_id, now, now)
            )
            conn.commit()
        
        logger.info(f"Created session: {session_id}")
        return session_id
    
    def session_exists(self, session_id: str) -> bool:
        """Check if a session exists."""
        with self._get_connection() as conn:
            result = conn.execute(
                "SELECT 1 FROM sessions WHERE session_id = ?",
                (session_id,)
            ).fetchone()
            return result is not None
    
    def add_message(
        self, 
        session_id: str, 
        role: str, 
        content: str
    ) -> Message:
        """
        Add a message to a session.
        
        Args:
            session_id: The session ID
            role: "user" or "assistant"
            content: The message content
            
        Returns:
            The created Message object
            
        Raises:
            ValueError: If session doesn't exist
        """
        if not self.session_exists(session_id):
            raise ValueError(f"Session not found: {session_id}")
        
        now = datetime.now()
        token_count = estimate_tokens(content)
        
        with self._get_connection() as conn:
            conn.execute(
                """INSERT INTO messages 
                   (session_id, role, content, timestamp, token_count) 
                   VALUES (?, ?, ?, ?, ?)""",
                (session_id, role, content, now.isoformat(), token_count)
            )
            
            conn.execute(
                "UPDATE sessions SET last_updated = ? WHERE session_id = ?",
                (now.isoformat(), session_id)
            )
            
            conn.commit()
        
        message = Message(
            role=role,
            content=content,
            timestamp=now,
            token_count=token_count,
        )
        
        logger.debug(f"Added message to session {session_id}: {role}, {token_count} tokens")
        return message
    
    def get_history(
        self, 
        session_id: str, 
        max_tokens: Optional[int] = None
    ) -> list[Message]:
        """
        Get conversation history for a session.
        
        Returns messages in chronological order, respecting the token limit.
        If max_tokens is specified, returns the most recent messages that
        fit within the limit.
        
        Args:
            session_id: The session ID
            max_tokens: Maximum total tokens to return (None for all)
            
        Returns:
            List of Message objects in chronological order
        """
        if max_tokens is None:
            max_tokens = getattr(self.settings, 'max_context_tokens', 4000)
        
        with self._get_connection() as conn:
            # Get all messages in reverse chronological order
            rows = conn.execute(
                """SELECT role, content, timestamp, token_count 
                   FROM messages 
                   WHERE session_id = ? 
                   ORDER BY id DESC""",
                (session_id,)
            ).fetchall()
        
        # Select messages that fit within token limit (most recent first)
        selected_messages = []
        total_tokens = 0
        
        for row in rows:
            if total_tokens + row["token_count"] > max_tokens:
                break
            
            message = Message(
                role=row["role"],
                content=row["content"],
                timestamp=datetime.fromisoformat(row["timestamp"]),
                token_count=row["token_count"],
            )
            selected_messages.append(message)
            total_tokens += row["token_count"]
        
        # Reverse to get chronological order
        selected_messages.reverse()
        
        logger.debug(
            f"Retrieved {len(selected_messages)} messages for session {session_id}, "
            f"{total_tokens} tokens"
        )
        
        return selected_messages
    
    def get_session(self, session_id: str) -> Optional[ConversationSession]:
        """
        Get a full session with all messages.
        
        Args:
            session_id: The session ID
            
        Returns:
            ConversationSession or None if not found
        """
        with self._get_connection() as conn:
            session_row = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?",
                (session_id,)
            ).fetchone()
            
            if not session_row:
                return None
            
            message_rows = conn.execute(
                """SELECT role, content, timestamp, token_count 
                   FROM messages 
                   WHERE session_id = ? 
                   ORDER BY id ASC""",
                (session_id,)
            ).fetchall()
        
        messages = [
            Message(
                role=row["role"],
                content=row["content"],
                timestamp=datetime.fromisoformat(row["timestamp"]),
                token_count=row["token_count"],
            )
            for row in message_rows
        ]
        
        return ConversationSession(
            session_id=session_id,
            messages=messages,
            created_at=datetime.fromisoformat(session_row["created_at"]),
            last_updated=datetime.fromisoformat(session_row["last_updated"]),
        )
    
    def clear_session(self, session_id: str) -> int:
        """
        Clear all messages from a session (keeps session itself).
        
        Args:
            session_id: The session ID
            
        Returns:
            Number of messages deleted
        """
        with self._get_connection() as conn:
            cursor = conn.execute(
                "DELETE FROM messages WHERE session_id = ?",
                (session_id,)
            )
            deleted = cursor.rowcount
            
            conn.execute(
                "UPDATE sessions SET last_updated = ? WHERE session_id = ?",
                (datetime.now().isoformat(), session_id)
            )
            
            conn.commit()
        
        logger.info(f"Cleared {deleted} messages from session {session_id}")
        return deleted
    
    def delete_session(self, session_id: str) -> bool:
        """
        Delete a session and all its messages.
        
        Args:
            session_id: The session ID
            
        Returns:
            True if session was deleted, False if not found
        """
        with self._get_connection() as conn:
            # Delete messages first (due to foreign key)
            conn.execute(
                "DELETE FROM messages WHERE session_id = ?",
                (session_id,)
            )
            
            cursor = conn.execute(
                "DELETE FROM sessions WHERE session_id = ?",
                (session_id,)
            )
            
            conn.commit()
            deleted = cursor.rowcount > 0
        
        if deleted:
            logger.info(f"Deleted session: {session_id}")
        
        return deleted
    
    def list_sessions(self, limit: int = 100) -> list[dict]:
        """
        List recent sessions.
        
        Args:
            limit: Maximum number of sessions to return
            
        Returns:
            List of session summaries
        """
        with self._get_connection() as conn:
            rows = conn.execute(
                """SELECT s.session_id, s.created_at, s.last_updated,
                          COUNT(m.id) as message_count,
                          COALESCE(SUM(m.token_count), 0) as total_tokens
                   FROM sessions s
                   LEFT JOIN messages m ON s.session_id = m.session_id
                   GROUP BY s.session_id
                   ORDER BY s.last_updated DESC
                   LIMIT ?""",
                (limit,)
            ).fetchall()
        
        return [
            {
                "session_id": row["session_id"],
                "created_at": row["created_at"],
                "last_updated": row["last_updated"],
                "message_count": row["message_count"],
                "total_tokens": row["total_tokens"],
            }
            for row in rows
        ]
    
    def get_stats(self) -> dict[str, Any]:
        """Get session store statistics."""
        with self._get_connection() as conn:
            session_count = conn.execute(
                "SELECT COUNT(*) FROM sessions"
            ).fetchone()[0]
            
            message_count = conn.execute(
                "SELECT COUNT(*) FROM messages"
            ).fetchone()[0]
            
            total_tokens = conn.execute(
                "SELECT COALESCE(SUM(token_count), 0) FROM messages"
            ).fetchone()[0]
        
        return {
            "total_sessions": session_count,
            "total_messages": message_count,
            "total_tokens": total_tokens,
            "db_path": str(self.db_path),
        }
    
    def close(self) -> None:
        """Close the session store (no-op for SQLite, but good practice)."""
        logger.info("Session store closed")


# Default instance
_default_store: Optional[SessionStore] = None


def get_session_store() -> SessionStore:
    """
    Get or create the default session store.
    
    Returns:
        The default SessionStore instance
    """
    global _default_store
    if _default_store is None:
        _default_store = SessionStore()
    return _default_store
