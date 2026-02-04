"""
Semantic Cache using ChromaDB and MiniLM embeddings.

This module provides zero-latency retrieval for recurrent queries
by storing query-response pairs with semantic similarity matching.

Features:
- Two-tier caching: In-memory LRU (sub-ms) + ChromaDB semantic (semantic similarity)
- Memory cache for exact query matches
- ChromaDB for semantic similarity matching
"""

import hashlib
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import chromadb
from cachetools import LRUCache
from chromadb.config import Settings as ChromaSettings
from sentence_transformers import SentenceTransformer

from config.settings import get_settings

logger = logging.getLogger(__name__)


@dataclass
class CacheEntry:
    """Represents a cached query-response pair."""
    query: str
    response: str
    model_used: str
    timestamp: datetime
    query_hash: str
    metadata: dict = field(default_factory=dict)
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for storage."""
        return {
            "query": self.query,
            "response": self.response,
            "model_used": self.model_used,
            "timestamp": self.timestamp.isoformat(),
            "query_hash": self.query_hash,
            **self.metadata,
        }


@dataclass
class CacheHit:
    """Result of a cache lookup."""
    found: bool
    entry: Optional[CacheEntry] = None
    similarity: float = 0.0
    lookup_time_ms: float = 0.0
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "found": self.found,
            "similarity": self.similarity,
            "lookup_time_ms": self.lookup_time_ms,
            "entry": self.entry.to_dict() if self.entry else None,
        }


@dataclass
class CacheStats:
    """Statistics for cache performance tracking."""
    total_lookups: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    memory_hits: int = 0  # NEW: Track in-memory LRU hits
    semantic_hits: int = 0  # NEW: Track ChromaDB semantic hits
    total_entries: int = 0
    memory_entries: int = 0  # NEW: Track memory cache size
    total_lookup_time_ms: float = 0.0
    total_latency_saved_ms: float = 0.0
    
    @property
    def hit_rate(self) -> float:
        """Calculate cache hit rate."""
        if self.total_lookups == 0:
            return 0.0
        return self.cache_hits / self.total_lookups
    
    @property
    def memory_hit_rate(self) -> float:
        """Calculate memory cache hit rate."""
        if self.total_lookups == 0:
            return 0.0
        return self.memory_hits / self.total_lookups
    
    @property
    def avg_lookup_time_ms(self) -> float:
        """Calculate average lookup time."""
        if self.total_lookups == 0:
            return 0.0
        return self.total_lookup_time_ms / self.total_lookups
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "total_lookups": self.total_lookups,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "memory_hits": self.memory_hits,
            "semantic_hits": self.semantic_hits,
            "hit_rate": self.hit_rate,
            "memory_hit_rate": self.memory_hit_rate,
            "total_entries": self.total_entries,
            "memory_entries": self.memory_entries,
            "avg_lookup_time_ms": self.avg_lookup_time_ms,
            "total_latency_saved_ms": self.total_latency_saved_ms,
        }


class SemanticCache:
    """
    Semantic cache using ChromaDB for vector storage and MiniLM for embeddings.
    
    Features:
    - Semantic similarity matching (not just exact string matching)
    - Configurable similarity threshold
    - Persistent storage with ChromaDB
    - Performance statistics tracking
    - Cache warming support
    
    Example:
        ```python
        cache = SemanticCache()
        
        # Check cache
        hit = cache.get("What is the capital of France?")
        if hit.found:
            return hit.entry.response
        
        # Generate and cache
        response = generate_response(query)
        cache.put(query, response, model_used="llama-8b")
        ```
    """
    
    EMBEDDING_MODEL = "all-MiniLM-L6-v2"
    COLLECTION_NAME = "query_cache"
    
    def __init__(
        self,
        persist_directory: Optional[Path] = None,
        similarity_threshold: Optional[float] = None,
        embedding_model: Optional[str] = None,
        memory_cache_size: Optional[int] = None,
    ):
        """
        Initialize the semantic cache.
        
        Args:
            persist_directory: Path to ChromaDB storage. Defaults to settings value.
            similarity_threshold: Minimum similarity for cache hit. Defaults to settings value.
            embedding_model: Sentence transformer model name. Defaults to MiniLM.
            memory_cache_size: Size of in-memory LRU cache. Defaults to settings value.
        """
        self.settings = get_settings()
        
        self.persist_directory = persist_directory or self.settings.cache_db_path
        self.similarity_threshold = similarity_threshold or self.settings.cache_similarity_threshold
        self.embedding_model_name = embedding_model or self.EMBEDDING_MODEL
        self.memory_cache_size = memory_cache_size or self.settings.memory_cache_size
        
        # Ensure directory exists
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        
        # Initialize in-memory LRU cache for exact matches (sub-millisecond lookups)
        self._memory_cache: LRUCache = LRUCache(maxsize=self.memory_cache_size)
        logger.info(f"In-memory LRU cache initialized: maxsize={self.memory_cache_size}")
        
        # Initialize embedding model
        logger.info(f"Loading embedding model: {self.embedding_model_name}")
        self._embedding_model: Optional[SentenceTransformer] = None
        
        # Initialize ChromaDB
        logger.info(f"Initializing ChromaDB at: {self.persist_directory}")
        self._client = chromadb.PersistentClient(
            path=str(self.persist_directory),
            settings=ChromaSettings(
                anonymized_telemetry=False,
                allow_reset=True,
            ),
        )
        
        # Get or create collection
        self._collection = self._client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},  # Use cosine similarity
        )
        
        # Statistics
        self.stats = CacheStats()
        self.stats.total_entries = self._collection.count()
        
        logger.info(
            f"Semantic cache initialized: "
            f"{self.stats.total_entries} entries, "
            f"threshold={self.similarity_threshold}, "
            f"memory_cache_size={self.memory_cache_size}"
        )
    
    @property
    def embedding_model(self) -> SentenceTransformer:
        """Lazy load embedding model."""
        if self._embedding_model is None:
            self._embedding_model = SentenceTransformer(self.embedding_model_name)
        return self._embedding_model
    
    def _compute_hash(self, text: str) -> str:
        """Compute hash for a text string."""
        return hashlib.sha256(text.encode()).hexdigest()[:16]
    
    def _get_embedding(self, text: str) -> list[float]:
        """Get embedding vector for text."""
        embedding = self.embedding_model.encode(text, convert_to_numpy=True)
        return embedding.tolist()
    
    def get(
        self,
        query: str,
        threshold_override: Optional[float] = None,
    ) -> CacheHit:
        """
        Look up a query in the cache.
        
        Two-tier lookup:
        1. Check in-memory LRU cache for exact match (sub-millisecond)
        2. If miss, check ChromaDB for semantic similarity match
        
        Args:
            query: The query to look up
            threshold_override: Optional threshold override for this lookup
            
        Returns:
            CacheHit with lookup results
        """
        start_time = time.perf_counter()
        threshold = threshold_override or self.similarity_threshold
        
        self.stats.total_lookups += 1
        query_hash = self._compute_hash(query)
        
        # =====================================================================
        # TIER 1: In-memory LRU cache (exact match, sub-millisecond)
        # =====================================================================
        if query_hash in self._memory_cache:
            lookup_time_ms = (time.perf_counter() - start_time) * 1000
            self.stats.total_lookup_time_ms += lookup_time_ms
            self.stats.cache_hits += 1
            self.stats.memory_hits += 1
            
            cached_data = self._memory_cache[query_hash]
            entry = CacheEntry(
                query=cached_data["query"],
                response=cached_data["response"],
                model_used=cached_data["model_used"],
                timestamp=datetime.fromisoformat(cached_data["timestamp"]),
                query_hash=query_hash,
                metadata=cached_data.get("metadata", {}),
            )
            
            # Estimate latency saved
            estimated_latency = float(cached_data.get("original_latency_ms", 500))
            self.stats.total_latency_saved_ms += estimated_latency
            
            logger.debug(
                f"Memory Cache HIT: hash={query_hash[:8]}, "
                f"lookup_time={lookup_time_ms:.3f}ms"
            )
            
            return CacheHit(
                found=True,
                entry=entry,
                similarity=1.0,  # Exact match
                lookup_time_ms=lookup_time_ms,
            )
        
        # =====================================================================
        # TIER 2: ChromaDB semantic cache (similarity match, ~18ms)
        # =====================================================================
        try:
            # Get query embedding
            query_embedding = self._get_embedding(query)
            
            # Search in ChromaDB
            results = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=1,
                include=["documents", "metadatas", "distances"],
            )
            
            lookup_time_ms = (time.perf_counter() - start_time) * 1000
            self.stats.total_lookup_time_ms += lookup_time_ms
            
            # Check if we have a result
            if (
                results["distances"]
                and results["distances"][0]
                and len(results["distances"][0]) > 0
            ):
                # ChromaDB returns distance, convert to similarity for cosine
                distance = results["distances"][0][0]
                similarity = 1.0 - distance  # Cosine distance to similarity
                
                if similarity >= threshold:
                    # Cache hit!
                    self.stats.cache_hits += 1
                    self.stats.semantic_hits += 1
                    
                    metadata = results["metadatas"][0][0] if results["metadatas"][0] else {}
                    
                    entry = CacheEntry(
                        query=results["documents"][0][0] if results["documents"][0] else query,
                        response=metadata.get("response", ""),
                        model_used=metadata.get("model_used", "unknown"),
                        timestamp=datetime.fromisoformat(
                            metadata.get("timestamp", datetime.now().isoformat())
                        ),
                        query_hash=metadata.get("query_hash", query_hash),
                        metadata={
                            k: v for k, v in metadata.items()
                            if k not in ["response", "model_used", "timestamp", "query_hash"]
                        },
                    )
                    
                    # Add to memory cache for faster future lookups
                    self._memory_cache[query_hash] = {
                        "query": entry.query,
                        "response": entry.response,
                        "model_used": entry.model_used,
                        "timestamp": entry.timestamp.isoformat(),
                        "original_latency_ms": metadata.get("original_latency_ms", "500"),
                        "metadata": entry.metadata,
                    }
                    self.stats.memory_entries = len(self._memory_cache)
                    
                    # Estimate latency saved
                    estimated_latency = float(metadata.get("original_latency_ms", 500))
                    self.stats.total_latency_saved_ms += estimated_latency
                    
                    logger.debug(
                        f"Semantic Cache HIT: similarity={similarity:.3f}, "
                        f"lookup_time={lookup_time_ms:.2f}ms"
                    )
                    
                    return CacheHit(
                        found=True,
                        entry=entry,
                        similarity=similarity,
                        lookup_time_ms=lookup_time_ms,
                    )
            
            # Cache miss
            self.stats.cache_misses += 1
            logger.debug(f"Cache MISS: lookup_time={lookup_time_ms:.2f}ms")
            
            return CacheHit(
                found=False,
                similarity=0.0,
                lookup_time_ms=lookup_time_ms,
            )
            
        except Exception as e:
            lookup_time_ms = (time.perf_counter() - start_time) * 1000
            logger.error(f"Cache lookup error: {e}")
            self.stats.cache_misses += 1
            
            return CacheHit(
                found=False,
                similarity=0.0,
                lookup_time_ms=lookup_time_ms,
            )
    
    def put(
        self,
        query: str,
        response: str,
        model_used: str,
        latency_ms: Optional[float] = None,
        metadata: Optional[dict] = None,
    ) -> str:
        """
        Store a query-response pair in the cache.
        
        Stores in both:
        1. In-memory LRU cache (for fast exact-match lookups)
        2. ChromaDB (for semantic similarity matching and persistence)
        
        Args:
            query: The original query
            response: The generated response
            model_used: Name of the model that generated the response
            latency_ms: Original generation latency (for statistics)
            metadata: Additional metadata to store
            
        Returns:
            The unique ID of the cached entry
        """
        query_hash = self._compute_hash(query)
        timestamp = datetime.now()
        
        # =====================================================================
        # Store in memory cache (for fast exact-match lookups)
        # =====================================================================
        self._memory_cache[query_hash] = {
            "query": query,
            "response": response,
            "model_used": model_used,
            "timestamp": timestamp.isoformat(),
            "original_latency_ms": str(latency_ms or 500),
            "metadata": metadata or {},
        }
        self.stats.memory_entries = len(self._memory_cache)
        
        # =====================================================================
        # Store in ChromaDB (for semantic similarity and persistence)
        # =====================================================================
        # Get embedding
        query_embedding = self._get_embedding(query)
        
        # Prepare metadata
        entry_metadata = {
            "response": response,
            "model_used": model_used,
            "timestamp": timestamp.isoformat(),
            "query_hash": query_hash,
            "original_latency_ms": str(latency_ms or 500),
        }
        if metadata:
            entry_metadata.update(metadata)
        
        # Upsert to collection (update if exists, insert if not)
        self._collection.upsert(
            ids=[query_hash],
            documents=[query],
            embeddings=[query_embedding],
            metadatas=[entry_metadata],
        )
        
        self.stats.total_entries = self._collection.count()
        
        logger.debug(f"Cached entry: hash={query_hash[:8]}, model={model_used}")
        
        return query_hash
    
    def delete(self, query: str) -> bool:
        """
        Delete a cached entry by query.
        
        Args:
            query: The query to delete
            
        Returns:
            True if entry was deleted, False if not found
        """
        query_hash = self._compute_hash(query)
        return self.invalidate_by_hash(query_hash)
    
    def invalidate_by_query(self, query: str, reason: str = "manual") -> bool:
        """
        Invalidate a cached entry by query string.
        
        Use this to remove entries that received negative feedback
        or had shadow mode disagreements.
        
        Args:
            query: The query to invalidate
            reason: Reason for invalidation (for logging)
            
        Returns:
            True if entry was invalidated, False if not found
        """
        query_hash = self._compute_hash(query)
        return self.invalidate_by_hash(query_hash, reason)
    
    def invalidate_by_hash(self, query_hash: str, reason: str = "manual") -> bool:
        """
        Invalidate a cached entry by its hash.
        
        Args:
            query_hash: The query hash to invalidate
            reason: Reason for invalidation (for logging)
            
        Returns:
            True if entry was invalidated, False if not found
        """
        try:
            # Remove from memory cache
            if query_hash in self._memory_cache:
                del self._memory_cache[query_hash]
                self.stats.memory_entries = len(self._memory_cache)
            
            # Remove from ChromaDB
            self._collection.delete(ids=[query_hash])
            self.stats.total_entries = self._collection.count()
            
            logger.info(f"Cache entry invalidated: hash={query_hash[:8]}, reason={reason}")
            return True
            
        except Exception as e:
            logger.warning(f"Could not invalidate cache entry: {e}")
            return False
    
    def invalidate_on_feedback(self, query: str, is_positive: bool) -> bool:
        """
        Invalidate cache entry based on user feedback.
        
        Negative feedback indicates the cached response was wrong
        and should not be served again.
        
        Args:
            query: The query that received feedback
            is_positive: True if thumbs up, False if thumbs down
            
        Returns:
            True if invalidated (only invalidates on negative feedback)
        """
        if not is_positive:
            return self.invalidate_by_query(query, reason="negative_feedback")
        return False
    
    def invalidate_on_shadow_disagreement(
        self,
        query: str,
        agreement_score: float,
        threshold: float = 0.7,
    ) -> bool:
        """
        Invalidate cache entry based on shadow mode disagreement.
        
        When shadow mode detects significant disagreement between
        small and large model responses, invalidate the cached entry.
        
        Args:
            query: The query that had disagreement
            agreement_score: Agreement score from shadow mode (0-1)
            threshold: Minimum agreement to keep the cache entry
            
        Returns:
            True if invalidated (when agreement below threshold)
        """
        if agreement_score < threshold:
            return self.invalidate_by_query(
                query, 
                reason=f"shadow_disagreement(score={agreement_score:.2f})"
            )
        return False
    
    def clear(self) -> int:
        """
        Clear all entries from the cache (both memory and ChromaDB).
        
        Returns:
            Number of entries deleted
        """
        count = self._collection.count()
        memory_count = len(self._memory_cache)
        
        # Clear memory cache
        self._memory_cache.clear()
        self.stats.memory_entries = 0
        
        # Delete and recreate collection
        self._client.delete_collection(self.COLLECTION_NAME)
        self._collection = self._client.create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        
        self.stats.total_entries = 0
        logger.info(f"Cache cleared: {count} ChromaDB + {memory_count} memory entries deleted")
        
        return count
    
    def warm(
        self,
        entries: list[dict],
        show_progress: bool = True,
    ) -> int:
        """
        Warm the cache with pre-computed entries.
        
        Args:
            entries: List of dicts with 'query', 'response', 'model_used' keys
            show_progress: Whether to show progress bar
            
        Returns:
            Number of entries added
        """
        from tqdm import tqdm
        
        iterator = tqdm(entries, desc="Warming cache") if show_progress else entries
        added = 0
        
        for entry in iterator:
            try:
                self.put(
                    query=entry["query"],
                    response=entry["response"],
                    model_used=entry.get("model_used", "unknown"),
                    metadata=entry.get("metadata"),
                )
                added += 1
            except Exception as e:
                logger.warning(f"Could not add cache entry: {e}")
        
        logger.info(f"Cache warmed with {added} entries")
        return added
    
    def get_stats(self) -> dict[str, Any]:
        """
        Get cache statistics.
        
        Returns:
            Dictionary with cache statistics
        """
        self.stats.total_entries = self._collection.count()
        return self.stats.to_dict()
    
    def reset_stats(self) -> None:
        """Reset statistics counters (except total_entries)."""
        entries = self.stats.total_entries
        self.stats = CacheStats()
        self.stats.total_entries = entries
        logger.info("Cache statistics reset")


# Convenience function for quick access
_default_cache: Optional[SemanticCache] = None


def get_semantic_cache() -> SemanticCache:
    """
    Get or create the default semantic cache.
    
    Returns:
        The default SemanticCache instance
    """
    global _default_cache
    if _default_cache is None:
        _default_cache = SemanticCache()
    return _default_cache
