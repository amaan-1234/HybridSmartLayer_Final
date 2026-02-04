"""
FastAPI Application for Hybrid Smart Layer.

This module provides a REST API for the hybrid inference system,
including query processing, metrics, and health checks.
"""

import asyncio
import logging
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator
from sse_starlette.sse import EventSourceResponse

from config.settings import get_settings
from src.feedback.feedback_store import FeedbackStore, get_feedback_store
from src.pipeline.hybrid_pipeline import HybridPipeline, PipelineResult
from src.router.calibrated_router import QueryRejectedError
from src.session.session_store import SessionStore, get_session_store

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Global instances
pipeline: Optional[HybridPipeline] = None
feedback_store: Optional[FeedbackStore] = None


# --- Request/Response Models ------------------------------------------------


class QueryRequest(BaseModel):
    """Request model for query endpoint."""
    query: str = Field(
        ...,
        description="The user query to process",
        min_length=1,
        max_length=10000,
        examples=["What is the capital of France?"]
    )
    session_id: Optional[str] = Field(
        None,
        description="Session ID for multi-turn conversation context"
    )
    force_model: Optional[str] = Field(
        None,
        description="Force specific model: 'small' or 'large'",
        pattern="^(small|large)$"
    )
    skip_cache: bool = Field(
        False,
        description="Skip cache lookup"
    )
    system_prompt: Optional[str] = Field(
        None,
        description="Optional system prompt for the LLM"
    )

    @field_validator("query")
    @classmethod
    def strip_and_validate_query(cls, v: str) -> str:
        """Trim whitespace and reject empty/blank queries."""
        if not isinstance(v, str):
            raise ValueError("query must be a string")
        stripped = v.strip()
        if not stripped:
            raise ValueError("query cannot be empty or whitespace")
        return stripped


class QueryResponse(BaseModel):
    """Response model for query endpoint."""
    response: str = Field(..., description="The generated response")
    model_used: str = Field(..., description="Name of the model used")
    model_type: str = Field(..., description="Type: 'small', 'large', or 'cache'")
    cache_hit: bool = Field(..., description="Whether response came from cache")
    latency_ms: float = Field(..., description="Total latency in milliseconds")
    estimated_cost: float = Field(..., description="Estimated cost in USD")
    complexity_score: float = Field(0.0, description="Query complexity score (0-1)")
    trust_score: float = Field(1.0, description="Current system trust score")
    shadow_audit_triggered: bool = Field(False, description="Whether shadow audit was triggered")


class MetricsResponse(BaseModel):
    """Response model for metrics endpoint."""
    pipeline: dict = Field(..., description="Pipeline-level metrics")
    cache: dict = Field(..., description="Cache statistics")
    router: dict = Field(..., description="Router metrics")
    drift_detector: dict = Field(..., description="Drift detection statistics")
    llm_client: dict = Field(..., description="LLM client metrics")


class HealthResponse(BaseModel):
    """Response model for health endpoint."""
    status: str = Field(..., description="Overall health status")
    components: dict = Field(..., description="Component health details")
    timestamp: str = Field(..., description="Health check timestamp")


class ErrorResponse(BaseModel):
    """Standard error response."""
    error: str
    detail: Optional[str] = None
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())


class FeedbackRequest(BaseModel):
    """Request model for feedback endpoint."""
    query: str = Field(..., description="The original user query")
    response: str = Field(..., description="The model's response")
    model_used: str = Field(..., description="Name of the model that generated the response")
    model_type: str = Field(..., description="Type: 'small', 'large', or 'cache'")
    is_positive: bool = Field(..., description="True for thumbs up, False for thumbs down")
    latency_ms: float = Field(0.0, description="Response latency in milliseconds")


class FeedbackStatsResponse(BaseModel):
    """Response model for feedback statistics."""
    total_feedback: int
    positive_count: int
    negative_count: int
    positive_rate: float
    by_model_type: dict
    today: dict


# --- Lifespan Management ----------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifespan."""
    global pipeline, feedback_store
    
    logger.info("Starting Hybrid Smart Layer API...")
    
    # Initialize pipeline
    try:
        pipeline = HybridPipeline()
        logger.info("Pipeline initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize pipeline: {e}")
        raise
    
    # Initialize feedback store
    try:
        feedback_store = FeedbackStore()
        logger.info("Feedback store initialized successfully")
    except Exception as e:
        logger.warning(f"Failed to initialize feedback store: {e}")
        feedback_store = None
    
    yield
    
    # Cleanup
    logger.info("Shutting down...")
    if pipeline:
        await pipeline.close()
    if feedback_store:
        feedback_store.close()


# --- FastAPI Application ----------------------------------------------------


app = FastAPI(
    title="Hybrid Smart Layer API",
    description="""
    Cost-Optimized Hybrid Inference System with Probabilistic Routing.
    
    This API provides intelligent query routing between fast (small) and 
    smart (large) language models, with semantic caching and real-time
    drift detection.
    
    ## Features
    
    - **Semantic Caching**: Zero-latency retrieval for recurring queries
    - **Calibrated Routing**: DistilBERT + Isotonic Regression for uncertainty-aware routing
    - **Shadow Mode**: Asynchronous quality monitoring with trust score adjustment
    
    ## Quick Start
    
    ```python
    import httpx
    
    response = httpx.post(
        "http://localhost:8000/query",
        json={"query": "What is the capital of France?"}
    )
    print(response.json())
    ```
    """,
    version="0.1.0",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Exception Handlers -----------------------------------------------------


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Handle all unhandled exceptions."""
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error="Internal Server Error",
            detail=str(exc),
        ).model_dump(),
    )


# --- API Endpoints ----------------------------------------------------------


@app.get("/", tags=["Info"])
async def root():
    """Root endpoint with API information."""
    return {
        "name": "Hybrid Smart Layer API",
        "version": "0.1.0",
        "status": "running",
        "docs": "/docs",
        "health": "/health",
    }


@app.post(
    "/query",
    response_model=QueryResponse,
    tags=["Inference"],
    summary="Process a query through the hybrid pipeline",
)
async def process_query(request: QueryRequest) -> QueryResponse:
    """
    Process a user query through the hybrid inference pipeline.
    
    The query will be:
    1. Checked against the semantic cache
    2. If not cached, routed through the calibrated router
    3. Processed by the appropriate model (small or large)
    4. Optionally shadow-audited for quality
    5. Cached for future use
    
    **Force Model Options:**
    - `small`: Always use the fast model (Llama 8B)
    - `large`: Always use the smart model (Llama 70B)
    - `null`: Let the router decide based on complexity
    """
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    
    try:
        result = await pipeline.query(
            user_query=request.query,
            session_id=request.session_id,
            force_model=request.force_model,
            skip_cache=request.skip_cache,
            system_prompt=request.system_prompt,
        )
        
        return QueryResponse(
            response=result.response,
            model_used=result.model_used,
            model_type=result.model_type,
            cache_hit=result.cache_hit,
            latency_ms=result.latency_ms,
            estimated_cost=result.estimated_cost,
            complexity_score=result.complexity_score,
            trust_score=result.trust_score,
            shadow_audit_triggered=result.shadow_audit_triggered,
        )
    
    except QueryRejectedError as e:
        # Empty/invalid queries get a 400 Bad Request
        raise HTTPException(status_code=400, detail=str(e))
        
    except Exception as e:
        logger.error(f"Query processing error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post(
    "/query/stream",
    tags=["Inference"],
    summary="Stream a response through the hybrid pipeline",
)
async def process_query_stream(request: QueryRequest):
    """
    Stream a response through the hybrid inference pipeline using Server-Sent Events.
    
    This endpoint streams tokens as they are generated by the LLM, providing
    real-time response streaming for better user experience.
    
    **Event Types:**
    - `start`: Initial event with model info and cache_hit status
    - `token`: Individual tokens as they arrive
    - `done`: Final event with latency and model_type
    - `error`: Error event if something goes wrong
    
    **Example client code (JavaScript):**
    ```javascript
    const eventSource = new EventSource('/query/stream', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({query: 'What is AI?'})
    });
    
    eventSource.onmessage = (event) => {
        const data = JSON.parse(event.data);
        if (data.event === 'token') {
            document.body.innerHTML += data.data;
        }
    };
    ```
    """
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    
    async def event_generator():
        """Generate SSE events from pipeline stream."""
        try:
            async for event in pipeline.query_stream(
                user_query=request.query,
                session_id=request.session_id,
                force_model=request.force_model,
                skip_cache=request.skip_cache,
                system_prompt=request.system_prompt,
            ):
                # Convert event to SSE format
                import json
                yield {
                    "event": event.get("event", "message"),
                    "data": json.dumps(event),
                }
        except Exception as e:
            logger.error(f"Stream error: {e}")
            import json
            yield {
                "event": "error",
                "data": json.dumps({"event": "error", "error": str(e)}),
            }
    
    return EventSourceResponse(event_generator())


@app.get(
    "/metrics",
    response_model=MetricsResponse,
    tags=["Monitoring"],
    summary="Get system metrics",
)
async def get_metrics() -> MetricsResponse:
    """
    Get comprehensive metrics for the hybrid inference system.
    
    Returns metrics for:
    - **Pipeline**: Query counts, cache hits, model usage, cost savings
    - **Cache**: Hit rate, total entries, latency savings
    - **Router**: Routing decisions, trust score, effective threshold
    - **Drift Detector**: Audit results, agreement rate, similarity scores
    - **LLM Client**: API calls, tokens, latency, costs
    """
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    
    return pipeline.get_metrics()


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Monitoring"],
    summary="Health check endpoint",
)
async def health_check() -> HealthResponse:
    """
    Perform a health check on all system components.
    
    Checks:
    - LLM client connectivity
    - Cache availability
    - Router functionality
    
    Returns overall status:
    - `healthy`: All components operational
    - `degraded`: Some components have issues
    - `unhealthy`: Critical failures
    """
    if pipeline is None:
        return HealthResponse(
            status="unhealthy",
            components={"pipeline": {"status": "not_initialized"}},
            timestamp=datetime.now().isoformat(),
        )
    
    health = await pipeline.health_check()
    return HealthResponse(**health)


@app.post(
    "/metrics/reset",
    tags=["Monitoring"],
    summary="Reset all metrics",
)
async def reset_metrics():
    """Reset all system metrics to zero."""
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    
    pipeline.reset_metrics()
    return {"message": "Metrics reset successfully"}


@app.get(
    "/cache/stats",
    tags=["Cache"],
    summary="Get cache statistics",
)
async def get_cache_stats():
    """Get detailed cache statistics."""
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    
    return pipeline.cache.get_stats()


@app.delete(
    "/cache",
    tags=["Cache"],
    summary="Clear the cache",
)
async def clear_cache():
    """Clear all entries from the semantic cache."""
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    
    count = pipeline.cache.clear()
    return {"message": f"Cache cleared: {count} entries deleted"}


# --- Session Endpoints ------------------------------------------------------


@app.post(
    "/session",
    tags=["Session"],
    summary="Create a new conversation session",
)
async def create_session():
    """
    Create a new conversation session for multi-turn context.
    
    Returns a session_id that can be passed to /query endpoints
    to maintain conversation history.
    """
    session_store = get_session_store()
    session_id = session_store.create_session()
    return {
        "session_id": session_id,
        "message": "Session created successfully",
    }


@app.get(
    "/session/{session_id}",
    tags=["Session"],
    summary="Get session history",
)
async def get_session(session_id: str):
    """
    Get the message history for a session.
    
    Returns all messages in the conversation, with timestamps
    and token counts.
    """
    session_store = get_session_store()
    session = session_store.get_session(session_id)
    
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    
    return session.to_dict()


@app.get(
    "/sessions",
    tags=["Session"],
    summary="List all sessions",
)
async def list_sessions(limit: int = Query(default=50, ge=1, le=200)):
    """
    List recent conversation sessions.
    
    Returns session IDs with message counts and timestamps.
    """
    session_store = get_session_store()
    return {
        "sessions": session_store.list_sessions(limit=limit),
    }


@app.delete(
    "/session/{session_id}",
    tags=["Session"],
    summary="Clear session history",
)
async def clear_session(session_id: str):
    """
    Clear all messages from a session (keeps the session itself).
    
    Use this to start fresh in an existing conversation.
    """
    session_store = get_session_store()
    
    if not session_store.session_exists(session_id):
        raise HTTPException(status_code=404, detail="Session not found")
    
    deleted = session_store.clear_session(session_id)
    return {
        "message": f"Session cleared: {deleted} messages deleted",
        "session_id": session_id,
    }


@app.delete(
    "/session/{session_id}/delete",
    tags=["Session"],
    summary="Delete a session completely",
)
async def delete_session(session_id: str):
    """
    Delete a session and all its messages permanently.
    """
    session_store = get_session_store()
    
    if not session_store.delete_session(session_id):
        raise HTTPException(status_code=404, detail="Session not found")
    
    return {
        "message": "Session deleted successfully",
        "session_id": session_id,
    }


@app.get(
    "/router/info",
    tags=["Router"],
    summary="Get router information",
)
async def get_router_info():
    """Get router configuration and current state."""
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    
    settings = get_settings()
    
    return {
        "complexity_threshold": pipeline.router.complexity_threshold,
        "effective_threshold": pipeline.router.get_effective_threshold(),
        "uncertainty_zone": {
            "low": pipeline.router.uncertainty_low,
            "high": pipeline.router.uncertainty_high,
        },
        "trust_score": pipeline.router.trust_score,
        "metrics": pipeline.router.metrics.to_dict(),
    }


@app.get(
    "/shadow/stats",
    tags=["Shadow Mode"],
    summary="Get shadow mode statistics",
)
async def get_shadow_stats():
    """Get shadow mode audit statistics."""
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    
    return pipeline.drift_detector.get_statistics()


@app.get(
    "/shadow/audits",
    tags=["Shadow Mode"],
    summary="Get recent audit results",
)
async def get_recent_audits(
    count: int = Query(10, ge=1, le=100, description="Number of audits to return")
):
    """Get recent shadow audit results."""
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    
    return pipeline.drift_detector.get_recent_audits(count)


@app.post(
    "/shadow/reset-trust",
    tags=["Shadow Mode"],
    summary="Reset trust score",
)
async def reset_trust_score():
    """Reset the trust score to initial value."""
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    
    pipeline.drift_detector.reset_trust_score()
    pipeline.router.trust_score = pipeline.drift_detector.trust_score.value
    
    return {
        "message": "Trust score reset",
        "new_trust_score": pipeline.drift_detector.trust_score.value,
    }


# --- Feedback Endpoints -----------------------------------------------------


@app.post(
    "/feedback",
    tags=["Feedback"],
    summary="Submit user feedback",
)
async def submit_feedback(request: FeedbackRequest):
    """
    Submit user feedback (thumbs up/down) on a response.
    
    This feedback is stored and can be used for:
    - Monitoring response quality
    - Identifying router mis-classifications
    - Generating training data for router improvements
    
    **Important**: Negative feedback will automatically invalidate
    the cached response to prevent serving wrong answers again.
    """
    if feedback_store is None:
        raise HTTPException(status_code=503, detail="Feedback store not initialized")
    
    feedback_id = feedback_store.add_feedback(
        query=request.query,
        response=request.response,
        model_used=request.model_used,
        model_type=request.model_type,
        is_positive=request.is_positive,
        latency_ms=request.latency_ms,
    )
    
    # Invalidate cache on negative feedback
    cache_invalidated = False
    if not request.is_positive and pipeline is not None:
        cache_invalidated = pipeline.cache.invalidate_on_feedback(
            query=request.query,
            is_positive=request.is_positive,
        )
        if cache_invalidated:
            logger.info(f"Cache invalidated for query due to negative feedback")
    
    return {
        "status": "recorded",
        "feedback_id": feedback_id,
        "is_positive": request.is_positive,
        "cache_invalidated": cache_invalidated,
    }


@app.get(
    "/feedback/stats",
    response_model=FeedbackStatsResponse,
    tags=["Feedback"],
    summary="Get feedback statistics",
)
async def get_feedback_stats():
    """
    Get comprehensive feedback statistics.
    
    Returns counts and rates for:
    - Overall feedback (positive/negative)
    - Feedback by model type (small/large/cache)
    - Today's feedback summary
    """
    if feedback_store is None:
        raise HTTPException(status_code=503, detail="Feedback store not initialized")
    
    stats = feedback_store.get_feedback_stats()
    return FeedbackStatsResponse(**stats)


@app.get(
    "/feedback/recent",
    tags=["Feedback"],
    summary="Get recent feedback entries",
)
async def get_recent_feedback(
    count: int = Query(10, ge=1, le=100, description="Number of entries to return"),
    model_type: Optional[str] = Query(None, description="Filter by model type"),
    is_positive: Optional[bool] = Query(None, description="Filter by positive/negative"),
):
    """Get recent feedback entries with optional filters."""
    if feedback_store is None:
        raise HTTPException(status_code=503, detail="Feedback store not initialized")
    
    entries = feedback_store.get_recent_feedback(
        count=count,
        model_type=model_type,
        is_positive=is_positive,
    )
    
    return [entry.to_dict() for entry in entries]


@app.post(
    "/feedback/export",
    tags=["Feedback"],
    summary="Export feedback for training",
)
async def export_feedback():
    """
    Export feedback data for router retraining.
    
    Creates a JSON file with queries and suggested labels based on feedback.
    Negative feedback on small model responses indicates the query was more
    complex than the router predicted.
    """
    if feedback_store is None:
        raise HTTPException(status_code=503, detail="Feedback store not initialized")
    
    output_path = feedback_store.export_for_training()
    
    return {
        "status": "exported",
        "path": str(output_path),
    }


@app.delete(
    "/feedback",
    tags=["Feedback"],
    summary="Clear all feedback",
)
async def clear_feedback():
    """Clear all feedback entries from the database."""
    if feedback_store is None:
        raise HTTPException(status_code=503, detail="Feedback store not initialized")
    
    count = feedback_store.clear()
    
    return {
        "status": "cleared",
        "entries_deleted": count,
    }


# --- Entry Point ------------------------------------------------------------


def run():
    """Run the API server."""
    import uvicorn
    
    settings = get_settings()
    
    uvicorn.run(
        "api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.debug,
    )


if __name__ == "__main__":
    run()
