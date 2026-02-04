"""
Streamlit Dashboard for Hybrid Smart Layer.

This module provides a web-based monitoring dashboard for the
hybrid inference system.
"""

import json
import time
from datetime import datetime

import httpx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# =============================================================================
# Configuration
# =============================================================================

st.set_page_config(
    page_title="Hybrid Smart Layer",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_URL = "http://localhost:8001"


# =============================================================================
# API Client
# =============================================================================

@st.cache_data(ttl=5)
def fetch_metrics():
    """Fetch metrics from the API."""
    try:
        response = httpx.get(f"{API_URL}/metrics", timeout=10)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        st.error(f"Failed to fetch metrics: {e}")
        return None


@st.cache_data(ttl=5)
def fetch_health():
    """Fetch health status from the API."""
    try:
        response = httpx.get(f"{API_URL}/health", timeout=10)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        return {"status": "unreachable", "error": str(e)}


def send_query(query: str, force_model: str = None, skip_cache: bool = False, session_id: str = None):
    """Send a query to the API."""
    try:
        payload = {
            "query": query,
            "skip_cache": skip_cache,
        }
        if force_model:
            payload["force_model"] = force_model
        if session_id:
            payload["session_id"] = session_id
        
        response = httpx.post(
            f"{API_URL}/query",
            json=payload,
            timeout=60,
        )
        response.raise_for_status()
        return response.json()
    except Exception as e:
        return {"error": str(e)}


def send_query_stream(query: str, force_model: str = None, skip_cache: bool = False, session_id: str = None):
    """
    Send a streaming query to the API.
    
    Yields events from the SSE stream:
    - {"event": "start", "model": "...", "cache_hit": bool}
    - {"event": "token", "data": "..."}
    - {"event": "done", "latency_ms": float}
    """
    try:
        payload = {
            "query": query,
            "skip_cache": skip_cache,
        }
        if force_model:
            payload["force_model"] = force_model
        if session_id:
            payload["session_id"] = session_id
        
        with httpx.stream(
            "POST",
            f"{API_URL}/query/stream",
            json=payload,
            timeout=120,
        ) as response:
            response.raise_for_status()
            
            for line in response.iter_lines():
                if line.startswith("data:"):
                    data_str = line[5:].strip()
                    if data_str:
                        try:
                            yield json.loads(data_str)
                        except json.JSONDecodeError:
                            continue
    except Exception as e:
        yield {"event": "error", "error": str(e)}


def reset_metrics():
    """Reset all metrics."""
    try:
        response = httpx.post(f"{API_URL}/metrics/reset", timeout=10)
        response.raise_for_status()
        return True
    except Exception:
        return False


def clear_cache():
    """Clear the cache."""
    try:
        response = httpx.delete(f"{API_URL}/cache", timeout=10)
        response.raise_for_status()
        return True
    except Exception:
        return False


def reset_trust_score():
    """Reset the trust score."""
    try:
        response = httpx.post(f"{API_URL}/shadow/reset-trust", timeout=10)
        response.raise_for_status()
        return True
    except Exception:
        return False


def create_session():
    """Create a new conversation session."""
    try:
        response = httpx.post(f"{API_URL}/session", timeout=10)
        response.raise_for_status()
        return response.json().get("session_id")
    except Exception:
        return None


def clear_session_history(session_id: str):
    """Clear session history."""
    try:
        response = httpx.delete(f"{API_URL}/session/{session_id}", timeout=10)
        response.raise_for_status()
        return True
    except Exception:
        return False


def submit_feedback(
    query: str,
    response: str,
    model_used: str,
    model_type: str,
    is_positive: bool,
    latency_ms: float = 0.0,
):
    """Submit user feedback to the API."""
    try:
        resp = httpx.post(
            f"{API_URL}/feedback",
            json={
                "query": query,
                "response": response,
                "model_used": model_used,
                "model_type": model_type,
                "is_positive": is_positive,
                "latency_ms": latency_ms,
            },
            timeout=10,
        )
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        return {"error": str(e)}


@st.cache_data(ttl=5)
def fetch_feedback_stats():
    """Fetch feedback statistics from the API."""
    try:
        response = httpx.get(f"{API_URL}/feedback/stats", timeout=10)
        response.raise_for_status()
        return response.json()
    except Exception:
        return None


# =============================================================================
# Dashboard Components
# =============================================================================

def render_header():
    """Render the dashboard header."""
    st.title("🧠 Hybrid Smart Layer Dashboard")
    st.markdown(
        "Cost-Optimized Hybrid Inference System with Probabilistic Routing"
    )
    st.divider()


def render_health_status(health: dict):
    """Render health status indicator."""
    status = health.get("status", "unknown")
    
    if status == "healthy":
        st.success("✅ System Healthy")
    elif status == "degraded":
        st.warning("⚠️ System Degraded")
    else:
        st.error("❌ System Unhealthy")


def render_key_metrics(metrics: dict):
    """Render key metrics as columns."""
    pipeline = metrics.get("pipeline", {})
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            label="Total Queries",
            value=pipeline.get("total_queries", 0),
        )
    
    with col2:
        hit_rate = pipeline.get("cache_hit_rate", 0) * 100
        st.metric(
            label="Cache Hit Rate",
            value=f"{hit_rate:.1f}%",
        )
    
    with col3:
        savings = pipeline.get("cost_savings_rate", 0) * 100
        st.metric(
            label="Cost Savings",
            value=f"{savings:.1f}%",
        )
    
    with col4:
        trust = metrics.get("drift_detector", {}).get("trust_score", {}).get("value", 1.0)
        st.metric(
            label="Trust Score",
            value=f"{trust:.2f}",
        )


def render_trust_score_gauge(metrics: dict):
    """Render trust score as a gauge chart."""
    trust_data = metrics.get("drift_detector", {}).get("trust_score", {})
    trust_value = trust_data.get("value", 1.0)
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=trust_value,
        domain={"x": [0, 1], "y": [0, 1]},
        title={"text": "Trust Score"},
        gauge={
            "axis": {"range": [0, 1]},
            "bar": {"color": "darkblue"},
            "steps": [
                {"range": [0, 0.5], "color": "red"},
                {"range": [0.5, 0.7], "color": "orange"},
                {"range": [0.7, 0.9], "color": "yellow"},
                {"range": [0.9, 1], "color": "green"},
            ],
            "threshold": {
                "line": {"color": "black", "width": 4},
                "thickness": 0.75,
                "value": trust_value,
            },
        },
    ))
    
    fig.update_layout(height=250, margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig, use_container_width=True)


def render_routing_distribution(metrics: dict):
    """Render routing distribution pie chart."""
    pipeline = metrics.get("pipeline", {})
    
    values = [
        pipeline.get("cache_hits", 0),
        pipeline.get("small_model_calls", 0),
        pipeline.get("large_model_calls", 0),
    ]
    labels = ["Cache", "Small Model", "Large Model"]
    colors = ["#2ecc71", "#3498db", "#9b59b6"]
    
    if sum(values) == 0:
        st.info("No queries processed yet")
        return
    
    fig = px.pie(
        values=values,
        names=labels,
        color_discrete_sequence=colors,
        title="Query Routing Distribution",
    )
    fig.update_traces(textposition="inside", textinfo="percent+label")
    fig.update_layout(height=300, margin=dict(l=20, r=20, t=40, b=20))
    
    st.plotly_chart(fig, use_container_width=True)


def render_performance_metrics(metrics: dict):
    """Render performance metrics."""
    pipeline = metrics.get("pipeline", {})
    llm = metrics.get("llm_client", {})
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Latency")
        avg_latency = pipeline.get("avg_latency_ms", 0)
        st.metric("Average Response Time", f"{avg_latency:.0f} ms")
        
        small_latency = llm.get("small_model", {}).get("avg_latency_ms", 0)
        large_latency = llm.get("large_model", {}).get("avg_latency_ms", 0)
        
        st.caption(f"Small Model: {small_latency:.0f} ms")
        st.caption(f"Large Model: {large_latency:.0f} ms")
    
    with col2:
        st.subheader("Cost")
        total_cost = pipeline.get("total_cost", 0)
        st.metric("Total Cost", f"${total_cost:.4f}")
        
        small_cost = llm.get("small_model", {}).get("total_cost", 0)
        large_cost = llm.get("large_model", {}).get("total_cost", 0)
        
        st.caption(f"Small Model: ${small_cost:.4f}")
        st.caption(f"Large Model: ${large_cost:.4f}")


def render_shadow_mode_stats(metrics: dict):
    """Render shadow mode statistics."""
    drift = metrics.get("drift_detector", {})
    trust = drift.get("trust_score", {})
    
    st.subheader("Shadow Mode Statistics")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Audits", trust.get("total_audits", 0))
    
    with col2:
        agreement_rate = trust.get("agreement_rate", 1.0) * 100
        st.metric("Agreement Rate", f"{agreement_rate:.1f}%")
    
    with col3:
        avg_similarity = drift.get("avg_similarity", 0)
        st.metric("Avg Similarity", f"{avg_similarity:.3f}")
    
    # Recent audits
    recent = drift.get("recent_audits", [])
    if recent:
        st.caption("Recent Audits:")
        for audit in recent[-5:]:
            agreement = "✅" if audit.get("is_agreement") else "❌"
            similarity = audit.get("similarity_score", 0)
            st.text(f"{agreement} Similarity: {similarity:.3f}")


def render_feedback_stats():
    """Render user feedback statistics."""
    stats = fetch_feedback_stats()
    
    if stats is None:
        st.info("No feedback data available")
        return
    
    st.subheader("📝 User Feedback")
    
    total = stats.get("total_feedback", 0)
    if total == 0:
        st.info("No feedback collected yet")
        return
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Feedback", total)
    
    with col2:
        positive_rate = stats.get("positive_rate", 0) * 100
        st.metric("Positive Rate", f"{positive_rate:.1f}%")
    
    with col3:
        today_total = stats.get("today", {}).get("total", 0)
        st.metric("Today's Feedback", today_total)
    
    # By model type breakdown
    by_model = stats.get("by_model_type", {})
    if by_model:
        st.caption("By Model Type:")
        for model_type, data in by_model.items():
            if data.get("total", 0) > 0:
                rate = data.get("positive_rate", 0) * 100
                st.text(f"  {model_type.capitalize()}: {data['positive']}/{data['total']} ({rate:.0f}% positive)")


def render_chat_interface():
    """Render the chat-based conversation interface with streaming support."""
    st.subheader("💬 Chat")
    
    # Initialize session state for chat
    if "chat_session_id" not in st.session_state:
        st.session_state.chat_session_id = create_session()
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "last_query" not in st.session_state:
        st.session_state.last_query = None
    if "last_response" not in st.session_state:
        st.session_state.last_response = None
    if "last_model_used" not in st.session_state:
        st.session_state.last_model_used = None
    if "last_model_type" not in st.session_state:
        st.session_state.last_model_type = None
    if "last_latency_ms" not in st.session_state:
        st.session_state.last_latency_ms = 0.0
    if "feedback_submitted" not in st.session_state:
        st.session_state.feedback_submitted = False
    
    # Controls row
    col1, col2, col3, col4 = st.columns([2, 1, 1, 1])
    
    with col1:
        force_model = st.selectbox(
            "Model",
            options=[None, "small", "large"],
            format_func=lambda x: "Auto (Router)" if x is None else x.capitalize(),
            key="chat_force_model",
        )
    
    with col2:
        skip_cache = st.checkbox("Skip Cache", value=False, key="chat_skip_cache")
    
    with col3:
        enable_streaming = st.checkbox("Stream", value=True, key="chat_streaming")
    
    with col4:
        if st.button("🗑️ New Chat", use_container_width=True):
            # Clear history and create new session
            st.session_state.chat_history = []
            st.session_state.chat_session_id = create_session()
            st.session_state.feedback_submitted = False
            st.session_state.last_response = None
            st.rerun()
    
    st.divider()
    
    # Display chat history
    chat_container = st.container()
    with chat_container:
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])
                if msg.get("metadata"):
                    meta = msg["metadata"]
                    st.caption(
                        f"Model: {meta.get('model_type', 'unknown')} | "
                        f"Latency: {meta.get('latency_ms', 0):.0f}ms | "
                        f"Cache: {'✓' if meta.get('cache_hit') else '✗'}"
                    )
    
    # Chat input
    if prompt := st.chat_input("Ask a question..."):
        # Reset feedback state for new query
        st.session_state.feedback_submitted = False
        
        # Add user message to history
        st.session_state.chat_history.append({
            "role": "user",
            "content": prompt,
        })
        
        # Display user message
        with st.chat_message("user"):
            st.write(prompt)
        
        # Get response
        session_id = st.session_state.chat_session_id
        
        if enable_streaming:
            # Streaming mode
            with st.chat_message("assistant"):
                response_placeholder = st.empty()
                full_response = ""
                model_type = "unknown"
                model_name = ""
                latency_ms = 0
                cache_hit = False
                
                for event in send_query_stream(prompt, force_model, skip_cache, session_id):
                    event_type = event.get("event", "")
                    
                    if event_type == "start":
                        model_name = event.get("model", "")
                        model_type = event.get("model_type", "unknown")
                        cache_hit = event.get("cache_hit", False)
                        
                    elif event_type == "token":
                        token = event.get("data", "")
                        full_response += token
                        response_placeholder.markdown(full_response + "▌")
                        
                    elif event_type == "done":
                        latency_ms = event.get("latency_ms", 0)
                        model_type = event.get("model_type", model_type)
                        response_placeholder.markdown(full_response)
                        st.caption(
                            f"Model: {model_type} | "
                            f"Latency: {latency_ms:.0f}ms | "
                            f"Cache: {'✓' if cache_hit else '✗'}"
                        )
                        
                    elif event_type == "error":
                        response_placeholder.error(f"Error: {event.get('error')}")
                        full_response = f"Error: {event.get('error')}"
                
                # Store for feedback
                st.session_state.last_query = prompt
                st.session_state.last_response = full_response
                st.session_state.last_model_used = model_name
                st.session_state.last_model_type = model_type
                st.session_state.last_latency_ms = latency_ms
                
                # Add to history
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": full_response,
                    "metadata": {
                        "model_type": model_type,
                        "latency_ms": latency_ms,
                        "cache_hit": cache_hit,
                    }
                })
        else:
            # Non-streaming mode
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    result = send_query(prompt, force_model, skip_cache, session_id)
                
                if "error" in result:
                    st.error(f"Error: {result['error']}")
                    response_text = f"Error: {result['error']}"
                else:
                    response_text = result.get("response", "")
                    st.write(response_text)
                    st.caption(
                        f"Model: {result.get('model_type', 'unknown')} | "
                        f"Latency: {result.get('latency_ms', 0):.0f}ms | "
                        f"Cache: {'✓' if result.get('cache_hit') else '✗'}"
                    )
                    
                    # Store for feedback
                    st.session_state.last_query = prompt
                    st.session_state.last_response = response_text
                    st.session_state.last_model_used = result.get("model_used", "")
                    st.session_state.last_model_type = result.get("model_type", "unknown")
                    st.session_state.last_latency_ms = result.get("latency_ms", 0)
                
                # Add to history
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": response_text,
                    "metadata": {
                        "model_type": result.get("model_type", "unknown"),
                        "latency_ms": result.get("latency_ms", 0),
                        "cache_hit": result.get("cache_hit", False),
                    }
                })
    
    # Feedback buttons (show if there's a last response and feedback not yet submitted)
    if st.session_state.last_response and not st.session_state.feedback_submitted:
        st.divider()
        st.markdown("**Was this response helpful?**")
        
        col1, col2, col3 = st.columns([1, 1, 4])
        
        with col1:
            if st.button("👍 Helpful", key="thumbs_up", use_container_width=True):
                result = submit_feedback(
                    query=st.session_state.last_query,
                    response=st.session_state.last_response,
                    model_used=st.session_state.last_model_used,
                    model_type=st.session_state.last_model_type,
                    is_positive=True,
                    latency_ms=st.session_state.last_latency_ms,
                )
                if "error" not in result:
                    st.session_state.feedback_submitted = True
                    st.success("Thanks for your feedback!")
                    st.cache_data.clear()
                else:
                    st.error(f"Failed to submit feedback: {result['error']}")
        
        with col2:
            if st.button("👎 Not Helpful", key="thumbs_down", use_container_width=True):
                result = submit_feedback(
                    query=st.session_state.last_query,
                    response=st.session_state.last_response,
                    model_used=st.session_state.last_model_used,
                    model_type=st.session_state.last_model_type,
                    is_positive=False,
                    latency_ms=st.session_state.last_latency_ms,
                )
                if "error" not in result:
                    st.session_state.feedback_submitted = True
                    st.warning("Thanks for your feedback! We'll use this to improve.")
                    st.cache_data.clear()
                else:
                    st.error(f"Failed to submit feedback: {result['error']}")
    
    elif st.session_state.feedback_submitted:
        st.info("✓ Feedback recorded")


def render_sidebar():
    """Render the sidebar."""
    with st.sidebar:
        st.header("⚙️ Controls")
        
        # Refresh
        if st.button("🔄 Refresh Data", use_container_width=True):
            st.cache_data.clear()
            st.rerun()
        
        st.divider()
        
        # Actions
        st.subheader("Actions")
        
        if st.button("Reset Metrics", use_container_width=True):
            if reset_metrics():
                st.success("Metrics reset!")
                st.cache_data.clear()
            else:
                st.error("Failed to reset metrics")
        
        if st.button("Clear Cache", use_container_width=True):
            if clear_cache():
                st.success("Cache cleared!")
                st.cache_data.clear()
            else:
                st.error("Failed to clear cache")
        
        if st.button("Reset Trust Score", use_container_width=True):
            if reset_trust_score():
                st.success("Trust score reset!")
                st.cache_data.clear()
            else:
                st.error("Failed to reset trust score")
        
        st.divider()
        
        # Info
        st.subheader("System Info")
        st.caption(f"API URL: {API_URL}")
        st.caption(f"Last Updated: {datetime.now().strftime('%H:%M:%S')}")
        
        # Auto-refresh option
        auto_refresh = st.checkbox("Auto-refresh (5s)", value=False)
        if auto_refresh:
            time.sleep(5)
            st.cache_data.clear()
            st.rerun()


# =============================================================================
# Main Application
# =============================================================================

def main():
    """Main application entry point."""
    render_header()
    render_sidebar()
    
    # Fetch data
    metrics = fetch_metrics()
    health = fetch_health()
    
    # Health status
    render_health_status(health)
    
    if metrics is None:
        st.warning("Unable to connect to API. Make sure the server is running.")
        st.code("uvicorn api.main:app --reload --port 8000")
        return
    
    # Key metrics
    st.subheader("📊 Key Metrics")
    render_key_metrics(metrics)
    
    st.divider()
    
    # Main dashboard
    col1, col2 = st.columns([1, 1])
    
    with col1:
        render_trust_score_gauge(metrics)
    
    with col2:
        render_routing_distribution(metrics)
    
    st.divider()
    
    # Performance, Shadow Mode, and Feedback
    col1, col2, col3 = st.columns([1, 1, 1])
    
    with col1:
        render_performance_metrics(metrics)
    
    with col2:
        render_shadow_mode_stats(metrics)
    
    with col3:
        render_feedback_stats()
    
    st.divider()
    
    # Chat interface
    render_chat_interface()


if __name__ == "__main__":
    main()
