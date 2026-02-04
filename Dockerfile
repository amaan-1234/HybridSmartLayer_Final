# =============================================================================
# Hybrid Smart Layer - Multi-stage Docker Build
# =============================================================================
# This Dockerfile builds both the FastAPI backend and Streamlit UI
# 
# Build: docker build -t hybrid-smart-layer .
# Run API: docker run -p 8001:8001 --env-file .env hybrid-smart-layer api
# Run UI: docker run -p 8501:8501 --env-file .env hybrid-smart-layer ui
# =============================================================================

FROM python:3.11-slim AS base

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user for security
RUN useradd --create-home --shell /bin/bash appuser

WORKDIR /app

# =============================================================================
# Dependencies Stage
# =============================================================================
FROM base AS dependencies

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# =============================================================================
# Application Stage
# =============================================================================
FROM dependencies AS application

# Copy application code
COPY config/ ./config/
COPY src/ ./src/
COPY api/ ./api/
COPY ui/ ./ui/
COPY data/ ./data/
COPY models/ ./models/

# Create necessary directories
RUN mkdir -p logs data/cache_db data/sessions

# Change ownership to non-root user
RUN chown -R appuser:appuser /app

USER appuser

# Expose ports
EXPOSE 8001 8501

# Default command (can be overridden)
CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8001"]
