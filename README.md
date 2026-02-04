# Hybrid Smart Layer

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-green.svg)](https://fastapi.tiangolo.com)
[![Docker](https://img.shields.io/badge/Docker-Ready-blue.svg)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A **Cost-Optimized Hybrid Inference System** for LLMs that intelligently routes queries between fast (8B) and smart (70B) models using a trained ML classifier, reducing API costs by 40-60% while maintaining response quality.

## Key Features

- **Semantic Caching** - Zero-latency retrieval for recurring queries using ChromaDB
- **Calibrated Router** - DistilBERT classifier with isotonic calibration for accurate complexity prediction
- **Shadow Mode** - Asynchronous drift detection comparing small vs large model responses
- **Conversation Memory** - Multi-turn session management with SQLite persistence
- **Real-time Streaming** - SSE-based token streaming for responsive UX
- **Cost Tracking** - Estimated token costs and savings metrics

## Architecture

```mermaid
flowchart TB
    subgraph Input
        A[User Query]
    end
    
    subgraph "Layer 1: Semantic Cache"
        B{Cache Hit?<br/>≥0.90 similarity}
        C[(ChromaDB<br/>+ MiniLM)]
    end
    
    subgraph "Layer 2: Router"
        D[DistilBERT<br/>Classifier]
        E{Complexity<br/>Score}
    end
    
    subgraph "Layer 3: Inference"
        F[Llama 8B<br/>Fast Model]
        G[Llama 70B<br/>Smart Model]
    end
    
    subgraph "Layer 4: Shadow Mode"
        H[Cross-Encoder<br/>Comparison]
        I[Trust Score<br/>Adjustment]
    end
    
    A --> B
    B -->|Yes| J[Return Cached]
    B -->|No| D
    D --> E
    E -->|Simple| F
    E -->|Complex| G
    F -->|10% Sample| H
    H --> I
    I -.->|Adjust Threshold| E
    F --> K[Response]
    G --> K
```

## Quick Start

### Option 1: Docker (Recommended)

```bash
# Clone and configure
git clone https://github.com/yourusername/HybridSmartLayer.git
cd HybridSmartLayer
cp .env.example .env
# Edit .env with your GROQ_API_KEY

# Start services
docker-compose up --build -d

# Access
# API: http://localhost:8001
# UI:  http://localhost:8501
```

### Option 2: Local Development

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Configure
cp .env.example .env
# Edit .env with your GROQ_API_KEY

# Start API
python -m uvicorn api.main:app --port 8001

# Start UI (separate terminal)
python -m streamlit run ui/app.py --server.port 8501
```

## Benchmark Results

*Tested with 20 queries across simple, medium, and complex categories*

| Metric | Hybrid System | Baseline (Large-Only) | Improvement |
|--------|---------------|----------------------|-------------|
| Avg Latency | 1036ms | 1168ms | **+11.3%** |
| P95 Latency | 2211ms | 2242ms | - |
| Est. Cost | $0.0022 | $0.0050 | **+54.8%** |
| Small Model Usage | 75% | 0% | - |

Run your own benchmark:
```bash
python -m benchmark.cost_benchmark --queries 50
```

## API Reference

### Query Endpoint

```bash
POST /query
Content-Type: application/json

{
    "query": "What is the capital of France?",
    "session_id": "optional-session-uuid",
    "force_model": null,
    "skip_cache": false
}
```

Response:
```json
{
    "response": "The capital of France is Paris.",
    "model_used": "llama-3.1-8b-instant",
    "model_type": "small",
    "cache_hit": false,
    "complexity_score": 0.15,
    "latency_ms": 145
}
```

### Session Management

```bash
POST /session              # Create new session
GET /session/{id}          # Get session history
GET /sessions              # List all sessions
DELETE /session/{id}       # Clear session messages
```

### Streaming

```bash
POST /query/stream         # SSE streaming response
```

## Project Structure

```
HybridSmartLayer/
├── api/                    # FastAPI application
│   └── main.py            
├── src/
│   ├── cache/             # Semantic cache (ChromaDB)
│   ├── router/            # Calibrated classifier
│   ├── inference/         # LLM client (Groq)
│   ├── shadow/            # Drift detection
│   ├── session/           # Conversation memory
│   └── pipeline/          # Orchestration layer
├── ui/                    # Streamlit dashboard
├── training/              # Router training scripts
├── benchmark/             # Cost/latency benchmarks
├── data/                  # Cache DB, sessions, logs
├── models/                # Saved model artifacts
├── Dockerfile             # Container build
├── docker-compose.yml     # Multi-service deployment
├── verify_system.py       # Main system verification script
└── requirements.txt
```

## Models Used

| Component | Model | Purpose |
|-----------|-------|---------|
| Fast Inference | `llama-3.1-8b-instant` | Simple queries via Groq |
| Smart Inference | `llama-3.3-70b-versatile` | Complex reasoning via Groq |
| Embeddings | `all-MiniLM-L6-v2` | Semantic cache similarity |
| Router | `distilbert-base-uncased` | Query complexity classification |
| Shadow Judge | `cross-encoder/stsb-distilroberta-base` | Response comparison |

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `GROQ_API_KEY` | Required | Groq API key |
| `CACHE_SIMILARITY_THRESHOLD` | 0.90 | Minimum similarity for cache hit |
| `ROUTER_COMPLEXITY_THRESHOLD` | 0.60 | Score threshold for large model |
| `SHADOW_SAMPLE_RATE` | 0.10 | Fraction of queries to audit |
| `MAX_CONTEXT_TOKENS` | 4000 | Max conversation history tokens |

## Development

### Running Tests

```bash
# Unit tests
pytest tests/

# Comprehensive system verification
python verify_system.py

# Benchmark
python -m benchmark.cost_benchmark
```

### Training the Router

```bash
python -m training.prepare_dataset
python -m training.train_classifier
python -m training.calibrate
```

