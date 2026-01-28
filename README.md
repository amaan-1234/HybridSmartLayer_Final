# Cost-Optimized Hybrid Inference System

A Self-Correcting Hybrid Inference Architecture for LLMs that optimizes for both cost and reliability through probabilistic routing and real-time drift detection.

## Overview

This system addresses a fundamental inefficiency in LLM deployment: state-of-the-art models are overkill for simple queries, while small models lack reliability for complex reasoning tasks. Our solution combines:

- **Semantic Caching**: Zero-latency retrieval for recurrent queries using ChromaDB
- **Calibrated Probabilistic Routing**: DistilBERT-based classifier with Isotonic Regression for true uncertainty estimation
- **Shadow Mode Verification**: Asynchronous drift detection using Cross-Encoders that silently audits performance in real-time

**Goal**: Reduce computational cost by 40-60% while maintaining 95%+ response reliability compared to a "Large Model Only" baseline.

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                           User Query                                     │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                    Layer 1: Semantic Cache (ChromaDB)                    │
│                     ┌─────────────────────────┐                          │
│                     │   Cache Hit? (≥0.90)    │                          │
│                     └─────────────────────────┘                          │
│                            │ No        │ Yes → Return Cached Response    │
└────────────────────────────┼───────────┴────────────────────────────────┘
                             ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                 Layer 2: Calibrated Router (DistilBERT)                  │
│          ┌──────────────────────────────────────────────┐               │
│          │  Complexity Score (0.0 = Simple, 1.0 = Complex)│              │
│          │  + Isotonic Calibration for true uncertainty   │              │
│          └──────────────────────────────────────────────┘               │
│                    │                          │                          │
│         Score < Threshold          Score ≥ Threshold                     │
│              (Simple)                   (Complex)                        │
└────────────────┼───────────────────────────┼────────────────────────────┘
                 ▼                           ▼
┌────────────────────────────┐  ┌────────────────────────────────────────┐
│   Llama 8B (Fast Model)    │  │      Llama 70B (Smart Model)           │
│   via Groq LPU             │  │      via Groq LPU                      │
└────────────────────────────┘  └────────────────────────────────────────┘
                 │
                 ▼ (10% sample)
┌─────────────────────────────────────────────────────────────────────────┐
│                  Layer 4: Shadow Mode (Async Audit)                      │
│     ┌─────────────────────────────────────────────────────────┐         │
│     │  Cross-Encoder compares 8B vs 70B responses             │         │
│     │  Updates Trust Score → Adjusts routing threshold        │         │
│     └─────────────────────────────────────────────────────────┘         │
└─────────────────────────────────────────────────────────────────────────┘
```

## Quick Start

### Prerequisites

- Python 3.9+
- NVIDIA GPU (for DistilBERT training)
- Groq API Key ([Get one free](https://console.groq.com))

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/HybridSmartLayer.git
cd HybridSmartLayer

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -e .

# Or using requirements.txt
pip install -r requirements.txt
```

### Configuration

1. Copy the example environment file:
```bash
cp .env.example .env
```

2. Edit `.env` with your API keys:
```env
GROQ_API_KEY=your_groq_api_key_here
```

### Running the System

#### 1. Prepare Training Data
```bash
python -m training.prepare_dataset
```

#### 2. Train the Router
```bash
python -m training.train_classifier
python -m training.calibrate
```

#### 3. Start the API Server
```bash
uvicorn api.main:app --reload --port 8000
```

#### 4. Launch the Dashboard
```bash
streamlit run ui/app.py
```

## Project Structure

```
HybridSmartLayer/
├── config/
│   └── settings.py          # Pydantic settings management
├── src/
│   ├── cache/
│   │   └── semantic_cache.py # ChromaDB + MiniLM embeddings
│   ├── router/
│   │   ├── classifier.py     # DistilBERT fine-tuning
│   │   └── calibrated_router.py
│   ├── inference/
│   │   └── llm_client.py     # Async Groq client
│   ├── shadow/
│   │   └── drift_detector.py # Cross-encoder auditing
│   └── pipeline/
│       └── hybrid_pipeline.py
├── training/
│   ├── prepare_dataset.py    # Label queries with 70B
│   ├── train_classifier.py   # DistilBERT training
│   └── calibrate.py          # Isotonic calibration
├── api/
│   └── main.py               # FastAPI application
├── ui/
│   └── app.py                # Streamlit dashboard
├── data/
│   ├── raw/                  # Downloaded datasets
│   ├── processed/            # Labeled training data
│   └── cache_db/             # ChromaDB persistence
├── models/                   # Saved model artifacts
└── evaluation/
    └── benchmark.py          # Metrics and visualization
```

## API Reference

### Query Endpoint

```bash
POST /query
Content-Type: application/json

{
    "query": "What is the capital of France?",
    "force_model": null  # Optional: "small" or "large" to bypass router
}
```

Response:
```json
{
    "response": "The capital of France is Paris.",
    "model_used": "llama-3.1-8b-instant",
    "cache_hit": false,
    "complexity_score": 0.15,
    "latency_ms": 145,
    "estimated_cost": 0.00012
}
```

### Metrics Endpoint

```bash
GET /metrics
```

Returns system statistics including cache hit rate, routing distribution, trust score, and cost savings.

## Models Used

| Component | Model | Purpose |
|-----------|-------|---------|
| Fast Inference | `llama-3.1-8b-instant` | Simple queries via Groq |
| Smart Inference | `llama-3.3-70b-versatile` | Complex reasoning via Groq |
| Embeddings | `all-MiniLM-L6-v2` | Semantic cache similarity |
| Router | `distilbert-base-uncased` | Query complexity classification |
| Shadow Judge | `cross-encoder/stsb-distilroberta-base` | Response comparison |

## Training Datasets

- **Databricks Dolly 15k**: General instruction following (simulates "easy" queries)
- **GSM8K**: Grade school math problems (simulates "complex" queries)

## Configuration Options

| Environment Variable | Default | Description |
|---------------------|---------|-------------|
| `GROQ_API_KEY` | Required | Groq API authentication |
| `CACHE_SIMILARITY_THRESHOLD` | 0.90 | Minimum similarity for cache hit |
| `ROUTER_COMPLEXITY_THRESHOLD` | 0.60 | Score above which routes to large model |
| `SHADOW_SAMPLE_RATE` | 0.10 | Fraction of queries to audit |
| `TRUST_SCORE_DECAY` | 0.05 | Penalty per shadow mismatch |
| `TRUST_SCORE_RECOVERY` | 0.01 | Recovery per successful audit |

## Evaluation Metrics

- **Cost Savings**: Percentage reduction vs large-model-only baseline
- **Accuracy**: Agreement rate with large model responses
- **Brier Score**: Calibration quality of router predictions
- **Shadow Catch Rate**: Percentage of failures detected by shadow mode

## License

MIT License - see LICENSE file for details.

## Acknowledgments

- Groq for LPU inference infrastructure
- HuggingFace for model hosting and datasets
- Databricks for the Dolly dataset
- OpenAI for GSM8K dataset
