"""
Local LLM Labeler using Ollama.

This script uses a locally running Ollama instance to label query complexity
without any API rate limits or costs. Great for generating large training datasets.

Prerequisites:
- Install Ollama: https://ollama.ai
- Pull a model: ollama pull llama3:8b

Features:
- No rate limits - as fast as your hardware allows
- No API costs
- Supports various Ollama models
- Checkpoint and resume capability
- Parallel processing support

Usage:
    # Start Ollama server first
    ollama serve
    
    # Run labeler
    python -m training.local_labeler
    
    # Use different model
    python -m training.local_labeler --model llama3:70b
"""

import argparse
import json
import logging
import time
from pathlib import Path
from typing import List, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

logger = logging.getLogger(__name__)

# Try to import ollama
try:
    import ollama
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False
    logger.warning("Ollama package not installed. Run: pip install ollama")


# Labeling prompt
COMPLEXITY_PROMPT = """Analyze the following query and determine its complexity for a language model.

Query: {query}

Classification criteria:
- SIMPLE (0): Basic questions, simple math, greetings, factual lookups, short answers expected
- COMPLEX (1): Multi-step reasoning, analysis, creative writing, detailed explanations, proofs

Consider:
- Does it require multiple reasoning steps?
- Does it need domain expertise?
- Is the expected answer long and detailed?
- Does it require synthesis or analysis?

Respond with ONLY a single digit: 0 for SIMPLE or 1 for COMPLEX.
Do not include any other text or explanation."""


def check_ollama_connection(model: str = "llama3:8b") -> bool:
    """Check if Ollama is running and model is available."""
    if not OLLAMA_AVAILABLE:
        return False
    
    try:
        # Try to list models
        models = ollama.list()
        model_names = [m["name"] for m in models.get("models", [])]
        
        # Check if requested model is available (handle version tags)
        base_model = model.split(":")[0]
        available = any(base_model in name for name in model_names)
        
        if not available:
            logger.warning(
                f"Model {model} not found. Available models: {model_names}. "
                f"Run: ollama pull {model}"
            )
        
        return True  # Ollama is running even if model not found
        
    except Exception as e:
        logger.error(f"Cannot connect to Ollama: {e}")
        logger.info("Make sure Ollama is running: ollama serve")
        return False


def label_single_query(query: str, model: str = "llama3:8b") -> Optional[int]:
    """
    Label a single query using Ollama.
    
    Args:
        query: The query to label
        model: Ollama model to use
        
    Returns:
        0 for simple, 1 for complex, None if failed
    """
    if not OLLAMA_AVAILABLE:
        return None
    
    try:
        response = ollama.generate(
            model=model,
            prompt=COMPLEXITY_PROMPT.format(query=query),
            options={
                "temperature": 0.0,  # Deterministic
                "num_predict": 5,  # Only need a single digit
            },
        )
        
        result = response.get("response", "").strip()
        
        # Parse the response
        if "0" in result:
            return 0
        elif "1" in result:
            return 1
        else:
            logger.warning(f"Unexpected response: {result}")
            return None
            
    except Exception as e:
        logger.error(f"Error labeling query: {e}")
        return None


def label_queries_parallel(
    queries: List[dict],
    model: str = "llama3:8b",
    num_workers: int = 4,
    checkpoint_path: Optional[Path] = None,
    checkpoint_interval: int = 50,
) -> List[dict]:
    """
    Label multiple queries in parallel using Ollama.
    
    Args:
        queries: List of query dicts with 'query' key
        model: Ollama model to use
        num_workers: Number of parallel workers
        checkpoint_path: Path to save checkpoints
        checkpoint_interval: Save checkpoint every N queries
        
    Returns:
        List of labeled query dicts with 'label' key added
    """
    # Load existing checkpoint if available
    labeled = []
    start_idx = 0
    
    if checkpoint_path and checkpoint_path.exists():
        with open(checkpoint_path, "r") as f:
            labeled = json.load(f)
        start_idx = len(labeled)
        logger.info(f"Resuming from checkpoint: {start_idx} queries already labeled")
    
    remaining = queries[start_idx:]
    
    if not remaining:
        logger.info("All queries already labeled")
        return labeled
    
    logger.info(f"Labeling {len(remaining)} queries with {num_workers} workers...")
    
    def label_with_index(idx_query):
        idx, query_dict = idx_query
        label = label_single_query(query_dict["query"], model)
        return idx, query_dict, label
    
    # Process in batches for checkpointing
    batch_size = checkpoint_interval
    
    for batch_start in range(0, len(remaining), batch_size):
        batch = remaining[batch_start:batch_start + batch_size]
        batch_with_idx = [(start_idx + batch_start + i, q) for i, q in enumerate(batch)]
        
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            futures = {
                executor.submit(label_with_index, item): item
                for item in batch_with_idx
            }
            
            for future in as_completed(futures):
                try:
                    idx, query_dict, label = future.result()
                    if label is not None:
                        query_dict["label"] = label
                        query_dict["source"] = "local_ollama"
                        labeled.append(query_dict)
                except Exception as e:
                    logger.error(f"Error processing query: {e}")
        
        # Save checkpoint
        if checkpoint_path:
            with open(checkpoint_path, "w") as f:
                json.dump(labeled, f, indent=2)
            logger.info(f"Checkpoint saved: {len(labeled)} queries labeled")
    
    return labeled


def label_dataset(
    input_path: Path,
    output_path: Path,
    model: str = "llama3:8b",
    num_workers: int = 4,
) -> dict:
    """
    Label an entire dataset using local Ollama.
    
    Args:
        input_path: Path to input JSON file with queries
        output_path: Path to save labeled dataset
        model: Ollama model to use
        num_workers: Number of parallel workers
        
    Returns:
        Dictionary with labeling statistics
    """
    # Check Ollama
    if not check_ollama_connection(model):
        raise RuntimeError("Cannot connect to Ollama")
    
    # Load queries
    with open(input_path, "r") as f:
        queries = json.load(f)
    
    logger.info(f"Loaded {len(queries)} queries from {input_path}")
    
    # Filter out already labeled queries
    unlabeled = [q for q in queries if "label" not in q]
    labeled_existing = [q for q in queries if "label" in q]
    
    logger.info(f"Found {len(unlabeled)} unlabeled queries")
    
    if not unlabeled:
        logger.info("All queries already labeled")
        return {"total": len(queries), "new_labeled": 0}
    
    # Checkpoint path
    checkpoint_path = output_path.with_suffix(".checkpoint.json")
    
    # Label queries
    start_time = time.time()
    new_labeled = label_queries_parallel(
        unlabeled,
        model=model,
        num_workers=num_workers,
        checkpoint_path=checkpoint_path,
    )
    elapsed = time.time() - start_time
    
    # Combine with existing
    all_labeled = labeled_existing + new_labeled
    
    # Save final output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(all_labeled, f, indent=2)
    
    # Clean up checkpoint
    if checkpoint_path.exists():
        checkpoint_path.unlink()
    
    # Calculate statistics
    simple_count = len([q for q in all_labeled if q.get("label") == 0])
    complex_count = len([q for q in all_labeled if q.get("label") == 1])
    
    stats = {
        "total_queries": len(all_labeled),
        "new_labeled": len(new_labeled),
        "simple_queries": simple_count,
        "complex_queries": complex_count,
        "elapsed_seconds": elapsed,
        "queries_per_second": len(new_labeled) / elapsed if elapsed > 0 else 0,
        "output_path": str(output_path),
    }
    
    logger.info(f"Labeling complete: {len(new_labeled)} new labels in {elapsed:.1f}s")
    
    return stats


def main():
    """Main entry point for local labeling."""
    parser = argparse.ArgumentParser(description="Label queries using local Ollama")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("./data/processed/combined_dataset.json"),
        help="Input JSON file with queries",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("./data/processed/locally_labeled.json"),
        help="Output path for labeled dataset",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="llama3:8b",
        help="Ollama model to use",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of parallel workers",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Only check Ollama connection",
    )
    
    args = parser.parse_args()
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    
    if not OLLAMA_AVAILABLE:
        logger.error("Ollama package not installed. Run: pip install ollama")
        return
    
    if args.check:
        if check_ollama_connection(args.model):
            print("Ollama is running and accessible")
        else:
            print("Cannot connect to Ollama")
        return
    
    # Run labeling
    try:
        stats = label_dataset(
            input_path=args.input,
            output_path=args.output,
            model=args.model,
            num_workers=args.workers,
        )
        
        print("\n" + "=" * 60)
        print("Local Labeling Complete")
        print("=" * 60)
        print(f"Total queries: {stats['total_queries']}")
        print(f"New labeled: {stats['new_labeled']}")
        print(f"Simple: {stats['simple_queries']}")
        print(f"Complex: {stats['complex_queries']}")
        print(f"Speed: {stats['queries_per_second']:.1f} queries/second")
        print(f"Output: {stats['output_path']}")
        
    except Exception as e:
        logger.error(f"Labeling failed: {e}")
        raise


if __name__ == "__main__":
    main()
