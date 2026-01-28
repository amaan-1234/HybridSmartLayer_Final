"""
Data Preparation Pipeline for Hybrid Smart Layer.

This script downloads and samples from two datasets:
1. databricks-dolly-15k (general/creative queries - "easy")
2. gsm8k (mathematical reasoning - "complex")

Then uses Llama 70B as a "teacher" to label query difficulty scores.
"""

import json
import logging
import os
import random
import sys
import time
from pathlib import Path
from typing import Optional

import pandas as pd
from datasets import load_dataset
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import get_settings
from src.inference.llm_client import LLMClient, ModelType

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


# Teacher prompt for difficulty labeling
DIFFICULTY_PROMPT = """Analyze the following query and rate its complexity on a scale from 0.0 to 1.0.

Scoring Guidelines:
- 0.0-0.2: Trivial factual questions, simple greetings, basic definitions
- 0.2-0.4: Standard questions requiring moderate knowledge retrieval
- 0.4-0.6: Questions requiring synthesis of multiple concepts
- 0.6-0.8: Complex reasoning, multi-step problems, nuanced analysis
- 0.8-1.0: Advanced mathematical reasoning, complex logic puzzles, expert-level tasks

Query: {query}

Output ONLY a single decimal number between 0.0 and 1.0. No explanation."""


def download_dolly_dataset(num_samples: int = 500, seed: int = 42) -> list[dict]:
    """
    Download and sample from databricks-dolly-15k dataset.
    
    Args:
        num_samples: Number of samples to extract
        seed: Random seed for reproducibility
        
    Returns:
        List of sampled queries with metadata
    """
    logger.info("Downloading databricks-dolly-15k dataset...")
    
    try:
        dataset = load_dataset("databricks/databricks-dolly-15k", split="train")
        logger.info(f"Loaded {len(dataset)} examples from Dolly dataset")
        
        # Sample random indices
        random.seed(seed)
        indices = random.sample(range(len(dataset)), min(num_samples, len(dataset)))
        
        samples = []
        for idx in indices:
            example = dataset[idx]
            # Combine instruction and context for full query
            query = example["instruction"]
            if example.get("context"):
                query = f"{query}\n\nContext: {example['context']}"
            
            samples.append({
                "query": query,
                "source": "dolly-15k",
                "category": example.get("category", "unknown"),
                "expected_complexity": "low",  # Dolly is generally simpler
                "original_response": example.get("response", ""),
            })
        
        logger.info(f"Sampled {len(samples)} examples from Dolly")
        return samples
        
    except Exception as e:
        logger.error(f"Error downloading Dolly dataset: {e}")
        raise


def download_gsm8k_dataset(num_samples: int = 500, seed: int = 42) -> list[dict]:
    """
    Download and sample from GSM8K dataset.
    
    Args:
        num_samples: Number of samples to extract
        seed: Random seed for reproducibility
        
    Returns:
        List of sampled queries with metadata
    """
    logger.info("Downloading GSM8K dataset...")
    
    try:
        dataset = load_dataset("openai/gsm8k", "main", split="train")
        logger.info(f"Loaded {len(dataset)} examples from GSM8K dataset")
        
        # Sample random indices
        random.seed(seed + 1)  # Different seed to avoid overlap patterns
        indices = random.sample(range(len(dataset)), min(num_samples, len(dataset)))
        
        samples = []
        for idx in indices:
            example = dataset[idx]
            
            samples.append({
                "query": example["question"],
                "source": "gsm8k",
                "category": "math",
                "expected_complexity": "high",  # GSM8K is mathematical reasoning
                "original_response": example.get("answer", ""),
            })
        
        logger.info(f"Sampled {len(samples)} examples from GSM8K")
        return samples
        
    except Exception as e:
        logger.error(f"Error downloading GSM8K dataset: {e}")
        raise


def parse_difficulty_score(response: str) -> Optional[float]:
    """
    Parse difficulty score from LLM response.
    
    Args:
        response: Raw LLM response text
        
    Returns:
        Parsed float score or None if parsing fails
    """
    try:
        # Clean the response
        cleaned = response.strip()
        
        # Try to extract a float
        score = float(cleaned)
        
        # Clamp to valid range
        return max(0.0, min(1.0, score))
        
    except ValueError:
        # Try to find a number in the response
        import re
        matches = re.findall(r"0?\.\d+|1\.0|0|1", cleaned)
        if matches:
            try:
                score = float(matches[0])
                return max(0.0, min(1.0, score))
            except ValueError:
                pass
        
        logger.warning(f"Could not parse difficulty score from: {response[:100]}")
        return None


def label_with_teacher(
    samples: list[dict],
    client: LLMClient,
    checkpoint_path: Path,
    checkpoint_interval: int = 25,
) -> list[dict]:
    """
    Label samples with difficulty scores using the large model as teacher.
    
    Args:
        samples: List of samples to label
        client: LLM client instance
        checkpoint_path: Path to save checkpoints
        checkpoint_interval: Save checkpoint every N samples
        
    Returns:
        List of samples with difficulty_score added
    """
    # Load existing checkpoint if available
    labeled_samples = []
    start_idx = 0
    
    if checkpoint_path.exists():
        logger.info(f"Loading checkpoint from {checkpoint_path}")
        with open(checkpoint_path, "r") as f:
            checkpoint_data = json.load(f)
            labeled_samples = checkpoint_data.get("samples", [])
            start_idx = len(labeled_samples)
            logger.info(f"Resuming from sample {start_idx}")
    
    # Process remaining samples
    for i, sample in enumerate(tqdm(samples[start_idx:], desc="Labeling samples")):
        idx = start_idx + i
        
        try:
            # Format the prompt
            prompt = DIFFICULTY_PROMPT.format(query=sample["query"][:2000])  # Truncate long queries
            
            # Get difficulty score from teacher
            result = client.generate_sync(
                prompt=prompt,
                model_type=ModelType.LARGE,
                temperature=0.1,  # Low temperature for consistent scoring
                max_tokens=10,
            )
            
            # Parse the score
            score = parse_difficulty_score(result.response)
            
            if score is None:
                # Retry once with explicit instruction
                result = client.generate_sync(
                    prompt=f"{prompt}\n\nRemember: Output ONLY a number like 0.45 or 0.8",
                    model_type=ModelType.LARGE,
                    temperature=0.0,
                    max_tokens=10,
                )
                score = parse_difficulty_score(result.response)
            
            # Use expected complexity as fallback
            if score is None:
                score = 0.3 if sample["expected_complexity"] == "low" else 0.7
                logger.warning(f"Using fallback score {score} for sample {idx}")
            
            sample["difficulty_score"] = score
            sample["teacher_response"] = result.response
            labeled_samples.append(sample)
            
            # Rate limiting - Groq has 30 RPM limit, so ~2.5s between requests
            time.sleep(2.5)
            
        except Exception as e:
            logger.error(f"Error labeling sample {idx}: {e}")
            # Use fallback score
            sample["difficulty_score"] = 0.3 if sample["expected_complexity"] == "low" else 0.7
            sample["teacher_response"] = f"ERROR: {str(e)}"
            labeled_samples.append(sample)
            # Wait longer after errors (likely rate limited)
            time.sleep(5.0)
        
        # Save checkpoint
        if (idx + 1) % checkpoint_interval == 0:
            save_checkpoint(checkpoint_path, labeled_samples)
            logger.info(f"Checkpoint saved at sample {idx + 1}")
    
    return labeled_samples


def save_checkpoint(path: Path, samples: list[dict]) -> None:
    """Save checkpoint to file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump({"samples": samples, "count": len(samples)}, f)


def analyze_labeled_data(df: pd.DataFrame) -> dict:
    """
    Analyze the labeled dataset for quality metrics.
    
    Args:
        df: DataFrame with labeled samples
        
    Returns:
        Dictionary of analysis metrics
    """
    analysis = {
        "total_samples": len(df),
        "sources": df["source"].value_counts().to_dict(),
        "score_distribution": {
            "mean": df["difficulty_score"].mean(),
            "std": df["difficulty_score"].std(),
            "min": df["difficulty_score"].min(),
            "max": df["difficulty_score"].max(),
            "median": df["difficulty_score"].median(),
        },
        "by_source": {},
    }
    
    # Analyze by source
    for source in df["source"].unique():
        source_df = df[df["source"] == source]
        analysis["by_source"][source] = {
            "count": len(source_df),
            "mean_score": source_df["difficulty_score"].mean(),
            "std_score": source_df["difficulty_score"].std(),
        }
    
    # Score buckets
    bins = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
    labels = ["trivial", "easy", "medium", "hard", "expert"]
    df["difficulty_bucket"] = pd.cut(df["difficulty_score"], bins=bins, labels=labels)
    analysis["difficulty_buckets"] = df["difficulty_bucket"].value_counts().to_dict()
    
    return analysis


def main():
    """Main entry point for data preparation."""
    settings = get_settings()
    
    # Ensure directories exist
    settings.ensure_directories()
    
    # Paths
    raw_dir = settings.data_dir / "raw"
    processed_dir = settings.data_dir / "processed"
    checkpoint_path = processed_dir / "labeling_checkpoint.json"
    output_path = processed_dir / "labeled_queries.parquet"
    
    num_samples = settings.training_samples_per_dataset
    
    logger.info("=" * 60)
    logger.info("Hybrid Smart Layer - Data Preparation Pipeline")
    logger.info("=" * 60)
    logger.info(f"Samples per dataset: {num_samples}")
    logger.info(f"Output path: {output_path}")
    
    # Step 1: Download datasets
    logger.info("\n[Step 1/4] Downloading datasets...")
    dolly_samples = download_dolly_dataset(num_samples)
    gsm8k_samples = download_gsm8k_dataset(num_samples)
    
    # Combine and shuffle
    all_samples = dolly_samples + gsm8k_samples
    random.seed(42)
    random.shuffle(all_samples)
    
    logger.info(f"Total samples: {len(all_samples)}")
    
    # Save raw samples
    raw_samples_path = raw_dir / "combined_samples.json"
    raw_dir.mkdir(parents=True, exist_ok=True)
    with open(raw_samples_path, "w") as f:
        json.dump(all_samples, f, indent=2)
    logger.info(f"Raw samples saved to {raw_samples_path}")
    
    # Step 2: Label with teacher model
    logger.info("\n[Step 2/4] Labeling samples with Llama 70B teacher...")
    
    if not settings.is_groq_configured:
        logger.error(
            "Groq API key not configured! "
            "Please set GROQ_API_KEY in your .env file."
        )
        logger.info("Creating dataset with heuristic labels instead...")
        
        # Use heuristic labeling as fallback
        for sample in all_samples:
            if sample["source"] == "gsm8k":
                # Math problems are complex
                sample["difficulty_score"] = random.uniform(0.6, 0.9)
            else:
                # Dolly queries are generally simpler
                sample["difficulty_score"] = random.uniform(0.1, 0.5)
            sample["teacher_response"] = "HEURISTIC"
        
        labeled_samples = all_samples
    else:
        client = LLMClient()
        labeled_samples = label_with_teacher(
            all_samples,
            client,
            checkpoint_path,
            checkpoint_interval=25,
        )
    
    # Step 3: Create DataFrame and save
    logger.info("\n[Step 3/4] Creating final dataset...")
    df = pd.DataFrame(labeled_samples)
    
    # Add binary label for classification
    threshold = 0.5
    df["is_complex"] = (df["difficulty_score"] >= threshold).astype(int)
    
    # Save to parquet
    df.to_parquet(output_path, index=False)
    logger.info(f"Dataset saved to {output_path}")
    
    # Also save as CSV for easy inspection
    csv_path = processed_dir / "labeled_queries.csv"
    df.to_csv(csv_path, index=False)
    logger.info(f"CSV copy saved to {csv_path}")
    
    # Step 4: Analyze and report
    logger.info("\n[Step 4/4] Analyzing labeled data...")
    analysis = analyze_labeled_data(df)
    
    # Save analysis
    analysis_path = processed_dir / "data_analysis.json"
    with open(analysis_path, "w") as f:
        json.dump(analysis, f, indent=2)
    
    # Print summary
    logger.info("\n" + "=" * 60)
    logger.info("DATA PREPARATION COMPLETE")
    logger.info("=" * 60)
    logger.info(f"Total samples: {analysis['total_samples']}")
    logger.info(f"Score distribution:")
    logger.info(f"  - Mean: {analysis['score_distribution']['mean']:.3f}")
    logger.info(f"  - Std:  {analysis['score_distribution']['std']:.3f}")
    logger.info(f"  - Range: [{analysis['score_distribution']['min']:.2f}, {analysis['score_distribution']['max']:.2f}]")
    logger.info("\nBy source:")
    for source, stats in analysis["by_source"].items():
        logger.info(f"  - {source}: {stats['count']} samples, mean={stats['mean_score']:.3f}")
    logger.info("\nDifficulty buckets:")
    for bucket, count in analysis["difficulty_buckets"].items():
        logger.info(f"  - {bucket}: {count}")
    logger.info(f"\nAnalysis saved to {analysis_path}")
    
    # Cleanup checkpoint
    if checkpoint_path.exists():
        os.remove(checkpoint_path)
        logger.info("Checkpoint file cleaned up")
    
    return df


if __name__ == "__main__":
    main()
