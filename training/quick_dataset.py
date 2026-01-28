"""
Quick Dataset Generator using Heuristic Labeling.

This script creates a labeled dataset without needing API calls,
using heuristic scoring based on dataset source.
"""

import random
import sys
from pathlib import Path

import pandas as pd
from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import get_settings

def main():
    settings = get_settings()
    settings.ensure_directories()
    
    num_samples = 100  # Per dataset
    
    print("=" * 60)
    print("Quick Dataset Generator (Heuristic Labeling)")
    print("=" * 60)
    
    # Download Dolly dataset
    print("\nLoading Dolly-15k dataset...")
    dolly = load_dataset("databricks/databricks-dolly-15k", split="train")
    print(f"  Loaded {len(dolly)} examples")
    
    # Download GSM8K dataset  
    print("\nLoading GSM8K dataset...")
    gsm8k = load_dataset("openai/gsm8k", "main", split="train")
    print(f"  Loaded {len(gsm8k)} examples")
    
    # Sample from each
    random.seed(42)
    dolly_indices = random.sample(range(len(dolly)), num_samples)
    gsm8k_indices = random.sample(range(len(gsm8k)), num_samples)
    
    samples = []
    
    # Process Dolly samples (simple queries)
    print(f"\nProcessing {num_samples} Dolly samples...")
    for idx in dolly_indices:
        example = dolly[idx]
        query = example["instruction"]
        if example.get("context"):
            query = f"{query}\n\nContext: {example['context']}"
        
        # Heuristic: Dolly is mostly simple (0.1-0.4)
        difficulty = random.uniform(0.1, 0.4)
        
        samples.append({
            "query": query,
            "source": "dolly-15k",
            "category": example.get("category", "unknown"),
            "difficulty_score": difficulty,
            "is_complex": 0,
            "teacher_response": "HEURISTIC",
            "original_response": example.get("response", ""),
        })
    
    # Process GSM8K samples (complex math queries)
    print(f"Processing {num_samples} GSM8K samples...")
    for idx in gsm8k_indices:
        example = gsm8k[idx]
        
        # Heuristic: GSM8K is complex math (0.6-0.9)
        difficulty = random.uniform(0.6, 0.9)
        
        samples.append({
            "query": example["question"],
            "source": "gsm8k",
            "category": "math",
            "difficulty_score": difficulty,
            "is_complex": 1,
            "teacher_response": "HEURISTIC",
            "original_response": example.get("answer", ""),
        })
    
    # Shuffle
    random.shuffle(samples)
    
    # Create DataFrame
    df = pd.DataFrame(samples)
    
    # Save
    output_path = settings.data_dir / "processed" / "labeled_queries.parquet"
    df.to_parquet(output_path, index=False)
    print(f"\nSaved to: {output_path}")
    
    csv_path = settings.data_dir / "processed" / "labeled_queries.csv"
    df.to_csv(csv_path, index=False)
    print(f"CSV copy: {csv_path}")
    
    # Stats
    print("\n" + "=" * 60)
    print("DATASET SUMMARY")
    print("=" * 60)
    print(f"Total samples: {len(df)}")
    print(f"  - Dolly (simple): {len(df[df['source'] == 'dolly-15k'])}")
    print(f"  - GSM8K (complex): {len(df[df['source'] == 'gsm8k'])}")
    print(f"Mean difficulty: {df['difficulty_score'].mean():.3f}")
    print(f"Complex queries: {df['is_complex'].sum()} ({df['is_complex'].mean()*100:.1f}%)")
    
    return df

if __name__ == "__main__":
    main()
