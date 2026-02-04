"""
GSM8K Evaluation Set with Ground-Truth Answers.

Download and prepare GSM8K test set for exact-match evaluation.
This provides a way to measure actual correctness, not just model agreement.
"""

import json
import logging
import re
import sys
from pathlib import Path
from typing import Optional

import pandas as pd
from datasets import load_dataset
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import get_settings

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def extract_gsm8k_answer(answer_text: str) -> Optional[str]:
    """
    Extract numerical answer from GSM8K answer format.
    
    GSM8K answers end with "#### NUMBER"
    
    Args:
        answer_text: Full answer text from GSM8K
        
    Returns:
        Extracted numerical answer or None
    """
    match = re.search(r"####\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)", answer_text)
    if match:
        return match.group(1).replace(",", "")
    return None


def download_gsm8k_test_set() -> pd.DataFrame:
    """
    Download GSM8K test set with ground-truth answers.
    
    Returns:
        DataFrame with questions and ground-truth answers
    """
    logger.info("Downloading GSM8K test set...")
    
    # Load test split
    dataset = load_dataset("openai/gsm8k", "main", split="test")
    logger.info(f"Loaded {len(dataset)} test examples")
    
    # Process into evaluation format
    examples = []
    for i, example in enumerate(tqdm(dataset, desc="Processing GSM8K")):
        answer = extract_gsm8k_answer(example["answer"])
        
        if answer is not None:
            examples.append({
                "id": f"gsm8k_test_{i}",
                "question": example["question"],
                "full_answer": example["answer"],
                "ground_truth": answer,
                "difficulty": "complex",  # All GSM8K is complex
            })
        else:
            logger.warning(f"Could not extract answer from example {i}")
    
    df = pd.DataFrame(examples)
    logger.info(f"Processed {len(df)} examples with extractable answers")
    
    return df


def create_evaluation_set(
    num_samples: Optional[int] = None,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Create a balanced evaluation set.
    
    Args:
        num_samples: Number of samples to use (None = all)
        seed: Random seed for sampling
        
    Returns:
        DataFrame with evaluation questions
    """
    # Download GSM8K test set
    gsm8k_df = download_gsm8k_test_set()
    
    # Sample if requested
    if num_samples is not None and num_samples < len(gsm8k_df):
        gsm8k_df = gsm8k_df.sample(n=num_samples, random_state=seed)
    
    return gsm8k_df


def evaluate_response(
    response: str,
    ground_truth: str,
) -> dict:
    """
    Evaluate a model response against ground truth.
    
    Args:
        response: Model's response
        ground_truth: Expected answer
        
    Returns:
        Dictionary with evaluation results
    """
    # Try to extract answer from response
    extracted = None
    
    # Pattern 1: "#### N"
    match = re.search(r"####\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)", response)
    if match:
        extracted = match.group(1).replace(",", "")
    
    # Pattern 2: "The answer is N"
    if not extracted:
        match = re.search(r"answer\s+is\s+\*?\*?(-?\d+(?:,\d{3})*(?:\.\d+)?)", response, re.IGNORECASE)
        if match:
            extracted = match.group(1).replace(",", "")
    
    # Pattern 3: "= N" at end
    if not extracted:
        match = re.search(r"=\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)\s*(?:\.|$)", response)
        if match:
            extracted = match.group(1).replace(",", "")
    
    # Pattern 4: Last number in response
    if not extracted:
        numbers = re.findall(r"(-?\d+(?:,\d{3})*(?:\.\d+)?)", response)
        if numbers:
            extracted = numbers[-1].replace(",", "")
    
    # Compare
    is_correct = False
    if extracted is not None:
        try:
            pred_num = float(extracted)
            true_num = float(ground_truth)
            is_correct = abs(pred_num - true_num) < 1e-6
        except ValueError:
            is_correct = extracted == ground_truth
    
    return {
        "extracted_answer": extracted,
        "ground_truth": ground_truth,
        "is_correct": is_correct,
        "extraction_method": "found" if extracted else "not_found",
    }


def main():
    """Download and prepare GSM8K evaluation set."""
    settings = get_settings()
    
    # Paths
    test_data_dir = settings.data_dir / "test_data"
    test_data_dir.mkdir(parents=True, exist_ok=True)
    
    output_path = test_data_dir / "gsm8k_test.json"
    parquet_path = test_data_dir / "gsm8k_test.parquet"
    
    logger.info("=" * 60)
    logger.info("GSM8K Evaluation Set Preparation")
    logger.info("=" * 60)
    
    # Create evaluation set
    df = create_evaluation_set(num_samples=500)  # Use 500 for evaluation
    
    # Save as JSON
    df.to_json(output_path, orient="records", indent=2)
    logger.info(f"Saved JSON to: {output_path}")
    
    # Save as Parquet
    df.to_parquet(parquet_path, index=False)
    logger.info(f"Saved Parquet to: {parquet_path}")
    
    # Print summary
    logger.info("\n" + "=" * 60)
    logger.info("SUMMARY")
    logger.info("=" * 60)
    logger.info(f"Total examples: {len(df)}")
    logger.info(f"Sample question: {df.iloc[0]['question'][:100]}...")
    logger.info(f"Sample answer: {df.iloc[0]['ground_truth']}")
    
    return df


if __name__ == "__main__":
    main()
