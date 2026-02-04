"""
Feedback Export for Retraining.

Exports negative feedback as training examples for the router.
"""

import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import get_settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def export_feedback_for_training():
    """
    Export negative feedback from the feedback store as training data.
    
    Logic:
    - Query that got thumbs-down + was routed to small model → should be complex
    - Query that got thumbs-down + was routed to large model → check if it was simple
    """
    settings = get_settings()
    
    feedback_path = settings.data_dir / "feedback_store.json"
    output_path = settings.data_dir / "processed" / "feedback_training_data.parquet"
    
    if not feedback_path.exists():
        logger.info("No feedback data found. Creating empty export.")
        pd.DataFrame(columns=["query", "is_complex", "source"]).to_parquet(output_path)
        return
    
    logger.info(f"Loading feedback from: {feedback_path}")
    
    with open(feedback_path, "r") as f:
        feedback_data = json.load(f)
    
    training_samples = []
    
    for entry in feedback_data.get("entries", []):
        query = entry.get("query", "")
        is_positive = entry.get("is_positive", True)
        model_type = entry.get("model_type", "")
        
        if not is_positive:
            # Negative feedback
            if model_type == "small":
                # Small model gave bad answer → query was too complex
                training_samples.append({
                    "query": query,
                    "is_complex": 1,
                    "source": "negative_feedback_small",
                    "original_model": "small",
                    "feedback_date": entry.get("timestamp", ""),
                })
            elif model_type == "large":
                # Large model gave bad answer → might be a data quality issue
                # Don't flip the label, just log it
                logger.warning(f"Large model got negative feedback: {query[:50]}...")
    
    if training_samples:
        df = pd.DataFrame(training_samples)
        df.to_parquet(output_path, index=False)
        logger.info(f"Exported {len(df)} training samples to: {output_path}")
    else:
        logger.info("No negative feedback to export")
    
    return len(training_samples)


if __name__ == "__main__":
    export_feedback_for_training()
