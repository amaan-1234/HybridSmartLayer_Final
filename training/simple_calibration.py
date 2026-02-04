"""
Simple Calibration Script.

Uses validation predictions from training to fit an isotonic regression
calibrator for the router probabilities.
"""

import logging
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import get_settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def calibrate_router():
    """Fit isotonic regression calibration on validation predictions."""
    settings = get_settings()
    
    # Load validation predictions from training
    val_preds_path = settings.router_model_path / "validation_predictions.parquet"
    
    if not val_preds_path.exists():
        logger.error(f"Validation predictions not found: {val_preds_path}")
        logger.info("Run training/train_classifier.py first")
        return None
    
    logger.info(f"Loading validation predictions from: {val_preds_path}")
    df = pd.read_parquet(val_preds_path)
    
    # Get predicted probabilities and true labels
    probs = df["probability"].values
    labels = df["true_label"].values
    
    logger.info(f"Loaded {len(probs)} validation samples")
    logger.info(f"Probability range: [{probs.min():.3f}, {probs.max():.3f}]")
    logger.info(f"Label distribution: {labels.sum()} complex, {len(labels) - labels.sum()} simple")
    
    # Fit isotonic regression
    # This maps raw probabilities to calibrated probabilities
    logger.info("Fitting isotonic regression calibrator...")
    
    calibrator = IsotonicRegression(out_of_bounds='clip')
    calibrator.fit(probs, labels)
    
    # Test calibration
    calibrated_probs = calibrator.predict(probs)
    
    logger.info("Calibration results:")
    logger.info(f"  Raw probs mean: {probs.mean():.3f}")
    logger.info(f"  Calibrated probs mean: {calibrated_probs.mean():.3f}")
    logger.info(f"  True labels mean: {labels.mean():.3f}")
    
    # Calculate calibration error
    # Perfect calibration: calibrated_probs.mean() ≈ labels.mean()
    calibration_error = abs(calibrated_probs.mean() - labels.mean())
    logger.info(f"  Calibration error: {calibration_error:.4f}")
    
    # Save calibrator
    calibrator_path = settings.router_model_path / "calibrator.pkl"
    with open(calibrator_path, "wb") as f:
        pickle.dump(calibrator, f)
    
    logger.info(f"Saved calibrator to: {calibrator_path}")
    
    return calibrator


if __name__ == "__main__":
    calibrate_router()
