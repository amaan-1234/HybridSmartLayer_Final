"""
Isotonic Regression Calibration Script.

This script fits an isotonic regression calibrator on the validation
predictions from the trained classifier to ensure well-calibrated
probability estimates.
"""

import json
import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import get_settings
from src.router.calibrated_router import CalibratorTrainer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def plot_calibration_curve(
    y_true: np.ndarray,
    y_prob_raw: np.ndarray,
    y_prob_calibrated: np.ndarray,
    save_path: Path,
) -> None:
    """
    Plot calibration curves (reliability diagrams).
    
    Args:
        y_true: True binary labels
        y_prob_raw: Raw probabilities from classifier
        y_prob_calibrated: Calibrated probabilities
        save_path: Path to save the plot
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Calibration curves
    ax1 = axes[0]
    
    # Perfect calibration line
    ax1.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    
    # Raw calibration curve
    prob_true_raw, prob_pred_raw = calibration_curve(
        y_true, y_prob_raw, n_bins=10, strategy="uniform"
    )
    ax1.plot(prob_pred_raw, prob_true_raw, "s-", label="Before calibration")
    
    # Calibrated curve
    prob_true_cal, prob_pred_cal = calibration_curve(
        y_true, y_prob_calibrated, n_bins=10, strategy="uniform"
    )
    ax1.plot(prob_pred_cal, prob_true_cal, "o-", label="After calibration")
    
    ax1.set_xlabel("Mean Predicted Probability")
    ax1.set_ylabel("Fraction of Positives")
    ax1.set_title("Calibration Curve (Reliability Diagram)")
    ax1.legend(loc="lower right")
    ax1.grid(True, alpha=0.3)
    
    # Histogram of predictions
    ax2 = axes[1]
    ax2.hist(y_prob_raw, bins=20, alpha=0.5, label="Before calibration", density=True)
    ax2.hist(y_prob_calibrated, bins=20, alpha=0.5, label="After calibration", density=True)
    ax2.set_xlabel("Predicted Probability")
    ax2.set_ylabel("Density")
    ax2.set_title("Distribution of Predictions")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    
    logger.info(f"Calibration plot saved to: {save_path}")


def compute_ece(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """
    Compute Expected Calibration Error (ECE).
    
    ECE measures the difference between predicted probabilities
    and actual outcomes across bins.
    
    Args:
        y_true: True binary labels
        y_prob: Predicted probabilities
        n_bins: Number of bins for calibration
        
    Returns:
        ECE value (lower is better)
    """
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    
    ece = 0.0
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (y_prob > bin_lower) & (y_prob <= bin_upper)
        prop_in_bin = np.mean(in_bin)
        
        if prop_in_bin > 0:
            avg_confidence = np.mean(y_prob[in_bin])
            avg_accuracy = np.mean(y_true[in_bin])
            ece += np.abs(avg_confidence - avg_accuracy) * prop_in_bin
    
    return float(ece)


def main():
    """Main calibration function."""
    settings = get_settings()
    
    # Paths
    model_path = settings.router_model_path
    val_predictions_path = model_path / "validation_predictions.parquet"
    calibrator_path = model_path / "isotonic_calibrator.pkl"
    plot_path = model_path / "calibration_curve.png"
    metrics_path = model_path / "calibration_metrics.json"
    
    logger.info("=" * 60)
    logger.info("Isotonic Regression Calibration")
    logger.info("=" * 60)
    
    # Check if validation predictions exist
    if not val_predictions_path.exists():
        logger.error(
            f"Validation predictions not found at {val_predictions_path}. "
            "Run train_classifier.py first."
        )
        return
    
    # Load validation predictions
    logger.info(f"Loading validation predictions from: {val_predictions_path}")
    df = pd.read_parquet(val_predictions_path)
    
    y_true = df["true_label"].values
    y_prob_raw = df["probability"].values
    
    logger.info(f"Loaded {len(y_true)} validation samples")
    logger.info(f"Class distribution: {np.mean(y_true):.2%} complex")
    
    # Compute metrics before calibration
    brier_before = brier_score_loss(y_true, y_prob_raw)
    ece_before = compute_ece(y_true, y_prob_raw)
    
    logger.info("\nBefore Calibration:")
    logger.info(f"  Brier Score: {brier_before:.4f}")
    logger.info(f"  ECE: {ece_before:.4f}")
    
    # Fit calibrator
    logger.info("\nFitting isotonic regression calibrator...")
    calibrator = CalibratorTrainer()
    calibrator.fit(y_prob_raw, y_true)
    
    # Transform probabilities
    y_prob_calibrated = calibrator.transform(y_prob_raw)
    
    # Compute metrics after calibration
    brier_after = brier_score_loss(y_true, y_prob_calibrated)
    ece_after = compute_ece(y_true, y_prob_calibrated)
    
    logger.info("\nAfter Calibration:")
    logger.info(f"  Brier Score: {brier_after:.4f}")
    logger.info(f"  ECE: {ece_after:.4f}")
    
    # Calculate improvement
    brier_improvement = (brier_before - brier_after) / brier_before * 100
    ece_improvement = (ece_before - ece_after) / ece_before * 100
    
    logger.info("\nImprovement:")
    logger.info(f"  Brier Score: {brier_improvement:+.2f}%")
    logger.info(f"  ECE: {ece_improvement:+.2f}%")
    
    # Save calibrator
    calibrator.save(calibrator_path)
    
    # Plot calibration curves
    logger.info("\nGenerating calibration plot...")
    plot_calibration_curve(
        y_true,
        y_prob_raw,
        y_prob_calibrated,
        plot_path,
    )
    
    # Save metrics
    metrics = {
        "before_calibration": {
            "brier_score": brier_before,
            "ece": ece_before,
        },
        "after_calibration": {
            "brier_score": brier_after,
            "ece": ece_after,
        },
        "improvement": {
            "brier_score_percent": brier_improvement,
            "ece_percent": ece_improvement,
        },
        "sample_count": len(y_true),
        "positive_rate": float(np.mean(y_true)),
    }
    
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    
    logger.info(f"\nMetrics saved to: {metrics_path}")
    
    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("CALIBRATION COMPLETE")
    logger.info("=" * 60)
    logger.info(f"Calibrator saved to: {calibrator_path}")
    logger.info(f"Calibration plot: {plot_path}")
    
    # Quality check
    if brier_after > 0.25:
        logger.warning(
            f"⚠️ Brier score ({brier_after:.4f}) is above 0.25. "
            "Consider collecting more training data or adjusting model."
        )
    else:
        logger.info(f"✓ Calibration quality is good (Brier: {brier_after:.4f})")
    
    return calibrator


if __name__ == "__main__":
    main()
