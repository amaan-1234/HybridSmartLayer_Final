"""
Formal Evaluation Suite for Hybrid Smart Layer.

This module provides rigorous evaluation with proper metrics:
- Brier score calculation with confidence intervals
- Expected Calibration Error (ECE)
- Reliability diagrams (calibration curves)
- Precision/Recall by difficulty bucket
- GSM8K exact-match evaluation

Run with: python -m evaluation.formal_evaluation
"""

import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import get_settings

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


@dataclass
class EvaluationMetrics:
    """Container for evaluation metrics."""
    brier_score: float
    brier_ci_low: float
    brier_ci_high: float
    ece: float
    accuracy: float
    precision_simple: float
    recall_simple: float
    precision_complex: float
    recall_complex: float
    sample_count: int
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "brier_score": self.brier_score,
            "brier_ci": [self.brier_ci_low, self.brier_ci_high],
            "ece": self.ece,
            "accuracy": self.accuracy,
            "precision": {
                "simple": self.precision_simple,
                "complex": self.precision_complex,
            },
            "recall": {
                "simple": self.recall_simple,
                "complex": self.recall_complex,
            },
            "sample_count": self.sample_count,
        }
    
    def __str__(self) -> str:
        return f"""
Evaluation Metrics ({self.sample_count} samples)
================================================
Brier Score: {self.brier_score:.4f} [{self.brier_ci_low:.4f}, {self.brier_ci_high:.4f}]
ECE:         {self.ece:.4f}
Accuracy:    {self.accuracy:.2%}

By Class:
  Simple Queries:  Precision={self.precision_simple:.2%}, Recall={self.recall_simple:.2%}
  Complex Queries: Precision={self.precision_complex:.2%}, Recall={self.recall_complex:.2%}
"""


class FormalEvaluator:
    """
    Formal evaluation suite for the hybrid inference system.
    
    Provides rigorous metrics including:
    - Calibration quality (Brier score, ECE)
    - Reliability diagrams
    - Per-class precision/recall
    - Confusion matrices
    """
    
    def __init__(
        self,
        output_dir: Optional[Path] = None,
    ):
        """
        Initialize the evaluator.
        
        Args:
            output_dir: Directory for output files (default: evaluation/)
        """
        self.settings = get_settings()
        self.output_dir = output_dir or Path("evaluation/results")
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def compute_brier_score(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        n_bootstrap: int = 1000,
        confidence: float = 0.95,
    ) -> tuple[float, float, float]:
        """
        Compute Brier score with bootstrap confidence interval.
        
        The Brier score measures the accuracy of probabilistic predictions.
        Range: [0, 1], lower is better. 0.25 = random guessing for binary.
        
        Args:
            y_true: True binary labels
            y_prob: Predicted probabilities
            n_bootstrap: Number of bootstrap samples
            confidence: Confidence level for interval
            
        Returns:
            Tuple of (brier_score, ci_low, ci_high)
        """
        # Main Brier score
        brier = brier_score_loss(y_true, y_prob)
        
        # Bootstrap confidence interval
        n = len(y_true)
        bootstrap_scores = []
        
        rng = np.random.default_rng(42)
        for _ in range(n_bootstrap):
            indices = rng.choice(n, size=n, replace=True)
            boot_true = y_true[indices]
            boot_prob = y_prob[indices]
            bootstrap_scores.append(brier_score_loss(boot_true, boot_prob))
        
        alpha = 1 - confidence
        ci_low = np.percentile(bootstrap_scores, 100 * alpha / 2)
        ci_high = np.percentile(bootstrap_scores, 100 * (1 - alpha / 2))
        
        return brier, ci_low, ci_high
    
    def compute_ece(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        n_bins: int = 10,
    ) -> float:
        """
        Compute Expected Calibration Error (ECE).
        
        ECE measures the difference between predicted probabilities
        and actual outcomes across bins. Lower is better.
        
        Args:
            y_true: True binary labels
            y_prob: Predicted probabilities
            n_bins: Number of bins for calibration
            
        Returns:
            ECE value (0.0 = perfect calibration)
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
    
    def plot_reliability_diagram(
        self,
        y_true: np.ndarray,
        y_prob_raw: np.ndarray,
        y_prob_calibrated: Optional[np.ndarray] = None,
        title: str = "Reliability Diagram",
        save_path: Optional[Path] = None,
    ) -> None:
        """
        Generate reliability diagram (calibration curve).
        
        A well-calibrated model should have points close to the diagonal.
        
        Args:
            y_true: True binary labels
            y_prob_raw: Raw probabilities from classifier
            y_prob_calibrated: Calibrated probabilities (optional)
            title: Plot title
            save_path: Path to save the figure
        """
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Reliability diagram
        ax1 = axes[0]
        
        # Perfect calibration line
        ax1.plot([0, 1], [0, 1], "k--", label="Perfect calibration", linewidth=2)
        
        # Raw calibration curve
        prob_true_raw, prob_pred_raw = calibration_curve(
            y_true, y_prob_raw, n_bins=10, strategy="uniform"
        )
        ax1.plot(
            prob_pred_raw, prob_true_raw, "s-",
            label=f"Before calibration (ECE={self.compute_ece(y_true, y_prob_raw):.3f})",
            color="coral", markersize=8, linewidth=2
        )
        
        # Calibrated curve (if provided)
        if y_prob_calibrated is not None:
            prob_true_cal, prob_pred_cal = calibration_curve(
                y_true, y_prob_calibrated, n_bins=10, strategy="uniform"
            )
            ax1.plot(
                prob_pred_cal, prob_true_cal, "o-",
                label=f"After calibration (ECE={self.compute_ece(y_true, y_prob_calibrated):.3f})",
                color="steelblue", markersize=8, linewidth=2
            )
        
        ax1.set_xlabel("Mean Predicted Probability", fontsize=12)
        ax1.set_ylabel("Fraction of Positives", fontsize=12)
        ax1.set_title("Calibration Curve (Reliability Diagram)", fontsize=14)
        ax1.legend(loc="lower right", fontsize=10)
        ax1.grid(True, alpha=0.3)
        ax1.set_xlim([0, 1])
        ax1.set_ylim([0, 1])
        
        # Histogram of predictions
        ax2 = axes[1]
        ax2.hist(
            y_prob_raw, bins=20, alpha=0.6,
            label="Raw predictions", density=True, color="coral"
        )
        if y_prob_calibrated is not None:
            ax2.hist(
                y_prob_calibrated, bins=20, alpha=0.6,
                label="Calibrated predictions", density=True, color="steelblue"
            )
        ax2.set_xlabel("Predicted Probability", fontsize=12)
        ax2.set_ylabel("Density", fontsize=12)
        ax2.set_title("Distribution of Predictions", fontsize=14)
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3)
        
        plt.suptitle(title, fontsize=16, fontweight="bold")
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            logger.info(f"Reliability diagram saved to: {save_path}")
        
        plt.close()
    
    def plot_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        labels: list[str] = ["Simple", "Complex"],
        save_path: Optional[Path] = None,
    ) -> None:
        """
        Plot confusion matrix.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            labels: Class labels
            save_path: Path to save figure
        """
        cm = confusion_matrix(y_true, y_pred)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
        ax.figure.colorbar(im, ax=ax)
        
        ax.set(
            xticks=np.arange(len(labels)),
            yticks=np.arange(len(labels)),
            xticklabels=labels,
            yticklabels=labels,
            ylabel="True Label",
            xlabel="Predicted Label",
            title="Confusion Matrix",
        )
        
        # Add text annotations
        thresh = cm.max() / 2.0
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(
                    j, i, format(cm[i, j], "d"),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=14,
                )
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            logger.info(f"Confusion matrix saved to: {save_path}")
        
        plt.close()
    
    def evaluate_routing(
        self,
        true_labels: np.ndarray,
        predicted_probs: np.ndarray,
        threshold: float = 0.5,
        calibrated_probs: Optional[np.ndarray] = None,
    ) -> EvaluationMetrics:
        """
        Evaluate router performance comprehensively.
        
        Args:
            true_labels: Ground truth labels (0=simple, 1=complex)
            predicted_probs: Predicted probabilities
            threshold: Decision threshold
            calibrated_probs: Calibrated probabilities (uses these if provided)
            
        Returns:
            EvaluationMetrics with all metrics
        """
        probs = calibrated_probs if calibrated_probs is not None else predicted_probs
        predictions = (probs >= threshold).astype(int)
        
        # Brier score with CI
        brier, brier_ci_low, brier_ci_high = self.compute_brier_score(
            true_labels, probs
        )
        
        # ECE
        ece = self.compute_ece(true_labels, probs)
        
        # Accuracy
        accuracy = accuracy_score(true_labels, predictions)
        
        # Per-class precision/recall
        precision, recall, _, _ = precision_recall_fscore_support(
            true_labels, predictions, labels=[0, 1], zero_division=0
        )
        
        return EvaluationMetrics(
            brier_score=brier,
            brier_ci_low=brier_ci_low,
            brier_ci_high=brier_ci_high,
            ece=ece,
            accuracy=accuracy,
            precision_simple=precision[0],
            recall_simple=recall[0],
            precision_complex=precision[1],
            recall_complex=recall[1],
            sample_count=len(true_labels),
        )
    
    def evaluate_by_difficulty_bucket(
        self,
        true_labels: np.ndarray,
        predicted_probs: np.ndarray,
        difficulty_scores: np.ndarray,
        n_buckets: int = 5,
    ) -> pd.DataFrame:
        """
        Evaluate performance by difficulty bucket.
        
        Args:
            true_labels: Ground truth labels
            predicted_probs: Predicted probabilities
            difficulty_scores: Difficulty scores for each sample
            n_buckets: Number of difficulty buckets
            
        Returns:
            DataFrame with per-bucket metrics
        """
        bucket_edges = np.linspace(0, 1, n_buckets + 1)
        results = []
        
        for i in range(n_buckets):
            low, high = bucket_edges[i], bucket_edges[i + 1]
            mask = (difficulty_scores >= low) & (difficulty_scores < high)
            
            if mask.sum() == 0:
                continue
            
            bucket_true = true_labels[mask]
            bucket_probs = predicted_probs[mask]
            bucket_preds = (bucket_probs >= 0.5).astype(int)
            
            results.append({
                "bucket": f"[{low:.1f}, {high:.1f})",
                "count": mask.sum(),
                "accuracy": accuracy_score(bucket_true, bucket_preds),
                "brier": brier_score_loss(bucket_true, bucket_probs),
                "mean_prob": bucket_probs.mean(),
                "positive_rate": bucket_true.mean(),
            })
        
        return pd.DataFrame(results)
    
    def run_evaluation(
        self,
        validation_path: Optional[Path] = None,
        generate_plots: bool = True,
    ) -> EvaluationMetrics:
        """
        Run complete evaluation suite.
        
        Args:
            validation_path: Path to validation predictions parquet
            generate_plots: Whether to generate visualization plots
            
        Returns:
            EvaluationMetrics with results
        """
        settings = get_settings()
        
        # Load validation predictions
        if validation_path is None:
            validation_path = settings.router_model_path / "validation_predictions.parquet"
        
        if not validation_path.exists():
            logger.error(f"Validation predictions not found at: {validation_path}")
            raise FileNotFoundError(f"Run training first: {validation_path}")
        
        logger.info(f"Loading validation data from: {validation_path}")
        df = pd.read_parquet(validation_path)
        
        y_true = df["true_label"].values
        y_prob_raw = df["probability"].values
        
        # Load calibrated probabilities if available
        y_prob_calibrated = None
        if "calibrated_probability" in df.columns:
            y_prob_calibrated = df["calibrated_probability"].values
        
        logger.info(f"Evaluating on {len(y_true)} samples")
        logger.info(f"Class distribution: {y_true.mean():.2%} complex")
        
        # Main evaluation
        metrics = self.evaluate_routing(
            y_true, y_prob_raw,
            threshold=settings.router_complexity_threshold,
            calibrated_probs=y_prob_calibrated,
        )
        
        logger.info(str(metrics))
        
        # Generate plots
        if generate_plots:
            self.plot_reliability_diagram(
                y_true, y_prob_raw, y_prob_calibrated,
                title="Router Calibration - Reliability Diagram",
                save_path=self.output_dir / "reliability_diagram.png",
            )
            
            # Predictions for confusion matrix
            probs = y_prob_calibrated if y_prob_calibrated is not None else y_prob_raw
            predictions = (probs >= settings.router_complexity_threshold).astype(int)
            
            self.plot_confusion_matrix(
                y_true, predictions,
                save_path=self.output_dir / "confusion_matrix.png",
            )
        
        # Save metrics
        metrics_path = self.output_dir / "evaluation_metrics.json"
        with open(metrics_path, "w") as f:
            json.dump(metrics.to_dict(), f, indent=2)
        logger.info(f"Metrics saved to: {metrics_path}")
        
        # Print quality assessment
        self._print_quality_assessment(metrics)
        
        return metrics
    
    def _print_quality_assessment(self, metrics: EvaluationMetrics) -> None:
        """Print quality assessment based on metrics."""
        print("\n" + "=" * 60)
        print("QUALITY ASSESSMENT")
        print("=" * 60)
        
        # Brier score assessment
        if metrics.brier_score < 0.15:
            print("✅ Brier Score: EXCELLENT (<0.15)")
        elif metrics.brier_score < 0.20:
            print("✓ Brier Score: Good (<0.20)")
        elif metrics.brier_score < 0.25:
            print("⚠️ Brier Score: Acceptable (<0.25, random baseline)")
        else:
            print("❌ Brier Score: Poor (>=0.25, worse than random)")
        
        # ECE assessment
        if metrics.ece < 0.05:
            print("✅ ECE: EXCELLENT (<0.05)")
        elif metrics.ece < 0.10:
            print("✓ ECE: Good (<0.10)")
        elif metrics.ece < 0.15:
            print("⚠️ ECE: Acceptable (<0.15)")
        else:
            print("❌ ECE: Poor (>=0.15, poorly calibrated)")
        
        # Accuracy assessment
        if metrics.accuracy >= 0.90:
            print("✅ Accuracy: EXCELLENT (>=90%)")
        elif metrics.accuracy >= 0.80:
            print("✓ Accuracy: Good (>=80%)")
        elif metrics.accuracy >= 0.70:
            print("⚠️ Accuracy: Acceptable (>=70%)")
        else:
            print("❌ Accuracy: Poor (<70%)")
        
        print("=" * 60)


# =============================================================================
# GSM8K Exact-Match Evaluation
# =============================================================================

class GSM8KEvaluator:
    """
    Evaluator for GSM8K (Grade School Math) with exact-match scoring.
    
    GSM8K provides ground-truth answers that can be compared exactly,
    unlike open-ended generation tasks.
    """
    
    def __init__(self):
        """Initialize GSM8K evaluator."""
        self.data_path = Path("data/test_data/gsm8k_test.json")
    
    def extract_answer(self, response: str) -> Optional[str]:
        """
        Extract the numerical answer from a model response.
        
        GSM8K answers are typically formatted as "#### NUMBER"
        
        Args:
            response: Model's response text
            
        Returns:
            Extracted answer or None
        """
        import re
        
        # Look for #### pattern
        match = re.search(r"####\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)", response)
        if match:
            return match.group(1).replace(",", "")
        
        # Look for "answer is X" pattern
        match = re.search(r"answer\s+is\s+(-?\d+(?:,\d{3})*(?:\.\d+)?)", response, re.IGNORECASE)
        if match:
            return match.group(1).replace(",", "")
        
        # Look for "= X" at end
        match = re.search(r"=\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)\s*$", response)
        if match:
            return match.group(1).replace(",", "")
        
        return None
    
    def evaluate_response(
        self,
        response: str,
        ground_truth: str,
    ) -> bool:
        """
        Check if response matches ground truth (exact match).
        
        Args:
            response: Model's response
            ground_truth: Ground truth answer
            
        Returns:
            True if exact match
        """
        extracted = self.extract_answer(response)
        if extracted is None:
            return False
        
        # Normalize for comparison
        try:
            pred_num = float(extracted)
            true_num = float(ground_truth.replace(",", ""))
            return abs(pred_num - true_num) < 1e-6
        except ValueError:
            return extracted == ground_truth


def main():
    """Run formal evaluation."""
    print("\n" + "=" * 60)
    print("FORMAL EVALUATION SUITE")
    print("=" * 60 + "\n")
    
    evaluator = FormalEvaluator()
    
    try:
        metrics = evaluator.run_evaluation(generate_plots=True)
        
        print("\n✅ Evaluation complete!")
        print(f"Results saved to: {evaluator.output_dir}")
        
        return metrics
        
    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}")
        print("\nTo run evaluation, you need validation predictions.")
        print("Run training first: python -m training.train_classifier")
        return None


if __name__ == "__main__":
    main()
