"""
Benchmarking and Evaluation Script.

This script evaluates the hybrid inference system against baselines
and generates comprehensive performance metrics.
"""

import asyncio
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import get_settings
from src.inference.llm_client import LLMClient, ModelType
from src.pipeline.hybrid_pipeline import HybridPipeline

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class Benchmarker:
    """
    Benchmarking class for evaluating the hybrid inference system.
    
    Compares against baselines:
    - Large Model Only (100% accuracy, highest cost)
    - Small Model Only (lowest cost, variable accuracy)
    - Length-based Router (simple heuristic)
    - Hybrid System (our approach)
    """
    
    def __init__(
        self,
        test_data_path: Path = None,
        output_dir: Path = None,
    ):
        """
        Initialize the benchmarker.
        
        Args:
            test_data_path: Path to test dataset
            output_dir: Directory for output files
        """
        self.settings = get_settings()
        self.test_data_path = test_data_path or (
            self.settings.data_dir / "processed" / "labeled_queries.parquet"
        )
        self.output_dir = output_dir or (self.settings.data_dir / "evaluation")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Cost multipliers (relative to small model)
        self.cost_multipliers = {
            "small": 1.0,
            "large": 10.0,  # Large model is ~10x more expensive
            "cache": 0.0,   # Cache is free
        }
        
        # Results storage
        self.results = {}
    
    def load_test_data(self, n_samples: int = 500) -> pd.DataFrame:
        """
        Load and sample test data.
        
        Args:
            n_samples: Number of test samples
            
        Returns:
            DataFrame with test queries
        """
        logger.info(f"Loading test data from: {self.test_data_path}")
        
        df = pd.read_parquet(self.test_data_path)
        
        # Sample balanced dataset
        n_per_source = n_samples // 2
        
        dolly_samples = df[df["source"] == "dolly-15k"].sample(
            n=min(n_per_source, len(df[df["source"] == "dolly-15k"])),
            random_state=42,
        )
        gsm8k_samples = df[df["source"] == "gsm8k"].sample(
            n=min(n_per_source, len(df[df["source"] == "gsm8k"])),
            random_state=42,
        )
        
        test_df = pd.concat([dolly_samples, gsm8k_samples]).reset_index(drop=True)
        logger.info(f"Loaded {len(test_df)} test samples")
        
        return test_df
    
    async def evaluate_baseline_large_only(
        self,
        test_df: pd.DataFrame,
        llm_client: LLMClient,
    ) -> dict[str, Any]:
        """
        Evaluate large model only baseline.
        
        This is the "gold standard" - highest accuracy but highest cost.
        """
        logger.info("Evaluating: Large Model Only Baseline")
        
        results = {
            "name": "Large Model Only",
            "responses": [],
            "latencies": [],
            "costs": [],
            "model_types": [],
        }
        
        for _, row in tqdm(test_df.iterrows(), total=len(test_df), desc="Large Only"):
            try:
                result = await llm_client.generate(
                    row["query"],
                    model_type=ModelType.LARGE,
                )
                
                results["responses"].append(result.response)
                results["latencies"].append(result.latency_ms)
                results["costs"].append(result.estimated_cost)
                results["model_types"].append("large")
                
            except Exception as e:
                logger.warning(f"Error: {e}")
                results["responses"].append("")
                results["latencies"].append(0)
                results["costs"].append(0)
                results["model_types"].append("error")
        
        return self._compute_metrics(results)
    
    async def evaluate_baseline_small_only(
        self,
        test_df: pd.DataFrame,
        llm_client: LLMClient,
    ) -> dict[str, Any]:
        """
        Evaluate small model only baseline.
        
        This is the lowest cost option but may have lower accuracy.
        """
        logger.info("Evaluating: Small Model Only Baseline")
        
        results = {
            "name": "Small Model Only",
            "responses": [],
            "latencies": [],
            "costs": [],
            "model_types": [],
        }
        
        for _, row in tqdm(test_df.iterrows(), total=len(test_df), desc="Small Only"):
            try:
                result = await llm_client.generate(
                    row["query"],
                    model_type=ModelType.SMALL,
                )
                
                results["responses"].append(result.response)
                results["latencies"].append(result.latency_ms)
                results["costs"].append(result.estimated_cost)
                results["model_types"].append("small")
                
            except Exception as e:
                logger.warning(f"Error: {e}")
                results["responses"].append("")
                results["latencies"].append(0)
                results["costs"].append(0)
                results["model_types"].append("error")
        
        return self._compute_metrics(results)
    
    async def evaluate_length_router(
        self,
        test_df: pd.DataFrame,
        llm_client: LLMClient,
        length_threshold: int = 100,
    ) -> dict[str, Any]:
        """
        Evaluate simple length-based router baseline.
        
        Routes queries longer than threshold to large model.
        """
        logger.info(f"Evaluating: Length Router (threshold={length_threshold})")
        
        results = {
            "name": f"Length Router (>{length_threshold})",
            "responses": [],
            "latencies": [],
            "costs": [],
            "model_types": [],
        }
        
        for _, row in tqdm(test_df.iterrows(), total=len(test_df), desc="Length Router"):
            try:
                # Simple length-based routing
                use_large = len(row["query"]) > length_threshold
                model_type = ModelType.LARGE if use_large else ModelType.SMALL
                
                result = await llm_client.generate(
                    row["query"],
                    model_type=model_type,
                )
                
                results["responses"].append(result.response)
                results["latencies"].append(result.latency_ms)
                results["costs"].append(result.estimated_cost)
                results["model_types"].append("large" if use_large else "small")
                
            except Exception as e:
                logger.warning(f"Error: {e}")
                results["responses"].append("")
                results["latencies"].append(0)
                results["costs"].append(0)
                results["model_types"].append("error")
        
        return self._compute_metrics(results)
    
    async def evaluate_hybrid_system(
        self,
        test_df: pd.DataFrame,
        pipeline: HybridPipeline,
    ) -> dict[str, Any]:
        """
        Evaluate our hybrid system with calibrated routing.
        """
        logger.info("Evaluating: Hybrid System (Calibrated Router)")
        
        # Clear cache for fair evaluation
        pipeline.cache.clear()
        pipeline.reset_metrics()
        
        results = {
            "name": "Hybrid System",
            "responses": [],
            "latencies": [],
            "costs": [],
            "model_types": [],
            "complexity_scores": [],
            "cache_hits": [],
        }
        
        for _, row in tqdm(test_df.iterrows(), total=len(test_df), desc="Hybrid"):
            try:
                result = await pipeline.query(row["query"])
                
                results["responses"].append(result.response)
                results["latencies"].append(result.latency_ms)
                results["costs"].append(result.estimated_cost)
                results["model_types"].append(result.model_type)
                results["complexity_scores"].append(result.complexity_score)
                results["cache_hits"].append(result.cache_hit)
                
            except Exception as e:
                logger.warning(f"Error: {e}")
                results["responses"].append("")
                results["latencies"].append(0)
                results["costs"].append(0)
                results["model_types"].append("error")
                results["complexity_scores"].append(0)
                results["cache_hits"].append(False)
        
        metrics = self._compute_metrics(results)
        
        # Add hybrid-specific metrics
        metrics["complexity_scores"] = results["complexity_scores"]
        metrics["cache_hits"] = results["cache_hits"]
        metrics["cache_hit_rate"] = sum(results["cache_hits"]) / len(results["cache_hits"])
        
        return metrics
    
    def _compute_metrics(self, results: dict) -> dict[str, Any]:
        """Compute aggregate metrics from results."""
        model_types = results["model_types"]
        latencies = results["latencies"]
        costs = results["costs"]
        
        # Count model usage
        small_count = sum(1 for t in model_types if t == "small")
        large_count = sum(1 for t in model_types if t == "large")
        cache_count = sum(1 for t in model_types if t == "cache")
        error_count = sum(1 for t in model_types if t == "error")
        total = len(model_types)
        
        # Compute relative cost (normalized to large-only baseline)
        relative_cost = (
            small_count * self.cost_multipliers["small"] +
            large_count * self.cost_multipliers["large"] +
            cache_count * self.cost_multipliers["cache"]
        ) / (total * self.cost_multipliers["large"])
        
        return {
            "name": results["name"],
            "total_queries": total,
            "small_model_count": small_count,
            "large_model_count": large_count,
            "cache_count": cache_count,
            "error_count": error_count,
            "small_model_rate": small_count / total if total > 0 else 0,
            "large_model_rate": large_count / total if total > 0 else 0,
            "avg_latency_ms": np.mean(latencies) if latencies else 0,
            "total_cost": sum(costs),
            "relative_cost": relative_cost,
            "cost_savings": 1 - relative_cost,
            "responses": results["responses"],
        }
    
    def compute_accuracy(
        self,
        baseline_responses: list[str],
        test_responses: list[str],
        judge_model=None,
    ) -> float:
        """
        Compute accuracy by comparing responses to baseline (large model).
        
        Uses simple string similarity for now; could use LLM judge.
        """
        from difflib import SequenceMatcher
        
        agreements = 0
        for baseline, test in zip(baseline_responses, test_responses):
            if not baseline or not test:
                continue
            
            # Simple string similarity
            similarity = SequenceMatcher(None, baseline, test).ratio()
            
            # Consider similar if > 0.7
            if similarity > 0.7:
                agreements += 1
        
        return agreements / len(baseline_responses) if baseline_responses else 0
    
    def plot_pareto_frontier(
        self,
        results_list: list[dict],
        output_path: Path = None,
    ):
        """
        Plot Pareto frontier of cost vs accuracy.
        """
        output_path = output_path or (self.output_dir / "pareto_frontier.png")
        
        # Get large-only baseline for accuracy computation
        large_only = next(
            (r for r in results_list if r["name"] == "Large Model Only"),
            None
        )
        
        if large_only is None:
            logger.warning("Large model baseline not found, skipping accuracy")
            return
        
        # Compute accuracies relative to large model
        points = []
        for result in results_list:
            if result["name"] == "Large Model Only":
                accuracy = 1.0  # By definition
            else:
                accuracy = self.compute_accuracy(
                    large_only["responses"],
                    result["responses"],
                )
            
            points.append({
                "name": result["name"],
                "cost": result["relative_cost"],
                "accuracy": accuracy,
                "cost_savings": result["cost_savings"],
            })
        
        # Create plot
        fig, ax = plt.subplots(figsize=(10, 6))
        
        colors = {
            "Large Model Only": "#9b59b6",
            "Small Model Only": "#3498db",
            "Hybrid System": "#2ecc71",
        }
        
        for point in points:
            color = colors.get(point["name"], "#95a5a6")
            ax.scatter(
                point["cost"],
                point["accuracy"],
                s=200,
                c=color,
                label=f"{point['name']} (savings: {point['cost_savings']:.1%})",
                zorder=5,
            )
            ax.annotate(
                point["name"],
                (point["cost"], point["accuracy"]),
                xytext=(10, 10),
                textcoords="offset points",
                fontsize=9,
            )
        
        # Pareto frontier line
        sorted_points = sorted(points, key=lambda x: x["cost"])
        frontier_costs = []
        frontier_accuracies = []
        max_acc = 0
        
        for point in sorted_points:
            if point["accuracy"] >= max_acc:
                frontier_costs.append(point["cost"])
                frontier_accuracies.append(point["accuracy"])
                max_acc = point["accuracy"]
        
        if len(frontier_costs) > 1:
            ax.plot(
                frontier_costs,
                frontier_accuracies,
                "k--",
                alpha=0.5,
                label="Pareto Frontier",
            )
        
        ax.set_xlabel("Relative Cost (1.0 = Large Model Only)")
        ax.set_ylabel("Accuracy (Agreement with Large Model)")
        ax.set_title("Cost vs Accuracy Pareto Frontier")
        ax.legend(loc="lower right")
        ax.grid(True, alpha=0.3)
        ax.set_xlim(-0.05, 1.1)
        ax.set_ylim(0, 1.05)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
        
        logger.info(f"Pareto frontier plot saved to: {output_path}")
        
        return points
    
    def plot_routing_analysis(
        self,
        hybrid_results: dict,
        test_df: pd.DataFrame,
        output_path: Path = None,
    ):
        """
        Plot routing analysis for hybrid system.
        """
        output_path = output_path or (self.output_dir / "routing_analysis.png")
        
        complexity_scores = hybrid_results.get("complexity_scores", [])
        true_labels = test_df["is_complex"].values
        
        if not complexity_scores:
            logger.warning("No complexity scores available")
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Plot 1: Complexity score distribution by true label
        ax1 = axes[0]
        simple_scores = [s for s, l in zip(complexity_scores, true_labels) if l == 0]
        complex_scores = [s for s, l in zip(complexity_scores, true_labels) if l == 1]
        
        ax1.hist(simple_scores, bins=20, alpha=0.5, label="Actually Simple", color="blue")
        ax1.hist(complex_scores, bins=20, alpha=0.5, label="Actually Complex", color="red")
        ax1.axvline(x=0.5, color="black", linestyle="--", label="Threshold")
        ax1.set_xlabel("Predicted Complexity Score")
        ax1.set_ylabel("Count")
        ax1.set_title("Complexity Score Distribution by True Label")
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Routing accuracy by source
        ax2 = axes[1]
        sources = test_df["source"].values
        model_types = hybrid_results.get("model_types", [])
        
        routing_data = {
            "dolly-15k": {"correct": 0, "incorrect": 0},
            "gsm8k": {"correct": 0, "incorrect": 0},
        }
        
        for source, model_type, true_label in zip(sources, model_types, true_labels):
            if source not in routing_data:
                continue
            
            # Correct routing: simple->small, complex->large
            expected_type = "large" if true_label == 1 else "small"
            if model_type == expected_type or model_type == "cache":
                routing_data[source]["correct"] += 1
            else:
                routing_data[source]["incorrect"] += 1
        
        x = ["Dolly (Simple)", "GSM8K (Complex)"]
        correct = [routing_data["dolly-15k"]["correct"], routing_data["gsm8k"]["correct"]]
        incorrect = [routing_data["dolly-15k"]["incorrect"], routing_data["gsm8k"]["incorrect"]]
        
        ax2.bar(x, correct, label="Correct Routing", color="green", alpha=0.7)
        ax2.bar(x, incorrect, bottom=correct, label="Incorrect Routing", color="red", alpha=0.7)
        ax2.set_ylabel("Count")
        ax2.set_title("Routing Accuracy by Dataset")
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
        
        logger.info(f"Routing analysis plot saved to: {output_path}")
    
    async def run_full_benchmark(
        self,
        n_samples: int = 100,
    ) -> dict[str, Any]:
        """
        Run the complete benchmark suite.
        """
        logger.info("=" * 60)
        logger.info("HYBRID SMART LAYER - BENCHMARK SUITE")
        logger.info("=" * 60)
        
        # Load test data
        test_df = self.load_test_data(n_samples)
        
        # Initialize clients
        llm_client = LLMClient()
        pipeline = HybridPipeline()
        
        results_list = []
        
        # Run baselines
        logger.info("\n[1/4] Large Model Only Baseline")
        large_results = await self.evaluate_baseline_large_only(test_df, llm_client)
        results_list.append(large_results)
        
        logger.info("\n[2/4] Small Model Only Baseline")
        small_results = await self.evaluate_baseline_small_only(test_df, llm_client)
        results_list.append(small_results)
        
        logger.info("\n[3/4] Length-based Router Baseline")
        length_results = await self.evaluate_length_router(test_df, llm_client)
        results_list.append(length_results)
        
        logger.info("\n[4/4] Hybrid System")
        hybrid_results = await self.evaluate_hybrid_system(test_df, pipeline)
        results_list.append(hybrid_results)
        
        # Generate plots
        logger.info("\nGenerating analysis plots...")
        pareto_points = self.plot_pareto_frontier(results_list)
        self.plot_routing_analysis(hybrid_results, test_df)
        
        # Compile final report
        report = {
            "timestamp": datetime.now().isoformat(),
            "n_samples": n_samples,
            "results": [],
            "pareto_points": pareto_points,
        }
        
        for result in results_list:
            report["results"].append({
                "name": result["name"],
                "total_queries": result["total_queries"],
                "small_model_rate": result["small_model_rate"],
                "large_model_rate": result["large_model_rate"],
                "avg_latency_ms": result["avg_latency_ms"],
                "relative_cost": result["relative_cost"],
                "cost_savings": result["cost_savings"],
            })
        
        # Save report
        report_path = self.output_dir / "benchmark_report.json"
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)
        
        # Print summary
        logger.info("\n" + "=" * 60)
        logger.info("BENCHMARK RESULTS SUMMARY")
        logger.info("=" * 60)
        
        for result in report["results"]:
            logger.info(f"\n{result['name']}:")
            logger.info(f"  Cost Savings: {result['cost_savings']:.1%}")
            logger.info(f"  Small Model Rate: {result['small_model_rate']:.1%}")
            logger.info(f"  Avg Latency: {result['avg_latency_ms']:.0f}ms")
        
        if pareto_points:
            hybrid_point = next(
                (p for p in pareto_points if p["name"] == "Hybrid System"),
                None
            )
            if hybrid_point:
                logger.info(f"\n🎯 HYBRID SYSTEM PERFORMANCE:")
                logger.info(f"  Accuracy: {hybrid_point['accuracy']:.1%}")
                logger.info(f"  Cost Savings: {hybrid_point['cost_savings']:.1%}")
        
        logger.info(f"\nReport saved to: {report_path}")
        
        # Cleanup
        await pipeline.close()
        await llm_client.close()
        
        return report


async def main():
    """Main entry point."""
    settings = get_settings()
    
    # Check for test data
    test_data_path = settings.data_dir / "processed" / "labeled_queries.parquet"
    
    if not test_data_path.exists():
        logger.error(
            f"Test data not found at {test_data_path}. "
            "Run prepare_dataset.py first."
        )
        return
    
    benchmarker = Benchmarker()
    report = await benchmarker.run_full_benchmark(n_samples=100)
    
    return report


if __name__ == "__main__":
    asyncio.run(main())
