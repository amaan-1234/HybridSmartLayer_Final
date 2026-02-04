"""
Cost and Latency Benchmark: Hybrid System vs Single-Model Baseline

This script compares the Hybrid Smart Layer performance against a large-model-only
baseline to quantify cost savings and latency improvements.

Usage:
    python -m benchmark.cost_benchmark
    python -m benchmark.cost_benchmark --queries 100
    python -m benchmark.cost_benchmark --output benchmark/results/latest.json
"""
import argparse
import asyncio
import json
import time
import statistics
from datetime import datetime
from pathlib import Path
from typing import Optional

import httpx

# Pricing per million tokens (Groq pricing as of 2024)
PRICING = {
    "llama-3.1-8b-instant": {"input": 0.05, "output": 0.08},
    "llama-3.3-70b-versatile": {"input": 0.59, "output": 0.79},
}

# Benchmark queries across different complexity levels
BENCHMARK_QUERIES = [
    # Simple factual (should route to small model)
    "What is the capital of France?",
    "Who wrote Romeo and Juliet?",
    "What is 2 + 2?",
    "What color is the sky?",
    "How many days are in a week?",
    "What is the largest planet?",
    "Who painted the Mona Lisa?",
    "What is H2O?",
    "How many continents are there?",
    "What is the boiling point of water?",
    
    # Medium complexity
    "Explain what photosynthesis is.",
    "What are the main differences between RAM and ROM?",
    "Summarize the water cycle.",
    "What causes earthquakes?",
    "Explain how a combustion engine works.",
    "What is the difference between weather and climate?",
    "How does the immune system work?",
    "Explain supply and demand.",
    "What is machine learning?",
    "How do vaccines work?",
    
    # Complex reasoning (should route to large model)
    "Compare and contrast democracy and authoritarianism, discussing their strengths and weaknesses.",
    "Explain the implications of quantum entanglement for computing and cryptography.",
    "Analyze the economic and social factors that led to the 2008 financial crisis.",
    "What are the ethical considerations of using AI in healthcare decision-making?",
    "Explain the relationship between inflation, interest rates, and unemployment.",
    "Discuss the pros and cons of nuclear energy versus renewable energy sources.",
    "Analyze how social media has changed political discourse in the last decade.",
    "Explain the philosophical implications of the trolley problem for autonomous vehicles.",
    "Compare different approaches to addressing climate change and their tradeoffs.",
    "Discuss the impact of automation on the future of work and society.",
    
    # Math problems
    "Calculate 15% of 340.",
    "What is 12 factorial?",
    "Solve: 3x + 7 = 22",
    "What is the square root of 144?",
    "Calculate the area of a circle with radius 5.",
    
    # Code-related
    "Write a Python function to check if a number is prime.",
    "Explain the difference between a list and a tuple in Python.",
    "What is the time complexity of binary search?",
    "Write a SQL query to find duplicate emails.",
    "Explain what a REST API is.",
]


class BenchmarkRunner:
    """Runs benchmark comparisons between hybrid and baseline systems."""
    
    def __init__(self, api_url: str = "http://localhost:8001"):
        self.api_url = api_url
        self.results = {
            "timestamp": datetime.now().isoformat(),
            "hybrid": {"queries": [], "summary": {}},
            "baseline": {"queries": [], "summary": {}},
            "comparison": {},
        }
    
    async def run_hybrid_query(self, query: str) -> dict:
        """Run a query through the hybrid system."""
        async with httpx.AsyncClient(timeout=60) as client:
            start = time.perf_counter()
            try:
                response = await client.post(
                    f"{self.api_url}/query",
                    json={"query": query, "skip_cache": True}
                )
                elapsed = (time.perf_counter() - start) * 1000
                
                if response.status_code == 200:
                    data = response.json()
                    return {
                        "success": True,
                        "latency_ms": elapsed,
                        "model_type": data.get("model_type", "unknown"),
                        "model_used": data.get("model_used", "unknown"),
                        "cache_hit": data.get("cache_hit", False),
                        "tokens": data.get("tokens_used", 0),
                        "estimated_cost": data.get("estimated_cost", 0),
                    }
                else:
                    return {"success": False, "error": f"HTTP {response.status_code}"}
            except Exception as e:
                return {"success": False, "error": str(e)}
    
    async def run_baseline_query(self, query: str) -> dict:
        """Run a query forcing the large model (baseline)."""
        async with httpx.AsyncClient(timeout=60) as client:
            start = time.perf_counter()
            try:
                response = await client.post(
                    f"{self.api_url}/query",
                    json={"query": query, "force_model": "large", "skip_cache": True}
                )
                elapsed = (time.perf_counter() - start) * 1000
                
                if response.status_code == 200:
                    data = response.json()
                    return {
                        "success": True,
                        "latency_ms": elapsed,
                        "model_used": data.get("model_used", "unknown"),
                        "tokens": data.get("tokens_used", 0),
                        "estimated_cost": data.get("estimated_cost", 0),
                    }
                else:
                    return {"success": False, "error": f"HTTP {response.status_code}"}
            except Exception as e:
                return {"success": False, "error": str(e)}
    
    def calculate_summary(self, results: list) -> dict:
        """Calculate summary statistics from query results."""
        successful = [r for r in results if r.get("success")]
        if not successful:
            return {"error": "No successful queries"}
        
        latencies = [r["latency_ms"] for r in successful]
        latencies_sorted = sorted(latencies)
        n = len(latencies_sorted)
        
        total_cost = sum(r.get("estimated_cost", 0) for r in successful)
        
        # Count model usage
        small_count = sum(1 for r in successful if r.get("model_type") == "small")
        large_count = sum(1 for r in successful if r.get("model_type") == "large")
        
        return {
            "total_queries": len(results),
            "successful_queries": len(successful),
            "failed_queries": len(results) - len(successful),
            "latency": {
                "avg_ms": statistics.mean(latencies),
                "p50_ms": latencies_sorted[n // 2],
                "p95_ms": latencies_sorted[int(n * 0.95)] if n >= 20 else latencies_sorted[-1],
                "p99_ms": latencies_sorted[int(n * 0.99)] if n >= 100 else latencies_sorted[-1],
                "min_ms": min(latencies),
                "max_ms": max(latencies),
            },
            "cost": {
                "total_usd": total_cost,
                "avg_per_query_usd": total_cost / len(successful) if successful else 0,
            },
            "routing": {
                "small_model_count": small_count,
                "large_model_count": large_count,
                "small_model_pct": (small_count / len(successful) * 100) if successful else 0,
            },
        }
    
    async def run_benchmark(self, queries: list, run_baseline: bool = True) -> dict:
        """Run the full benchmark suite."""
        print("=" * 70)
        print("HYBRID SMART LAYER - COST & LATENCY BENCHMARK")
        print(f"Queries: {len(queries)} | Started: {datetime.now().strftime('%H:%M:%S')}")
        print("=" * 70)
        
        # Run hybrid system benchmark
        print("\n[1/2] Running HYBRID system benchmark...")
        for i, query in enumerate(queries, 1):
            result = await self.run_hybrid_query(query)
            result["query"] = query[:50] + "..." if len(query) > 50 else query
            self.results["hybrid"]["queries"].append(result)
            
            status = "OK" if result["success"] else "FAIL"
            model = result.get("model_type", "?")[:5]
            latency = result.get("latency_ms", 0)
            print(f"  [{i:03d}/{len(queries)}] {status} | {model:5} | {latency:6.0f}ms")
        
        self.results["hybrid"]["summary"] = self.calculate_summary(
            self.results["hybrid"]["queries"]
        )
        
        # Run baseline benchmark (optional)
        if run_baseline:
            print("\n[2/2] Running BASELINE (large-only) benchmark...")
            for i, query in enumerate(queries, 1):
                result = await self.run_baseline_query(query)
                result["query"] = query[:50] + "..." if len(query) > 50 else query
                self.results["baseline"]["queries"].append(result)
                
                status = "OK" if result["success"] else "FAIL"
                latency = result.get("latency_ms", 0)
                print(f"  [{i:03d}/{len(queries)}] {status} | large | {latency:6.0f}ms")
            
            self.results["baseline"]["summary"] = self.calculate_summary(
                self.results["baseline"]["queries"]
            )
            
            # Calculate comparison
            h = self.results["hybrid"]["summary"]
            b = self.results["baseline"]["summary"]
            
            if h.get("latency") and b.get("latency"):
                latency_improvement = (
                    (b["latency"]["avg_ms"] - h["latency"]["avg_ms"]) 
                    / b["latency"]["avg_ms"] * 100
                )
                cost_savings = (
                    (b["cost"]["total_usd"] - h["cost"]["total_usd"])
                    / b["cost"]["total_usd"] * 100
                ) if b["cost"]["total_usd"] > 0 else 0
                
                self.results["comparison"] = {
                    "latency_improvement_pct": latency_improvement,
                    "cost_savings_pct": cost_savings,
                    "hybrid_avg_latency_ms": h["latency"]["avg_ms"],
                    "baseline_avg_latency_ms": b["latency"]["avg_ms"],
                    "hybrid_total_cost_usd": h["cost"]["total_usd"],
                    "baseline_total_cost_usd": b["cost"]["total_usd"],
                }
        
        return self.results
    
    def print_summary(self):
        """Print a formatted summary of benchmark results."""
        h = self.results["hybrid"]["summary"]
        b = self.results["baseline"]["summary"]
        c = self.results["comparison"]
        
        print("\n" + "=" * 70)
        print("BENCHMARK RESULTS")
        print("=" * 70)
        
        print("\n--- HYBRID SYSTEM ---")
        print(f"  Successful Queries: {h['successful_queries']}/{h['total_queries']}")
        print(f"  Avg Latency:        {h['latency']['avg_ms']:.0f}ms")
        print(f"  P95 Latency:        {h['latency']['p95_ms']:.0f}ms")
        print(f"  Small Model Usage:  {h['routing']['small_model_pct']:.1f}%")
        print(f"  Total Cost:         ${h['cost']['total_usd']:.6f}")
        
        if b:
            print("\n--- BASELINE (Large-Only) ---")
            print(f"  Successful Queries: {b['successful_queries']}/{b['total_queries']}")
            print(f"  Avg Latency:        {b['latency']['avg_ms']:.0f}ms")
            print(f"  P95 Latency:        {b['latency']['p95_ms']:.0f}ms")
            print(f"  Total Cost:         ${b['cost']['total_usd']:.6f}")
        
        if c:
            print("\n--- COMPARISON ---")
            print(f"  Latency Improvement: {c['latency_improvement_pct']:+.1f}%")
            print(f"  Cost Savings:        {c['cost_savings_pct']:+.1f}%")
        
        print("\n" + "=" * 70)
    
    def generate_markdown_table(self) -> str:
        """Generate a markdown table for README."""
        h = self.results["hybrid"]["summary"]
        b = self.results["baseline"]["summary"]
        c = self.results["comparison"]
        
        md = "## Benchmark Results\n\n"
        md += f"*Tested on {self.results['timestamp'][:10]} with {h['total_queries']} queries*\n\n"
        
        md += "| Metric | Hybrid System | Baseline (Large-Only) | Improvement |\n"
        md += "|--------|---------------|----------------------|-------------|\n"
        
        if h.get("latency") and b.get("latency"):
            md += f"| Avg Latency | {h['latency']['avg_ms']:.0f}ms | {b['latency']['avg_ms']:.0f}ms | {c['latency_improvement_pct']:+.1f}% |\n"
            md += f"| P95 Latency | {h['latency']['p95_ms']:.0f}ms | {b['latency']['p95_ms']:.0f}ms | - |\n"
            md += f"| Est. Cost | ${h['cost']['total_usd']:.4f} | ${b['cost']['total_usd']:.4f} | {c['cost_savings_pct']:+.1f}% |\n"
            md += f"| Small Model Usage | {h['routing']['small_model_pct']:.1f}% | 0% | - |\n"
        
        return md
    
    def save_results(self, output_path: str):
        """Save results to JSON file."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, "w") as f:
            json.dump(self.results, f, indent=2)
        
        # Also save markdown table
        md_path = path.with_suffix(".md")
        with open(md_path, "w") as f:
            f.write(self.generate_markdown_table())
        
        print(f"\nResults saved to: {path}")
        print(f"Markdown table saved to: {md_path}")


async def main():
    parser = argparse.ArgumentParser(description="Benchmark hybrid system vs baseline")
    parser.add_argument("--queries", type=int, default=45, help="Number of queries to run")
    parser.add_argument("--api-url", default="http://localhost:8001", help="API URL")
    parser.add_argument("--output", default="benchmark/results/benchmark_results.json", help="Output file")
    parser.add_argument("--no-baseline", action="store_true", help="Skip baseline comparison")
    args = parser.parse_args()
    
    # Select queries
    queries = BENCHMARK_QUERIES[:args.queries]
    
    # Run benchmark
    runner = BenchmarkRunner(api_url=args.api_url)
    await runner.run_benchmark(queries, run_baseline=not args.no_baseline)
    
    # Print and save results
    runner.print_summary()
    runner.save_results(args.output)


if __name__ == "__main__":
    asyncio.run(main())
