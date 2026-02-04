"""
End-to-End LLM Test (Lightweight).

Tests the pipeline with a small number of real LLM calls
to verify the full system works.

NOTE: This requires GROQ_API_KEY to be set.
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import get_settings


async def test_end_to_end():
    """Run lightweight E2E test with real LLM calls."""
    settings = get_settings()
    
    print("=" * 60)
    print("END-TO-END LLM TEST")
    print("=" * 60)
    
    if not settings.groq_api_key:
        print("SKIPPED: GROQ_API_KEY not set")
        print("Set the environment variable to run this test")
        return False
    
    # Import here to avoid errors if API key not set
    from src.inference.llm_client import LLMClient, ModelType
    
    client = LLMClient()
    
    # Small set of test queries
    tests = [
        ("What is 2+2?", ModelType.SMALL, "4"),
        ("What is the capital of France?", ModelType.SMALL, "Paris"),
        ("Define photosynthesis briefly", ModelType.SMALL, "light"),
    ]
    
    print(f"\nRunning {len(tests)} queries with real LLM calls...\n")
    
    passed = 0
    total_cost = 0.0
    
    for query, model_type, expected_contains in tests:
        try:
            result = await client.generate(query, model_type=model_type)
            
            contains_expected = expected_contains.lower() in result.response.lower()
            status = "PASS" if contains_expected else "WARN"
            
            print(f"[{status}] {query}")
            print(f"       Model: {result.model_used}")
            print(f"       Latency: {result.latency_ms:.0f}ms")
            print(f"       Response: {result.response[:80]}...")
            print(f"       Contains '{expected_contains}': {contains_expected}")
            
            total_cost += result.estimated_cost
            
            if contains_expected:
                passed += 1
                
        except Exception as e:
            print(f"[FAIL] {query}")
            print(f"       Error: {e}")
    
    await client.close()
    
    print(f"\nResults: {passed}/{len(tests)} passed")
    print(f"Total cost: ${total_cost:.6f}")
    
    return passed == len(tests)


if __name__ == "__main__":
    success = asyncio.run(test_end_to_end())
    print(f"\nOverall: {'PASS' if success else 'FAIL'}")
