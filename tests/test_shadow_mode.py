"""
Test Shadow Mode with Known Ground Truth.

Uses GSM8K questions with known answers to verify that
shadow mode correctly detects when models disagree.
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.shadow.drift_detector import DriftDetector


def test_shadow_mode():
    """Test shadow mode with known queries."""
    print("=" * 60)
    print("SHADOW MODE TEST")
    print("=" * 60)
    
    detector = DriftDetector()
    
    # Test cases with simulated model responses
    test_cases = [
        # (query, small_response, large_response, should_agree)
        (
            "What is 2+2?",
            "The answer is 4.",
            "2+2 equals 4.",
            True,  # Both correct
        ),
        (
            "What is the capital of France?",
            "The capital of France is Paris.",
            "Paris is the capital of France.",
            True,  # Both correct
        ),
        (
            "What is 1234567 mod 97?",
            "The answer is 42.",  # Wrong!
            "1234567 mod 97 equals 48.",  # Correct
            False,  # Should detect disagreement
        ),
        (
            "Explain quantum entanglement",
            "It's when particles are linked.",
            "Quantum entanglement is a phenomenon where two particles become correlated...",
            True,  # Similar meaning
        ),
    ]
    
    print("\nTesting model agreement detection:\n")
    
    passed = 0
    for query, small_resp, large_resp, should_agree in test_cases:
        # Simulate shadow audit
        agreement = detector.compute_agreement(small_resp, large_resp)
        detected_agree = agreement > 0.5
        
        if detected_agree == should_agree:
            status = "PASS"
            passed += 1
        else:
            status = "FAIL"
        
        print(f"[{status}] Query: {query[:35]}")
        print(f"       Agreement: {agreement:.2f}, Expected match: {should_agree}")
    
    print(f"\nPassed: {passed}/{len(test_cases)}")
    
    # Test trust score mechanics
    print("\n" + "-" * 40)
    print("Testing trust score mechanics:")
    
    initial_trust = detector.trust_score
    print(f"  Initial trust score: {initial_trust:.2f}")
    
    # Simulate a disagreement
    detector.record_shadow_result(False)
    after_mismatch = detector.trust_score
    print(f"  After mismatch: {after_mismatch:.2f}")
    
    # Simulate agreement
    detector.record_shadow_result(True)
    after_match = detector.trust_score
    print(f"  After match: {after_match:.2f}")
    
    # Check trust score changed correctly
    trust_decay_ok = after_mismatch < initial_trust
    trust_recovery_ok = after_match > after_mismatch
    
    print(f"\n  Trust decay working: {'PASS' if trust_decay_ok else 'FAIL'}")
    print(f"  Trust recovery working: {'PASS' if trust_recovery_ok else 'FAIL'}")
    
    return passed == len(test_cases) and trust_decay_ok and trust_recovery_ok


if __name__ == "__main__":
    success = test_shadow_mode()
    print(f"\nOverall: {'PASS' if success else 'FAIL'}")
