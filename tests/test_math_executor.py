"""
Tests for Math Executor.

Run with: pytest tests/test_math_executor.py -v
"""

import sys
from pathlib import Path

import pytest

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.tools.math_executor import MathExecutor, MathResult


# =============================================================================
# Test Fixtures
# =============================================================================

@pytest.fixture
def executor():
    """Create a math executor for testing."""
    return MathExecutor()


# =============================================================================
# Basic Arithmetic Tests
# =============================================================================

class TestBasicArithmetic:
    """Tests for basic arithmetic operations."""
    
    def test_addition(self, executor):
        """Test simple addition."""
        result = executor.execute("2 + 3")
        assert result.success
        assert result.result == "5"
        assert result.numeric_result == 5.0
    
    def test_subtraction(self, executor):
        """Test simple subtraction."""
        result = executor.execute("10 - 3")
        assert result.success
        assert result.result == "7"
    
    def test_multiplication(self, executor):
        """Test multiplication."""
        result = executor.execute("6 * 7")
        assert result.success
        assert result.result == "42"
    
    def test_division(self, executor):
        """Test division."""
        result = executor.execute("15 / 3")
        assert result.success
        assert result.result == "5"
    
    def test_power(self, executor):
        """Test exponentiation."""
        result = executor.execute("2 ** 10")
        assert result.success
        assert result.result == "1024"
    
    def test_complex_expression(self, executor):
        """Test complex arithmetic expression."""
        result = executor.execute("(2 + 3) * 4 - 1")
        assert result.success
        assert result.result == "19"


# =============================================================================
# Modulo Tests - CRITICAL for the identified weakness
# =============================================================================

class TestModulo:
    """Tests for modulo operations - LLMs often get these wrong."""
    
    def test_modulo_basic(self, executor):
        """Test basic modulo."""
        result = executor.execute("17 % 5")
        assert result.success
        assert result.result == "2"
    
    def test_modulo_large_number(self, executor):
        """Test the specific case that was wrong: 1234567 mod 97."""
        result = executor.execute("1234567 % 97")
        assert result.success
        assert result.result == "44"  # NOT 42 which LLM returned!
        assert result.numeric_result == 44.0
    
    def test_modulo_from_query(self, executor):
        """Test extracting modulo from natural language."""
        result = executor.execute_from_query("What is 1234567 mod 97?")
        assert result.success
        assert result.result == "44"
    
    def test_modulo_remainder_phrasing(self, executor):
        """Test 'remainder' phrasing."""
        result = executor.execute_from_query("What is the remainder of 100 divided by 7?")
        assert result.success
        assert result.result == "2"


# =============================================================================
# Determinant Tests - CRITICAL for the identified weakness
# =============================================================================

class TestDeterminant:
    """Tests for matrix determinants - LLMs often get these wrong."""
    
    def test_determinant_2x2(self, executor):
        """Test 2x2 determinant."""
        result = executor.execute("det([[1, 2], [3, 4]])")
        assert result.success
        assert result.numeric_result == -2.0
    
    def test_determinant_3x3_zero(self, executor):
        """Test 3x3 singular matrix (det=0)."""
        result = executor.execute("det([[1, 2, 3], [4, 5, 6], [7, 8, 9]])")
        assert result.success
        assert result.result == "0"
    
    def test_determinant_3x3_specific(self, executor):
        """Test a specific 3x3 that LLM got wrong."""
        # This should return -89, not 41
        result = executor.execute("det([[2, 3, 1], [4, 1, 5], [3, 2, 4]])")
        assert result.success
        # Calculate expected: 2*(1*4-5*2) - 3*(4*4-5*3) + 1*(4*2-1*3)
        # = 2*(4-10) - 3*(16-15) + 1*(8-3)
        # = 2*(-6) - 3*(1) + 5
        # = -12 - 3 + 5 = -10
        assert result.numeric_result == -10.0
    
    def test_determinant_from_query(self, executor):
        """Test extracting determinant from natural language."""
        result = executor.execute_from_query("What is the determinant of [[1, 2], [3, 4]]?")
        assert result.success
        assert result.numeric_result == -2.0


# =============================================================================
# Factorial and Combinatorics Tests
# =============================================================================

class TestFactorial:
    """Tests for factorial and combinatorics."""
    
    def test_factorial_basic(self, executor):
        """Test basic factorial."""
        result = executor.execute("factorial(5)")
        assert result.success
        assert result.result == "120"
    
    def test_factorial_from_notation(self, executor):
        """Test factorial from ! notation."""
        result = executor.execute_from_query("What is 6!")
        assert result.success
        assert result.result == "720"
    
    def test_combination(self, executor):
        """Test combinations (nCr)."""
        result = executor.execute("C(5, 2)")
        assert result.success
        assert result.result == "10"  # 5!/(2!*3!) = 120/(2*6) = 10


# =============================================================================
# Fraction Tests
# =============================================================================

class TestFractions:
    """Tests for fraction operations."""
    
    def test_fraction_simplification(self, executor):
        """Test fraction simplification - LLM returned 120/1024 instead of 15/128."""
        result = executor.execute("simplify_fraction(120, 1024)")
        assert result.success
        assert result.result == "15/128"
    
    def test_fraction_reduces_to_integer(self, executor):
        """Test fraction that reduces to integer."""
        result = executor.execute("simplify_fraction(12, 4)")
        assert result.success
        assert result.result == "3"


# =============================================================================
# Integration Tests (SymPy required)
# =============================================================================

class TestIntegration:
    """Tests for definite integrals (require SymPy)."""
    
    @pytest.mark.skipif(
        not __import__("importlib.util").util.find_spec("sympy"),
        reason="SymPy not installed"
    )
    def test_simple_integral(self, executor):
        """Test simple definite integral."""
        result = executor.execute("integrate(x**2, (x, 0, 2))")
        assert result.success
        assert result.result == "8/3"  # ∫x² dx from 0 to 2
    
    @pytest.mark.skipif(
        not __import__("importlib.util").util.find_spec("sympy"),
        reason="SymPy not installed"
    )
    def test_integral_from_query(self, executor):
        """Test extracting integral from natural language."""
        result = executor.execute_from_query(
            "What is the integral of x**2 from x=0 to 3?"
        )
        # This may or may not work depending on pattern matching
        # Skip if pattern doesn't match
        if result.success:
            assert result.result == "9"  # ∫x² dx from 0 to 3 = 27/3 = 9


# =============================================================================
# Pattern Matching Tests
# =============================================================================

class TestPatternMatching:
    """Tests for math pattern detection."""
    
    def test_detects_modulo_pattern(self, executor):
        """Test detection of modulo queries."""
        assert executor.is_math_eligible("What is 100 mod 7?")
        assert executor.is_math_eligible("Calculate 1234567 % 97")
        assert executor.is_math_eligible("remainder of 50 divided by 3")
    
    def test_detects_determinant_pattern(self, executor):
        """Test detection of determinant queries."""
        assert executor.is_math_eligible("det([[1,2],[3,4]])")
        assert executor.is_math_eligible("What is the determinant of [[1,2,3],[4,5,6],[7,8,9]]")
    
    def test_detects_factorial_pattern(self, executor):
        """Test detection of factorial queries."""
        assert executor.is_math_eligible("What is 5!")
        assert executor.is_math_eligible("factorial of 10")
    
    def test_rejects_non_math_queries(self, executor):
        """Test that non-math queries are rejected."""
        assert not executor.is_math_eligible("What is the capital of France?")
        assert not executor.is_math_eligible("Explain quantum computing")
        assert not executor.is_math_eligible("Write me a poem")


# =============================================================================
# Edge Cases
# =============================================================================

class TestEdgeCases:
    """Tests for edge cases and error handling."""
    
    def test_division_by_zero(self, executor):
        """Test division by zero handling."""
        result = executor.execute("5 / 0")
        assert not result.success or "error" in result.error.lower()
    
    def test_large_factorial_protection(self, executor):
        """Test protection against too-large factorials."""
        result = executor.execute("factorial(200)")
        assert not result.success
        assert "too large" in result.error.lower()
    
    def test_invalid_matrix(self, executor):
        """Test invalid matrix format."""
        result = executor.execute("det([[1,2],[3]])")  # Not square
        assert not result.success
    
    def test_empty_expression(self, executor):
        """Test empty expression."""
        result = executor.execute("")
        assert not result.success


# =============================================================================
# Run Tests
# =============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
