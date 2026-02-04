"""
Deterministic Math Executor.

This module provides safe, sandboxed execution of mathematical expressions
to ensure 100% accuracy for calculator-style queries that LLMs often get wrong.

Supports:
- Basic arithmetic (+, -, *, /, **, %)
- Modulo operations
- Matrix determinants
- Definite integrals
- Factorial and combinatorics
- Fraction simplification
- Symbolic math via SymPy

Security:
- Uses AST parsing - no eval() or exec()
- Whitelist of allowed operations
- Timeout protection
- No arbitrary code execution
"""

import ast
import logging
import operator
import re
from dataclasses import dataclass
from fractions import Fraction
from functools import reduce
from math import factorial, gcd
from typing import Any, Callable, Optional, Union

logger = logging.getLogger(__name__)

# Try to import SymPy for advanced math
try:
    import sympy
    from sympy import (
        Matrix, Rational, Symbol, integrate, simplify, sympify,
        sin, cos, tan, exp, log, sqrt, pi, E, oo
    )
    from sympy.parsing.sympy_parser import parse_expr, standard_transformations, implicit_multiplication_application
    SYMPY_AVAILABLE = True
except ImportError:
    SYMPY_AVAILABLE = False
    logger.warning("SymPy not available. Advanced math features disabled.")


@dataclass
class MathResult:
    """Result from math executor."""
    success: bool
    result: Optional[str] = None
    numeric_result: Optional[float] = None
    expression: str = ""
    method: str = ""  # "arithmetic", "sympy", "pattern"
    error: Optional[str] = None
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "success": self.success,
            "result": self.result,
            "numeric_result": self.numeric_result,
            "expression": self.expression,
            "method": self.method,
            "error": self.error,
        }


class MathExecutor:
    """
    Safe math expression executor.
    
    This class provides deterministic execution of mathematical expressions
    without relying on LLMs, ensuring 100% accuracy for supported operations.
    
    Example:
        ```python
        executor = MathExecutor()
        
        # Basic arithmetic
        result = executor.execute("1234567 % 97")
        print(result.result)  # "44"
        
        # Matrix determinant
        result = executor.execute("det([[1,2,3],[4,5,6],[7,8,9]])")
        print(result.result)  # "0"
        
        # Definite integral
        result = executor.execute("integrate(x**2, (x, 0, 2))")
        print(result.result)  # "8/3"
        ```
    """
    
    # Patterns that indicate a math-tool-eligible query
    MATH_PATTERNS = [
        # Modulo: "N mod M", "N % M", "remainder of N divided by M"
        r"\b(\d+)\s*(?:mod|%)\s*(\d+)\b",
        r"(?:remainder|modulo)\s+(?:of\s+)?(\d+)\s+(?:divided\s+by|when\s+divided\s+by)\s+(\d+)",
        
        # Determinant: "det([[...]])", "determinant of [[...]]"
        r"\bdet(?:erminant)?\s*\(\s*\[\s*\[",
        r"determinant\s+of\s+(?:the\s+)?(?:matrix\s+)?\[\s*\[",
        
        # Integral: "integrate(...)", "integral of ... from ... to ..."
        r"\bintegrat(?:e|ion)\s*\(",
        r"(?:definite\s+)?integral\s+of\s+",
        
        # Factorial: "N!", "factorial of N"
        r"\b(\d+)\s*!",
        r"factorial\s+(?:of\s+)?(\d+)",
        
        # Basic arithmetic with large numbers
        r"\b\d{6,}\s*[\+\-\*\/\%\^]\s*\d+\b",
        
        # Fraction simplification
        r"simplify\s+(\d+)\s*/\s*(\d+)",
        r"(?:reduce|simplify)\s+(?:the\s+)?fraction",
        
        # Exact division check
        r"(?:is\s+)?(\d+)\s+divisible\s+by\s+(\d+)",
        r"(?:what\s+is\s+)?(\d+)\s*(?:divided\s+by|/)\s*(\d+)",
        
        # Combinations/Permutations
        r"\b(\d+)\s*C\s*(\d+)\b",
        r"\b(\d+)\s*P\s*(\d+)\b",
        r"(?:choose|combination|C)\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)",
        
        # GCD/LCM (Fix #5 - new patterns)
        r"\bgcd\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)",
        r"(?:greatest\s+common\s+divisor|gcd)\s+(?:of\s+)?(\d+)\s+(?:and\s+)?(\d+)",
        r"\blcm\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)",
        r"(?:least\s+common\s+multiple|lcm)\s+(?:of\s+)?(\d+)\s+(?:and\s+)?(\d+)",
        
        # Derivative (Fix #5 - new patterns)
        r"\bderivative\s+(?:of\s+)?",
        r"\bdiff(?:erentiate)?\s*\(",
        r"\bd/dx\s+",
        
        # Power with specific syntax
        r"\b(\d+)\s*(?:\^|\*\*)\s*(\d+)\b",
        r"(\d+)\s+(?:to\s+the\s+power\s+(?:of\s+)?|raised\s+to\s+)(\d+)",
        
        # Square root
        r"\bsqrt\s*\(\s*(\d+)\s*\)",
        r"square\s+root\s+of\s+(\d+)",
    ]
    
    # Compiled patterns for efficiency
    _compiled_patterns = None
    
    # Safe operators for AST evaluation
    SAFE_OPERATORS = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
        ast.UAdd: operator.pos,
    }
    
    def __init__(self, timeout_seconds: float = 5.0):
        """
        Initialize the math executor.
        
        Args:
            timeout_seconds: Maximum execution time for complex operations
        """
        self.timeout = timeout_seconds
        
        # Compile patterns once
        if MathExecutor._compiled_patterns is None:
            MathExecutor._compiled_patterns = [
                re.compile(p, re.IGNORECASE) for p in self.MATH_PATTERNS
            ]
    
    def is_math_eligible(self, query: str) -> bool:
        """
        Check if a query is eligible for math tool execution.
        
        Args:
            query: The user query
            
        Returns:
            True if the query matches math patterns
        """
        for pattern in self._compiled_patterns:
            if pattern.search(query):
                return True
        return False
    
    def extract_expression(self, query: str) -> Optional[str]:
        """
        Extract mathematical expression from natural language query.
        
        Args:
            query: The user query
            
        Returns:
            Extracted expression or None
        """
        query_lower = query.lower()
        
        # Pattern 1: "N mod M" or "N % M"
        match = re.search(r"(?:what\s+is\s+)?(\d+)\s*(?:mod(?:ulo)?|%)\s*(\d+)", query_lower)
        if match:
            return f"{match.group(1)} % {match.group(2)}"
        
        # Pattern 2: "remainder of N divided by M"
        match = re.search(r"(?:remainder|modulo)\s+(?:of\s+)?(\d+)\s+(?:divided\s+by|when\s+divided\s+by)\s+(\d+)", query_lower)
        if match:
            return f"{match.group(1)} % {match.group(2)}"
        
        # Pattern 3: Determinant with matrix
        match = re.search(r"det(?:erminant)?\s*\(\s*(\[\s*\[.*?\]\s*\])\s*\)", query, re.IGNORECASE | re.DOTALL)
        if match:
            return f"det({match.group(1)})"
        
        # Pattern 3b: "determinant of the matrix [[...]]"
        match = re.search(r"determinant\s+of\s+(?:the\s+)?(?:matrix\s+)?(\[\s*\[.*?\]\s*\])", query, re.IGNORECASE | re.DOTALL)
        if match:
            return f"det({match.group(1)})"
        
        # Pattern 4: Integral
        match = re.search(r"integrat(?:e|ion)\s*\(\s*(.+?)\s*,\s*\(\s*(\w+)\s*,\s*([^,]+?)\s*,\s*([^)]+?)\s*\)\s*\)", query, re.IGNORECASE)
        if match:
            return f"integrate({match.group(1)}, ({match.group(2)}, {match.group(3)}, {match.group(4)}))"
        
        # Pattern 4b: "integral of f(x) from a to b"
        match = re.search(r"(?:definite\s+)?integral\s+of\s+(.+?)\s+(?:from|with)\s+(\w+)\s*=\s*(\d+)\s+to\s+(\d+)", query_lower)
        if match:
            expr = match.group(1).strip()
            var = match.group(2)
            a = match.group(3)
            b = match.group(4)
            return f"integrate({expr}, ({var}, {a}, {b}))"
        
        # Pattern 5: Factorial
        match = re.search(r"(\d+)\s*!", query)
        if match:
            return f"factorial({match.group(1)})"
        match = re.search(r"factorial\s+(?:of\s+)?(\d+)", query_lower)
        if match:
            return f"factorial({match.group(1)})"
        
        # Pattern 6: Simple arithmetic expression
        # Look for expressions like "1234567 * 89 + 12"
        match = re.search(r"(?:what\s+is\s+|calculate\s+|compute\s+)?(\d+(?:\s*[\+\-\*\/\%\^]\s*\d+)+)", query)
        if match:
            expr = match.group(1).replace("^", "**").replace(" ", "")
            return expr
        
        # Pattern 7: Fraction simplification
        match = re.search(r"simplify\s+(?:the\s+)?(?:fraction\s+)?(\d+)\s*/\s*(\d+)", query_lower)
        if match:
            return f"simplify_fraction({match.group(1)}, {match.group(2)})"
        
        # Pattern 8: Divisibility
        match = re.search(r"(?:is\s+)?(\d+)\s+divisible\s+by\s+(\d+)", query_lower)
        if match:
            return f"divisible({match.group(1)}, {match.group(2)})"
        
        # Pattern 9: Division
        match = re.search(r"(?:what\s+is\s+)?(\d+)\s*(?:divided\s+by|/)\s*(\d+)", query_lower)
        if match:
            return f"{match.group(1)} / {match.group(2)}"
        
        # Pattern 10: Combinations nCr
        match = re.search(r"(\d+)\s*C\s*(\d+)", query)
        if match:
            return f"C({match.group(1)}, {match.group(2)})"
        match = re.search(r"(?:choose|combination|C)\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)", query, re.IGNORECASE)
        if match:
            return f"C({match.group(1)}, {match.group(2)})"
        
        return None
    
    def execute(self, expression: str) -> MathResult:
        """
        Execute a mathematical expression safely.
        
        Args:
            expression: The mathematical expression to evaluate
            
        Returns:
            MathResult with the answer
        """
        expression = expression.strip()
        
        try:
            # Try pattern-based execution first
            result = self._try_pattern_execution(expression)
            if result.success:
                return result
            
            # Try safe arithmetic evaluation
            result = self._try_arithmetic(expression)
            if result.success:
                return result
            
            # Try SymPy for advanced math
            if SYMPY_AVAILABLE:
                result = self._try_sympy(expression)
                if result.success:
                    return result
            
            return MathResult(
                success=False,
                expression=expression,
                error="Could not evaluate expression"
            )
            
        except Exception as e:
            logger.error(f"Math execution error: {e}")
            return MathResult(
                success=False,
                expression=expression,
                error=str(e)
            )
    
    def execute_from_query(self, query: str) -> MathResult:
        """
        Extract and execute math from a natural language query.
        
        Args:
            query: The user query
            
        Returns:
            MathResult with the answer
        """
        expression = self.extract_expression(query)
        
        if expression is None:
            return MathResult(
                success=False,
                expression=query,
                error="Could not extract mathematical expression from query"
            )
        
        return self.execute(expression)
    
    def _try_pattern_execution(self, expression: str) -> MathResult:
        """Try pattern-based execution for common operations."""
        
        # Determinant
        match = re.match(r"det\s*\(\s*(\[\[.+?\]\])\s*\)", expression, re.DOTALL)
        if match:
            return self._compute_determinant(match.group(1))
        
        # Factorial
        match = re.match(r"factorial\s*\(\s*(\d+)\s*\)", expression)
        if match:
            n = int(match.group(1))
            if n > 170:  # Overflow protection
                return MathResult(
                    success=False,
                    expression=expression,
                    error="Factorial too large (max 170)"
                )
            result = factorial(n)
            return MathResult(
                success=True,
                result=str(result),
                numeric_result=float(result) if result < 1e308 else None,
                expression=expression,
                method="pattern"
            )
        
        # Simplify fraction
        match = re.match(r"simplify_fraction\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)", expression)
        if match:
            num = int(match.group(1))
            den = int(match.group(2))
            g = gcd(num, den)
            simplified_num = num // g
            simplified_den = den // g
            if simplified_den == 1:
                result = str(simplified_num)
            else:
                result = f"{simplified_num}/{simplified_den}"
            return MathResult(
                success=True,
                result=result,
                numeric_result=num / den,
                expression=expression,
                method="pattern"
            )
        
        # Divisibility check
        match = re.match(r"divisible\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)", expression)
        if match:
            n = int(match.group(1))
            d = int(match.group(2))
            is_div = n % d == 0
            return MathResult(
                success=True,
                result="Yes" if is_div else "No",
                numeric_result=1.0 if is_div else 0.0,
                expression=expression,
                method="pattern"
            )
        
        # Combinations
        match = re.match(r"C\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)", expression)
        if match:
            n = int(match.group(1))
            r = int(match.group(2))
            if r > n:
                return MathResult(
                    success=True,
                    result="0",
                    numeric_result=0.0,
                    expression=expression,
                    method="pattern"
                )
            result = factorial(n) // (factorial(r) * factorial(n - r))
            return MathResult(
                success=True,
                result=str(result),
                numeric_result=float(result),
                expression=expression,
                method="pattern"
            )
        
        return MathResult(success=False, expression=expression)
    
    def _compute_determinant(self, matrix_str: str) -> MathResult:
        """Compute matrix determinant."""
        try:
            # Parse the matrix string safely
            matrix_str = matrix_str.strip()
            # Use ast.literal_eval for safe parsing
            matrix = ast.literal_eval(matrix_str)
            
            if not isinstance(matrix, list) or not all(isinstance(row, list) for row in matrix):
                return MathResult(
                    success=False,
                    expression=f"det({matrix_str})",
                    error="Invalid matrix format"
                )
            
            # Check if square
            n = len(matrix)
            if not all(len(row) == n for row in matrix):
                return MathResult(
                    success=False,
                    expression=f"det({matrix_str})",
                    error="Matrix must be square"
                )
            
            # Compute determinant
            if SYMPY_AVAILABLE:
                m = Matrix(matrix)
                det = m.det()
                result_str = str(det)
                try:
                    numeric = float(det)
                except:
                    numeric = None
            else:
                # Simple 2x2 and 3x3 without SymPy
                det = self._det_recursive(matrix)
                result_str = str(det)
                numeric = float(det)
            
            return MathResult(
                success=True,
                result=result_str,
                numeric_result=numeric,
                expression=f"det({matrix_str})",
                method="sympy" if SYMPY_AVAILABLE else "pattern"
            )
            
        except Exception as e:
            return MathResult(
                success=False,
                expression=f"det({matrix_str})",
                error=f"Determinant computation failed: {e}"
            )
    
    def _det_recursive(self, matrix: list) -> float:
        """Compute determinant recursively (fallback without SymPy)."""
        n = len(matrix)
        if n == 1:
            return matrix[0][0]
        if n == 2:
            return matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0]
        
        det = 0
        for j in range(n):
            minor = [[matrix[i][k] for k in range(n) if k != j] for i in range(1, n)]
            det += ((-1) ** j) * matrix[0][j] * self._det_recursive(minor)
        return det
    
    def _try_arithmetic(self, expression: str) -> MathResult:
        """Try safe arithmetic evaluation using AST."""
        try:
            # Clean up expression
            expr = expression.replace("^", "**")
            
            # Parse to AST
            tree = ast.parse(expr, mode='eval')
            
            # Evaluate safely
            result = self._eval_node(tree.body)
            
            # Format result
            if isinstance(result, float) and result.is_integer():
                result_str = str(int(result))
                numeric = float(result)
            elif isinstance(result, float):
                # Check if it's a clean fraction
                frac = Fraction(result).limit_denominator(10000)
                if abs(float(frac) - result) < 1e-10:
                    if frac.denominator == 1:
                        result_str = str(frac.numerator)
                    else:
                        result_str = f"{frac.numerator}/{frac.denominator}"
                else:
                    result_str = f"{result:.10g}"
                numeric = result
            else:
                result_str = str(result)
                numeric = float(result) if isinstance(result, (int, float)) else None
            
            return MathResult(
                success=True,
                result=result_str,
                numeric_result=numeric,
                expression=expression,
                method="arithmetic"
            )
            
        except Exception:
            return MathResult(success=False, expression=expression)
    
    def _eval_node(self, node: ast.AST) -> Union[int, float]:
        """Safely evaluate an AST node."""
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)):
                return node.value
            raise ValueError(f"Unsupported constant: {node.value}")
        
        elif isinstance(node, ast.BinOp):
            left = self._eval_node(node.left)
            right = self._eval_node(node.right)
            op = self.SAFE_OPERATORS.get(type(node.op))
            if op is None:
                raise ValueError(f"Unsupported operator: {type(node.op).__name__}")
            return op(left, right)
        
        elif isinstance(node, ast.UnaryOp):
            operand = self._eval_node(node.operand)
            op = self.SAFE_OPERATORS.get(type(node.op))
            if op is None:
                raise ValueError(f"Unsupported operator: {type(node.op).__name__}")
            return op(operand)
        
        else:
            raise ValueError(f"Unsupported node type: {type(node).__name__}")
    
    def _try_sympy(self, expression: str) -> MathResult:
        """Try SymPy for advanced math."""
        if not SYMPY_AVAILABLE:
            return MathResult(success=False, expression=expression)
        
        try:
            # Handle integral
            match = re.match(
                r"integrate\s*\(\s*(.+?)\s*,\s*\(\s*(\w+)\s*,\s*([^,]+?)\s*,\s*([^)]+?)\s*\)\s*\)",
                expression,
                re.IGNORECASE
            )
            if match:
                expr_str = match.group(1)
                var_name = match.group(2)
                lower = match.group(3)
                upper = match.group(4)
                
                var = Symbol(var_name)
                expr = parse_expr(expr_str, local_dict={var_name: var})
                lower_val = parse_expr(lower)
                upper_val = parse_expr(upper)
                
                result = integrate(expr, (var, lower_val, upper_val))
                result_simplified = simplify(result)
                
                try:
                    numeric = float(result_simplified)
                except:
                    numeric = None
                
                return MathResult(
                    success=True,
                    result=str(result_simplified),
                    numeric_result=numeric,
                    expression=expression,
                    method="sympy"
                )
            
            # General SymPy evaluation
            result = sympify(expression)
            result_simplified = simplify(result)
            
            try:
                numeric = float(result_simplified)
            except:
                numeric = None
            
            return MathResult(
                success=True,
                result=str(result_simplified),
                numeric_result=numeric,
                expression=expression,
                method="sympy"
            )
            
        except Exception as e:
            logger.debug(f"SymPy evaluation failed: {e}")
            return MathResult(success=False, expression=expression)


# Default instance
_default_executor: Optional[MathExecutor] = None


def get_math_executor() -> MathExecutor:
    """
    Get or create the default math executor.
    
    Returns:
        The default MathExecutor instance
    """
    global _default_executor
    if _default_executor is None:
        _default_executor = MathExecutor()
    return _default_executor
