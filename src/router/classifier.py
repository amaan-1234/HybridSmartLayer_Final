"""
DistilBERT-based Query Complexity Classifier.

This module provides a fine-tuned DistilBERT model for classifying
query complexity (simple vs complex).

Supports both PyTorch and ONNX runtime for inference:
- ONNX provides ~5x speedup for inference (~50ms vs ~250ms)
- Automatically uses ONNX if quantized model is available
"""

import logging
import time
from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch
from torch import nn
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizer,
)

from config.settings import get_settings

logger = logging.getLogger(__name__)

# Try to import ONNX runtime
try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False
    logger.debug("ONNX Runtime not available, using PyTorch only")


class QueryComplexityClassifier:
    """
    DistilBERT-based classifier for query complexity.
    
    This classifier predicts whether a query is "simple" (suitable for small model)
    or "complex" (requires large model).
    
    Features:
    - Fine-tuned DistilBERT for fast inference
    - ONNX Runtime support for ~5x faster inference
    - Outputs probability scores (not just binary labels)
    - GPU acceleration when available
    - Easy save/load for model persistence
    
    Example:
        ```python
        classifier = QueryComplexityClassifier()
        
        # Get complexity probability
        prob = classifier.predict("What is 2+2?")  # Returns ~0.1 (simple)
        prob = classifier.predict("Prove the Riemann hypothesis")  # Returns ~0.9 (complex)
        ```
    """
    
    BASE_MODEL = "distilbert-base-uncased"
    
    def __init__(
        self,
        model_path: Optional[Path] = None,
        device: Optional[str] = None,
        use_onnx: bool = True,
        onnx_path: Optional[Path] = None,
    ):
        """
        Initialize the classifier.
        
        Args:
            model_path: Path to fine-tuned model. If None, uses base DistilBERT.
            device: Device to use ('cuda', 'cpu', or 'auto'). Defaults to auto.
            use_onnx: Whether to use ONNX Runtime if available. Defaults to True.
            onnx_path: Path to ONNX model directory. Defaults to ./models/onnx_router.
        """
        self.settings = get_settings()
        
        # Determine device
        if device is None or device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        logger.info(f"Using device: {self.device}")
        
        # Initialize model and tokenizer
        self._model: Optional[PreTrainedModel] = None
        self._tokenizer: Optional[PreTrainedTokenizer] = None
        self._model_path = model_path
        
        # ONNX configuration
        self._use_onnx = use_onnx
        self._onnx_path = onnx_path or Path("./models/onnx_router")
        self._onnx_session: Optional["ort.InferenceSession"] = None
        self._is_onnx_loaded = False
        
        # Model configuration
        self.max_length = 256
        self.num_labels = 2  # Binary classification: simple (0) vs complex (1)
        
        # Try to load ONNX model if requested and available
        if use_onnx and ONNX_AVAILABLE:
            self._try_load_onnx()
    
    def _try_load_onnx(self) -> bool:
        """
        Try to load the ONNX model for faster inference.
        
        Returns:
            True if ONNX model was loaded successfully
        """
        if not ONNX_AVAILABLE:
            return False
        
        # Check for quantized model first (faster), then regular ONNX
        quantized_path = self._onnx_path / "model_quantized.onnx"
        regular_path = self._onnx_path / "model.onnx"
        
        onnx_file = None
        if quantized_path.exists():
            onnx_file = quantized_path
            logger.info(f"Found quantized ONNX model: {onnx_file}")
        elif regular_path.exists():
            onnx_file = regular_path
            logger.info(f"Found ONNX model: {onnx_file}")
        
        if onnx_file is None:
            logger.info("No ONNX model found, will use PyTorch")
            return False
        
        try:
            # Create session options for optimized performance
            sess_options = ort.SessionOptions()
            sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            
            # Use CPU provider (GPU can be added if needed)
            providers = ["CPUExecutionProvider"]
            if "CUDAExecutionProvider" in ort.get_available_providers() and self.device == "cuda":
                providers.insert(0, "CUDAExecutionProvider")
            
            self._onnx_session = ort.InferenceSession(
                str(onnx_file),
                sess_options=sess_options,
                providers=providers,
            )
            self._is_onnx_loaded = True
            
            # Load tokenizer from ONNX path if available, otherwise from model path
            if (self._onnx_path / "tokenizer_config.json").exists():
                self._tokenizer = AutoTokenizer.from_pretrained(str(self._onnx_path))
            
            logger.info(f"ONNX model loaded successfully (providers: {providers})")
            return True
            
        except Exception as e:
            logger.warning(f"Failed to load ONNX model: {e}. Falling back to PyTorch.")
            self._is_onnx_loaded = False
            return False
    
    @property
    def is_using_onnx(self) -> bool:
        """Check if the classifier is using ONNX for inference."""
        return self._is_onnx_loaded
    
    @property
    def tokenizer(self) -> PreTrainedTokenizer:
        """Lazy load tokenizer."""
        if self._tokenizer is None:
            # First check ONNX path for tokenizer
            if self._onnx_path and (self._onnx_path / "tokenizer_config.json").exists():
                logger.info(f"Loading tokenizer from ONNX path: {self._onnx_path}")
                self._tokenizer = AutoTokenizer.from_pretrained(str(self._onnx_path))
            elif self._model_path and self._model_path.exists():
                logger.info(f"Loading tokenizer from: {self._model_path}")
                self._tokenizer = AutoTokenizer.from_pretrained(str(self._model_path))
            else:
                logger.info(f"Loading tokenizer from: {self.BASE_MODEL}")
                self._tokenizer = AutoTokenizer.from_pretrained(self.BASE_MODEL)
        return self._tokenizer
    
    @property
    def model(self) -> PreTrainedModel:
        """Lazy load PyTorch model (only if not using ONNX)."""
        if self._model is None:
            if self._model_path and self._model_path.exists():
                logger.info(f"Loading fine-tuned model from: {self._model_path}")
                self._model = AutoModelForSequenceClassification.from_pretrained(
                    str(self._model_path),
                    num_labels=self.num_labels,
                )
            else:
                logger.info(f"Loading base model: {self.BASE_MODEL}")
                self._model = AutoModelForSequenceClassification.from_pretrained(
                    self.BASE_MODEL,
                    num_labels=self.num_labels,
                )
            
            self._model.to(self.device)
            self._model.eval()
        
        return self._model
    
    def predict(
        self,
        query: Union[str, list[str]],
        return_logits: bool = False,
    ) -> Union[float, list[float], np.ndarray]:
        """
        Predict complexity probability for query(ies).
        
        Uses ONNX Runtime if available for ~5x faster inference.
        
        Args:
            query: Single query string or list of queries
            return_logits: If True, return raw logits instead of probabilities
            
        Returns:
            Probability of being "complex" (0.0-1.0) or list of probabilities
        """
        # Handle single query vs batch
        single_input = isinstance(query, str)
        queries = [query] if single_input else query
        
        # Use ONNX if loaded, otherwise use PyTorch
        if self._is_onnx_loaded:
            return self._predict_onnx(queries, single_input, return_logits)
        else:
            return self._predict_pytorch(queries, single_input, return_logits)
    
    def _predict_onnx(
        self,
        queries: list[str],
        single_input: bool,
        return_logits: bool,
    ) -> Union[float, list[float], np.ndarray]:
        """Predict using ONNX Runtime (~50ms inference)."""
        # Tokenize with numpy outputs for ONNX
        inputs = self.tokenizer(
            queries,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="np",
        )
        
        # Run ONNX inference
        logits = self._onnx_session.run(
            None,
            {
                "input_ids": inputs["input_ids"].astype(np.int64),
                "attention_mask": inputs["attention_mask"].astype(np.int64),
            },
        )[0]
        
        if return_logits:
            return logits[0] if single_input else logits
        
        # Convert to probabilities using softmax
        exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
        
        # Get probability of "complex" class (index 1)
        complex_probs = probs[:, 1]
        
        return float(complex_probs[0]) if single_input else complex_probs.tolist()
    
    def _predict_pytorch(
        self,
        queries: list[str],
        single_input: bool,
        return_logits: bool,
    ) -> Union[float, list[float], np.ndarray]:
        """Predict using PyTorch (~250ms inference)."""
        # Tokenize
        inputs = self.tokenizer(
            queries,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        
        # Move to device
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Forward pass
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
        
        if return_logits:
            result = logits.cpu().numpy()
            return result[0] if single_input else result
        
        # Convert to probabilities using softmax
        probs = torch.softmax(logits, dim=1)
        
        # Get probability of "complex" class (index 1)
        complex_probs = probs[:, 1].cpu().numpy()
        
        return float(complex_probs[0]) if single_input else complex_probs.tolist()
    
    def predict_with_confidence(
        self,
        query: str,
    ) -> dict:
        """
        Predict with full confidence information.
        
        Args:
            query: Query string
            
        Returns:
            Dict with 'simple_prob', 'complex_prob', 'prediction', 'confidence'
        """
        inputs = self.tokenizer(
            query,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=1)[0]
        
        simple_prob = float(probs[0].cpu())
        complex_prob = float(probs[1].cpu())
        
        return {
            "simple_prob": simple_prob,
            "complex_prob": complex_prob,
            "prediction": "complex" if complex_prob > 0.5 else "simple",
            "confidence": max(simple_prob, complex_prob),
        }
    
    def save(self, path: Path) -> None:
        """
        Save the model and tokenizer.
        
        Args:
            path: Directory to save to
        """
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        logger.info(f"Model saved to: {path}")
    
    def load(self, path: Path) -> None:
        """
        Load a saved model.
        
        Args:
            path: Directory to load from
        """
        self._model_path = path
        self._model = None  # Reset to trigger reload
        self._tokenizer = None
        _ = self.model  # Trigger load
        logger.info(f"Model loaded from: {path}")


class ComplexityClassifierForTraining(nn.Module):
    """
    PyTorch module wrapper for training the complexity classifier.
    
    This is used by the training script for fine-tuning DistilBERT
    on the labeled dataset.
    """
    
    def __init__(
        self,
        model_name: str = "distilbert-base-uncased",
        num_labels: int = 2,
        dropout_rate: float = 0.1,
    ):
        """
        Initialize the training module.
        
        Args:
            model_name: HuggingFace model name
            num_labels: Number of output classes
            dropout_rate: Dropout rate for regularization
        """
        super().__init__()
        
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_labels,
        )
        
        # Add dropout for regularization
        self.dropout = nn.Dropout(dropout_rate)
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ):
        """
        Forward pass.
        
        Args:
            input_ids: Tokenized input IDs
            attention_mask: Attention mask
            labels: Optional labels for loss computation
            
        Returns:
            Model outputs with loss (if labels provided)
        """
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )
        
        return outputs
    
    def save_pretrained(self, path: Path) -> None:
        """Save the underlying model."""
        self.model.save_pretrained(path)
    
    @classmethod
    def from_pretrained(cls, path: Path, **kwargs):
        """Load from a saved model."""
        instance = cls(**kwargs)
        instance.model = AutoModelForSequenceClassification.from_pretrained(path)
        return instance
