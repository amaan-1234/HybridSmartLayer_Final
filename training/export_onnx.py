"""
ONNX Export Script for Query Complexity Classifier.

This script exports the trained DistilBERT router model to ONNX format
for faster inference (~5x speedup compared to PyTorch).

Features:
- Export to ONNX format with dynamic axes support
- Dynamic quantization for even faster inference
- Verification of exported model accuracy

Usage:
    python -m training.export_onnx
    
    # Custom paths
    python -m training.export_onnx --model-path ./models/calibrated_router --output-path ./models/onnx_router
"""

import argparse
import logging
from pathlib import Path
import numpy as np

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

logger = logging.getLogger(__name__)


def export_to_onnx(
    model_path: Path,
    output_path: Path,
    quantize: bool = True,
    verify: bool = True,
) -> dict:
    """
    Export the DistilBERT classifier to ONNX format.
    
    Args:
        model_path: Path to the trained PyTorch model directory
        output_path: Path to save the ONNX model
        quantize: Whether to apply dynamic quantization
        verify: Whether to verify the exported model
        
    Returns:
        Dictionary with export results and timing info
    """
    import time
    results = {}
    
    # Ensure output directory exists
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Load model and tokenizer
    logger.info(f"Loading model from {model_path}...")
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    
    # Set model to eval mode
    model.eval()
    
    # Create dummy input for tracing
    dummy_text = "What is the capital of France?"
    dummy_inputs = tokenizer(
        dummy_text,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=128,
    )
    
    # Define output paths
    onnx_path = output_path / "model.onnx"
    quantized_path = output_path / "model_quantized.onnx"
    
    # Export to ONNX
    logger.info("Exporting to ONNX format...")
    start_time = time.perf_counter()
    
    torch.onnx.export(
        model,
        (dummy_inputs["input_ids"], dummy_inputs["attention_mask"]),
        str(onnx_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
            "logits": {0: "batch_size"},
        },
        opset_version=14,
        do_constant_folding=True,
    )
    
    export_time = time.perf_counter() - start_time
    results["export_time_seconds"] = export_time
    results["onnx_path"] = str(onnx_path)
    logger.info(f"ONNX export completed in {export_time:.2f}s")
    
    # Get file sizes
    onnx_size_mb = onnx_path.stat().st_size / (1024 * 1024)
    results["onnx_size_mb"] = onnx_size_mb
    logger.info(f"ONNX model size: {onnx_size_mb:.2f} MB")
    
    # Apply quantization
    if quantize:
        logger.info("Applying dynamic quantization...")
        start_time = time.perf_counter()
        
        from onnxruntime.quantization import quantize_dynamic, QuantType
        
        quantize_dynamic(
            str(onnx_path),
            str(quantized_path),
            weight_type=QuantType.QUInt8,
        )
        
        quant_time = time.perf_counter() - start_time
        results["quantization_time_seconds"] = quant_time
        results["quantized_path"] = str(quantized_path)
        
        quantized_size_mb = quantized_path.stat().st_size / (1024 * 1024)
        results["quantized_size_mb"] = quantized_size_mb
        results["size_reduction_percent"] = (1 - quantized_size_mb / onnx_size_mb) * 100
        
        logger.info(f"Quantization completed in {quant_time:.2f}s")
        logger.info(f"Quantized model size: {quantized_size_mb:.2f} MB ({results['size_reduction_percent']:.1f}% reduction)")
    
    # Verify the exported model
    if verify:
        logger.info("Verifying exported model...")
        verification = verify_onnx_model(
            model_path=model_path,
            onnx_path=quantized_path if quantize else onnx_path,
            tokenizer=tokenizer,
        )
        results["verification"] = verification
    
    # Copy tokenizer files to output directory
    logger.info("Copying tokenizer files...")
    tokenizer.save_pretrained(output_path)
    
    logger.info(f"Export complete! Files saved to {output_path}")
    
    return results


def verify_onnx_model(
    model_path: Path,
    onnx_path: Path,
    tokenizer,
    num_samples: int = 10,
    tolerance: float = 1e-3,
) -> dict:
    """
    Verify that the ONNX model produces similar outputs to the PyTorch model.
    
    Args:
        model_path: Path to original PyTorch model
        onnx_path: Path to exported ONNX model
        tokenizer: Tokenizer instance
        num_samples: Number of test samples
        tolerance: Maximum allowed difference
        
    Returns:
        Dictionary with verification results
    """
    import onnxruntime as ort
    import torch
    import time
    
    # Load PyTorch model
    pytorch_model = AutoModelForSequenceClassification.from_pretrained(model_path)
    pytorch_model.eval()
    
    # Load ONNX model
    ort_session = ort.InferenceSession(
        str(onnx_path),
        providers=["CPUExecutionProvider"],
    )
    
    # Test queries
    test_queries = [
        "What is 2 + 2?",
        "Explain quantum entanglement in detail.",
        "Hello world",
        "What is the capital of France?",
        "Prove that the square root of 2 is irrational using proof by contradiction.",
        "How do I make coffee?",
        "Write a comprehensive analysis of the socioeconomic factors.",
        "What is AI?",
        "Calculate 15 * 23",
        "Describe the theory of relativity.",
    ][:num_samples]
    
    results = {
        "passed": True,
        "num_samples": len(test_queries),
        "pytorch_times_ms": [],
        "onnx_times_ms": [],
        "max_difference": 0.0,
        "predictions_match": 0,
    }
    
    for query in test_queries:
        # Tokenize
        inputs = tokenizer(
            query,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=128,
        )
        
        # PyTorch inference
        start_time = time.perf_counter()
        with torch.no_grad():
            pytorch_outputs = pytorch_model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
            )
        pytorch_time_ms = (time.perf_counter() - start_time) * 1000
        results["pytorch_times_ms"].append(pytorch_time_ms)
        
        pytorch_logits = pytorch_outputs.logits.numpy()
        
        # ONNX inference
        start_time = time.perf_counter()
        onnx_outputs = ort_session.run(
            None,
            {
                "input_ids": inputs["input_ids"].numpy(),
                "attention_mask": inputs["attention_mask"].numpy(),
            },
        )
        onnx_time_ms = (time.perf_counter() - start_time) * 1000
        results["onnx_times_ms"].append(onnx_time_ms)
        
        onnx_logits = onnx_outputs[0]
        
        # Compare outputs
        diff = np.abs(pytorch_logits - onnx_logits).max()
        results["max_difference"] = max(results["max_difference"], diff)
        
        # Check predictions match
        pytorch_pred = np.argmax(pytorch_logits)
        onnx_pred = np.argmax(onnx_logits)
        if pytorch_pred == onnx_pred:
            results["predictions_match"] += 1
        
        if diff > tolerance:
            results["passed"] = False
            logger.warning(f"Output difference {diff:.6f} exceeds tolerance {tolerance}")
    
    # Calculate averages
    results["avg_pytorch_time_ms"] = np.mean(results["pytorch_times_ms"])
    results["avg_onnx_time_ms"] = np.mean(results["onnx_times_ms"])
    results["speedup"] = results["avg_pytorch_time_ms"] / results["avg_onnx_time_ms"]
    results["prediction_accuracy"] = results["predictions_match"] / results["num_samples"]
    
    logger.info(f"Verification results:")
    logger.info(f"  - Predictions match: {results['predictions_match']}/{results['num_samples']}")
    logger.info(f"  - Max output difference: {results['max_difference']:.6f}")
    logger.info(f"  - PyTorch avg time: {results['avg_pytorch_time_ms']:.2f}ms")
    logger.info(f"  - ONNX avg time: {results['avg_onnx_time_ms']:.2f}ms")
    logger.info(f"  - Speedup: {results['speedup']:.2f}x")
    
    return results


def main():
    """Main entry point for ONNX export."""
    parser = argparse.ArgumentParser(description="Export router to ONNX format")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("./models/calibrated_router"),
        help="Path to trained PyTorch model",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path("./models/onnx_router"),
        help="Path to save ONNX model",
    )
    parser.add_argument(
        "--no-quantize",
        action="store_true",
        help="Skip quantization",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip verification",
    )
    
    args = parser.parse_args()
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    
    # Run export
    results = export_to_onnx(
        model_path=args.model_path,
        output_path=args.output_path,
        quantize=not args.no_quantize,
        verify=not args.no_verify,
    )
    
    print("\n" + "=" * 60)
    print("ONNX Export Summary")
    print("=" * 60)
    print(f"ONNX model: {results.get('onnx_path', 'N/A')}")
    print(f"ONNX size: {results.get('onnx_size_mb', 0):.2f} MB")
    
    if "quantized_path" in results:
        print(f"Quantized model: {results['quantized_path']}")
        print(f"Quantized size: {results.get('quantized_size_mb', 0):.2f} MB")
        print(f"Size reduction: {results.get('size_reduction_percent', 0):.1f}%")
    
    if "verification" in results:
        v = results["verification"]
        print(f"\nVerification:")
        print(f"  - Passed: {v.get('passed', False)}")
        print(f"  - Speedup: {v.get('speedup', 0):.2f}x")
        print(f"  - Prediction accuracy: {v.get('prediction_accuracy', 0) * 100:.1f}%")


if __name__ == "__main__":
    main()
