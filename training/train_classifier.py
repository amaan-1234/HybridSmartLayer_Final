"""
DistilBERT Classifier Training Script.

This script fine-tunes a DistilBERT model on the labeled query dataset
for query complexity classification.
"""

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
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


class QueryDataset(Dataset):
    """PyTorch Dataset for query complexity classification."""
    
    def __init__(
        self,
        queries: list[str],
        labels: list[int],
        tokenizer,
        max_length: int = 256,
    ):
        """
        Initialize the dataset.
        
        Args:
            queries: List of query strings
            labels: List of binary labels (0=simple, 1=complex)
            tokenizer: HuggingFace tokenizer
            max_length: Maximum sequence length
        """
        self.queries = queries
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.queries)
    
    def __getitem__(self, idx):
        query = self.queries[idx]
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            query,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label": torch.tensor(label, dtype=torch.long),
        }


def load_training_data(data_path: Path) -> tuple[list[str], list[int]]:
    """
    Load and prepare training data.
    
    Args:
        data_path: Path to the labeled parquet file
        
    Returns:
        Tuple of (queries, labels)
    """
    logger.info(f"Loading training data from: {data_path}")
    
    df = pd.read_parquet(data_path)
    
    queries = df["query"].tolist()
    labels = df["is_complex"].tolist()
    
    logger.info(
        f"Loaded {len(queries)} samples: "
        f"{sum(labels)} complex, {len(labels) - sum(labels)} simple"
    )
    
    return queries, labels


def train_epoch(
    model,
    dataloader: DataLoader,
    optimizer,
    scheduler,
    device: str,
) -> float:
    """
    Train for one epoch.
    
    Args:
        model: The model to train
        dataloader: Training data loader
        optimizer: Optimizer
        scheduler: Learning rate scheduler
        device: Device to train on
        
    Returns:
        Average loss for the epoch
    """
    model.train()
    total_loss = 0.0
    
    progress_bar = tqdm(dataloader, desc="Training")
    
    for batch in progress_bar:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)
        
        optimizer.zero_grad()
        
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )
        
        loss = outputs.loss
        total_loss += loss.item()
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        
        optimizer.step()
        scheduler.step()
        
        progress_bar.set_postfix({"loss": f"{loss.item():.4f}"})
    
    return total_loss / len(dataloader)


def evaluate(
    model,
    dataloader: DataLoader,
    device: str,
) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Evaluate the model.
    
    Args:
        model: The model to evaluate
        dataloader: Evaluation data loader
        device: Device to evaluate on
        
    Returns:
        Tuple of (accuracy, predictions, true_labels)
    """
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"]
            
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            
            probs = torch.softmax(outputs.logits, dim=1)
            preds = torch.argmax(probs, dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())  # Probability of complex class
    
    accuracy = accuracy_score(all_labels, all_preds)
    
    return accuracy, np.array(all_preds), np.array(all_labels), np.array(all_probs)


def main():
    """Main training function."""
    settings = get_settings()
    
    # Paths
    data_path = settings.data_dir / "processed" / "labeled_queries.parquet"
    output_path = settings.router_model_path
    
    # Hyperparameters
    batch_size = settings.training_batch_size
    num_epochs = settings.training_epochs
    learning_rate = settings.training_learning_rate
    max_length = 256
    model_name = "distilbert-base-uncased"
    
    # Device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")
    
    logger.info("=" * 60)
    logger.info("DistilBERT Classifier Training")
    logger.info("=" * 60)
    logger.info(f"Model: {model_name}")
    logger.info(f"Batch size: {batch_size}")
    logger.info(f"Epochs: {num_epochs}")
    logger.info(f"Learning rate: {learning_rate}")
    
    # Check if data exists
    if not data_path.exists():
        logger.error(
            f"Training data not found at {data_path}. "
            "Run prepare_dataset.py first."
        )
        return
    
    # Load data
    queries, labels = load_training_data(data_path)
    
    # Split data
    train_queries, val_queries, train_labels, val_labels = train_test_split(
        queries, labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )
    
    logger.info(f"Training samples: {len(train_queries)}")
    logger.info(f"Validation samples: {len(val_queries)}")
    
    # Initialize tokenizer and model
    logger.info(f"Loading tokenizer and model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
    )
    model.to(device)
    
    # Create datasets
    train_dataset = QueryDataset(train_queries, train_labels, tokenizer, max_length)
    val_dataset = QueryDataset(val_queries, val_labels, tokenizer, max_length)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    
    # Optimizer and scheduler
    optimizer = AdamW(model.parameters(), lr=learning_rate)
    total_steps = len(train_loader) * num_epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps,
    )
    
    # Training loop
    best_accuracy = 0.0
    best_model_state = None
    
    for epoch in range(num_epochs):
        logger.info(f"\n{'='*60}")
        logger.info(f"Epoch {epoch + 1}/{num_epochs}")
        logger.info("=" * 60)
        
        # Train
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, device)
        logger.info(f"Training loss: {train_loss:.4f}")
        
        # Evaluate
        accuracy, preds, true_labels, probs = evaluate(model, val_loader, device)
        f1 = f1_score(true_labels, preds, average="weighted")
        
        logger.info(f"Validation accuracy: {accuracy:.4f}")
        logger.info(f"Validation F1: {f1:.4f}")
        
        # Save best model
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model_state = model.state_dict().copy()
            logger.info(f"New best model! Accuracy: {accuracy:.4f}")
    
    # Load best model and save
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    # Final evaluation
    logger.info("\n" + "=" * 60)
    logger.info("Final Evaluation")
    logger.info("=" * 60)
    
    accuracy, preds, true_labels, probs = evaluate(model, val_loader, device)
    
    logger.info("\nClassification Report:")
    logger.info(classification_report(
        true_labels, preds,
        target_names=["Simple", "Complex"]
    ))
    
    # Save model (use safe_serialization=False to avoid Windows file lock issues)
    output_path.mkdir(parents=True, exist_ok=True)
    # First try to clear any existing files
    import shutil
    import gc
    gc.collect()  # Force garbage collection to release any file handles
    for f in output_path.glob("*.bin"):
        try:
            f.unlink()
        except:
            pass
    for f in output_path.glob("*.safetensors"):
        try:
            f.unlink()
        except:
            pass
    # Save using PyTorch format to avoid safetensors locking issues
    model.save_pretrained(output_path, safe_serialization=False)
    tokenizer.save_pretrained(output_path)
    
    # Save validation predictions for calibration
    val_results = pd.DataFrame({
        "query": val_queries,
        "true_label": val_labels,
        "predicted_label": preds.tolist(),
        "probability": probs.tolist(),
    })
    val_results_path = output_path / "validation_predictions.parquet"
    val_results.to_parquet(val_results_path, index=False)
    
    logger.info(f"\nModel saved to: {output_path}")
    logger.info(f"Validation predictions saved for calibration: {val_results_path}")
    logger.info(f"Best validation accuracy: {best_accuracy:.4f}")
    
    return model, tokenizer


if __name__ == "__main__":
    main()
