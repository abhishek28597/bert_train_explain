import os
import json
import torch
from torch import nn
from torch.utils.data import DataLoader
from transformers import BertTokenizer, AdamW, get_linear_schedule_with_warmup
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from tqdm import tqdm
import sys

# Add utils to path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
from utils.model import BERTClassifier
from utils.dataset import TextClassificationDataset
from utils.helpers import load_imdb_data


def train_epoch(model, data_loader, optimizer, scheduler, device):
    """Train for one epoch and return average loss and accuracy."""
    model.train()
    total_loss = 0
    predictions = []
    actual_labels = []
    num_batches = 0
    
    progress_bar = tqdm(data_loader, desc="Training", unit="batch", file=sys.stdout)
    for batch in progress_bar:
        optimizer.zero_grad()
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['label'].to(device)
        
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        loss = nn.CrossEntropyLoss()(outputs, labels)
        loss.backward()
        optimizer.step()
        scheduler.step()
        
        total_loss += loss.item()
        num_batches += 1
        avg_loss = total_loss / num_batches
        
        # Get predictions for accuracy
        _, preds = torch.max(outputs, dim=1)
        predictions.extend(preds.cpu().tolist())
        actual_labels.extend(labels.cpu().tolist())
        
        progress_bar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'avg_loss': f'{avg_loss:.4f}'
        })
    
    accuracy = accuracy_score(actual_labels, predictions)
    return avg_loss, accuracy


def evaluate(model, data_loader, device):
    """Evaluate model and return accuracy."""
    model.eval()
    predictions = []
    actual_labels = []
    
    with torch.no_grad():
        for batch in data_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)
            
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            _, preds = torch.max(outputs, dim=1)
            predictions.extend(preds.cpu().tolist())
            actual_labels.extend(labels.cpu().tolist())
    
    return accuracy_score(actual_labels, predictions)


def run_training(
    data_file,
    bert_model_name="bert-base-uncased",
    num_classes=2,
    max_length=128,
    batch_size=16,
    num_epochs=4,
    learning_rate=2e-5,
    data_limit=200,
    models_dir="models",
    progress_file="training_progress.json",
    metrics_file="training_metrics.json"
):
    """
    Run training and save progress/metrics to JSON files.
    
    Args:
        data_file: Path to CSV data file
        bert_model_name: BERT model name
        num_classes: Number of classes
        max_length: Maximum sequence length
        batch_size: Batch size
        num_epochs: Number of epochs
        learning_rate: Learning rate
        data_limit: Limit on number of data samples
        models_dir: Directory to save model checkpoints
        progress_file: JSON file to write training progress
        metrics_file: JSON file to write training metrics
    """
    # Initialize progress tracking
    progress = {
        "status": "running",
        "current_epoch": 0,
        "total_epochs": num_epochs,
        "current_batch": 0,
        "total_batches": 0,
        "current_loss": 0.0,
        "eta_seconds": 0
    }
    
    metrics = {
        "epochs": [],
        "train_loss": [],
        "val_loss": [],
        "train_accuracy": [],
        "val_accuracy": []
    }
    
    # Load data
    texts, labels = load_imdb_data(data_file, limit=data_limit)
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts, labels, test_size=0.2, random_state=42
    )
    
    # Setup tokenizer and datasets
    tokenizer = BertTokenizer.from_pretrained(bert_model_name)
    train_dataset = TextClassificationDataset(train_texts, train_labels, tokenizer, max_length)
    val_dataset = TextClassificationDataset(val_texts, val_labels, tokenizer, max_length)
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size)
    
    # Update progress with total batches
    progress["total_batches"] = len(train_dataloader)
    
    # Setup device and model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BERTClassifier(bert_model_name, num_classes).to(device)
    
    # Setup optimizer and scheduler
    optimizer = AdamW(model.parameters(), lr=learning_rate)
    total_steps = len(train_dataloader) * num_epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=0, num_training_steps=total_steps
    )
    
    # Create models directory
    os.makedirs(models_dir, exist_ok=True)
    
    # Track best validation accuracy
    best_val_accuracy = 0.0
    
    # Training loop
    for epoch in range(num_epochs):
        progress["current_epoch"] = epoch + 1
        progress["current_batch"] = 0
        progress["current_loss"] = 0.0
        
        # Write initial progress
        with open(progress_file, 'w') as f:
            json.dump(progress, f)
        
        # Train
        train_loss, train_acc = train_epoch(model, train_dataloader, optimizer, scheduler, device)
        progress["current_loss"] = float(train_loss)
        progress["current_batch"] = progress["total_batches"]
        
        # Evaluate
        val_acc = evaluate(model, val_dataloader, device)
        
        # Calculate validation loss (for metrics)
        model.eval()
        val_loss = 0.0
        val_count = 0
        with torch.no_grad():
            for batch in val_dataloader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['label'].to(device)
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = nn.CrossEntropyLoss()(outputs, labels)
                val_loss += loss.item()
                val_count += 1
        val_loss = val_loss / val_count if val_count > 0 else 0.0
        
        # Save metrics
        metrics["epochs"].append(epoch + 1)
        metrics["train_loss"].append(float(train_loss))
        metrics["val_loss"].append(float(val_loss))
        metrics["train_accuracy"].append(float(train_acc))
        metrics["val_accuracy"].append(float(val_acc))
        
        with open(metrics_file, 'w') as f:
            json.dump(metrics, f)
        
        # Save checkpoint
        checkpoint_path = os.path.join(models_dir, f"bert_classifier_epoch_{epoch + 1}.pth")
        torch.save(model.state_dict(), checkpoint_path)
        
        # Save best model
        if val_acc > best_val_accuracy:
            best_val_accuracy = val_acc
            best_checkpoint_path = os.path.join(models_dir, "bert_classifier_best.pth")
            torch.save(model.state_dict(), best_checkpoint_path)
        
        # Update and save progress
        progress["current_batch"] = progress["total_batches"]
        progress["current_loss"] = float(train_loss)
        with open(progress_file, 'w') as f:
            json.dump(progress, f)
    
    # Mark training as complete
    progress["status"] = "completed"
    with open(progress_file, 'w') as f:
        json.dump(progress, f)
    
    print(f"\nTraining completed! Best validation accuracy: {best_val_accuracy:.4f}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train BERT classifier")
    parser.add_argument("--data_file", type=str, required=True)
    parser.add_argument("--bert_model_name", type=str, default="bert-base-uncased")
    parser.add_argument("--num_epochs", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--data_limit", type=int, default=200)
    parser.add_argument("--models_dir", type=str, default="models")
    parser.add_argument("--progress_file", type=str, default="training_progress.json")
    parser.add_argument("--metrics_file", type=str, default="training_metrics.json")
    
    args = parser.parse_args()
    
    run_training(
        data_file=args.data_file,
        bert_model_name=args.bert_model_name,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        max_length=args.max_length,
        data_limit=args.data_limit,
        models_dir=args.models_dir,
        progress_file=args.progress_file,
        metrics_file=args.metrics_file
    )

