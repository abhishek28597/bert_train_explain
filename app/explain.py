import os
import json
import torch
import numpy as np
from transformers import BertTokenizer
import sys

# Add utils to path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
from utils.model import BERTClassifier
from utils.helpers import predict_sentiment


def bert_explain(model, text, tokenizer, device, n_layers=3, max_length=128):
    """
    Compute token attribution to CLS token from the last N layers.
    
    Args:
        model: BERTClassifier model
        text: Input text string
        tokenizer: BertTokenizer instance
        device: torch device
        n_layers: Number of last layers to use for attribution (default: 3)
        max_length: Maximum sequence length (default: 128)
    
    Returns:
        dict: Contains token attributions, tokens, and attention scores
    """
    model.eval()
    
    # Tokenize input
    encoding = tokenizer(
        text,
        return_tensors='pt',
        max_length=max_length,
        padding='max_length',
        truncation=True
    )
    input_ids = encoding['input_ids'].to(device)
    attention_mask = encoding['attention_mask'].to(device)
    
    # Get total number of layers
    total_layers = len(model.bert.encoder.layer)
    start_layer = max(0, total_layers - n_layers)
    
    # Forward pass with attention outputs
    with torch.no_grad():
        outputs = model.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_attentions=True
        )
        attentions = outputs.attentions  # Tuple of (batch_size, num_heads, seq_len, seq_len)
    
    # Extract attention from last N layers
    last_n_attentions = attentions[start_layer:]
    
    # Aggregate attention across layers and heads
    batch_size, num_heads, seq_len, _ = last_n_attentions[0].shape
    
    # Initialize attribution scores (one per token)
    token_attributions = torch.zeros(seq_len, device=device)
    
    # For each of the last N layers
    for layer_attention in last_n_attentions:
        # layer_attention shape: (batch_size, num_heads, seq_len, seq_len)
        # Average across heads
        avg_attention = layer_attention.mean(dim=1)  # (batch_size, seq_len, seq_len)
        
        # Extract attention FROM CLS token (row 0)
        cls_attention = avg_attention[0, 0, :]  # (seq_len,)
        
        # Add to cumulative attribution
        token_attributions += cls_attention
    
    # Average across layers
    token_attributions = token_attributions / len(last_n_attentions)
    
    # Convert to numpy for easier handling
    token_attributions = token_attributions.cpu().numpy()
    
    # Get token strings
    token_ids = input_ids[0].cpu().numpy()
    tokens = tokenizer.convert_ids_to_tokens(token_ids)
    
    # Filter out padding tokens
    valid_indices = attention_mask[0].cpu().numpy() == 1
    tokens = [tokens[i] for i in range(len(tokens)) if valid_indices[i]]
    attributions = [float(token_attributions[i]) for i in range(len(token_attributions)) if valid_indices[i]]
    
    # Exclude CLS and SEP tokens from top tokens calculation
    content_token_attr_pairs = [
        (tok, attr) for tok, attr in zip(tokens, attributions)
        if tok not in ['[CLS]', '[SEP]']
    ]
    content_token_attr_pairs.sort(key=lambda x: x[1], reverse=True)
    
    # Get top tokens (excluding CLS and SEP)
    top_tokens = content_token_attr_pairs[:10]  # Top 10 content tokens
    
    return {
        'tokens': tokens,
        'attributions': attributions,
        'top_tokens': [[tok, float(score)] for tok, score in top_tokens]
    }


def explain_across_epochs(
    text,
    models_dir="models",
    bert_model_name="bert-base-uncased",
    num_classes=2,
    max_length=128,
    n_layers=3,
    output_file="explanation_results.json"
):
    """
    Run explanation across all model checkpoints sequentially.
    
    Args:
        text: Input text to explain
        models_dir: Directory containing model checkpoints
        bert_model_name: BERT model name
        num_classes: Number of classes
        max_length: Maximum sequence length
        n_layers: Number of layers to use for attention
        output_file: JSON file to save results
    
    Returns:
        dict: Results for all epochs
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = BertTokenizer.from_pretrained(bert_model_name)
    
    results = {
        "text": text,
        "epochs": []
    }
    
    # Find all epoch checkpoints
    checkpoint_files = []
    for filename in os.listdir(models_dir):
        if filename.startswith("bert_classifier_epoch_") and filename.endswith(".pth"):
            epoch_num = int(filename.split("_")[-1].split(".")[0])
            checkpoint_files.append((epoch_num, os.path.join(models_dir, filename)))
    
    # Sort by epoch number
    checkpoint_files.sort(key=lambda x: x[0])
    
    if not checkpoint_files:
        raise ValueError(f"No epoch checkpoints found in {models_dir}")
    
    # Process each checkpoint sequentially
    for epoch_num, checkpoint_path in checkpoint_files:
        print(f"Processing epoch {epoch_num}...")
        
        # Load model
        model = BERTClassifier(bert_model_name, num_classes).to(device)
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        model.eval()
        
        # Get prediction
        sentiment = predict_sentiment(text, model, tokenizer, device, max_length)
        
        # Get explanation
        explanation = bert_explain(model, text, tokenizer, device, n_layers, max_length)
        
        # Store results
        epoch_result = {
            "epoch": epoch_num,
            "checkpoint": checkpoint_path,
            "prediction": sentiment,
            "tokens": explanation['tokens'],
            "attributions": explanation['attributions'],
            "top_tokens": explanation['top_tokens']
        }
        results["epochs"].append(epoch_result)
        
        # Clear model from memory
        del model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    
    # Save results
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Explain BERT predictions across epochs")
    parser.add_argument("--text", type=str, required=True)
    parser.add_argument("--models_dir", type=str, default="models")
    parser.add_argument("--bert_model_name", type=str, default="bert-base-uncased")
    parser.add_argument("--num_classes", type=int, default=2)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--n_layers", type=int, default=3)
    parser.add_argument("--output_file", type=str, default="explanation_results.json")
    
    args = parser.parse_args()
    
    explain_across_epochs(
        text=args.text,
        models_dir=args.models_dir,
        bert_model_name=args.bert_model_name,
        num_classes=args.num_classes,
        max_length=args.max_length,
        n_layers=args.n_layers,
        output_file=args.output_file
    )

