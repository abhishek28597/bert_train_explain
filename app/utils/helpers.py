import pandas as pd
import torch
import numpy as np
from transformers import BertTokenizer


def load_imdb_data(data_file, limit=None):
    """
    Load IMDB dataset from CSV file.
    
    Args:
        data_file: Path to CSV file
        limit: Optional limit on number of samples to load
    
    Returns:
        texts: List of text strings
        labels: List of labels (0 for negative, 1 for positive)
    """
    df = pd.read_csv(data_file)
    texts = df['review'].tolist()
    labels = [1 if sentiment == "positive" else 0 for sentiment in df['sentiment'].tolist()]
    
    if limit:
        texts = texts[:limit]
        labels = labels[:limit]
    
    return texts, labels


def predict_sentiment(text, model, tokenizer, device, max_length=128):
    """
    Predict sentiment for a given text.
    
    Args:
        text: Input text string
        model: BERTClassifier model
        tokenizer: BertTokenizer instance
        device: torch device
        max_length: Maximum sequence length
    
    Returns:
        "positive" or "negative"
    """
    model.eval()
    encoding = tokenizer(
        text,
        return_tensors='pt',
        max_length=max_length,
        padding='max_length',
        truncation=True
    )
    input_ids = encoding['input_ids'].to(device)
    attention_mask = encoding['attention_mask'].to(device)

    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        _, preds = torch.max(outputs, dim=1)
    return "positive" if preds.item() == 1 else "negative"


def visualize_attention_html(explanation, original_text=None):
    """
    Generate HTML for visualizing token attributions with color gradient overlay.
    Deep red = high attribution, light red = low attribution.
    
    Args:
        explanation: Dictionary output from bert_explain() function
        original_text: Optional original text string for better display
    
    Returns:
        HTML string for visualization
    """
    tokens = explanation['tokens']
    attributions = explanation['attributions']
    
    # Normalize attributions using only content tokens (exclude CLS and SEP for better normalization)
    content_attributions = [
        attr for tok, attr in zip(tokens, attributions)
        if tok not in ['[CLS]', '[SEP]']
    ]
    
    if len(content_attributions) > 0:
        content_attributions_array = np.array(content_attributions)
        min_attr = content_attributions_array.min()
        max_attr = content_attributions_array.max()
        
        # Avoid division by zero
        if max_attr == min_attr:
            normalized_attrs = np.ones(len(attributions))
        else:
            # Normalize all tokens based on content token range
            attributions_array = np.array(attributions)
            normalized_attrs = (attributions_array - min_attr) / (max_attr - min_attr)
            # Clip to [0, 1] in case CLS/SEP are outside the range
            normalized_attrs = np.clip(normalized_attrs, 0, 1)
    else:
        normalized_attrs = np.ones(len(attributions))
    
    # Create HTML with color-coded tokens
    html_parts = ['<div style="font-family: monospace; font-size: 14px; line-height: 1.8; padding: 10px; background-color: #f5f5f5; border-radius: 5px;">']
    
    for idx, (token, norm_attr) in enumerate(zip(tokens, normalized_attrs)):
        # Handle special tokens
        display_token = token
        if token.startswith('##'):
            display_token = token[2:]  # Remove ## prefix for subword tokens
        elif token == '[CLS]':
            display_token = '[CLS]'
        elif token == '[SEP]':
            display_token = '[SEP]'
        elif token == '[PAD]':
            continue  # Skip padding tokens
        
        # For CLS and SEP tokens, use neutral gray styling (not part of gradient)
        if token in ['[CLS]', '[SEP]']:
            color = 'rgb(200, 200, 200)'  # Neutral gray
            text_color = 'black'
            font_weight = 'normal'
        else:
            # Convert normalized attribution to RGB color for content tokens
            # Deep red (high): rgb(220, 20, 60) -> Light red (low): rgb(255, 240, 240)
            # Interpolate between deep red and light red
            red = int(220 + (255 - 220) * (1 - norm_attr))  # 220 to 255
            green = int(20 + (240 - 20) * (1 - norm_attr))  # 20 to 240
            blue = int(60 + (240 - 60) * (1 - norm_attr))   # 60 to 240
            color = f'rgb({red}, {green}, {blue})'
            # Use white text for very dark backgrounds, black for light
            text_color = 'white' if norm_attr > 0.5 else 'black'
            font_weight = 'bold' if norm_attr > 0.7 else 'normal'
        
        html_parts.append(
            f'<span style="background-color: {color}; color: {text_color}; padding: 2px 4px; margin: 1px; border-radius: 3px; font-weight: {font_weight};" title="Attribution: {attributions[idx]:.4f}">{display_token}</span>'
        )
    
    html_parts.append('</div>')
    
    # Add legend
    legend_html = '''
    <div style="margin-top: 10px; font-family: sans-serif; font-size: 12px;">
        <strong>Attribution Gradient:</strong>
        <span style="background-color: rgb(220, 20, 60); color: white; padding: 2px 8px; margin: 0 2px; border-radius: 3px;">High</span>
        <span style="background-color: rgb(255, 200, 200); color: black; padding: 2px 8px; margin: 0 2px; border-radius: 3px;">Medium</span>
        <span style="background-color: rgb(255, 240, 240); color: black; padding: 2px 8px; margin: 0 2px; border-radius: 3px;">Low</span>
    </div>
    '''
    
    html_parts.append(legend_html)
    
    return ''.join(html_parts)

