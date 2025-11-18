# BERT Fine-tuning Web Application

A simple web application for training and explaining BERT models for sentiment classification. This application provides an intuitive interface for:

- **Training**: Configure hyperparameters and train BERT models with real-time progress tracking and visualization
- **Explanation**: Analyze how attention patterns evolve across training epochs

## Features

- Interactive training interface with configurable hyperparameters
- Real-time training progress with tqdm-style progress bar
- Live loss and accuracy curves during training
- Attention visualization across all training epochs
- Token-level attention heatmaps showing model focus

## Setup

### 1. Create Virtual Environment

```bash
cd app
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Prepare Data

Make sure your IMDB dataset CSV file is available. The default path is:
```
/Users/abhishekpatra/Desktop/bert_finetune/src/IMDB Dataset.csv
```

You can change this path in the training form.

### 4. Run the Application

```bash
python app.py
```

Or using uvicorn directly:

```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

The application will be available at `http://localhost:8000`

## Usage

### Training

1. Navigate to the Train page
2. Configure hyperparameters (or use defaults):
   - Data file path
   - BERT model name
   - Number of epochs
   - Batch size
   - Learning rate
   - Max sequence length
   - Data limit (number of samples)
3. Click "Start Training"
4. Monitor progress with the progress bar and live plots
5. After training completes, the "Explain" tab will appear

### Explanation

1. Navigate to the Explain page (available after training)
2. Enter text you want to analyze
3. Click "Explain"
4. View attention visualizations for each epoch, showing how the model's focus changes during training

## Cleanup After Experiments

After completing an experiment, you can clean up all generated files (model checkpoints, training state files, and cache) using the cleanup script:

### Basic Cleanup

Remove all model checkpoints and training state files:

```bash
cd app
python cleanup.py
```

### Advanced Options

**Keep the best model checkpoint:**
```bash
python cleanup.py --keep-best
```

**Keep Python cache directories:**
```bash
python cleanup.py --keep-cache
```

**Combine options:**
```bash
python cleanup.py --keep-best --keep-cache
```

### What Gets Cleaned

The cleanup script removes:
- All model checkpoint files (`*.pth`) from the `models/` directory
- Training state JSON files:
  - `training_progress.json`
  - `training_metrics.json`
  - `explanation_results.json`
- Python cache directories (`__pycache__/`) throughout the project

**Note:** It's recommended to run the cleanup script after each experiment to:
- Free up disk space (model files can be 400+ MB each)
- Ensure a clean state for the next experiment
- Prevent the application from showing previous training results

## Project Structure

```
app/
├── app.py                 # FastAPI application
├── train.py               # Training script
├── explain.py             # Explanation script
├── cleanup.py             # Cleanup script for experiments
├── requirements.txt       # Python dependencies
├── README.md             # This file
├── models/               # Model checkpoints (created during training)
├── static/
│   ├── css/
│   │   └── style.css    # Styling
│   └── js/
│       └── main.js      # Common JavaScript
├── templates/
│   ├── base.html        # Base template
│   ├── train.html       # Training page
│   └── explain.html     # Explanation page
└── utils/
    ├── model.py         # BERTClassifier model
    ├── dataset.py       # Dataset class
    └── helpers.py       # Helper functions
```

## Default Hyperparameters

- **BERT Model**: `bert-base-uncased`
- **Epochs**: 4
- **Batch Size**: 16
- **Learning Rate**: 2e-5
- **Max Length**: 128
- **Data Limit**: 200 samples

## Notes

- Model checkpoints are saved after each epoch in the `models/` directory
- Training progress and metrics are saved to JSON files for real-time updates
- The explain feature processes checkpoints sequentially to save memory
- The application uses polling (every 1.5 seconds) to update training progress
- **Important**: Run `python cleanup.py` after each experiment to clean up generated files and ensure a fresh start for the next experiment

## Troubleshooting

- **No models found**: Make sure training has completed at least one epoch
- **CUDA out of memory**: Reduce batch size or data limit
- **Port already in use**: Change the port in `app.py` or use `--port` with uvicorn

