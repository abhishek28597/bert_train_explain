import os
import json
import threading
import subprocess
from pathlib import Path
from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from typing import Optional

app = FastAPI()

# Paths
BASE_DIR = Path(__file__).parent

# Mount static files
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")

# Setup templates
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

# Training state
training_state = {
    "is_running": False,
    "thread": None
}
MODELS_DIR = BASE_DIR / "models"
PROGRESS_FILE = BASE_DIR / "training_progress.json"
METRICS_FILE = BASE_DIR / "training_metrics.json"
EXPLANATION_FILE = BASE_DIR / "explanation_results.json"


class TrainingConfig(BaseModel):
    data_file: str
    bert_model_name: str = "bert-base-uncased"
    num_epochs: int = 4
    batch_size: int = 16
    learning_rate: float = 2e-5
    max_length: int = 128
    data_limit: int = 200


class ExplainRequest(BaseModel):
    text: str


def run_training_thread(config: TrainingConfig):
    """Run training in a separate thread."""
    import sys
    sys.path.insert(0, str(BASE_DIR))
    import train
    
    train.run_training(
        data_file=config.data_file,
        bert_model_name=config.bert_model_name,
        num_epochs=config.num_epochs,
        batch_size=config.batch_size,
        learning_rate=config.learning_rate,
        max_length=config.max_length,
        data_limit=config.data_limit,
        models_dir=str(MODELS_DIR),
        progress_file=str(PROGRESS_FILE),
        metrics_file=str(METRICS_FILE)
    )
    training_state["is_running"] = False


@app.get("/", response_class=HTMLResponse)
async def train_page(request: Request):
    """Serve the training page."""
    return templates.TemplateResponse("train.html", {"request": request})


@app.get("/explain", response_class=HTMLResponse)
async def explain_page(request: Request):
    """Serve the explanation page."""
    return templates.TemplateResponse("explain.html", {"request": request})


@app.post("/api/train/start")
async def start_training(config: TrainingConfig):
    """Start training with given configuration."""
    if training_state["is_running"]:
        return JSONResponse(
            {"error": "Training is already running"},
            status_code=400
        )
    
    # Create models directory if it doesn't exist
    MODELS_DIR.mkdir(exist_ok=True)
    
    # Reset progress files
    if PROGRESS_FILE.exists():
        PROGRESS_FILE.unlink()
    if METRICS_FILE.exists():
        METRICS_FILE.unlink()
    
    # Start training in background thread
    training_state["is_running"] = True
    thread = threading.Thread(target=run_training_thread, args=(config,))
    thread.daemon = True
    thread.start()
    training_state["thread"] = thread
    
    return {"status": "started", "message": "Training started successfully"}


@app.get("/api/train/status")
async def get_training_status():
    """Get current training status."""
    if not training_state["is_running"]:
        # Check if training completed - also verify model files exist
        if PROGRESS_FILE.exists():
            with open(PROGRESS_FILE, 'r') as f:
                progress = json.load(f)
            if progress.get("status") == "completed":
                # Verify that model files actually exist
                model_files = list(MODELS_DIR.glob("bert_classifier_epoch_*.pth"))
                if model_files or (MODELS_DIR / "bert_classifier_best.pth").exists():
                    return {
                        "is_running": False,
                        "completed": True,
                        "progress": progress
                    }
                # If models don't exist, treat as not completed
        return {
            "is_running": False,
            "completed": False,
            "progress": None
        }
    
    # Read progress file
    if PROGRESS_FILE.exists():
        with open(PROGRESS_FILE, 'r') as f:
            progress = json.load(f)
        return {
            "is_running": True,
            "completed": False,
            "progress": progress
        }
    
    return {
        "is_running": True,
        "completed": False,
        "progress": {
            "status": "initializing",
            "current_epoch": 0,
            "total_epochs": 0
        }
    }


@app.get("/api/train/plots")
async def get_training_plots():
    """Get training metrics for plotting."""
    if not METRICS_FILE.exists():
        return {
            "epochs": [],
            "train_loss": [],
            "val_loss": [],
            "train_accuracy": [],
            "val_accuracy": []
        }
    
    with open(METRICS_FILE, 'r') as f:
        metrics = json.load(f)
    
    return metrics


@app.post("/api/explain")
async def explain_text(request: ExplainRequest):
    """Run explanation across all checkpoints."""
    if not MODELS_DIR.exists() or not any(MODELS_DIR.glob("bert_classifier_epoch_*.pth")):
        return JSONResponse(
            {"error": "No trained models found. Please train the model first."},
            status_code=400
        )
    
    import sys
    sys.path.insert(0, str(BASE_DIR))
    import explain
    
    try:
        results = explain.explain_across_epochs(
            text=request.text,
            models_dir=str(MODELS_DIR),
            output_file=str(EXPLANATION_FILE)
        )
        return results
    except Exception as e:
        return JSONResponse(
            {"error": str(e)},
            status_code=500
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

