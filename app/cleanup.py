#!/usr/bin/env python3
"""
Cleanup script for BERT fine-tuning experiments.

This script removes:
- Model checkpoint files (*.pth)
- Training state JSON files (training_progress.json, training_metrics.json, explanation_results.json)
- Python cache files (__pycache__ directories)

Usage:
    python cleanup.py [--keep-best] [--keep-cache]
    
Options:
    --keep-best    Keep the best model checkpoint (bert_classifier_best.pth)
    --keep-cache   Keep __pycache__ directories
"""

import os
import sys
import argparse
from pathlib import Path
import shutil


def cleanup_models(models_dir, keep_best=False):
    """Remove model checkpoint files."""
    models_path = Path(models_dir)
    if not models_path.exists():
        print(f"Models directory '{models_dir}' does not exist. Skipping...")
        return 0
    
    removed_count = 0
    total_size = 0
    
    # Find all .pth files
    model_files = list(models_path.glob("*.pth"))
    
    for model_file in model_files:
        # Skip best model if --keep-best is set
        if keep_best and model_file.name == "bert_classifier_best.pth":
            print(f"  Keeping: {model_file.name}")
            continue
        
        file_size = model_file.stat().st_size
        total_size += file_size
        model_file.unlink()
        removed_count += 1
        print(f"  Removed: {model_file.name} ({file_size / (1024*1024):.2f} MB)")
    
    if removed_count == 0:
        print("  No model files to remove.")
    else:
        print(f"  Removed {removed_count} model file(s) ({total_size / (1024*1024):.2f} MB total)")
    
    return removed_count


def cleanup_json_files(base_dir):
    """Remove training state JSON files."""
    json_files = [
        "training_progress.json",
        "training_metrics.json",
        "explanation_results.json"
    ]
    
    removed_count = 0
    base_path = Path(base_dir)
    
    for json_file in json_files:
        file_path = base_path / json_file
        if file_path.exists():
            file_path.unlink()
            removed_count += 1
            print(f"  Removed: {json_file}")
    
    if removed_count == 0:
        print("  No JSON state files to remove.")
    else:
        print(f"  Removed {removed_count} JSON file(s)")
    
    return removed_count


def cleanup_cache(base_dir, keep_cache=False):
    """Remove Python cache directories."""
    if keep_cache:
        print("  Skipping cache cleanup (--keep-cache specified)")
        return 0
    
    removed_count = 0
    base_path = Path(base_dir)
    
    # Find all __pycache__ directories
    for cache_dir in base_path.rglob("__pycache__"):
        if cache_dir.is_dir():
            shutil.rmtree(cache_dir)
            removed_count += 1
            print(f"  Removed: {cache_dir.relative_to(base_path)}")
    
    if removed_count == 0:
        print("  No cache directories to remove.")
    else:
        print(f"  Removed {removed_count} cache directory(ies)")
    
    return removed_count


def main():
    parser = argparse.ArgumentParser(
        description="Clean up BERT fine-tuning experiment files",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python cleanup.py                    # Remove all checkpoints and state files
  python cleanup.py --keep-best        # Keep best model, remove others
  python cleanup.py --keep-cache       # Keep __pycache__ directories
        """
    )
    parser.add_argument(
        "--keep-best",
        action="store_true",
        help="Keep the best model checkpoint (bert_classifier_best.pth)"
    )
    parser.add_argument(
        "--keep-cache",
        action="store_true",
        help="Keep __pycache__ directories"
    )
    parser.add_argument(
        "--models-dir",
        type=str,
        default="models",
        help="Path to models directory (default: models)"
    )
    
    args = parser.parse_args()
    
    # Get the directory where this script is located
    script_dir = Path(__file__).parent.absolute()
    
    print("=" * 60)
    print("BERT Fine-tuning Cleanup Script")
    print("=" * 60)
    print()
    
    # Cleanup models
    models_dir = script_dir / args.models_dir
    print(f"Cleaning model checkpoints in: {models_dir}")
    model_count = cleanup_models(models_dir, keep_best=args.keep_best)
    print()
    
    # Cleanup JSON files
    print(f"Cleaning training state files in: {script_dir}")
    json_count = cleanup_json_files(script_dir)
    print()
    
    # Cleanup cache
    print(f"Cleaning Python cache in: {script_dir}")
    cache_count = cleanup_cache(script_dir, keep_cache=args.keep_cache)
    print()
    
    # Summary
    print("=" * 60)
    print("Cleanup Summary:")
    print(f"  Model files removed: {model_count}")
    print(f"  JSON files removed: {json_count}")
    print(f"  Cache directories removed: {cache_count}")
    print("=" * 60)
    
    if model_count == 0 and json_count == 0 and cache_count == 0:
        print("\nNothing to clean up. All files are already removed.")
        return 1
    
    print("\nCleanup completed successfully!")
    return 0


if __name__ == "__main__":
    sys.exit(main())

