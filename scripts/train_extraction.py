#!/usr/bin/env python3
"""
Script to train the PDF extraction model.

Usage:
    python scripts/train_extraction.py --data-dir data/labeled --output-dir models/extraction
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.extraction.model import ExtractionModel
from src.extraction.dataset import RFQDataset


def main():
    parser = argparse.ArgumentParser(
        description="Train the RFQ extraction model"
    )
    parser.add_argument(
        "--data-dir",
        default="data/labeled",
        help="Directory containing labeled training data"
    )
    parser.add_argument(
        "--output-dir",
        default="models/extraction",
        help="Directory to save trained model"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Training batch size"
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=5e-5,
        help="Learning rate"
    )
    parser.add_argument(
        "--base-model",
        default="microsoft/layoutlmv3-base",
        help="Base model to fine-tune"
    )

    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        print(f"Error: Data directory not found: {data_dir}")
        print("\nPlease run annotation first:")
        print("  python scripts/annotate_pdfs.py --pdf-dir data/raw_pdfs")
        sys.exit(1)

    # Check for training data
    json_files = list(data_dir.glob("*.json"))
    if not json_files:
        print(f"Error: No annotation files found in {data_dir}")
        sys.exit(1)

    print(f"Found {len(json_files)} annotation files")

    # Create dataset
    print("\nLoading dataset...")
    try:
        train_dataset = RFQDataset(
            data_dir=str(data_dir),
            processor_name=args.base_model
        )
        print(f"Loaded {len(train_dataset)} training samples")
    except Exception as e:
        print(f"Error loading dataset: {e}")
        sys.exit(1)

    if len(train_dataset) < 10:
        print("\nWarning: Very few training samples. Consider annotating more PDFs.")
        print("Recommended minimum: 50-100 annotated PDFs")

    # Create model
    print(f"\nInitializing model from {args.base_model}...")
    model = ExtractionModel(base_model=args.base_model)

    # Train
    print("\nStarting training...")
    result = model.train(
        train_dataset=train_dataset,
        output_dir=args.output_dir,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate
    )

    print("\nTraining complete!")
    print(f"  Final loss: {result['train_loss']:.4f}")
    print(f"  Model saved to: {result['model_path']}")


if __name__ == "__main__":
    main()
