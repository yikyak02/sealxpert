#!/usr/bin/env python3
"""
Script to train/fine-tune the product matching embeddings.

Usage:
    python scripts/train_matching.py --pricebook "Sample Pricebook Rev 1.xlsx"
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.matching.embeddings import ProductEmbeddings
from src.utils.database import ProductDatabase


def main():
    parser = argparse.ArgumentParser(
        description="Train product matching embeddings"
    )
    parser.add_argument(
        "--pricebook",
        default="Sample Pricebook Rev 1.xlsx",
        help="Path to pricebook Excel file"
    )
    parser.add_argument(
        "--output-dir",
        default="models/matching",
        help="Directory to save embeddings"
    )
    parser.add_argument(
        "--fine-tune",
        action="store_true",
        help="Fine-tune embeddings on product pairs"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=5,
        help="Fine-tuning epochs"
    )
    parser.add_argument(
        "--num-pairs",
        type=int,
        default=2000,
        help="Number of training pairs to generate"
    )
    parser.add_argument(
        "--model",
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="Base embedding model"
    )

    args = parser.parse_args()

    pricebook_path = Path(args.pricebook)
    if not pricebook_path.exists():
        print(f"Error: Pricebook not found: {pricebook_path}")
        sys.exit(1)

    # Load database
    print(f"Loading database from {pricebook_path}...")
    database = ProductDatabase(str(pricebook_path))
    print(f"Loaded {len(database)} products")

    # Create embeddings
    print(f"\nInitializing embeddings model: {args.model}")
    embeddings = ProductEmbeddings(model_name=args.model)

    # Fine-tune if requested
    if args.fine_tune:
        print(f"\nGenerating {args.num_pairs} training pairs...")
        train_pairs = embeddings.generate_training_pairs(
            database,
            num_positive=args.num_pairs // 2,
            num_negative=args.num_pairs // 2
        )
        print(f"Generated {len(train_pairs)} pairs")

        print(f"\nFine-tuning for {args.epochs} epochs...")
        embeddings.fine_tune(
            train_pairs=train_pairs,
            output_dir=args.output_dir,
            epochs=args.epochs
        )

    # Build and save index
    print("\nBuilding embeddings index...")
    embeddings.build_index(database)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    embeddings.save(str(output_dir))

    print(f"\nEmbeddings saved to {output_dir}")

    # Test with a sample query
    print("\n" + "="*50)
    print("Testing similarity search...")
    test_queries = [
        "GLOVES WORKING COTTON",
        "BRUSH PAINT",
        "VALVE BRONZE"
    ]

    for query in test_queries:
        print(f"\nQuery: '{query}'")
        results = embeddings.search(query, top_k=3)
        for product, score in results:
            print(f"  {score:.3f} - [{product.impa}] {product.impa_description[:50]}")


if __name__ == "__main__":
    main()
