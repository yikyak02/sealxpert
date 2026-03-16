#!/usr/bin/env python3
"""
Script to auto-annotate PDF RFQs for training data generation.

Usage:
    python scripts/annotate_pdfs.py --pdf-dir data/raw_pdfs --output-dir data/labeled
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.extraction.annotator import auto_annotate_directory, RFQAnnotator


def main():
    parser = argparse.ArgumentParser(
        description="Auto-annotate RFQ PDFs for training"
    )
    parser.add_argument(
        "--pdf-dir",
        default="data/raw_pdfs",
        help="Directory containing PDF files"
    )
    parser.add_argument(
        "--output-dir",
        default="data/labeled",
        help="Directory to save annotations"
    )
    parser.add_argument(
        "--single",
        help="Process a single PDF file"
    )

    args = parser.parse_args()

    if args.single:
        # Process single file
        pdf_path = Path(args.single)
        if not pdf_path.exists():
            print(f"Error: File not found: {pdf_path}")
            sys.exit(1)

        annotator = RFQAnnotator()
        annotation = annotator.auto_annotate(str(pdf_path))

        # Validate
        issues = annotator.validate_annotation(annotation)
        if issues:
            print("Validation warnings:")
            for issue in issues:
                print(f"  - {issue}")

        # Print results
        print(f"\nExtracted {len(annotation.line_items)} line items:")
        for i, item in enumerate(annotation.line_items, 1):
            print(f"  {i}. [{item.impa_code}] {item.description[:50]}... "
                  f"Qty: {item.quantity} {item.unit}")

        # Save
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_file = output_dir / f"{pdf_path.stem}.json"
        annotation.save(str(output_file))
        print(f"\nSaved to: {output_file}")

    else:
        # Process directory
        pdf_dir = Path(args.pdf_dir)
        if not pdf_dir.exists():
            print(f"Error: Directory not found: {pdf_dir}")
            sys.exit(1)

        annotations = auto_annotate_directory(
            str(pdf_dir),
            args.output_dir
        )

        print(f"\nProcessed {len(annotations)} PDFs")
        total_items = sum(len(a.line_items) for a in annotations)
        print(f"Total line items extracted: {total_items}")


if __name__ == "__main__":
    main()
