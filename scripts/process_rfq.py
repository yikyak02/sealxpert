#!/usr/bin/env python3
"""
Process RFQ PDFs and generate quotations.

Usage:
    python scripts/process_rfq.py --pdf "SINWA(0107PP)(9)-DERRICK.pdf" --pricebook "Sample Pricebook Rev 1.xlsx"
"""

import argparse
import sys
import json
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pipeline.processor import RFQProcessor, process_rfq


def main():
    parser = argparse.ArgumentParser(
        description="Process RFQ PDFs and generate quotations"
    )
    parser.add_argument(
        "--pdf",
        required=True,
        help="Path to RFQ PDF file (or directory for batch)"
    )
    parser.add_argument(
        "--pricebook",
        default="Sample Pricebook Rev 1.xlsx",
        help="Path to pricebook Excel file"
    )
    parser.add_argument(
        "--output",
        help="Output file path (JSON)"
    )
    parser.add_argument(
        "--batch",
        action="store_true",
        help="Process all PDFs in directory"
    )
    parser.add_argument(
        "--model-dir",
        help="Directory containing trained extraction model (optional)"
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Minimal output"
    )

    args = parser.parse_args()

    # Validate inputs
    pdf_path = Path(args.pdf)
    pricebook_path = Path(args.pricebook)

    if not pricebook_path.exists():
        print(f"Error: Pricebook not found: {pricebook_path}")
        sys.exit(1)

    # Create processor
    print("Initializing processor...")
    processor = RFQProcessor.quick_setup(str(pricebook_path))

    if args.batch:
        # Batch processing
        if not pdf_path.is_dir():
            print(f"Error: {pdf_path} is not a directory")
            sys.exit(1)

        pdf_files = list(pdf_path.glob("*.pdf"))
        if not pdf_files:
            print(f"No PDF files found in {pdf_path}")
            sys.exit(1)

        print(f"Processing {len(pdf_files)} PDFs...")
        output_dir = args.output or "data/processed"

        results = processor.process_batch(
            [str(p) for p in pdf_files],
            output_dir=output_dir
        )

        print(f"\nProcessed {len(results)} PDFs")
        print(f"Results saved to: {output_dir}")

    else:
        # Single file processing
        if not pdf_path.exists():
            print(f"Error: PDF not found: {pdf_path}")
            sys.exit(1)

        if args.quiet:
            result = processor.process(str(pdf_path))
            if args.output:
                result.save(args.output)
                print(f"Results saved to: {args.output}")
            else:
                print(json.dumps(result.to_dict(), indent=2))
        else:
            result = processor.interactive_process(str(pdf_path))
            if args.output:
                result.save(args.output)
                print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    main()
