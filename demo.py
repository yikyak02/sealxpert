#!/usr/bin/env python3
"""
Demo script for the RFQ Processing System.

This script demonstrates the complete workflow:
1. Loading the product database
2. Processing an RFQ PDF
3. Extracting line items
4. Matching against database
5. Generating quotation
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from src.pipeline.processor import RFQProcessor


def main():
    print("=" * 70)
    print("SealXpert RFQ Processing System - Demo")
    print("=" * 70)

    # Configuration
    pricebook_path = "Sample Pricebook Rev 1.xlsx"
    pdf_path = "data/raw_pdfs/SINWA(0107PP)(9)-DERRICK.pdf"

    # Check files exist
    if not Path(pricebook_path).exists():
        print(f"Error: Pricebook not found: {pricebook_path}")
        sys.exit(1)

    if not Path(pdf_path).exists():
        # Try the other PDF
        pdf_path = "data/raw_pdfs/SINWA(0507MB)(11)-VK.pdf"
        if not Path(pdf_path).exists():
            print("Error: No sample PDF found")
            sys.exit(1)

    # Initialize
    print(f"\n1. Loading product database...")
    processor = RFQProcessor.quick_setup(pricebook_path)
    print("   Done!")

    # Process
    print(f"\n2. Processing RFQ: {pdf_path}")
    result = processor.process(pdf_path)
    print(f"   Done! (took {result.processing_time:.2f}s)")

    # Summary
    print(f"\n3. Extraction Summary:")
    print(f"   - Pages processed: {result.num_pages}")
    print(f"   - Line items extracted: {result.num_items_extracted}")

    summary = result.quotation.get('summary', {})
    print(f"\n4. Matching Summary:")
    print(f"   - Exact matches: {summary.get('exact_matches', 0)}")
    print(f"   - Similar matches: {summary.get('similar_matches', 0)}")
    print(f"   - Not found: {summary.get('not_found', 0)}")
    print(f"   - Subtotal: ${summary.get('subtotal', 0):.2f}")

    # Show detailed results
    print("\n" + "=" * 70)
    print("5. Detailed Results")
    print("=" * 70)

    # Show exact matches
    exact_matches = [i for i in result.quotation.get('line_items', [])
                    if i.get('match_status') == 'exact']
    if exact_matches:
        print("\nEXACT MATCHES:")
        for item in exact_matches[:5]:
            req = item.get('requested', {})
            matched = item.get('matched_product')
            print(f"\n  [{req.get('impa')}] {req.get('description', '')[:45]}...")
            print(f"    -> Matched: {matched.get('internal_code')} - "
                  f"{matched.get('internal_description', '')[:35]}")
            print(f"    -> {req.get('quantity')} x ${(item.get('unit_price') or 0):.2f} = "
                  f"${(item.get('total_price') or 0):.2f}")

    # Show similar matches
    similar_matches = [i for i in result.quotation.get('line_items', [])
                      if i.get('match_status') == 'similar']
    if similar_matches:
        print("\nSIMILAR MATCHES (suggested alternatives):")
        for item in similar_matches[:3]:
            req = item.get('requested', {})
            matched = item.get('matched_product')
            conf = item.get('confidence', 0)
            print(f"\n  [{req.get('impa')}] {req.get('description', '')[:45]}...")
            print(f"    -> Suggested ({conf:.0%}): {matched.get('internal_code')} - "
                  f"{matched.get('internal_description', '')[:35]}")

    # Show not found
    not_found = [i for i in result.quotation.get('line_items', [])
                if i.get('match_status') == 'not_found']
    if not_found:
        print(f"\nNOT FOUND ({len(not_found)} items):")
        for item in not_found[:3]:
            req = item.get('requested', {})
            print(f"  [{req.get('impa')}] {req.get('description', '')[:50]}...")

    print("\n" + "=" * 70)
    print("Demo complete!")
    print("=" * 70)

    # Save results
    output_path = f"demo_result.json"
    result.save(output_path)
    print(f"\nFull results saved to: {output_path}")


if __name__ == "__main__":
    main()
