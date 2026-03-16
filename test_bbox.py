#!/usr/bin/env python3
"""Test bounding box extraction."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.extraction.annotator import RFQAnnotator

def main():
    # Test bbox extraction on a file with IMPA codes
    annotator = RFQAnnotator()
    pdf_path = 'data/raw_pdfs/SINWA(0107PP)(9)-DERRICK.pdf'

    print('Testing bounding box extraction...\n')
    annotation = annotator.auto_annotate(pdf_path)
    print(f'Extracted {len(annotation.line_items)} line items\n')
    
    # Check first 3 items for bboxes
    for i, item in enumerate(annotation.line_items[:3], 1):
        print(f'{i}. IMPA:{item.impa_code} {item.description[:30]}...')
        has_impa = '✓' if item.impa_bbox else '✗'
        has_desc = '✓' if item.desc_bbox else '✗'
        has_qty = '✓' if item.qty_bbox else '✗'
        has_unit = '✓' if item.unit_bbox else '✗'
        print(f'   Bboxes: IMPA:{has_impa} Desc:{has_desc} Qty:{has_qty} Unit:{has_unit}')
        
    # Save one to check
    output_file = 'test_bbox_output.json'
    annotation.save(output_file)
    print(f'\nSaved to {output_file}')

if __name__ == '__main__':
    main()
