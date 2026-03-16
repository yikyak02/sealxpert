import json
from pathlib import Path
from collections import defaultdict

labeled_dir = Path('data/labeled')
json_files = list(labeled_dir.glob('*.json'))

print(f"Checking {len(json_files)} annotation files...\n")

files_with_duplicates = []
total_items_checked = 0

for json_file in sorted(json_files):
    with open(json_file) as f:
        data = json.load(f)
    
    line_items = data.get('line_items', [])
    if not line_items:
        continue
    
    total_items_checked += len(line_items)
    
    # Check for duplicate bboxes within this file
    unit_bboxes = []
    qty_bboxes = []
    
    for item in line_items:
        if item.get('unit_bbox'):
            unit_bboxes.append(tuple(item['unit_bbox']))
        if item.get('qty_bbox'):
            qty_bboxes.append(tuple(item['qty_bbox']))
    
    # Check for duplicates
    has_duplicate = False
    if len(unit_bboxes) != len(set(unit_bboxes)):
        has_duplicate = True
        print(f"❌ {json_file.name}")
        print(f"   Unit bbox duplicates: {len(unit_bboxes)} total, {len(set(unit_bboxes))} unique")
        
        # Find which are duplicated
        bbox_counts = defaultdict(list)
        for i, bbox in enumerate(unit_bboxes, 1):
            bbox_counts[bbox].append(i)
        
        for bbox, line_nums in bbox_counts.items():
            if len(line_nums) > 1:
                print(f"   Lines {line_nums} share bbox: {[round(c, 2) for c in bbox]}")
    
    if len(qty_bboxes) != len(set(qty_bboxes)):
        if not has_duplicate:
            print(f"❌ {json_file.name}")
            has_duplicate = True
        print(f"   Qty bbox duplicates: {len(qty_bboxes)} total, {len(set(qty_bboxes))} unique")
    
    if has_duplicate:
        files_with_duplicates.append(json_file.name)
        print()

print("="*60)
if files_with_duplicates:
    print(f"❌ Found {len(files_with_duplicates)} files with duplicate bboxes:")
    for fname in files_with_duplicates:
        print(f"   - {fname}")
else:
    print(f"✅ All {len(json_files)} files have unique bounding boxes!")
    print(f"✅ Checked {total_items_checked} total line items")
