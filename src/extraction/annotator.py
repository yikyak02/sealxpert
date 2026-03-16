"""
Annotation tool for labeling RFQ PDFs for training.

This module provides utilities for creating labeled training data
for the PDF extraction model.
"""

import json
import re
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from .pdf_parser import PDFParser, TextBlock


@dataclass
class RFQLineItem:
    """Represents a single line item extracted from an RFQ."""

    line_number: Optional[int]
    impa_code: str
    description: str
    quantity: float
    unit: str

    # Bounding boxes for each field (for training)
    impa_bbox: Optional[List[float]] = None
    desc_bbox: Optional[List[float]] = None
    qty_bbox: Optional[List[float]] = None
    unit_bbox: Optional[List[float]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AnnotatedRFQ:
    """Represents a fully annotated RFQ document."""

    filename: str
    num_pages: int
    customer_name: Optional[str]
    line_items: List[RFQLineItem]
    raw_text: str

    # Metadata
    annotation_version: str = "1.0"
    annotator: Optional[str] = None
    notes: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            'filename': self.filename,
            'num_pages': self.num_pages,
            'customer_name': self.customer_name,
            'line_items': [item.to_dict() for item in self.line_items],
            'raw_text': self.raw_text,
            'annotation_version': self.annotation_version,
            'annotator': self.annotator,
            'notes': self.notes
        }

    def save(self, output_path: str):
        """Save annotation to JSON file."""
        with open(output_path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, json_path: str) -> 'AnnotatedRFQ':
        """Load annotation from JSON file."""
        with open(json_path, 'r') as f:
            data = json.load(f)

        line_items = [RFQLineItem(**item) for item in data['line_items']]
        return cls(
            filename=data['filename'],
            num_pages=data['num_pages'],
            customer_name=data.get('customer_name'),
            line_items=line_items,
            raw_text=data.get('raw_text', ''),
            annotation_version=data.get('annotation_version', '1.0'),
            annotator=data.get('annotator'),
            notes=data.get('notes')
        )


class RFQAnnotator:
    """
    Tool for annotating RFQ PDFs.

    Provides both automatic pre-annotation (using heuristics) and
    manual annotation support.
    """

    # Common patterns found in RFQs
    IMPA_PATTERN = re.compile(r'\b(\d{6})\b')  # 6-digit IMPA codes
    LINE_NUM_PATTERN = re.compile(r'^\s*(\d{1,3})\s*[\.\):]?\s*')  # Line numbers at start
    QTY_PATTERN = re.compile(r'\b(\d+(?:\.\d+)?)\s*$')  # Quantity at end of line
    QTY_WITH_UNIT_PATTERN = re.compile(r'\b(\d+(?:\.\d+)?)\s+([A-Z/]+)\s*$', re.IGNORECASE)
    
    UNIT_PATTERNS = [
        'PCS', 'PC', 'PCE', 'PIECE', 'PIECES',
        'SET', 'SETS',
        'DOZ', 'DOZEN',
        'PRS', 'PR', 'PAIR', 'PAIRS',
        'BTL', 'BOTTLE', 'BOTTLES',
        'TIN', 'TINS',
        'KGS', 'KG', 'KILOGRAM', 'KILOGRAMS',
        'MTR', 'METER', 'METERS', 'METRE', 'METRES',
        'RLS', 'ROLL', 'ROLLS',
        'SHT', 'SHEET', 'SHEETS',
        'CAN', 'CANS',
        'C/L', 'CARTON', 'CARTONS',
        'TUB', 'TUBE', 'TUBES',
        'PKT', 'PACKET', 'PACKETS', 'PACK', 'PACKS',
        'BOX', 'BOXES',
        'LENGTH', 'LENGTHS',
        'BAG', 'BAGS',
        'DRUM', 'DRUMS',
        'PAIL', 'PAILS',
        'JUG', 'JUGS',
        'LTR', 'LITER', 'LITERS', 'LITRE', 'LITRES',
        'GAL', 'GALLON', 'GALLONS',
        'EA', 'EACH'
    ]

    def __init__(self):
        self.current_pdf: Optional[PDFParser] = None
        self.current_annotation: Optional[AnnotatedRFQ] = None

    def auto_annotate(self, pdf_path: str) -> AnnotatedRFQ:
        """
        Automatically annotate an RFQ using heuristics.

        This provides a starting point that can be manually corrected.

        Args:
            pdf_path: Path to the PDF file.

        Returns:
            AnnotatedRFQ with extracted line items.
        """
        line_items = []
        raw_text_parts = []

        with PDFParser(pdf_path) as parser:
            self.current_pdf = parser  # Store for bbox extraction
            num_pages = parser.num_pages

            for page_num in range(num_pages):
                # Try table extraction first (more reliable for structured RFQs)
                tables = parser.extract_tables(page_num)

                if tables:
                    items = self._extract_from_tables(tables, page_num)
                    line_items.extend(items)
                else:
                    # Fall back to text-based extraction
                    words = parser.extract_words(page_num)
                    items = self._extract_from_text(words, page_num)
                    line_items.extend(items)

                # Collect raw text
                blocks = parser.extract_text_blocks(page_num)
                raw_text_parts.append('\n'.join(b.text for b in blocks))

            filename = Path(pdf_path).name
            self.current_pdf = None  # Clear after processing

        # Try to extract customer name from filename or content
        customer_name = self._extract_customer_name(filename, raw_text_parts)

        annotation = AnnotatedRFQ(
            filename=filename,
            num_pages=num_pages,
            customer_name=customer_name,
            line_items=line_items,
            raw_text='\n\n'.join(raw_text_parts)
        )

        self.current_annotation = annotation
        return annotation

    def _extract_from_tables(
        self, tables: List[Any], page_num: int
    ) -> List[RFQLineItem]:
        """Extract line items from tables."""
        items = []
        
        # Get word-level bounding boxes from the same page for bbox extraction
        if self.current_pdf:
            words = self.current_pdf.extract_words(page_num)
        else:
            words = []

        for table in tables:
            for row in table.rows:
                if not row or len(row) < 3:
                    continue

                # Skip header rows
                row_text = ' '.join(str(cell) for cell in row if cell)
                if any(header in row_text.upper() for header in
                       ['DESCRIPTION', 'IMPA', 'QUANTITY', 'ITEM']):
                    continue

                item = self._parse_table_row(row, words)
                if item:
                    items.append(item)

        return items

    def _parse_table_row(self, row: List[str], words: List[TextBlock] = None) -> Optional[RFQLineItem]:
        """Parse a table row into an RFQLineItem."""
        # Clean up row
        row = [str(cell).strip() if cell else '' for cell in row]

        # Skip empty rows
        if not any(row):
            return None

        # Find IMPA code (6-digit number)
        impa_code = ''
        description = None
        quantity = None
        unit = None
        line_number = None

        for i, cell in enumerate(row):
            # Check for IMPA code
            impa_match = self.IMPA_PATTERN.search(cell)
            if impa_match and not impa_code:
                impa_code = impa_match.group(1)

                # Check if line number is in the same cell
                line_match = re.match(r'^(\d{1,3})\s+' + impa_code, cell)
                if line_match:
                    line_number = int(line_match.group(1))
                continue

            # Check for line number (1-3 digit number at start)
            if i == 0 and re.match(r'^\d{1,3}$', cell):
                try:
                    ln = int(cell)
                    if ln <= 200:  # Reasonable line number
                        line_number = ln
                except ValueError:
                    pass
                continue

            # Check for unit
            cell_upper = cell.upper()
            for unit_pattern in self.UNIT_PATTERNS:
                if cell_upper == unit_pattern or (len(cell_upper) <= 10 and unit_pattern in cell_upper):
                    unit = unit_pattern
                    break
            if unit:
                continue

            # Check for quantity (numeric value)
            try:
                val = float(cell.replace(',', ''))
                if 0 < val < 100000:  # Reasonable quantity range
                    quantity = val
                continue
            except ValueError:
                pass

            # Remaining text is likely description (take longest one)
            if len(cell) > 5:
                if not description or len(cell) > len(description):
                    description = cell

        # Extract bounding boxes from words if available
        # First, determine spatial filtering to get words for THIS row only
        impa_bbox = None
        desc_bbox = None
        qty_bbox = None
        unit_bbox = None
        
        if words:
            # Find anchor word (line number) to determine the y-coordinate range for this row
            # Line numbers are typically in the leftmost column (x < 150)
            anchor_y = None
            for word in words:
                if line_number and word.text == str(line_number) and word.bbox[0] < 150:
                    anchor_y = word.bbox[1]  # y0 coordinate
                    break
            
            # If no line number found, try to find any word from the description
            if anchor_y is None and description:
                first_desc_word = description.split()[0] if description.split() else ''
                if first_desc_word:
                    for word in words:
                        if word.text == first_desc_word:
                            anchor_y = word.bbox[1]
                            break
            
            # Filter words to those near this y-coordinate (within 10 points)
            row_words = words
            if anchor_y is not None:
                row_words = [w for w in words if abs(w.bbox[1] - anchor_y) < 10]
            
            # NOW reconstruct description from filtered row_words to ensure proper spacing
            # (Table extractors often concatenate text without spaces)
            if line_number and description:
                desc_word_texts = []
                found_line_num = False
                
                # Find words between line number and quantity/unit within THIS ROW
                for word in row_words:
                    # Find line number first
                    if not found_line_num:
                        if word.text == str(line_number):
                            found_line_num = True
                        continue
                    
                    # Stop at quantity
                    if quantity:
                        try:
                            word_val = float(word.text.replace(',', ''))
                            if 0 < word_val < 100000 and abs(word_val - quantity) < 0.01:
                                break
                        except ValueError:
                            pass
                    
                    # Stop at unit
                    if unit and unit in word.text.upper():
                        break
                    
                    # Collect words for description
                    if word.text.strip():
                        desc_word_texts.append(word.text)
                
                # Use reconstructed description if we got words
                if desc_word_texts:
                    description = ' '.join(desc_word_texts)
                    # Clean up noise
                    description = re.sub(r'\s+', ' ', description)
                    description = re.sub(r'EQUIPMENT DATA:.*$', '', description, flags=re.IGNORECASE).strip()
                    description = re.sub(r'EQUIPMENT:.*$', '', description, flags=re.IGNORECASE).strip()
            
            # Extract bounding boxes from the filtered row_words
            desc_words = []
            for word in row_words:
                word_text = word.text.upper()
                
                # IMPA code bbox
                if not impa_bbox and impa_code and impa_code in word.text:
                    impa_bbox = list(word.bbox)
                
                # Unit bbox
                if not unit_bbox and unit and unit in word_text:
                    unit_bbox = list(word.bbox)
                
                # Quantity bbox
                if not qty_bbox and quantity:
                    try:
                        word_val = float(word.text.replace(',', ''))
                        if abs(word_val - quantity) < 0.01:
                            qty_bbox = list(word.bbox)
                    except ValueError:
                        pass
                
                # Collect description words (for bbox)
                if description and word.text in description:
                    desc_words.append(word)
            
            # Merge description bboxes
            if desc_words:
                x0 = min(w.bbox[0] for w in desc_words)
                y0 = min(w.bbox[1] for w in desc_words)
                x1 = max(w.bbox[2] for w in desc_words)
                y1 = max(w.bbox[3] for w in desc_words)
                desc_bbox = [x0, y0, x1, y1]

        # Validate we have minimum required fields
        # Either IMPA code OR (line number AND description)
        if impa_code:
            # Has IMPA code
            return RFQLineItem(
                line_number=line_number,
                impa_code=impa_code,
                description=description or '',
                quantity=quantity or 0,
                unit=unit or 'PCS',
                impa_bbox=impa_bbox,
                desc_bbox=desc_bbox,
                qty_bbox=qty_bbox,
                unit_bbox=unit_bbox
            )
        elif line_number and description and len(description) > 3:
            # No IMPA but has line number and description
            return RFQLineItem(
                line_number=line_number,
                impa_code='',
                description=description,
                quantity=quantity or 1.0,
                unit=unit or 'PCS',
                impa_bbox=impa_bbox,
                desc_bbox=desc_bbox,
                qty_bbox=qty_bbox,
                unit_bbox=unit_bbox
            )

        return None

    def _extract_from_text(
        self, words: List[TextBlock], page_num: int
    ) -> List[RFQLineItem]:
        """Extract line items from raw text (fallback method)."""
        items = []

        # Group words by y-coordinate (same line)
        lines = self._group_words_by_line(words)

        for line_words in lines:
            line_text = ' '.join(w.text for w in line_words)
            
            # Try IMPA-based parsing first
            item = self._parse_text_line(line_text, line_words)
            if item:
                items.append(item)
                continue
            
            # Fallback: Try line-number-based parsing (for RFQs without IMPA)
            item = self._parse_line_without_impa(line_text, line_words)
            if item:
                items.append(item)

        return items

    def _group_words_by_line(
        self, words: List[TextBlock], tolerance: float = 5.0
    ) -> List[List[TextBlock]]:
        """Group words that are on the same line."""
        if not words:
            return []

        # Sort by y-coordinate
        sorted_words = sorted(words, key=lambda w: (w.y0, w.x0))

        lines = []
        current_line = [sorted_words[0]]
        current_y = sorted_words[0].y0

        for word in sorted_words[1:]:
            if abs(word.y0 - current_y) <= tolerance:
                current_line.append(word)
            else:
                # Sort current line by x-coordinate
                current_line.sort(key=lambda w: w.x0)
                lines.append(current_line)
                current_line = [word]
                current_y = word.y0

        if current_line:
            current_line.sort(key=lambda w: w.x0)
            lines.append(current_line)

        return lines

    def _parse_text_line(
        self, line_text: str, words: List[TextBlock]
    ) -> Optional[RFQLineItem]:
        """Parse a text line into an RFQLineItem."""
        # Find IMPA code
        impa_match = self.IMPA_PATTERN.search(line_text)
        if not impa_match:
            return None

        impa_code = impa_match.group(1)

        # Find quantity (look for number pattern)
        qty_match = self.QTY_PATTERN.search(line_text)
        quantity = float(qty_match.group(1)) if qty_match else 0

        # Find unit
        unit = 'PCS'
        for u in self.UNIT_PATTERNS:
            if u in line_text.upper():
                unit = u
                break

        # Description is text between IMPA and quantity/unit
        description = line_text
        if impa_match:
            description = line_text[impa_match.end():].strip()
        # Remove quantity and unit from description
        for pattern in [str(int(quantity)), str(quantity), unit]:
            description = description.replace(pattern, '').strip()
        
        # Reconstruct description from word objects to ensure proper spacing
        # (Some PDFs don't have explicit spaces in text extraction)
        if words and impa_match:
            desc_word_texts = []
            impa_found = False
            for word in words:
                if impa_code in word.text:
                    impa_found = True
                    continue
                if impa_found:
                    # Stop at quantity or unit
                    if (qty_match and qty_match.group(1) in word.text) or unit in word.text.upper():
                        break
                    if word.text:
                        desc_word_texts.append(word.text)
            
            if desc_word_texts:
                description = ' '.join(desc_word_texts)

        # Extract bounding boxes
        impa_bbox = None
        desc_bbox = None
        qty_bbox = None
        unit_bbox = None
        
        # Find anchor y-coordinate from IMPA code to filter words for this line
        anchor_y = None
        for word in words:
            if impa_code in word.text:
                anchor_y = word.bbox[1]  # y0 coordinate
                break
        
        # Filter words to those near the anchor y-coordinate (within 10 points)
        row_words = words
        if anchor_y is not None:
            row_words = [w for w in words if abs(w.bbox[1] - anchor_y) < 10]
        
        for word in row_words:
            word_text = word.text.upper()
            
            # IMPA code bbox
            if not impa_bbox and impa_code in word.text:
                impa_bbox = list(word.bbox)
            
            # Unit bbox
            if not unit_bbox and unit in word_text:
                unit_bbox = list(word.bbox)
            
            # Quantity bbox
            if not qty_bbox and qty_match and qty_match.group(1) in word.text:
                qty_bbox = list(word.bbox)
        
        # Description bbox: merge all words between IMPA and quantity
        desc_words = []
        impa_found = False
        for word in row_words:
            if impa_code in word.text:
                impa_found = True
                continue
            if impa_found:
                # Stop at quantity or unit
                if (qty_match and qty_match.group(1) in word.text) or unit in word.text.upper():
                    break
                desc_words.append(word)
        
        if desc_words:
            # Merge bounding boxes
            x0 = min(w.bbox[0] for w in desc_words)
            y0 = min(w.bbox[1] for w in desc_words)
            x1 = max(w.bbox[2] for w in desc_words)
            y1 = max(w.bbox[3] for w in desc_words)
            desc_bbox = [x0, y0, x1, y1]

        return RFQLineItem(
            line_number=None,
            impa_code=impa_code,
            description=description,
            quantity=quantity,
            unit=unit,
            impa_bbox=impa_bbox,
            desc_bbox=desc_bbox,
            qty_bbox=qty_bbox,
            unit_bbox=unit_bbox
        )

    def _parse_line_without_impa(
        self, line_text: str, words: List[TextBlock]
    ) -> Optional[RFQLineItem]:
        """
        Parse a text line that doesn't have an IMPA code.
        
        Uses line number, quantity, and unit patterns to identify line items.
        """
        # Skip header lines
        header_keywords = ['DESCRIPTION', 'QUANTITY', 'UNIT', 'ITEM', 'QTY', 'IMPA', 
                          'MATERIAL', 'PART', 'MAKER', 'REMARK', 'REF', 'CUSTOMER']
        if any(keyword in line_text.upper() for keyword in header_keywords):
            # Check if line has actual content beyond headers
            if len(line_text.split()) <= 5:
                return None
        
        # Skip footer/signature lines
        footer_keywords = ['REGARDS', 'THANK YOU', 'BEST', 'SINCERELY', 'PHONE', 
                          'EMAIL', 'TEL:', 'FAX:', 'EXECUTIVE', '@']
        if any(keyword in line_text.upper() for keyword in footer_keywords):
            return None
        
        # Look for line number at the start
        line_match = self.LINE_NUM_PATTERN.match(line_text)
        if not line_match:
            return None
        
        line_number = int(line_match.group(1))
        
        # Skip if line number is too large (likely not a line number)
        if line_number > 200:
            return None
        
        # Remove line number from text
        remaining_text = line_text[line_match.end():].strip()
        
        # Need at least some description
        if len(remaining_text) < 5:
            return None
        
        # Extract quantity and unit (usually at the end)
        quantity = 1.0  # Default
        unit = 'PCS'     # Default
        description = remaining_text
        
        # Try to find quantity with unit pattern first
        qty_unit_match = self.QTY_WITH_UNIT_PATTERN.search(remaining_text)
        if qty_unit_match:
            try:
                quantity = float(qty_unit_match.group(1))
                unit_candidate = qty_unit_match.group(2).upper()
                
                # Validate unit
                if any(unit_candidate == u or unit_candidate in u for u in self.UNIT_PATTERNS):
                    unit = unit_candidate
                    # Remove quantity and unit from description
                    description = remaining_text[:qty_unit_match.start()].strip()
            except ValueError:
                pass
        else:
            # Try to find unit alone
            for unit_pattern in self.UNIT_PATTERNS:
                # Look for unit near the end of the line
                unit_pattern_regex = re.compile(r'\b' + re.escape(unit_pattern) + r'\b\s*$', re.IGNORECASE)
                unit_match = unit_pattern_regex.search(remaining_text)
                if unit_match:
                    unit = unit_pattern
                    # Look for quantity before unit
                    text_before_unit = remaining_text[:unit_match.start()].strip()
                    qty_match = self.QTY_PATTERN.search(text_before_unit)
                    if qty_match:
                        try:
                            quantity = float(qty_match.group(1))
                            description = text_before_unit[:qty_match.start()].strip()
                        except ValueError:
                            description = text_before_unit
                    else:
                        description = text_before_unit
                    break
        
        # Reconstruct description from word objects to ensure proper spacing
        # (Some PDFs have concatenated text that needs to be reconstructed from individual words)
        if words:
            desc_word_texts = []
            line_num_found = False
            for word in words:
                # Skip line number
                if not line_num_found and re.match(r'^\d{1,3}[\.\):]?$', word.text):
                    line_num_found = True
                    continue
                
                if not line_num_found:
                    continue
                
                # Stop at quantity (look for the numeric value)
                try:
                    word_as_num = float(word.text.replace(',', ''))
                    if 0 < word_as_num < 100000 and abs(word_as_num - quantity) < 0.01:
                        break  # Found the quantity value
                except ValueError:
                    pass
                
                # Stop at unit
                if unit in word.text.upper():
                    break
                
                # Add word to description
                if word.text.strip():
                    desc_word_texts.append(word.text)
            
            # Use reconstructed description if we found words
            if desc_word_texts:
                description = ' '.join(desc_word_texts)
        
        # Clean up description
        description = description.strip()
        
        # Must have some description
        if len(description) < 3:
            return None
        
        # Remove common noise from description
        description = re.sub(r'\s+', ' ', description)  # Normalize whitespace
        description = re.sub(r'EQUIPMENT DATA:.*$', '', description, flags=re.IGNORECASE).strip()
        description = re.sub(r'EQUIPMENT:.*$', '', description, flags=re.IGNORECASE).strip()
        
        # Extract bounding boxes
        desc_bbox = None
        qty_bbox = None
        unit_bbox = None
        
        # Find words that match our extracted fields
        desc_words = []
        line_num_found = False
        
        for word in words:
            word_text = word.text.upper()
            
            # Skip line number
            if not line_num_found and re.match(r'^\d{1,3}$', word.text):
                line_num_found = True
                continue
            
            # Unit bbox
            if not unit_bbox and unit in word_text:
                unit_bbox = list(word.bbox)
            
            # Quantity bbox (look for numeric values)
            if not qty_bbox:
                try:
                    word_val = float(word.text.replace(',', ''))
                    if abs(word_val - quantity) < 0.01:  # Match within small tolerance
                        qty_bbox = list(word.bbox)
                except ValueError:
                    pass
            
            # Collect description words (skip qty and unit words)
            if line_num_found and word.text not in [str(int(quantity)), str(quantity)]:
                if unit not in word_text:
                    desc_words.append(word)
        
        # Merge description bounding boxes
        if desc_words:
            x0 = min(w.bbox[0] for w in desc_words)
            y0 = min(w.bbox[1] for w in desc_words)
            x1 = max(w.bbox[2] for w in desc_words)
            y1 = max(w.bbox[3] for w in desc_words)
            desc_bbox = [x0, y0, x1, y1]
        
        return RFQLineItem(
            line_number=line_number,
            impa_code='',  # Empty for non-IMPA items
            description=description,
            quantity=quantity,
            unit=unit,
            impa_bbox=None,
            desc_bbox=desc_bbox,
            qty_bbox=qty_bbox,
            unit_bbox=unit_bbox
        )

    def _extract_customer_name(
        self, filename: str, text_parts: List[str]
    ) -> Optional[str]:
        """Try to extract customer name from filename or content."""
        # Try from filename (often contains customer identifier)
        # Pattern: COMPANY(DATE)(ID)-NAME.pdf
        match = re.search(r'^([A-Za-z]+)', filename)
        if match:
            return match.group(1)
        return None

    def validate_annotation(self, annotation: AnnotatedRFQ) -> List[str]:
        """
        Validate an annotation for completeness.

        Returns:
            List of validation warnings/errors.
        """
        issues = []

        if not annotation.line_items:
            issues.append("No line items extracted")

        for i, item in enumerate(annotation.line_items):
            # IMPA code validation (optional now)
            if item.impa_code and len(item.impa_code) != 6:
                issues.append(f"Line {i+1}: Invalid IMPA code length: {item.impa_code}")
            
            # Description is required
            if not item.description or len(item.description) < 3:
                issues.append(f"Line {i+1}: Missing or too short description")

            if item.quantity <= 0:
                issues.append(f"Line {i+1}: Invalid quantity: {item.quantity}")

        return issues

    def export_for_training(
        self, annotations: List[AnnotatedRFQ], output_dir: str
    ) -> Dict[str, Any]:
        """
        Export annotations in format suitable for model training.

        Args:
            annotations: List of annotated RFQs.
            output_dir: Directory to save training data.

        Returns:
            Summary of exported data.
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        training_data = []

        for ann in annotations:
            # Create token-level labels for each line item
            for item in ann.line_items:
                training_data.append({
                    'text': f"{item.impa_code} {item.description} {item.unit} {item.quantity}",
                    'labels': {
                        'impa': item.impa_code,
                        'description': item.description,
                        'unit': item.unit,
                        'quantity': item.quantity
                    },
                    'source_file': ann.filename
                })

        # Save training data
        train_file = output_path / 'training_data.json'
        with open(train_file, 'w') as f:
            json.dump(training_data, f, indent=2)

        # Save metadata
        meta_file = output_path / 'metadata.json'
        metadata = {
            'num_documents': len(annotations),
            'num_line_items': len(training_data),
            'files': [ann.filename for ann in annotations]
        }
        with open(meta_file, 'w') as f:
            json.dump(metadata, f, indent=2)

        return metadata


def auto_annotate_directory(
    pdf_dir: str, output_dir: str
) -> List[AnnotatedRFQ]:
    """
    Auto-annotate all PDFs in a directory.

    Args:
        pdf_dir: Directory containing PDF files.
        output_dir: Directory to save annotations.

    Returns:
        List of annotations.
    """
    pdf_path = Path(pdf_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    annotator = RFQAnnotator()
    annotations = []

    for pdf_file in pdf_path.glob('*.pdf'):
        print(f"Processing: {pdf_file.name}")
        try:
            annotation = annotator.auto_annotate(str(pdf_file))
            annotations.append(annotation)

            # Save individual annotation
            output_file = output_path / f"{pdf_file.stem}.json"
            annotation.save(str(output_file))

            # Validate
            issues = annotator.validate_annotation(annotation)
            if issues:
                print(f"  Warnings: {issues}")
            else:
                print(f"  Extracted {len(annotation.line_items)} line items")

        except Exception as e:
            print(f"  Error: {e}")

    return annotations
