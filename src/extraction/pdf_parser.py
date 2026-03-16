"""PDF parsing utilities for extracting text and layout information."""

import fitz  # PyMuPDF
import pdfplumber
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from PIL import Image
import io


@dataclass
class TextBlock:
    """Represents a block of text with its bounding box."""

    text: str
    bbox: Tuple[float, float, float, float]  # (x0, y0, x1, y1)
    page_num: int
    font_size: Optional[float] = None
    font_name: Optional[str] = None

    @property
    def x0(self) -> float:
        return self.bbox[0]

    @property
    def y0(self) -> float:
        return self.bbox[1]

    @property
    def x1(self) -> float:
        return self.bbox[2]

    @property
    def y1(self) -> float:
        return self.bbox[3]

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    def to_dict(self) -> Dict[str, Any]:
        return {
            'text': self.text,
            'bbox': list(self.bbox),
            'page_num': self.page_num,
            'font_size': self.font_size,
            'font_name': self.font_name
        }


@dataclass
class TableCell:
    """Represents a cell in a table."""

    text: str
    row: int
    col: int
    bbox: Tuple[float, float, float, float]
    page_num: int


@dataclass
class ExtractedTable:
    """Represents an extracted table."""

    cells: List[TableCell]
    rows: List[List[str]]  # 2D list of cell texts
    bbox: Tuple[float, float, float, float]
    page_num: int


class PDFParser:
    """
    Parses PDF documents to extract text, layout, and table information.
    """

    def __init__(self, pdf_path: str):
        """
        Initialize parser with a PDF file.

        Args:
            pdf_path: Path to the PDF file.
        """
        self.pdf_path = Path(pdf_path)
        if not self.pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        self._doc = None
        self._plumber_pdf = None

    def __enter__(self):
        self._doc = fitz.open(self.pdf_path)
        self._plumber_pdf = pdfplumber.open(self.pdf_path)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._doc:
            self._doc.close()
        if self._plumber_pdf:
            self._plumber_pdf.close()

    @property
    def num_pages(self) -> int:
        """Return the number of pages in the PDF."""
        return len(self._doc)

    def get_page_image(self, page_num: int, dpi: int = 150) -> Image.Image:
        """
        Render a page as an image.

        Args:
            page_num: Page number (0-indexed).
            dpi: Resolution for rendering.

        Returns:
            PIL Image of the page.
        """
        page = self._doc[page_num]
        mat = fitz.Matrix(dpi / 72, dpi / 72)
        pix = page.get_pixmap(matrix=mat)
        img_data = pix.tobytes("png")
        return Image.open(io.BytesIO(img_data))

    def extract_text_blocks(self, page_num: int) -> List[TextBlock]:
        """
        Extract text blocks with bounding boxes from a page.

        Args:
            page_num: Page number (0-indexed).

        Returns:
            List of TextBlock objects.
        """
        page = self._doc[page_num]
        blocks = []

        # Extract text with detailed info
        text_dict = page.get_text("dict")

        for block in text_dict.get("blocks", []):
            if block.get("type") == 0:  # Text block
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        text = span.get("text", "").strip()
                        if text:
                            blocks.append(TextBlock(
                                text=text,
                                bbox=tuple(span.get("bbox", (0, 0, 0, 0))),
                                page_num=page_num,
                                font_size=span.get("size"),
                                font_name=span.get("font")
                            ))

        return blocks

    def extract_words(self, page_num: int) -> List[TextBlock]:
        """
        Extract individual words with bounding boxes.

        Args:
            page_num: Page number (0-indexed).

        Returns:
            List of TextBlock objects (one per word).
        """
        page = self._doc[page_num]
        words = page.get_text("words")

        blocks = []
        for word in words:
            # word format: (x0, y0, x1, y1, text, block_no, line_no, word_no)
            text = word[4].strip()
            if text:
                blocks.append(TextBlock(
                    text=text,
                    bbox=(word[0], word[1], word[2], word[3]),
                    page_num=page_num
                ))

        return blocks

    def extract_tables(self, page_num: int) -> List[ExtractedTable]:
        """
        Extract tables from a page using pdfplumber.

        Args:
            page_num: Page number (0-indexed).

        Returns:
            List of ExtractedTable objects.
        """
        page = self._plumber_pdf.pages[page_num]
        tables = []

        for table in page.find_tables():
            extracted = table.extract()
            if not extracted:
                continue

            cells = []
            for row_idx, row in enumerate(extracted):
                for col_idx, cell_text in enumerate(row):
                    cells.append(TableCell(
                        text=str(cell_text) if cell_text else "",
                        row=row_idx,
                        col=col_idx,
                        bbox=table.bbox,  # Simplified: using table bbox
                        page_num=page_num
                    ))

            tables.append(ExtractedTable(
                cells=cells,
                rows=extracted,
                bbox=table.bbox,
                page_num=page_num
            ))

        return tables

    def extract_all(self) -> Dict[str, Any]:
        """
        Extract all text, tables, and metadata from the PDF.

        Returns:
            Dictionary with extracted content.
        """
        result = {
            'filename': self.pdf_path.name,
            'num_pages': self.num_pages,
            'pages': []
        }

        for page_num in range(self.num_pages):
            page_data = {
                'page_num': page_num,
                'text_blocks': [b.to_dict() for b in self.extract_text_blocks(page_num)],
                'words': [w.to_dict() for w in self.extract_words(page_num)],
                'tables': []
            }

            # Extract tables
            for table in self.extract_tables(page_num):
                page_data['tables'].append({
                    'rows': table.rows,
                    'bbox': list(table.bbox)
                })

            result['pages'].append(page_data)

        return result

    def get_page_dimensions(self, page_num: int) -> Tuple[float, float]:
        """Get page width and height."""
        page = self._doc[page_num]
        rect = page.rect
        return rect.width, rect.height


def parse_pdf(pdf_path: str) -> Dict[str, Any]:
    """
    Convenience function to parse a PDF and extract all content.

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        Dictionary with extracted content.
    """
    with PDFParser(pdf_path) as parser:
        return parser.extract_all()
