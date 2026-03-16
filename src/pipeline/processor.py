"""
End-to-end RFQ processing pipeline.
"""

import json
from pathlib import Path
from typing import Dict, Any, List, Optional
from dataclasses import dataclass
import time

from ..extraction.model import ExtractionModel
from ..extraction.annotator import RFQAnnotator
from ..matching.matcher import ProductMatcher, RequestedItem
from ..matching.embeddings import ProductEmbeddings
from ..utils.database import ProductDatabase
from ..utils.config import load_config


@dataclass
class ProcessingResult:
    """Complete result of processing an RFQ."""

    filename: str
    processing_time: float
    num_pages: int
    num_items_extracted: int
    extraction_results: List[Dict[str, Any]]
    quotation: Dict[str, Any]
    report: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            'filename': self.filename,
            'processing_time': self.processing_time,
            'num_pages': self.num_pages,
            'num_items_extracted': self.num_items_extracted,
            'extraction_results': self.extraction_results,
            'quotation': self.quotation
        }

    def save(self, output_path: str):
        """Save results to JSON file."""
        with open(output_path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)


class RFQProcessor:
    """
    Complete RFQ processing pipeline.

    Combines PDF extraction and product matching to process
    RFQ documents end-to-end.
    """

    def __init__(
        self,
        extraction_model: Optional[ExtractionModel] = None,
        matcher: Optional[ProductMatcher] = None,
        config_path: Optional[str] = None,
        use_heuristic_extraction: bool = True
    ):
        """
        Initialize the processor.

        Args:
            extraction_model: Trained extraction model (optional).
            matcher: Product matcher (optional, will be created from config).
            config_path: Path to configuration file.
            use_heuristic_extraction: Use rule-based extraction as fallback/primary.
        """
        self.config = load_config(config_path) if config_path else {}
        self.extraction_model = extraction_model
        self.matcher = matcher
        self.use_heuristic_extraction = use_heuristic_extraction

        # Heuristic extractor (always available as fallback)
        self.annotator = RFQAnnotator()

    @classmethod
    def from_config(cls, config_path: str) -> 'RFQProcessor':
        """
        Create processor from configuration file.

        Args:
            config_path: Path to config YAML file.

        Returns:
            Configured RFQProcessor.
        """
        config = load_config(config_path)

        # Load extraction model if available
        extraction_model = None
        model_path = config.get('extraction', {}).get('model_path')
        if model_path and Path(model_path).exists():
            extraction_model = ExtractionModel.load(model_path)

        # Create matcher
        pricebook_path = config['data']['pricebook_path']
        embedding_model = config.get('matching', {}).get(
            'embedding_model', 'sentence-transformers/all-MiniLM-L6-v2'
        )
        similarity_threshold = config.get('matching', {}).get(
            'similarity_threshold', 0.7
        )

        database = ProductDatabase(pricebook_path)
        embeddings = ProductEmbeddings(model_name=embedding_model)
        embeddings.build_index(database)

        matcher = ProductMatcher(
            database=database,
            embeddings=embeddings,
            similarity_threshold=similarity_threshold
        )

        return cls(
            extraction_model=extraction_model,
            matcher=matcher,
            config_path=config_path
        )

    @classmethod
    def quick_setup(cls, pricebook_path: str) -> 'RFQProcessor':
        """
        Quick setup with just the pricebook.

        Uses heuristic extraction and embedding-based matching.

        Args:
            pricebook_path: Path to pricebook Excel file.

        Returns:
            Configured RFQProcessor.
        """
        database = ProductDatabase(pricebook_path)
        embeddings = ProductEmbeddings()
        embeddings.build_index(database)

        matcher = ProductMatcher(
            database=database,
            embeddings=embeddings
        )

        return cls(
            extraction_model=None,
            matcher=matcher,
            use_heuristic_extraction=True
        )

    def process(self, pdf_path: str) -> ProcessingResult:
        """
        Process a single RFQ PDF.

        Args:
            pdf_path: Path to the PDF file.

        Returns:
            ProcessingResult with extraction and matching results.
        """
        start_time = time.time()
        pdf_path = Path(pdf_path)

        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        # Step 1: Extract items from PDF
        extraction_results = []

        if self.extraction_model and not self.use_heuristic_extraction:
            # Use ML model
            page_results = self.extraction_model.predict_pdf(str(pdf_path))
            for page_result in page_results:
                extraction_results.extend(page_result.to_line_items())
        else:
            # Use heuristic extraction
            annotation = self.annotator.auto_annotate(str(pdf_path))
            for item in annotation.line_items:
                extraction_results.append({
                    'impa_code': item.impa_code,
                    'description': item.description,
                    'quantity': item.quantity,
                    'unit': item.unit,
                    'line_number': item.line_number
                })

        num_pages = 1  # Default
        try:
            from ..extraction.pdf_parser import PDFParser
            with PDFParser(str(pdf_path)) as parser:
                num_pages = parser.num_pages
        except Exception:
            pass

        # Step 2: Match extracted items against database
        if self.matcher and extraction_results:
            quotation = self.matcher.process_rfq(extraction_results)
            report = self.matcher.generate_quotation_report(quotation)
        else:
            quotation = {'line_items': [], 'summary': {}}
            report = "No matcher configured or no items extracted."

        processing_time = time.time() - start_time

        return ProcessingResult(
            filename=pdf_path.name,
            processing_time=processing_time,
            num_pages=num_pages,
            num_items_extracted=len(extraction_results),
            extraction_results=extraction_results,
            quotation=quotation,
            report=report
        )

    def process_batch(
        self,
        pdf_paths: List[str],
        output_dir: Optional[str] = None
    ) -> List[ProcessingResult]:
        """
        Process multiple RFQ PDFs.

        Args:
            pdf_paths: List of PDF file paths.
            output_dir: Optional directory to save results.

        Returns:
            List of ProcessingResults.
        """
        results = []

        for pdf_path in pdf_paths:
            try:
                print(f"Processing: {pdf_path}")
                result = self.process(pdf_path)
                results.append(result)

                if output_dir:
                    output_path = Path(output_dir)
                    output_path.mkdir(parents=True, exist_ok=True)
                    result_file = output_path / f"{Path(pdf_path).stem}_result.json"
                    result.save(str(result_file))

                print(f"  Extracted {result.num_items_extracted} items")
                print(f"  Processing time: {result.processing_time:.2f}s")

            except Exception as e:
                print(f"  Error: {e}")

        return results

    def interactive_process(self, pdf_path: str) -> ProcessingResult:
        """
        Process with interactive output.

        Args:
            pdf_path: Path to PDF file.

        Returns:
            ProcessingResult.
        """
        print(f"\n{'='*60}")
        print(f"Processing RFQ: {pdf_path}")
        print('='*60)

        result = self.process(pdf_path)

        print(f"\nExtracted {result.num_items_extracted} items from {result.num_pages} pages")
        print(f"Processing time: {result.processing_time:.2f} seconds")
        print("\n" + result.report)

        return result


def process_rfq(
    pdf_path: str,
    pricebook_path: str,
    output_path: Optional[str] = None
) -> ProcessingResult:
    """
    Convenience function for quick RFQ processing.

    Args:
        pdf_path: Path to RFQ PDF.
        pricebook_path: Path to pricebook Excel.
        output_path: Optional path to save results.

    Returns:
        ProcessingResult.
    """
    processor = RFQProcessor.quick_setup(pricebook_path)
    result = processor.process(pdf_path)

    if output_path:
        result.save(output_path)

    return result
