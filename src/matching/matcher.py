"""
Product matching logic combining exact and fuzzy matching.
"""

from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import re

from ..utils.database import ProductDatabase, Product, MatchResult
from .embeddings import ProductEmbeddings


@dataclass
class RequestedItem:
    """Represents an item requested in an RFQ."""

    impa_code: str
    description: str
    quantity: float
    unit: str
    line_number: Optional[int] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'RequestedItem':
        return cls(
            impa_code=str(data.get('impa_code', data.get('impa', ''))),
            description=data.get('description', ''),
            quantity=float(data.get('quantity', 0)),
            unit=data.get('unit', 'PCS'),
            line_number=data.get('line_number')
        )


class ProductMatcher:
    """
    Matches requested products against the company database.

    Combines:
    1. Exact IMPA code matching
    2. Fuzzy description matching using embeddings
    3. Category-based alternatives
    """

    def __init__(
        self,
        database: ProductDatabase,
        embeddings: Optional[ProductEmbeddings] = None,
        similarity_threshold: float = 0.7,
        top_k_alternatives: int = 3
    ):
        """
        Initialize the matcher.

        Args:
            database: Product database for lookups.
            embeddings: Optional embeddings for similarity search.
            similarity_threshold: Minimum similarity for suggestions.
            top_k_alternatives: Number of alternatives to suggest.
        """
        self.database = database
        self.embeddings = embeddings
        self.similarity_threshold = similarity_threshold
        self.top_k_alternatives = top_k_alternatives

        # Build embeddings index if provided
        if embeddings and embeddings.index is None:
            print("Building embeddings index...")
            embeddings.build_index(database)

    def match_item(self, item: RequestedItem) -> MatchResult:
        """
        Match a single requested item against the database.

        Args:
            item: The requested item.

        Returns:
            MatchResult with matched product and alternatives.
        """
        matched_product = None
        match_type = 'not_found'
        confidence = 0.0
        alternatives = []

        # Step 1: Try exact IMPA match
        if item.impa_code:
            matched_product = self.database.lookup_by_impa(item.impa_code)
            if matched_product:
                match_type = 'exact'
                confidence = 1.0

        # Step 2: If no exact match, try fuzzy matching
        if not matched_product and self.embeddings:
            # Create search query from available information
            query = self._build_search_query(item)

            if query:
                # Search for similar products
                similar = self.embeddings.search(
                    query,
                    top_k=self.top_k_alternatives + 1,
                    threshold=self.similarity_threshold
                )

                if similar:
                    # Best match becomes the matched product
                    best_product, best_score = similar[0]
                    matched_product = best_product
                    match_type = 'similar'
                    confidence = best_score

                    # Rest become alternatives
                    alternatives = similar[1:self.top_k_alternatives + 1]

        # Step 3: If still no match, find category-based alternatives
        if not matched_product and item.impa_code and len(item.impa_code) >= 2:
            category = item.impa_code[:2]
            category_products = self.database.get_products_by_category(category)

            if category_products:
                # Return first few from same category as alternatives
                alternatives = [(p, 0.5) for p in category_products[:self.top_k_alternatives]]
                match_type = 'category_suggestion'

        # Calculate total price
        total_price = None
        if matched_product and item.quantity > 0:
            total_price = matched_product.price * item.quantity

        return MatchResult(
            requested_impa=item.impa_code,
            requested_description=item.description,
            requested_qty=item.quantity,
            requested_unit=item.unit,
            matched_product=matched_product,
            match_type=match_type,
            confidence=confidence,
            alternatives=alternatives,
            total_price=total_price
        )

    def match_items(self, items: List[RequestedItem]) -> List[MatchResult]:
        """
        Match multiple items against the database.

        Args:
            items: List of requested items.

        Returns:
            List of MatchResults.
        """
        return [self.match_item(item) for item in items]

    def _build_search_query(self, item: RequestedItem) -> str:
        """Build a search query from item information."""
        parts = []

        if item.description:
            parts.append(item.description)

        # Add IMPA code context (helps with category matching)
        if item.impa_code and len(item.impa_code) >= 2:
            # Could add category name based on IMPA prefix
            pass

        return ' '.join(parts)

    def process_rfq(
        self,
        line_items: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Process a complete RFQ and return quotation data.

        Args:
            line_items: List of line item dictionaries from extraction.

        Returns:
            Quotation data with matched products and pricing.
        """
        # Convert to RequestedItem objects
        items = [RequestedItem.from_dict(item) for item in line_items]

        # Match all items
        results = self.match_items(items)

        # Compile quotation
        quotation = {
            'line_items': [],
            'summary': {
                'total_items': len(items),
                'exact_matches': 0,
                'similar_matches': 0,
                'not_found': 0,
                'subtotal': 0.0
            }
        }

        for i, (item, result) in enumerate(zip(items, results)):
            line = {
                'line_number': item.line_number or (i + 1),
                'requested': {
                    'impa': item.impa_code,
                    'description': item.description,
                    'quantity': item.quantity,
                    'unit': item.unit
                },
                'match_status': result.match_type,
                'confidence': round(result.confidence, 3),
                'matched_product': None,
                'unit_price': None,
                'total_price': None,
                'alternatives': []
            }

            if result.matched_product:
                line['matched_product'] = {
                    'impa': result.matched_product.impa,
                    'description': result.matched_product.impa_description,
                    'internal_code': result.matched_product.internal_code,
                    'internal_description': result.matched_product.internal_description,
                    'unit': result.matched_product.unit
                }
                line['unit_price'] = result.matched_product.price
                line['total_price'] = result.total_price

                if result.total_price:
                    quotation['summary']['subtotal'] += result.total_price

            # Add alternatives
            for alt_product, alt_score in result.alternatives:
                line['alternatives'].append({
                    'impa': alt_product.impa,
                    'description': alt_product.impa_description,
                    'internal_code': alt_product.internal_code,
                    'unit_price': alt_product.price,
                    'similarity': round(alt_score, 3)
                })

            quotation['line_items'].append(line)

            # Update summary
            if result.match_type == 'exact':
                quotation['summary']['exact_matches'] += 1
            elif result.match_type in ['similar', 'category_suggestion']:
                quotation['summary']['similar_matches'] += 1
            else:
                quotation['summary']['not_found'] += 1

        return quotation

    def generate_quotation_report(
        self,
        quotation: Dict[str, Any],
        include_alternatives: bool = True
    ) -> str:
        """
        Generate a human-readable quotation report.

        Args:
            quotation: Quotation data from process_rfq.
            include_alternatives: Whether to include alternatives.

        Returns:
            Formatted report string.
        """
        lines = []
        lines.append("=" * 80)
        lines.append("QUOTATION REPORT")
        lines.append("=" * 80)
        lines.append("")

        # Summary
        summary = quotation['summary']
        lines.append(f"Total Items Requested: {summary['total_items']}")
        lines.append(f"  - Exact Matches: {summary['exact_matches']}")
        lines.append(f"  - Similar/Alternative Matches: {summary['similar_matches']}")
        lines.append(f"  - Not Found: {summary['not_found']}")
        lines.append(f"Subtotal: ${summary['subtotal']:.2f}")
        lines.append("")
        lines.append("-" * 80)

        # Line items
        for item in quotation['line_items']:
            lines.append("")
            lines.append(f"Line {item['line_number']}:")
            lines.append(f"  Requested: [{item['requested']['impa']}] "
                        f"{item['requested']['description']}")
            lines.append(f"  Quantity: {item['requested']['quantity']} {item['requested']['unit']}")
            lines.append(f"  Status: {item['match_status'].upper()} "
                        f"(Confidence: {item['confidence']:.1%})")

            if item['matched_product']:
                mp = item['matched_product']
                lines.append(f"  Matched: [{mp['impa']}] {mp['description']}")
                lines.append(f"           Internal: {mp['internal_code']} - "
                            f"{mp['internal_description']}")
                unit_price = item.get('unit_price')
                total_price = item.get('total_price')
                unit_str = f"${unit_price:.2f}" if unit_price is not None else "N/A"
                total_str = f"${total_price:.2f}" if total_price is not None else "N/A"
                lines.append(f"  Unit Price: {unit_str}")
                lines.append(f"  Total: {total_str}")
            else:
                lines.append("  ** NO MATCH FOUND **")

            if include_alternatives and item['alternatives']:
                lines.append("  Alternatives:")
                for alt in item['alternatives']:
                    alt_price = alt.get('unit_price')
                    alt_price_str = f"${alt_price:.2f}" if alt_price is not None else "N/A"
                    lines.append(f"    - [{alt['impa']}] {alt['description']} "
                               f"@ {alt_price_str} "
                               f"(Similarity: {alt['similarity']:.1%})")

            lines.append("-" * 80)

        return '\n'.join(lines)


def create_matcher(
    pricebook_path: str,
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    similarity_threshold: float = 0.7,
    device: str = "auto"
) -> ProductMatcher:
    """
    Convenience function to create a fully configured ProductMatcher.

    Args:
        pricebook_path: Path to pricebook Excel file.
        embedding_model: Sentence transformer model name.
        similarity_threshold: Minimum similarity for suggestions.
        device: Device for embeddings.

    Returns:
        Configured ProductMatcher.
    """
    # Load database
    database = ProductDatabase(pricebook_path)

    # Create embeddings
    embeddings = ProductEmbeddings(model_name=embedding_model, device=device)
    embeddings.build_index(database)

    # Create matcher
    return ProductMatcher(
        database=database,
        embeddings=embeddings,
        similarity_threshold=similarity_threshold
    )
