"""Product database management utilities."""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass


@dataclass
class Product:
    """Represents a product from the database."""

    impa: str
    impa_description: str
    unit: str
    internal_code: str
    internal_description: str
    qty: float
    price: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            'impa': self.impa,
            'impa_description': self.impa_description,
            'unit': self.unit,
            'internal_code': self.internal_code,
            'internal_description': self.internal_description,
            'qty': self.qty,
            'price': self.price
        }


@dataclass
class MatchResult:
    """Result of a product match attempt."""

    requested_impa: str
    requested_description: str
    requested_qty: float
    requested_unit: str
    matched_product: Optional[Product]
    match_type: str  # 'exact', 'similar', 'not_found'
    confidence: float
    alternatives: List[Tuple[Product, float]]  # (product, similarity_score)
    total_price: Optional[float]

    def to_dict(self) -> Dict[str, Any]:
        result = {
            'requested': {
                'impa': self.requested_impa,
                'description': self.requested_description,
                'qty': self.requested_qty,
                'unit': self.requested_unit
            },
            'match_type': self.match_type,
            'confidence': self.confidence,
            'matched_product': self.matched_product.to_dict() if self.matched_product else None,
            'total_price': self.total_price,
            'alternatives': [
                {'product': p.to_dict(), 'similarity': s}
                for p, s in self.alternatives
            ]
        }
        return result


class ProductDatabase:
    """
    Manages the product database for lookups and similarity searches.
    """

    def __init__(self, pricebook_path: str):
        """
        Initialize the product database.

        Args:
            pricebook_path: Path to the Excel pricebook file.
        """
        self.pricebook_path = Path(pricebook_path)
        self.df: Optional[pd.DataFrame] = None
        self.products: Dict[str, Product] = {}  # IMPA -> Product mapping
        self._load_database()

    def _load_database(self):
        """Load and index the product database."""
        if not self.pricebook_path.exists():
            raise FileNotFoundError(f"Pricebook not found: {self.pricebook_path}")

        self.df = pd.read_excel(self.pricebook_path)

        # Standardize column names
        expected_cols = ['IMPA', 'IMPA PRODUCT DESCRIPTION', 'UNIT', 'CODE',
                         'DESCRIPTION', 'QTY', 'Price']

        if not all(col in self.df.columns for col in expected_cols):
            raise ValueError(f"Expected columns: {expected_cols}, got: {self.df.columns.tolist()}")

        # Create IMPA -> Product mapping
        for _, row in self.df.iterrows():
            impa = str(row['IMPA']).strip()
            product = Product(
                impa=impa,
                impa_description=str(row['IMPA PRODUCT DESCRIPTION']),
                unit=str(row['UNIT']),
                internal_code=str(row['CODE']),
                internal_description=str(row['DESCRIPTION']),
                qty=float(row['QTY']) if pd.notna(row['QTY']) else 1.0,
                price=float(row['Price']) if pd.notna(row['Price']) else 0.0
            )
            self.products[impa] = product

        print(f"Loaded {len(self.products)} products from database")

    def lookup_by_impa(self, impa: str) -> Optional[Product]:
        """
        Look up a product by IMPA code.

        Args:
            impa: The IMPA code to look up.

        Returns:
            Product if found, None otherwise.
        """
        # Normalize IMPA code (remove leading zeros, spaces, etc.)
        impa = str(impa).strip()
        return self.products.get(impa)

    def get_all_products(self) -> List[Product]:
        """Return all products in the database."""
        return list(self.products.values())

    def get_all_descriptions(self) -> List[str]:
        """Return all IMPA descriptions for embedding."""
        return [p.impa_description for p in self.products.values()]

    def get_all_impas(self) -> List[str]:
        """Return all IMPA codes."""
        return list(self.products.keys())

    def search_by_description(self, query: str, limit: int = 10) -> List[Product]:
        """
        Simple text search by description (case-insensitive substring match).

        Args:
            query: Search query.
            limit: Maximum results to return.

        Returns:
            List of matching products.
        """
        query_lower = query.lower()
        matches = []

        for product in self.products.values():
            if query_lower in product.impa_description.lower():
                matches.append(product)
            elif query_lower in product.internal_description.lower():
                matches.append(product)

            if len(matches) >= limit:
                break

        return matches

    def get_products_by_category(self, category_prefix: str) -> List[Product]:
        """
        Get all products in a category (by IMPA code prefix).

        IMPA codes are structured where the first 2 digits indicate category.
        E.g., 17xxxx = Cleaning supplies, 19xxxx = Clothing, etc.

        Args:
            category_prefix: First 2 digits of IMPA code.

        Returns:
            List of products in that category.
        """
        return [
            p for impa, p in self.products.items()
            if impa.startswith(category_prefix)
        ]

    def __len__(self) -> int:
        return len(self.products)

    def __repr__(self) -> str:
        return f"ProductDatabase(products={len(self.products)})"
