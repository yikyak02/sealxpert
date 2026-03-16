"""
Product embeddings for semantic similarity search.
"""

import torch
import numpy as np
import faiss
import pickle
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader
import json

from ..utils.database import ProductDatabase, Product


class ProductEmbeddings:
    """
    Manages product embeddings for similarity-based matching.

    Uses Sentence-BERT to encode product descriptions and FAISS
    for fast similarity search.
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "auto"
    ):
        """
        Initialize embeddings manager.

        Args:
            model_name: Sentence transformer model name.
            device: Device to use ('auto', 'cpu', 'cuda', 'mps').
        """
        self.model_name = model_name
        self.device = self._get_device(device)

        # Load model
        self.model = SentenceTransformer(model_name, device=str(self.device))
        self.embedding_dim = self.model.get_sentence_embedding_dimension()

        # FAISS index
        self.index: Optional[faiss.IndexFlatIP] = None  # Inner product (cosine after normalization)

        # Product mapping
        self.products: List[Product] = []
        self.impa_to_idx: Dict[str, int] = {}

    def _get_device(self, device_config: str) -> torch.device:
        """Determine the device to use."""
        if device_config == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            elif torch.backends.mps.is_available():
                return torch.device("mps")
            else:
                return torch.device("cpu")
        return torch.device(device_config)

    def build_index(self, database: ProductDatabase, batch_size: int = 64):
        """
        Build FAISS index from product database.

        Args:
            database: Product database to index.
            batch_size: Batch size for encoding.
        """
        self.products = database.get_all_products()

        if not self.products:
            raise ValueError("No products in database")

        # Create combined text for each product (IMPA description + internal description)
        texts = []
        for p in self.products:
            # Combine multiple text fields for richer representation
            combined = f"{p.impa_description} {p.internal_description}".strip()
            texts.append(combined)

        print(f"Encoding {len(texts)} products...")

        # Encode in batches
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True  # For cosine similarity
        )

        # Build FAISS index
        self.index = faiss.IndexFlatIP(self.embedding_dim)
        self.index.add(embeddings.astype('float32'))

        # Build mapping
        self.impa_to_idx = {p.impa: i for i, p in enumerate(self.products)}

        print(f"Built index with {self.index.ntotal} products")

    def search(
        self,
        query: str,
        top_k: int = 5,
        threshold: float = 0.0
    ) -> List[Tuple[Product, float]]:
        """
        Search for similar products.

        Args:
            query: Search query (product description).
            top_k: Number of results to return.
            threshold: Minimum similarity threshold.

        Returns:
            List of (Product, similarity_score) tuples.
        """
        if self.index is None:
            raise ValueError("Index not built. Call build_index first.")

        # Encode query
        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        # Search
        scores, indices = self.index.search(query_embedding.astype('float32'), top_k)

        # Filter and return results
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if score >= threshold and idx < len(self.products):
                results.append((self.products[idx], float(score)))

        return results

    def search_batch(
        self,
        queries: List[str],
        top_k: int = 5,
        threshold: float = 0.0
    ) -> List[List[Tuple[Product, float]]]:
        """
        Search for similar products in batch.

        Args:
            queries: List of search queries.
            top_k: Number of results per query.
            threshold: Minimum similarity threshold.

        Returns:
            List of result lists.
        """
        if self.index is None:
            raise ValueError("Index not built. Call build_index first.")

        if not queries:
            return []

        # Encode queries
        query_embeddings = self.model.encode(
            queries,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        # Search
        scores, indices = self.index.search(query_embeddings.astype('float32'), top_k)

        # Filter and return results
        all_results = []
        for query_scores, query_indices in zip(scores, indices):
            results = []
            for score, idx in zip(query_scores, query_indices):
                if score >= threshold and idx < len(self.products):
                    results.append((self.products[idx], float(score)))
            all_results.append(results)

        return all_results

    def get_embedding(self, text: str) -> np.ndarray:
        """Get embedding for a single text."""
        return self.model.encode(
            [text],
            convert_to_numpy=True,
            normalize_embeddings=True
        )[0]

    def fine_tune(
        self,
        train_pairs: List[Tuple[str, str, float]],
        output_dir: str,
        epochs: int = 5,
        batch_size: int = 32,
        warmup_steps: int = 100
    ):
        """
        Fine-tune the embedding model on product similarity pairs.

        Args:
            train_pairs: List of (text1, text2, similarity) tuples.
                         similarity should be 0-1 where 1 is most similar.
            output_dir: Directory to save fine-tuned model.
            epochs: Number of training epochs.
            batch_size: Training batch size.
            warmup_steps: Warmup steps for scheduler.
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Convert pairs to InputExamples
        train_examples = [
            InputExample(texts=[t1, t2], label=sim)
            for t1, t2, sim in train_pairs
        ]

        # Create DataLoader
        train_dataloader = DataLoader(
            train_examples,
            shuffle=True,
            batch_size=batch_size
        )

        # Use CosineSimilarityLoss
        train_loss = losses.CosineSimilarityLoss(self.model)

        # Fine-tune
        print(f"Fine-tuning on {len(train_examples)} pairs...")
        self.model.fit(
            train_objectives=[(train_dataloader, train_loss)],
            epochs=epochs,
            warmup_steps=warmup_steps,
            output_path=str(output_path / "fine_tuned"),
            show_progress_bar=True
        )

        print(f"Model saved to {output_path / 'fine_tuned'}")

    def generate_training_pairs(
        self,
        database: ProductDatabase,
        num_positive: int = 1000,
        num_negative: int = 1000
    ) -> List[Tuple[str, str, float]]:
        """
        Generate training pairs from product database.

        Positive pairs: Products in the same category (similar IMPA prefix)
        Negative pairs: Products in different categories

        Args:
            database: Product database.
            num_positive: Number of positive pairs to generate.
            num_negative: Number of negative pairs to generate.

        Returns:
            List of (text1, text2, similarity) tuples.
        """
        import random

        products = database.get_all_products()
        if len(products) < 10:
            raise ValueError("Need at least 10 products to generate pairs")

        pairs = []

        # Group products by category (first 2 digits of IMPA)
        categories: Dict[str, List[Product]] = {}
        for p in products:
            cat = p.impa[:2]
            if cat not in categories:
                categories[cat] = []
            categories[cat].append(p)

        # Generate positive pairs (same category)
        for _ in range(num_positive):
            # Pick a category with at least 2 products
            valid_cats = [c for c, prods in categories.items() if len(prods) >= 2]
            if not valid_cats:
                break

            cat = random.choice(valid_cats)
            p1, p2 = random.sample(categories[cat], 2)

            text1 = f"{p1.impa_description}"
            text2 = f"{p2.impa_description}"

            # Higher similarity for same category
            pairs.append((text1, text2, 0.8))

        # Generate negative pairs (different categories)
        cat_list = list(categories.keys())
        for _ in range(num_negative):
            if len(cat_list) < 2:
                break

            cat1, cat2 = random.sample(cat_list, 2)
            if not categories[cat1] or not categories[cat2]:
                continue

            p1 = random.choice(categories[cat1])
            p2 = random.choice(categories[cat2])

            text1 = f"{p1.impa_description}"
            text2 = f"{p2.impa_description}"

            # Lower similarity for different categories
            pairs.append((text1, text2, 0.2))

        random.shuffle(pairs)
        return pairs

    def save(self, output_dir: str):
        """
        Save embeddings index and metadata.

        Args:
            output_dir: Directory to save to.
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Save FAISS index
        if self.index is not None:
            faiss.write_index(self.index, str(output_path / "faiss.index"))

        # Save product list
        products_data = [p.to_dict() for p in self.products]
        with open(output_path / "products.json", 'w') as f:
            json.dump(products_data, f)

        # Save metadata
        metadata = {
            'model_name': self.model_name,
            'embedding_dim': self.embedding_dim,
            'num_products': len(self.products)
        }
        with open(output_path / "metadata.json", 'w') as f:
            json.dump(metadata, f)

        print(f"Embeddings saved to {output_path}")

    @classmethod
    def load(cls, index_dir: str, device: str = "auto") -> 'ProductEmbeddings':
        """
        Load saved embeddings index.

        Args:
            index_dir: Directory containing saved index.
            device: Device to use.

        Returns:
            ProductEmbeddings instance.
        """
        index_path = Path(index_dir)

        # Load metadata
        with open(index_path / "metadata.json", 'r') as f:
            metadata = json.load(f)

        # Create instance
        instance = cls(model_name=metadata['model_name'], device=device)

        # Load FAISS index
        instance.index = faiss.read_index(str(index_path / "faiss.index"))

        # Load products
        with open(index_path / "products.json", 'r') as f:
            products_data = json.load(f)

        instance.products = [
            Product(**p) for p in products_data
        ]
        instance.impa_to_idx = {p.impa: i for i, p in enumerate(instance.products)}

        print(f"Loaded index with {len(instance.products)} products")
        return instance
