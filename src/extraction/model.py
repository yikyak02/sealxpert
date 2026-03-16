"""
LayoutLM-based extraction model for RFQ documents.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import (
    LayoutLMv3ForTokenClassification,
    AutoProcessor,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback
)
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import numpy as np
from PIL import Image

from .dataset import RFQDataset, RFQDataCollator
from .pdf_parser import PDFParser


@dataclass
class ExtractionResult:
    """Result of extraction from a single page."""

    impa_codes: List[str]
    descriptions: List[str]
    quantities: List[float]
    units: List[str]
    confidences: List[float]
    raw_predictions: List[Dict[str, Any]]

    def to_line_items(self) -> List[Dict[str, Any]]:
        """Convert to list of line item dictionaries."""
        items = []
        n = len(self.impa_codes)

        for i in range(n):
            items.append({
                'impa_code': self.impa_codes[i],
                'description': self.descriptions[i] if i < len(self.descriptions) else '',
                'quantity': self.quantities[i] if i < len(self.quantities) else 0,
                'unit': self.units[i] if i < len(self.units) else 'PCS',
                'confidence': self.confidences[i] if i < len(self.confidences) else 0.0
            })

        return items


class ExtractionModel:
    """
    Token classification model for extracting structured data from RFQ PDFs.

    Uses LayoutLMv3 fine-tuned for token classification to identify:
    - IMPA codes
    - Product descriptions
    - Quantities
    - Units of measure
    """

    LABEL_MAP = RFQDataset.LABEL_MAP
    INV_LABEL_MAP = RFQDataset.INV_LABEL_MAP
    NUM_LABELS = len(LABEL_MAP)

    def __init__(
        self,
        model_path: Optional[str] = None,
        base_model: str = "microsoft/layoutlmv3-base",
        device: str = "auto"
    ):
        """
        Initialize the extraction model.

        Args:
            model_path: Path to fine-tuned model. If None, uses base model.
            base_model: Base model name for initialization.
            device: Device to use ('auto', 'cpu', 'cuda', 'mps').
        """
        self.base_model = base_model
        self.device = self._get_device(device)

        # Load processor
        self.processor = AutoProcessor.from_pretrained(
            base_model,
            apply_ocr=False
        )

        # Load model
        if model_path and Path(model_path).exists():
            print(f"Loading fine-tuned model from {model_path}")
            self.model = LayoutLMv3ForTokenClassification.from_pretrained(
                model_path,
                num_labels=self.NUM_LABELS,
                id2label=self.INV_LABEL_MAP,
                label2id=self.LABEL_MAP
            )
        else:
            print(f"Initializing from base model: {base_model}")
            self.model = LayoutLMv3ForTokenClassification.from_pretrained(
                base_model,
                num_labels=self.NUM_LABELS,
                id2label=self.INV_LABEL_MAP,
                label2id=self.LABEL_MAP
            )

        self.model.to(self.device)
        self.model.eval()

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

    def train(
        self,
        train_dataset: RFQDataset,
        eval_dataset: Optional[RFQDataset] = None,
        output_dir: str = "models/extraction",
        num_epochs: int = 10,
        batch_size: int = 4,
        learning_rate: float = 5e-5,
        warmup_ratio: float = 0.1,
        early_stopping_patience: int = 3
    ) -> Dict[str, Any]:
        """
        Fine-tune the model on labeled RFQ data.

        Args:
            train_dataset: Training dataset.
            eval_dataset: Optional evaluation dataset.
            output_dir: Directory to save trained model.
            num_epochs: Number of training epochs.
            batch_size: Batch size for training.
            learning_rate: Learning rate.
            warmup_ratio: Warmup ratio for scheduler.
            early_stopping_patience: Early stopping patience.

        Returns:
            Training metrics.
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Training arguments
        training_args = TrainingArguments(
            output_dir=str(output_path),
            num_train_epochs=num_epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            learning_rate=learning_rate,
            warmup_ratio=warmup_ratio,
            weight_decay=0.01,
            logging_dir=str(output_path / "logs"),
            logging_steps=10,
            eval_strategy="epoch" if eval_dataset else "no",
            save_strategy="epoch",
            load_best_model_at_end=True if eval_dataset else False,
            metric_for_best_model="eval_loss" if eval_dataset else None,
            greater_is_better=False,
            save_total_limit=2,
            remove_unused_columns=False,
            report_to="none"  # Disable wandb/tensorboard
        )

        # Data collator
        data_collator = RFQDataCollator(self.processor)

        # Callbacks
        callbacks = []
        if eval_dataset and early_stopping_patience > 0:
            callbacks.append(
                EarlyStoppingCallback(early_stopping_patience=early_stopping_patience)
            )

        # Trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
            callbacks=callbacks,
            compute_metrics=self._compute_metrics
        )

        # Train
        print("Starting training...")
        train_result = trainer.train()

        # Save model
        trainer.save_model(str(output_path / "final"))
        self.processor.save_pretrained(str(output_path / "final"))

        # returned from trainer.train() is a TrainOutput object with training metrics
        return {
            'train_loss': train_result.training_loss,
            'train_runtime': train_result.metrics.get('train_runtime'),
            'model_path': str(output_path / "final")
        }

    def _compute_metrics(self, eval_pred) -> Dict[str, float]:
        """Compute evaluation metrics."""
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=-1)

        # Flatten and filter padding
        true_labels = []
        pred_labels = []

        for pred_seq, label_seq in zip(predictions, labels):
            for pred, label in zip(pred_seq, label_seq):
                if label != -100:  # Ignore padding
                    true_labels.append(label)
                    pred_labels.append(pred)

        # Calculate accuracy
        correct = sum(1 for t, p in zip(true_labels, pred_labels) if t == p)
        accuracy = correct / len(true_labels) if true_labels else 0

        # Calculate per-class metrics
        from collections import defaultdict
        class_correct = defaultdict(int)
        class_total = defaultdict(int)

        for t, p in zip(true_labels, pred_labels):
            class_total[t] += 1
            if t == p:
                class_correct[t] += 1

        metrics = {'accuracy': accuracy}
        for label_id, label_name in self.INV_LABEL_MAP.items():
            if class_total[label_id] > 0:
                metrics[f'{label_name}_accuracy'] = (
                    class_correct[label_id] / class_total[label_id]
                )

        return metrics

    def predict_page(
        self,
        image: Image.Image,
        words: List[str],
        boxes: List[List[int]]
    ) -> ExtractionResult:
        """
        Run prediction on a single page.

        Args:
            image: Page image.
            words: List of words extracted from page.
            boxes: Bounding boxes for each word (normalized 0-1000).

        Returns:
            ExtractionResult with extracted fields.
        """
        if not words:
            return ExtractionResult([], [], [], [], [], [])

        # Prepare input
        encoding = self.processor(
            image,
            words,
            boxes=boxes,
            max_length=512,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        # Move to device
        encoding = {k: v.to(self.device) for k, v in encoding.items()}

        # Run inference
        with torch.no_grad():
            outputs = self.model(**encoding)

        # Get predictions
        predictions = outputs.logits.argmax(-1).squeeze().cpu().numpy()
        probs = torch.softmax(outputs.logits, dim=-1).squeeze().cpu().numpy()

        # Parse predictions into structured output
        return self._parse_predictions(words, predictions, probs)

    def predict_pdf(self, pdf_path: str) -> List[ExtractionResult]:
        """
        Extract structured data from all pages of a PDF.

        Args:
            pdf_path: Path to the PDF file.

        Returns:
            List of ExtractionResult, one per page.
        """
        results = []

        with PDFParser(pdf_path) as parser:
            for page_num in range(parser.num_pages):
                # Get page image
                image = parser.get_page_image(page_num, dpi=150)

                # Extract words and boxes
                word_blocks = parser.extract_words(page_num)
                page_width, page_height = parser.get_page_dimensions(page_num)

                words = [w.text for w in word_blocks]
                boxes = [
                    [
                        int(w.x0 * 1000 / page_width),
                        int(w.y0 * 1000 / page_height),
                        int(w.x1 * 1000 / page_width),
                        int(w.y1 * 1000 / page_height)
                    ]
                    for w in word_blocks
                ]

                # Run prediction
                result = self.predict_page(image, words, boxes)
                results.append(result)

        return results

    def _parse_predictions(
        self,
        words: List[str],
        predictions: np.ndarray,
        probs: np.ndarray
    ) -> ExtractionResult:
        """Parse model predictions into structured extraction result."""
        impa_codes = []
        descriptions = []
        quantities = []
        units = []
        confidences = []
        raw_preds = []

        current_entity = None
        current_tokens = []
        current_probs = []

        for i, (word, pred) in enumerate(zip(words, predictions[:len(words)])):
            label = self.INV_LABEL_MAP.get(pred, 'O')
            prob = float(probs[i][pred]) if i < len(probs) else 0.0

            raw_preds.append({
                'word': word,
                'label': label,
                'confidence': prob
            })

            if label.startswith('B-'):
                # Save previous entity
                if current_entity and current_tokens:
                    self._save_entity(
                        current_entity, current_tokens, current_probs,
                        impa_codes, descriptions, quantities, units, confidences
                    )

                # Start new entity
                current_entity = label[2:]  # Remove 'B-' prefix
                current_tokens = [word]
                current_probs = [prob]

            elif label.startswith('I-') and current_entity == label[2:]:
                # Continue current entity
                current_tokens.append(word)
                current_probs.append(prob)

            else:
                # End current entity
                if current_entity and current_tokens:
                    self._save_entity(
                        current_entity, current_tokens, current_probs,
                        impa_codes, descriptions, quantities, units, confidences
                    )
                current_entity = None
                current_tokens = []
                current_probs = []

        # Don't forget last entity
        if current_entity and current_tokens:
            self._save_entity(
                current_entity, current_tokens, current_probs,
                impa_codes, descriptions, quantities, units, confidences
            )

        return ExtractionResult(
            impa_codes=impa_codes,
            descriptions=descriptions,
            quantities=quantities,
            units=units,
            confidences=confidences,
            raw_predictions=raw_preds
        )

    def _save_entity(
        self,
        entity_type: str,
        tokens: List[str],
        probs: List[float],
        impa_codes: List[str],
        descriptions: List[str],
        quantities: List[float],
        units: List[str],
        confidences: List[float]
    ):
        """Save a completed entity to the appropriate list."""
        text = ' '.join(tokens)
        confidence = np.mean(probs)

        if entity_type == 'IMPA':
            impa_codes.append(text)
            confidences.append(confidence)
        elif entity_type == 'DESC':
            descriptions.append(text)
        elif entity_type == 'QTY':
            try:
                quantities.append(float(text.replace(',', '')))
            except ValueError:
                quantities.append(0.0)
        elif entity_type == 'UNIT':
            units.append(text.upper())

    def save(self, output_dir: str):
        """Save model and processor."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        self.model.save_pretrained(str(output_path))
        self.processor.save_pretrained(str(output_path))
        print(f"Model saved to {output_path}")

    @classmethod
    def load(cls, model_dir: str, device: str = "auto") -> 'ExtractionModel':
        """Load a saved model."""
        return cls(model_path=model_dir, device=device)
