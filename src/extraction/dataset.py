"""
Dataset classes for training the RFQ extraction model.
"""

import json
import torch
from torch.utils.data import Dataset
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from PIL import Image
import numpy as np
from transformers import AutoProcessor


class RFQDataset(Dataset):
    """
    Dataset for training LayoutLM-based extraction model.

    Each sample contains:
    - Page image
    - Word tokens with bounding boxes
    - Labels for each token (IMPA, DESC, QTY, UNIT, etc.)
    """

    LABEL_MAP = {
        'O': 0,         # Outside any entity
        'B-IMPA': 1,    # Beginning of IMPA code
        'I-IMPA': 2,    # Inside IMPA code
        'B-DESC': 3,    # Beginning of description
        'I-DESC': 4,    # Inside description
        'B-QTY': 5,     # Beginning of quantity
        'I-QTY': 6,     # Inside quantity
        'B-UNIT': 7,    # Beginning of unit
        'I-UNIT': 8,    # Inside unit
    }

    INV_LABEL_MAP = {v: k for k, v in LABEL_MAP.items()}

    def __init__(
        self,
        data_dir: str,
        processor_name: str = "microsoft/layoutlmv3-base",
        max_length: int = 512,
        image_size: Tuple[int, int] = (224, 224),
        is_training: bool = True
    ):
        """
        Initialize the dataset.

        Args:
            data_dir: Directory containing annotated data.
            processor_name: HuggingFace processor name.
            max_length: Maximum sequence length.
            image_size: Image resize dimensions.
            is_training: Whether this is for training or inference.
        """
        self.data_dir = Path(data_dir)
        self.max_length = max_length
        self.image_size = image_size
        self.is_training = is_training

        # Load processor
        self.processor = AutoProcessor.from_pretrained(
            processor_name,
            apply_ocr=False  # We handle OCR ourselves
        )

        # Load samples
        self.samples = self._load_samples()

    def _load_samples(self) -> List[Dict[str, Any]]:
        """Load all training samples from the data directory."""
        samples = []

        # Load from training_data.json if it exists
        training_file = self.data_dir / 'training_data.json'
        if training_file.exists():
            with open(training_file, 'r') as f:
                raw_data = json.load(f)

            for item in raw_data:
                samples.append(self._process_sample(item))

        # Also load from individual annotation files
        for json_file in self.data_dir.glob('*.json'):
            if json_file.name in ['training_data.json', 'metadata.json']:
                continue

            with open(json_file, 'r') as f:
                annotation = json.load(f)

            # Convert annotation to training samples
            for line_item in annotation.get('line_items', []):
                sample = {
                    'text': f"{line_item['impa_code']} {line_item['description']} "
                            f"{line_item['unit']} {line_item['quantity']}",
                    'labels': line_item,
                    'source_file': annotation['filename']
                }
                samples.append(self._process_sample(sample))

        return samples

    def _process_sample(self, raw_sample: Dict[str, Any]) -> Dict[str, Any]:
        """Process a raw sample into model-ready format."""
        text = raw_sample['text']
        labels_info = raw_sample['labels']

        # Tokenize text
        words = text.split()

        # Create labels for each word
        word_labels = []
        impa_code = str(labels_info.get('impa', labels_info.get('impa_code', '')))
        description = labels_info.get('description', '')
        unit = labels_info.get('unit', '')
        quantity = str(labels_info.get('quantity', ''))

        desc_words = description.split() if description else []

        for word in words:
            if word == impa_code:
                word_labels.append('B-IMPA')
            elif word in desc_words:
                idx = desc_words.index(word) if word in desc_words else -1
                if idx == 0:
                    word_labels.append('B-DESC')
                else:
                    word_labels.append('I-DESC')
            elif word == unit:
                word_labels.append('B-UNIT')
            elif word == quantity or word == str(int(float(quantity))) if quantity else False:
                word_labels.append('B-QTY')
            else:
                word_labels.append('O')

        # Create dummy bounding boxes (normalized 0-1000)
        # In production, these would come from actual PDF parsing
        boxes = []
        x = 0
        for word in words:
            width = len(word) * 10
            boxes.append([x, 100, x + width, 130])
            x += width + 10

        return {
            'words': words,
            'boxes': boxes,
            'word_labels': word_labels,
            'source_file': raw_sample.get('source_file', 'unknown')
        }

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]

        words = sample['words']
        boxes = sample['boxes']
        word_labels = sample['word_labels']

        # Convert labels to IDs
        label_ids = [self.LABEL_MAP.get(l, 0) for l in word_labels]

        # Normalize boxes to 0-1000 range (LayoutLM format)
        normalized_boxes = []
        for box in boxes:
            normalized_boxes.append([
                min(box[0], 1000),
                min(box[1], 1000),
                min(box[2], 1000),
                min(box[3], 1000)
            ])

        # Create a dummy image (in production, use actual page image)
        image = Image.new('RGB', self.image_size, color='white')

        # Process with LayoutLM processor
        encoding = self.processor(
            image,
            words,
            boxes=normalized_boxes,
            word_labels=label_ids if self.is_training else None,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        # Squeeze batch dimension
        result = {k: v.squeeze(0) for k, v in encoding.items()}

        if self.is_training:
            result['labels'] = result.pop('word_labels', result.get('labels'))

        return result

    @classmethod
    def create_from_annotations(
        cls,
        annotation_dir: str,
        pdf_dir: str,
        output_dir: str,
        processor_name: str = "microsoft/layoutlmv3-base"
    ) -> 'RFQDataset':
        """
        Create dataset from annotation files and corresponding PDFs.

        Args:
            annotation_dir: Directory containing JSON annotation files.
            pdf_dir: Directory containing source PDF files.
            output_dir: Directory to save processed dataset.

        Returns:
            RFQDataset instance.
        """
        from .pdf_parser import PDFParser
        from .annotator import AnnotatedRFQ

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        training_samples = []
        annotation_path = Path(annotation_dir)
        pdf_path = Path(pdf_dir)

        for json_file in annotation_path.glob('*.json'):
            if json_file.name in ['metadata.json', 'training_data.json']:
                continue

            # Load annotation
            annotation = AnnotatedRFQ.load(str(json_file))

            # Find corresponding PDF
            pdf_file = pdf_path / annotation.filename
            if not pdf_file.exists():
                print(f"Warning: PDF not found for {annotation.filename}")
                continue

            # Extract words and boxes from PDF
            with PDFParser(str(pdf_file)) as parser:
                for page_num in range(parser.num_pages):
                    words = parser.extract_words(page_num)
                    page_width, page_height = parser.get_page_dimensions(page_num)

                    # Get page image
                    image = parser.get_page_image(page_num)
                    image_path = output_path / f"{json_file.stem}_p{page_num}.png"
                    image.save(str(image_path))

                    # Create sample with actual bboxes
                    word_texts = [w.text for w in words]
                    word_boxes = [
                        [
                            int(w.x0 * 1000 / page_width),
                            int(w.y0 * 1000 / page_height),
                            int(w.x1 * 1000 / page_width),
                            int(w.y1 * 1000 / page_height)
                        ]
                        for w in words
                    ]

                    # Assign labels based on annotation
                    word_labels = cls._assign_labels(
                        word_texts, annotation.line_items
                    )

                    training_samples.append({
                        'image_path': str(image_path),
                        'words': word_texts,
                        'boxes': word_boxes,
                        'word_labels': word_labels,
                        'source_file': annotation.filename,
                        'page_num': page_num
                    })

        # Save processed samples
        with open(output_path / 'training_data.json', 'w') as f:
            json.dump(training_samples, f, indent=2)

        return cls(str(output_path), processor_name)

    @staticmethod
    def _assign_labels(words: List[str], line_items: List[Any]) -> List[str]:
        """Assign BIO labels to words based on line items."""
        labels = ['O'] * len(words)

        for item in line_items:
            impa = str(item.impa_code) if hasattr(item, 'impa_code') else str(item.get('impa_code', ''))

            # Find IMPA code in words
            for i, word in enumerate(words):
                if impa in word:
                    labels[i] = 'B-IMPA'
                    break

            # Find unit
            unit = item.unit if hasattr(item, 'unit') else item.get('unit', '')
            for i, word in enumerate(words):
                if word.upper() == unit.upper():
                    labels[i] = 'B-UNIT'
                    break

            # Find quantity
            qty = item.quantity if hasattr(item, 'quantity') else item.get('quantity', 0)
            qty_str = str(qty).rstrip('0').rstrip('.')
            for i, word in enumerate(words):
                if qty_str in word or word == str(int(float(qty))):
                    labels[i] = 'B-QTY'
                    break

        return labels


class RFQDataCollator:
    """Custom data collator for RFQ dataset."""

    def __init__(self, processor):
        self.processor = processor

    def __call__(self, features: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        # Stack all tensors
        batch = {}
        for key in features[0].keys():
            if isinstance(features[0][key], torch.Tensor):
                batch[key] = torch.stack([f[key] for f in features])
            else:
                batch[key] = [f[key] for f in features]
        return batch
