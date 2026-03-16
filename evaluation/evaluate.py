#!/usr/bin/env python3
"""
Evaluation framework for the RFQ processing system.

Measures:
1. Extraction accuracy (IMPA codes, quantities, units)
2. Matching accuracy (exact vs. similar matches)
3. End-to-end processing quality
"""

import json
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))


@dataclass
class ExtractionMetrics:
    """Metrics for extraction evaluation."""

    total_items: int
    correct_impa: int
    correct_quantity: int
    correct_unit: int
    precision: float
    recall: float
    f1_score: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            'total_items': self.total_items,
            'correct_impa': self.correct_impa,
            'correct_quantity': self.correct_quantity,
            'correct_unit': self.correct_unit,
            'impa_accuracy': self.correct_impa / self.total_items if self.total_items else 0,
            'quantity_accuracy': self.correct_quantity / self.total_items if self.total_items else 0,
            'unit_accuracy': self.correct_unit / self.total_items if self.total_items else 0,
            'precision': self.precision,
            'recall': self.recall,
            'f1_score': self.f1_score
        }


@dataclass
class MatchingMetrics:
    """Metrics for matching evaluation."""

    total_items: int
    exact_matches: int
    similar_matches: int
    not_found: int
    avg_confidence: float
    mrr: float  # Mean Reciprocal Rank

    def to_dict(self) -> Dict[str, Any]:
        return {
            'total_items': self.total_items,
            'exact_match_rate': self.exact_matches / self.total_items if self.total_items else 0,
            'similar_match_rate': self.similar_matches / self.total_items if self.total_items else 0,
            'not_found_rate': self.not_found / self.total_items if self.total_items else 0,
            'avg_confidence': self.avg_confidence,
            'mrr': self.mrr
        }


class Evaluator:
    """
    Evaluates the RFQ processing pipeline.
    """

    def __init__(self, ground_truth_dir: Optional[str] = None):
        """
        Initialize evaluator.

        Args:
            ground_truth_dir: Directory containing ground truth annotations.
        """
        self.ground_truth_dir = Path(ground_truth_dir) if ground_truth_dir else None
        self.ground_truth: Dict[str, List[Dict]] = {}

        if self.ground_truth_dir and self.ground_truth_dir.exists():
            self._load_ground_truth()

    def _load_ground_truth(self):
        """Load ground truth annotations."""
        for json_file in self.ground_truth_dir.glob("*.json"):
            with open(json_file, 'r') as f:
                data = json.load(f)

            filename = data.get('filename', json_file.stem + '.pdf')
            self.ground_truth[filename] = data.get('line_items', [])

    def evaluate_extraction(
        self,
        predictions: List[Dict[str, Any]],
        ground_truth: List[Dict[str, Any]]
    ) -> ExtractionMetrics:
        """
        Evaluate extraction results against ground truth.

        Args:
            predictions: Predicted line items.
            ground_truth: Ground truth line items.

        Returns:
            ExtractionMetrics.
        """
        # Create lookup by IMPA code
        gt_by_impa = {
            str(item.get('impa_code', item.get('impa', ''))).strip(): item
            for item in ground_truth
        }
        pred_by_impa = {
            str(item.get('impa_code', item.get('impa', ''))).strip(): item
            for item in predictions
        }

        total = len(ground_truth)
        correct_impa = 0
        correct_qty = 0
        correct_unit = 0
        true_positives = 0
        false_positives = 0

        # Check predictions against ground truth
        for impa, pred_item in pred_by_impa.items():
            if impa in gt_by_impa:
                true_positives += 1
                correct_impa += 1

                gt_item = gt_by_impa[impa]

                # Check quantity
                pred_qty = float(pred_item.get('quantity', 0))
                gt_qty = float(gt_item.get('quantity', 0))
                if abs(pred_qty - gt_qty) < 0.01:
                    correct_qty += 1

                # Check unit
                pred_unit = str(pred_item.get('unit', '')).upper()
                gt_unit = str(gt_item.get('unit', '')).upper()
                if pred_unit == gt_unit:
                    correct_unit += 1
            else:
                false_positives += 1

        false_negatives = len(gt_by_impa) - true_positives

        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
        recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        return ExtractionMetrics(
            total_items=total,
            correct_impa=correct_impa,
            correct_quantity=correct_qty,
            correct_unit=correct_unit,
            precision=precision,
            recall=recall,
            f1_score=f1
        )

    def evaluate_matching(
        self,
        quotation: Dict[str, Any],
        ground_truth_matches: Optional[List[Dict]] = None
    ) -> MatchingMetrics:
        """
        Evaluate matching results.

        Args:
            quotation: Quotation from processor.
            ground_truth_matches: Optional ground truth for correct matches.

        Returns:
            MatchingMetrics.
        """
        line_items = quotation.get('line_items', [])
        total = len(line_items)

        exact = sum(1 for item in line_items if item.get('match_status') == 'exact')
        similar = sum(1 for item in line_items
                     if item.get('match_status') in ['similar', 'category_suggestion'])
        not_found = sum(1 for item in line_items if item.get('match_status') == 'not_found')

        confidences = [item.get('confidence', 0) for item in line_items]
        avg_confidence = np.mean(confidences) if confidences else 0

        # Calculate MRR if ground truth is provided
        mrr = 0.0
        if ground_truth_matches:
            reciprocal_ranks = []
            for gt_match in ground_truth_matches:
                gt_impa = gt_match.get('correct_match_impa')
                if not gt_impa:
                    continue

                # Find corresponding prediction
                req_impa = gt_match.get('requested_impa')
                for item in line_items:
                    if item['requested']['impa'] == req_impa:
                        # Check if matched correctly
                        if item.get('matched_product', {}).get('impa') == gt_impa:
                            reciprocal_ranks.append(1.0)
                        else:
                            # Check alternatives
                            for rank, alt in enumerate(item.get('alternatives', []), 2):
                                if alt.get('impa') == gt_impa:
                                    reciprocal_ranks.append(1.0 / rank)
                                    break
                            else:
                                reciprocal_ranks.append(0.0)
                        break

            mrr = np.mean(reciprocal_ranks) if reciprocal_ranks else 0.0

        return MatchingMetrics(
            total_items=total,
            exact_matches=exact,
            similar_matches=similar,
            not_found=not_found,
            avg_confidence=avg_confidence,
            mrr=mrr
        )

    def evaluate_pipeline(
        self,
        result: Dict[str, Any],
        ground_truth_file: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Evaluate complete pipeline result.

        Args:
            result: ProcessingResult as dict.
            ground_truth_file: Optional path to ground truth.

        Returns:
            Complete evaluation metrics.
        """
        metrics = {
            'filename': result.get('filename'),
            'processing_time': result.get('processing_time'),
            'num_items_extracted': result.get('num_items_extracted', 0)
        }

        # Load ground truth if available
        gt_items = []
        if ground_truth_file:
            with open(ground_truth_file, 'r') as f:
                gt_data = json.load(f)
            gt_items = gt_data.get('line_items', [])
        elif result.get('filename') in self.ground_truth:
            gt_items = self.ground_truth[result['filename']]

        # Extraction metrics
        if gt_items:
            extraction_metrics = self.evaluate_extraction(
                result.get('extraction_results', []),
                gt_items
            )
            metrics['extraction'] = extraction_metrics.to_dict()
        else:
            metrics['extraction'] = None

        # Matching metrics
        matching_metrics = self.evaluate_matching(result.get('quotation', {}))
        metrics['matching'] = matching_metrics.to_dict()

        return metrics

    def generate_report(self, metrics: Dict[str, Any]) -> str:
        """Generate human-readable evaluation report."""
        lines = []
        lines.append("=" * 60)
        lines.append("EVALUATION REPORT")
        lines.append("=" * 60)
        lines.append(f"\nFile: {metrics.get('filename')}")
        lines.append(f"Processing Time: {metrics.get('processing_time', 0):.2f}s")
        lines.append(f"Items Extracted: {metrics.get('num_items_extracted', 0)}")

        if metrics.get('extraction'):
            ext = metrics['extraction']
            lines.append("\n--- Extraction Metrics ---")
            lines.append(f"IMPA Accuracy: {ext['impa_accuracy']:.1%}")
            lines.append(f"Quantity Accuracy: {ext['quantity_accuracy']:.1%}")
            lines.append(f"Unit Accuracy: {ext['unit_accuracy']:.1%}")
            lines.append(f"Precision: {ext['precision']:.1%}")
            lines.append(f"Recall: {ext['recall']:.1%}")
            lines.append(f"F1 Score: {ext['f1_score']:.1%}")

        if metrics.get('matching'):
            match = metrics['matching']
            lines.append("\n--- Matching Metrics ---")
            lines.append(f"Exact Match Rate: {match['exact_match_rate']:.1%}")
            lines.append(f"Similar Match Rate: {match['similar_match_rate']:.1%}")
            lines.append(f"Not Found Rate: {match['not_found_rate']:.1%}")
            lines.append(f"Average Confidence: {match['avg_confidence']:.1%}")
            if match['mrr'] > 0:
                lines.append(f"Mean Reciprocal Rank: {match['mrr']:.3f}")

        lines.append("\n" + "=" * 60)
        return '\n'.join(lines)


def main():
    """Run evaluation on processed results."""
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate RFQ processing results")
    parser.add_argument("--result", required=True, help="Path to result JSON file")
    parser.add_argument("--ground-truth", help="Path to ground truth JSON file")
    parser.add_argument("--ground-truth-dir", help="Directory with ground truth files")

    args = parser.parse_args()

    # Load result
    with open(args.result, 'r') as f:
        result = json.load(f)

    # Create evaluator
    evaluator = Evaluator(ground_truth_dir=args.ground_truth_dir)

    # Evaluate
    metrics = evaluator.evaluate_pipeline(
        result,
        ground_truth_file=args.ground_truth
    )

    # Generate report
    report = evaluator.generate_report(metrics)
    print(report)

    # Save metrics
    output_path = Path(args.result).with_suffix('.metrics.json')
    with open(output_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"\nMetrics saved to: {output_path}")


if __name__ == "__main__":
    main()
