# SealXpert RFQ Processing System

Automated Request for Quotation (RFQ) processing system that extracts product requests from PDF documents and matches them against a company product database to generate quotations.

## Overview

When customers send RFQ PDFs requesting products and prices, this system:

1. **Extracts** line items from PDFs (IMPA codes, descriptions, quantities, units)
2. **Matches** requested products against the company database
3. **Suggests alternatives** when exact matches aren't found (using semantic similarity)
4. **Generates quotations** with pricing

## Features

- **PDF Extraction**: Handles various RFQ formats using table detection and text parsing
- **Exact Matching**: Direct lookup by IMPA code (industry-standard product identifier)
- **Fuzzy Matching**: Semantic similarity search using sentence embeddings when exact matches fail
- **Alternative Suggestions**: Recommends similar products from the same category
- **Trainable Models**: Fine-tune on your specific RFQ formats for better accuracy

## Installation

```bash
# Clone or navigate to the project
cd sealXpert

# Install dependencies
pip install -r requirements.txt
```

### Dependencies

- Python 3.8+
- PyTorch
- Transformers (HuggingFace)
- Sentence-Transformers
- FAISS (similarity search)
- PyMuPDF & pdfplumber (PDF processing)
- pandas (data handling)

## Quick Start

### 1. Run the Demo

```bash
python demo.py
```

This processes a sample RFQ PDF and shows extraction and matching results.

### 2. Process Your Own RFQ

```bash
python scripts/process_rfq.py \
    --pdf "path/to/your/rfq.pdf" \
    --pricebook "Sample Pricebook Rev 1.xlsx"
```

### 3. Batch Process Multiple RFQs

```bash
python scripts/process_rfq.py \
    --pdf "data/raw_pdfs/" \
    --pricebook "Sample Pricebook Rev 1.xlsx" \
    --batch \
    --output "data/processed/"
```

## Project Structure

```
sealXpert/
├── config/
│   └── config.yaml             # Configuration settings
│
├── src/
│   ├── extraction/             # PDF extraction module
│   │   ├── pdf_parser.py       # PDF text & table extraction
│   │   ├── annotator.py        # Auto-annotation tool for labeling
│   │   ├── dataset.py          # PyTorch dataset for training
│   │   └── model.py            # LayoutLMv3-based extraction model
│   │
│   ├── matching/               # Product matching module
│   │   ├── embeddings.py       # Sentence embeddings & FAISS index
│   │   └── matcher.py          # Exact & similarity-based matching
│   │
│   ├── pipeline/
│   │   └── processor.py        # End-to-end processing pipeline
│   │
│   └── utils/
│       ├── config.py           # Configuration loader
│       └── database.py         # Product database management
│
├── scripts/
│   ├── annotate_pdfs.py        # Generate training annotations
│   ├── train_extraction.py     # Train the extraction model
│   ├── train_matching.py       # Build/fine-tune embeddings
│   └── process_rfq.py          # Process RFQ documents
│
├── evaluation/
│   └── evaluate.py             # Evaluation metrics & reporting
│
├── data/
│   ├── raw_pdfs/               # Input RFQ PDFs
│   ├── labeled/                # Annotated training data
│   └── processed/              # Output results
│
├── models/
│   ├── extraction/             # Trained extraction models
│   └── matching/               # Embedding indices
│
├── demo.py                     # Quick demonstration script
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## Data Format

### Product Database (Excel)

The pricebook Excel file should have these columns:

| Column | Description |
|--------|-------------|
| IMPA | 6-digit IMPA product code |
| IMPA PRODUCT DESCRIPTION | Standard product description |
| UNIT | Unit of measure (PCS, BTL, KG, etc.) |
| CODE | Internal product code |
| DESCRIPTION | Internal product name |
| QTY | Quantity per unit |
| Price | Selling price |

### RFQ PDFs

The system handles RFQs containing:
- IMPA codes (6-digit numbers)
- Product descriptions
- Quantities
- Units of measure

Different table formats are supported through the extraction module.

## Training Custom Models

For better accuracy on your specific RFQ formats, you can train custom models.

### Step 1: Collect Training Data

Place RFQ PDFs in `data/raw_pdfs/`

### Step 2: Auto-Annotate

```bash
python scripts/annotate_pdfs.py \
    --pdf-dir data/raw_pdfs \
    --output-dir data/labeled
```

This creates JSON annotation files with extracted line items.

### Step 3: Review Annotations

Check and correct the JSON files in `data/labeled/`. Each file contains:

```json
{
  "filename": "example.pdf",
  "line_items": [
    {
      "impa_code": "190101",
      "description": "GLOVES WORKING COTTON ORDINARY",
      "quantity": 100.0,
      "unit": "DOZ"
    }
  ]
}
```

### Step 4: Train Extraction Model

Requires 50-100+ annotated PDFs for good results:

```bash
python scripts/train_extraction.py \
    --data-dir data/labeled \
    --output-dir models/extraction \
    --epochs 10 \
    --batch-size 4
```

### Step 5: Build/Fine-tune Embeddings

```bash
python scripts/train_matching.py \
    --pricebook "Sample Pricebook Rev 1.xlsx" \
    --output-dir models/matching \
    --fine-tune \
    --epochs 5
```

### Step 6: Process RFQs With Trained Models

Run batch processing on your RFQs to generate quotation outputs:

```bash
python scripts/process_rfq.py \
  --pdf "data/raw_pdfs/" \
  --pricebook "Sample Pricebook Rev 1.xlsx" \
  --batch \
  --output "data/processed/"
```

Generated result files will be saved in `data/processed/`.

## Configuration

Edit `config/config.yaml` to customize:

```yaml
# Data paths
data:
  pricebook_path: "Sample Pricebook Rev 1.xlsx"

# Extraction model settings
extraction:
  model_name: "microsoft/layoutlmv3-base"
  batch_size: 4
  learning_rate: 5e-5
  num_epochs: 10

# Matching settings
matching:
  embedding_model: "sentence-transformers/all-MiniLM-L6-v2"
  similarity_threshold: 0.7
  top_k_alternatives: 3
```

## Output Format

Processing results are saved as JSON:

```json
{
  "filename": "rfq.pdf",
  "processing_time": 4.2,
  "num_items_extracted": 154,
  "quotation": {
    "line_items": [
      {
        "line_number": 1,
        "requested": {
          "impa": "450702",
          "description": "LUBRICANT WD-40 SPRAY 360ML",
          "quantity": 40.0,
          "unit": "TIN"
        },
        "match_status": "exact",
        "confidence": 1.0,
        "matched_product": {
          "impa": "450702",
          "internal_code": "SP40",
          "internal_description": "SEALXPERT SP40 MULTIPURPOSE LUBRICANT"
        },
        "unit_price": 6.00,
        "total_price": 240.00,
        "alternatives": []
      }
    ],
    "summary": {
      "total_items": 154,
      "exact_matches": 6,
      "similar_matches": 75,
      "not_found": 73,
      "subtotal": 608.00
    }
  }
}
```

## Evaluation

Evaluate processing results:

```bash
python evaluation/evaluate.py \
    --result data/processed/rfq_result.json \
    --ground-truth data/labeled/rfq.json
```

## API Usage

```python
from src.pipeline.processor import RFQProcessor

# Initialize
processor = RFQProcessor.quick_setup("pricebook.xlsx")

# Process single RFQ
result = processor.process("rfq.pdf")

# Access results
print(f"Items extracted: {result.num_items_extracted}")
print(f"Exact matches: {result.quotation['summary']['exact_matches']}")

# Get quotation report
print(result.report)

# Save results
result.save("output.json")
```

## Architecture

### Extraction Pipeline

1. **PDF Parsing**: Extract text blocks and tables using PyMuPDF + pdfplumber
2. **Heuristic Extraction**: Pattern matching for IMPA codes, quantities, units
3. **ML Extraction** (optional): LayoutLMv3 token classification for complex formats

### Matching Pipeline

1. **Exact Match**: Direct IMPA code lookup in database
2. **Embedding Search**: Encode descriptions with Sentence-BERT, search with FAISS
3. **Category Fallback**: Suggest products from same IMPA category prefix

## Troubleshooting

### Low extraction accuracy
- Ensure PDFs are text-based (not scanned images)
- Check if table structure is being detected
- Train custom model on your specific formats

### Few exact matches
- Verify IMPA codes in pricebook match RFQ format
- Check pricebook has products in requested categories
- Use a complete product database (not sample)

### Slow processing
- Reduce embedding model size: use `all-MiniLM-L6-v2` (fast) vs larger models
- Pre-build and save the FAISS index
- Process in batches

## License

Internal use only.

## Support

For issues or questions, contact the development team.
