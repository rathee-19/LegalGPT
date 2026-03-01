#!/usr/bin/env python3
"""
build_bm25.py

- Reads index_output/metadata.jsonl (produced by data_chunking.py)
- Tokenizes text using NLTK
- Builds BM25 index
- Saves to index_output/bm25.pkl
"""

import argparse
import json
import pickle
import logging
import sys
from pathlib import Path

# Try importing rank_bm25 and nltk
try:
    from rank_bm25 import BM25Okapi
    from nltk.tokenize import word_tokenize
    import nltk
except ImportError:
    print("Error: Missing dependencies. Please run: pip install rank_bm25 nltk")
    sys.exit(1)

# Ensure punkt tokenizer is downloaded
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    print("Downloading NLTK 'punkt' tokenizer...")
    nltk.download('punkt')

def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler()]
    )

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", required=True, help="Path to metadata.jsonl")
    parser.add_argument("--out", default="./index_output/bm25.pkl", help="Output path for pickle file")
    args = parser.parse_args()

    setup_logging()
    
    input_path = Path(args.metadata)
    output_path = Path(args.out)
    
    # Create output directory if it doesn't exist
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        logging.error(f"Metadata file not found: {input_path}")
        return

    texts = []
    chunk_ids = []
    metas = []

    logging.info(f"Reading metadata from {input_path}...")
    
    try:
        with open(input_path, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                if not line.strip(): 
                    continue
                
                try:
                    rec = json.loads(line)
                    
                    # Validate required fields
                    if "text" not in rec or "chunk_id" not in rec:
                        logging.warning(f"Line {line_num} missing 'text' or 'chunk_id'. Skipping.")
                        continue
                        
                    texts.append(rec["text"])
                    chunk_ids.append(rec["chunk_id"])
                    metas.append(rec)
                    
                except json.JSONDecodeError:
                    logging.warning(f"Malformed JSON on line {line_num}")
    except Exception as e:
        logging.error(f"Failed to read metadata file: {e}")
        return

    if not texts:
        logging.error("No valid chunks found to index.")
        return

    logging.info(f"Tokenizing {len(texts)} chunks...")
    
    # Tokenize corpus (lowercased)
    tokenized_corpus = [word_tokenize(doc.lower()) for doc in texts]

    logging.info("Building BM25 index...")
    bm25 = BM25Okapi(tokenized_corpus)

    # Prepare payload
    payload = {
        "bm25": bm25,
        "chunk_ids": chunk_ids,
        "metas": metas
    }

    logging.info(f"Saving index to {output_path}...")
    try:
        with open(output_path, "wb") as f:
            pickle.dump(payload, f)
        logging.info("Success! BM25 index built and saved.")
    except Exception as e:
        logging.error(f"Failed to save pickle file: {e}")

if __name__ == "__main__":
    main()