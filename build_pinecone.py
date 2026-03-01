#!/usr/bin/env python3
import argparse
import json
import logging
import time
from pathlib import Path
from sentence_transformers import SentenceTransformer
import pinecone
from dotenv import load_dotenv
import os

load_dotenv()
PINECONE_API_KEY = os.environ.get("PINECONE_API_KEY")
PINECONE_INDEX = "lma"

def get_pinecone_client(api_key):
    try:
        from pinecone import Pinecone
        return Pinecone(api_key=api_key), False
    except ImportError:
        pinecone.init(api_key=api_key, environment="us-east-1")
        return pinecone, True

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", required=True, help="Path to metadata.jsonl")
    parser.add_argument("--model", default="sentence-transformers/all-mpnet-base-v2")
    parser.add_argument("--batch-size", type=int, default=100)
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO)
    
    logging.info("Loading metadata...")
    chunks = []
    with open(args.metadata, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                chunks.append(json.loads(line))
                
    logging.info(f"Loaded {len(chunks)} chunks. Loading model {args.model}...")
    model = SentenceTransformer(args.model)
    
    pc, is_legacy = get_pinecone_client(PINECONE_API_KEY)
    
    if is_legacy:
        idx = pinecone.Index(PINECONE_INDEX)
    else:
        idx = pc.Index(PINECONE_INDEX)

    total = len(chunks)
    logging.info("Starting upsert...")
    
    for i in range(0, total, args.batch_size):
        batch = chunks[i:i+args.batch_size]
        texts = [c['text'] for c in batch]
        ids = [str(c['chunk_id']) for c in batch]
        
        try:
            embeddings = model.encode(texts)
            vectors = []
            for j, emb in enumerate(embeddings):
                # Metadata for Pinecone (No complex nested dicts)
                meta = {
                    "text": batch[j]['text'],
                    "doc_id": str(batch[j].get('doc_id', '')),
                    "chunk_type": str(batch[j].get('chunk_type', '')),
                    "parent_id": str(batch[j].get('parent_id', '')),
                    "file_path": str(batch[j].get('file_path', ''))
                }
                vectors.append({"id": ids[j], "values": emb.tolist(), "metadata": meta})
            
            idx.upsert(vectors=vectors)
            logging.info(f"Upserted batch {i}-{i+len(batch)}")
        except Exception as e:
            logging.error(f"Batch failed: {e}")

if __name__ == "__main__":
    main()