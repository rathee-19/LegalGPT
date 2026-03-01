#!/usr/bin/env python3
"""
retrieve_rerank.py

1. Hybrid Retrieval: Combines Pinecone (Dense) and BM25 (Sparse).
2. Score Fusion: Normalizes and computes weighted scores (0.6 Dense / 0.4 BM25).
3. Reranking: Uses a Cross-Encoder to refine the top results.
4. Prompt Assembly: Constructs a context-aware prompt for the LLM.

Usage:
  python retrieve_rerank.py --index-dir ./index_output --query "Your query here"
"""

import argparse
import json
import logging
import pickle
import sys
import numpy as np
from pathlib import Path
from typing import List, Dict

# Third-party imports
from sentence_transformers import SentenceTransformer, CrossEncoder
from nltk.tokenize import word_tokenize
import pinecone

# --- CONFIGURATION ---
# Replace these with your actual credentials
PINECONE_API_KEY = "pcsk_2w3QAe_UafmDJx9h8aL8mGnosWX6EiHoEoJv4JfijwsEPC7Y2ENH3iSQmDyo2gGhj2DD2L"
PINECONE_INDEX_NAME = "lma"
# ---------------------

def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler()]
    )

def get_pinecone_index():
    """Returns a Pinecone Index object, handling both new and legacy SDKs."""
    try:
        from pinecone import Pinecone
        pc = Pinecone(api_key=PINECONE_API_KEY)
        return pc.Index(PINECONE_INDEX_NAME)
    except ImportError:
        # Legacy SDK support
        pinecone.init(api_key=PINECONE_API_KEY, environment="us-east-1")
        return pinecone.Index(PINECONE_INDEX_NAME)

def normalize_scores(scores: List[float]) -> np.ndarray:
    """Min-Max normalization to make Dense and BM25 scores comparable."""
    if not scores:
        return np.array([])
    arr = np.array(scores)
    if arr.max() == arr.min():
        return arr # Avoid division by zero
    return (arr - arr.min()) / (arr.max() - arr.min())

def main():
    parser = argparse.ArgumentParser(description="Hybrid Retrieval & Reranking System")
    parser.add_argument("--index-dir", required=True, help="Directory containing bm25.pkl")
    parser.add_argument("--query", required=True, help="The search query")
    parser.add_argument("--topk", type=int, default=5, help="Number of final chunks to return")
    parser.add_argument("--rerank-k", type=int, default=50, help="Number of candidates to rerank")
    args = parser.parse_args()

    setup_logging()
    index_dir = Path(args.index_dir)
    bm25_path = index_dir / "bm25.pkl"

    # ---------------------------------------------------------
    # 1. DENSE RETRIEVAL (Pinecone)
    # ---------------------------------------------------------
    logging.info(f"Encoding query: '{args.query}'")
    # Use the same model used in build_pinecone.py
    emb_model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")
    query_vector = emb_model.encode(args.query).tolist()

    logging.info("Querying Pinecone...")
    index = get_pinecone_index()
    
    # Fetch more candidates than needed to allow for intersection with BM25
    dense_results = index.query(
        vector=query_vector, 
        top_k=args.rerank_k, 
        include_metadata=True
    )

    # Dictionary to hold merged candidates: {chunk_id: candidate_dict}
    candidates: Dict[str, Dict] = {}

    # Process Dense Results
    for match in dense_results['matches']:
        # Handle potential differences in Pinecone SDK response objects
        mid = match['id'] if isinstance(match, dict) else match.id
        score = match['score'] if isinstance(match, dict) else match.score
        meta = match['metadata'] if isinstance(match, dict) else match.metadata
        
        candidates[mid] = {
            "chunk_id": mid,
            "text": meta.get('text', ''),
            "chunk_type": meta.get('chunk_type', 'unknown'),
            "file_path": meta.get('file_path', 'unknown'),
            "dense_score": score,
            "bm25_score": 0.0, # Initialize
            "metadata": meta
        }

    # ---------------------------------------------------------
    # 2. SPARSE RETRIEVAL (BM25)
    # ---------------------------------------------------------
    if bm25_path.exists():
        logging.info("Querying BM25...")
        try:
            with open(bm25_path, "rb") as f:
                bm25_data = pickle.load(f)
            
            bm25 = bm25_data["bm25"]
            chunk_ids = bm25_data["chunk_ids"]
            all_metas = bm25_data["metas"]

            tokenized_query = word_tokenize(args.query.lower())
            doc_scores = bm25.get_scores(tokenized_query)
            
            # Get indices of top N scorers
            top_n_indices = np.argsort(doc_scores)[::-1][:args.rerank_k]

            for idx in top_n_indices:
                cid = chunk_ids[idx]
                score = doc_scores[idx]
                
                # If exists from dense, update score; else add new
                if cid in candidates:
                    candidates[cid]["bm25_score"] = score
                else:
                    meta = all_metas[idx]
                    candidates[cid] = {
                        "chunk_id": cid,
                        "text": meta.get("text", ""),
                        "chunk_type": meta.get("chunk_type", "unknown"),
                        "file_path": meta.get("file_path", "unknown"),
                        "dense_score": 0.0,
                        "bm25_score": score,
                        "metadata": meta
                    }
        except Exception as e:
            logging.error(f"BM25 retrieval failed: {e}")
    else:
        logging.warning("BM25 index not found. Proceeding with Dense only.")

    # ---------------------------------------------------------
    # 3. HYBRID FUSION
    # ---------------------------------------------------------
    logging.info("Fusing scores...")
    candidate_list = list(candidates.values())
    
    if not candidate_list:
        logging.error("No results found.")
        return

    # Extract score lists
    d_scores = [c['dense_score'] for c in candidate_list]
    b_scores = [c['bm25_score'] for c in candidate_list]

    # Normalize
    d_norm = normalize_scores(d_scores)
    b_norm = normalize_scores(b_scores)

    # Weighted Sum (Alpha = 0.6 favor dense)
    # You can adjust this based on "Experiment and learn which method works" [cite: 61]
    alpha = 0.6
    for i, cand in enumerate(candidate_list):
        cand['hybrid_score'] = (alpha * d_norm[i]) + ((1 - alpha) * b_norm[i])

    # Sort by Hybrid Score and select top candidates for Reranking
    to_rerank = sorted(candidate_list, key=lambda x: x['hybrid_score'], reverse=True)[:args.rerank_k]

    # ---------------------------------------------------------
    # 4. RERANKING (Cross-Encoder)
    # ---------------------------------------------------------
    logging.info(f"Reranking top {len(to_rerank)} candidates...")
    # Using a standard Cross-Encoder model suitable for RAG
    reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
    
    pairs = [[args.query, c['text']] for c in to_rerank]
    
    if pairs:
        rerank_scores = reranker.predict(pairs)
        for i, c in enumerate(to_rerank):
            c['rerank_score'] = float(rerank_scores[i])
    else:
        logging.warning("No pairs to rerank.")
        return

    # Sort by Rerank Score and take top K
    final_results = sorted(to_rerank, key=lambda x: x['rerank_score'], reverse=True)[:args.topk]

    # ---------------------------------------------------------
    # 5. FINAL OUTPUT & PROMPT ASSEMBLY
    # ---------------------------------------------------------
    print("\n" + "="*60)
    print(f"QUERY: {args.query}")
    print("="*60 + "\n")

    context_parts = []

    for rank, item in enumerate(final_results, 1):
        # Friend's code uses 'parent', 'child', 'grandchild' - useful for context
        ctype = item['chunk_type'].upper()
        score = item['rerank_score']
        text = item['text'].replace("\n", " ").strip()
        file_name = Path(item['file_path']).name
        
        print(f"Rank {rank} | Score: {score:.4f} | Type: {ctype} | Source: {file_name}")
        print(f"Text: {text[:200]}...") # Preview
        print("-" * 40)

        # Build coherent context block [cite: 69]
        context_parts.append(f"Source ({file_name}, {ctype}):\n{item['text']}")

    # Assemble final Prompt for the Agent
    full_context = "\n\n---\n\n".join(context_parts)
    
    system_prompt = (
        f"You are a Subject Matter Expert AI.\n"
        f"Use the following retrieved context to answer the user's question.\n\n"
        f"CONTEXT:\n{full_context}\n\n"
        f"QUESTION: {args.query}\n\n"
        f"ANSWER:"
    )

    # Save prompt for debug/audit
    with open(index_dir / "last_prompt.txt", "w", encoding="utf-8") as f:
        f.write(system_prompt)
        
    print(f"\n[INFO] Final prompt saved to {index_dir / 'last_prompt.txt'}")

if __name__ == "__main__":
    main()