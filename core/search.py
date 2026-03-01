import pickle
import numpy as np
from pathlib import Path
from typing import List, Dict
import pinecone
from sentence_transformers import SentenceTransformer, CrossEncoder
from nltk.tokenize import word_tokenize
import config

def _get_pinecone_index():
    """Returns a Pinecone Index object."""
    try:
        from pinecone import Pinecone
        pc = Pinecone(api_key=config.PINECONE_API_KEY)
        return pc.Index(config.PINECONE_INDEX_NAME)
    except ImportError:
        pinecone.init(api_key=config.PINECONE_API_KEY, environment="us-east-1")
        return pinecone.Index(config.PINECONE_INDEX_NAME)

def _normalize_scores(scores: List[float]) -> np.ndarray:
    """Min-Max normalization."""
    if not scores:
        return np.array([])
    arr = np.array(scores)
    if arr.max() == arr.min():
        return arr
    return (arr - arr.min()) / (arr.max() - arr.min())


class HybridSearcher:
    """
    Loads all models and data ONCE and provides a fast .search() method.
    """
    def __init__(self, bm25_path: Path):
        print("Loading HybridSearcher models...")
        # Load models
        self.emb_model = SentenceTransformer(config.EMBEDDING_MODEL)
        self.reranker = CrossEncoder(config.RERANKER_MODEL)
        
        # Connect to Pinecone
        self.pinecone_index = _get_pinecone_index()
        
        # Load BM25 data
        self.bm25_data = None
        if bm25_path.exists():
            with open(bm25_path, "rb") as f:
                self.bm25_data = pickle.load(f)
            print("BM25 data loaded successfully.")
        else:
            print(f"Warning: BM25 pickle not found at {bm25_path}. Sparse search will be skipped.")
        
        print("HybridSearcher ready.")

    def search(self, query: str) -> str:
        """Performs the full hybrid search and reranking pipeline."""
        try:
            # 1. DENSE RETRIEVAL (Pinecone)
            query_vector = self.emb_model.encode(query).tolist()
            dense_results = self.pinecone_index.query(
                vector=query_vector, 
                top_k=config.RAG_RERANK_K, 
                include_metadata=True
            )
            
            candidates: Dict[str, Dict] = {}
            for match in dense_results['matches']:
                mid, score, meta = match.id, match.score, match.metadata
                candidates[mid] = {
                    "text": meta.get('text', ''),
                    "file_path": meta.get('file_path', 'unknown'),
                    "dense_score": score,
                    "bm25_score": 0.0,
                }

            # 2. SPARSE RETRIEVAL (BM25)
            if self.bm25_data:
                bm25 = self.bm25_data["bm25"]
                chunk_ids = self.bm25_data["chunk_ids"]
                all_metas = self.bm25_data["metas"]
                
                tokenized_query = word_tokenize(query.lower())
                doc_scores = bm25.get_scores(tokenized_query)
                top_n_indices = np.argsort(doc_scores)[::-1][:config.RAG_RERANK_K]

                for idx in top_n_indices:
                    cid, score = chunk_ids[idx], doc_scores[idx]
                    if cid in candidates:
                        candidates[cid]["bm25_score"] = score
                    else:
                        meta = all_metas[idx]
                        candidates[cid] = {
                            "text": meta.get("text", ""),
                            "file_path": meta.get("file_path", "unknown"),
                            "dense_score": 0.0,
                            "bm25_score": score,
                        }
            
            # 3. SCORE FUSION
            candidate_list = list(candidates.values())
            if not candidate_list:
                return "No relevant documents found."

            d_scores = [c['dense_score'] for c in candidate_list]
            b_scores = [c['bm25_score'] for c in candidate_list]
            d_norm = _normalize_scores(d_scores)
            b_norm = _normalize_scores(b_scores)

            for i, cand in enumerate(candidate_list):
                cand['hybrid_score'] = (config.RAG_ALPHA * d_norm[i]) + ((1 - config.RAG_ALPHA) * b_norm[i])
            
            to_rerank = sorted(candidate_list, key=lambda x: x['hybrid_score'], reverse=True)[:config.RAG_RERANK_K]

            # 4. RERANKING
            pairs = [[query, c['text']] for c in to_rerank]
            if pairs:
                rerank_scores = self.reranker.predict(pairs)
                for i, c in enumerate(to_rerank):
                    c['rerank_score'] = float(rerank_scores[i])
            
            final_results = sorted(to_rerank, key=lambda x: x.get('rerank_score', 0), reverse=True)[:config.RAG_TOP_K]

            # 5. FORMAT OUTPUT
            context_parts = [f"Source ({Path(item['file_path']).name}):\n{item['text']}" for item in final_results]
            return "\n\n---\n\n".join(context_parts)

        except Exception as e:
            return f"Search Error: {e}"