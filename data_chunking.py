#!/usr/bin/env python3
"""
data_chunking.py (Merged Version)

- Contains embedded HierarchicalChunker (Friend's Code).
- Reads documents.jsonl.
- Outputs index_output/metadata.jsonl (flattened chunks).
"""

import argparse
import json
import logging
import time
import uuid
from pathlib import Path
from logging.handlers import RotatingFileHandler
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Optional

from langchain_text_splitters import RecursiveCharacterTextSplitter
try:
    from langchain_experimental.text_splitter import SemanticChunker
    from sentence_transformers import SentenceTransformer
    SEMANTIC_AVAILABLE = True
except ImportError:
    SEMANTIC_AVAILABLE = False

import tiktoken

@dataclass
class Chunk:
    id: str
    text: str
    chunk_type: str  # 'parent', 'child', 'grandchild'
    parent_id: Optional[str]
    token_count: int
    metadata: Dict[str, Any]

class TokenCounter:
    def __init__(self, encoding_name: str = "cl100k_base"):
        self.encoding = tiktoken.get_encoding(encoding_name)
    def count_tokens(self, text: str) -> int:
        return len(self.encoding.encode(text))

class HierarchicalChunker:
    def __init__(self, parent_chunk_size=2048, child_chunk_size=512, grandchild_chunk_size=128, 
                 chunk_overlap=50, use_semantic_chunking=True, embedding_model_name="BAAI/bge-small-en-v1.5"):
        self.token_counter = TokenCounter()
        self.use_semantic = use_semantic_chunking and SEMANTIC_AVAILABLE
        
        # Parent Splitter
        self.parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=parent_chunk_size * 4,
            chunk_overlap=chunk_overlap * 4,
            length_function=self.token_counter.count_tokens,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        
        # Child Splitter
        if self.use_semantic:
            logging.info(f"Using semantic chunking with {embedding_model_name}")
            self.embedding_model = SentenceTransformer(embedding_model_name)
            self.child_splitter = RecursiveCharacterTextSplitter(
                chunk_size=child_chunk_size * 4,
                chunk_overlap=chunk_overlap * 4,
                length_function=self.token_counter.count_tokens
            )
        else:
            self.child_splitter = RecursiveCharacterTextSplitter(
                chunk_size=child_chunk_size * 4,
                chunk_overlap=chunk_overlap * 4,
                length_function=self.token_counter.count_tokens
            )
            
        # Grandchild Splitter
        self.grandchild_splitter = RecursiveCharacterTextSplitter(
            chunk_size=grandchild_chunk_size * 4,
            chunk_overlap=int(chunk_overlap * 0.5) * 4,
            length_function=self.token_counter.count_tokens
        )

    def chunk_document(self, text: str, document_metadata: Dict[str, Any]) -> List[Chunk]:
        all_chunks = []
        
        # 1. Parent
        parent_texts = self.parent_splitter.split_text(text)
        for p_idx, p_txt in enumerate(parent_texts):
            p_id = str(uuid.uuid4())
            p_chunk = Chunk(
                id=p_id, text=p_txt, chunk_type="parent", parent_id=None,
                token_count=self.token_counter.count_tokens(p_txt),
                metadata={**document_metadata, "chunk_index": p_idx, "granularity": "large"}
            )
            all_chunks.append(p_chunk)
            
            # 2. Child
            child_texts = self.child_splitter.split_text(p_txt)
            for c_idx, c_txt in enumerate(child_texts):
                c_id = str(uuid.uuid4())
                c_chunk = Chunk(
                    id=c_id, text=c_txt, chunk_type="child", parent_id=p_id,
                    token_count=self.token_counter.count_tokens(c_txt),
                    metadata={**document_metadata, "parent_chunk_id": p_id, "granularity": "medium"}
                )
                all_chunks.append(c_chunk)
                
                # 3. Grandchild
                gc_texts = self.grandchild_splitter.split_text(c_txt)
                for g_idx, g_txt in enumerate(gc_texts):
                    g_id = str(uuid.uuid4())
                    g_chunk = Chunk(
                        id=g_id, text=g_txt, chunk_type="grandchild", parent_id=c_id,
                        token_count=self.token_counter.count_tokens(g_txt),
                        metadata={**document_metadata, "parent_chunk_id": c_id, "grandparent_chunk_id": p_id, "granularity": "small"}
                    )
                    all_chunks.append(g_chunk)
        return all_chunks

def setup_logging(log_dir: Path):
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            RotatingFileHandler(log_dir / "chunking.log", maxBytes=5_000_000, backupCount=3),
            logging.StreamHandler()
        ]
    )

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("jsonl", help="Input documents.jsonl")
    parser.add_argument("--output-dir", default="./index_output")
    parser.add_argument("--use-semantic", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(out_dir / "logs")

    chunker = HierarchicalChunker(use_semantic_chunking=args.use_semantic)

    docs_processed = 0
    chunks_generated = 0
    meta_out = out_dir / "metadata.jsonl"

    with open(args.jsonl, "r", encoding="utf-8") as f_in, \
         open(meta_out, "w", encoding="utf-8") as f_out:
        
        for line in f_in:
            if not line.strip(): continue
            try:
                doc = json.loads(line)
                text = doc.get("text", "")
                if not text: continue

                # Prepare metadata
                meta = doc.get("metadata", {})
                meta["file_path"] = doc.get("file_path", "unknown")
                meta["doc_id"] = doc.get("id", str(uuid.uuid4()))

                chunks = chunker.chunk_document(text, meta)
                
                for c in chunks:
                    # Flatten for storage
                    record = {
                        "chunk_id": c.id,
                        "doc_id": meta["doc_id"],
                        "text": c.text,
                        "chunk_type": c.chunk_type,
                        "parent_id": c.parent_id,
                        "token_count": c.token_count,
                        "file_path": meta["file_path"],
                        "metadata": c.metadata
                    }
                    f_out.write(json.dumps(record, ensure_ascii=False) + "\n")
                    chunks_generated += 1
                
                docs_processed += 1
                if docs_processed % 10 == 0:
                    logging.info(f"Processed {docs_processed} docs, {chunks_generated} chunks generated.")

            except Exception as e:
                logging.error(f"Error processing line: {e}")

    logging.info(f"Completed. Total Docs: {docs_processed}, Total Chunks: {chunks_generated}")

if __name__ == "__main__":
    main()