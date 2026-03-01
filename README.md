# Project Report — Legal SME Agent

## Summary
A production-oriented Legal Subject Matter Expert (SME) conversational agent combining hybrid retrieval (sparse + dense), hierarchical chunking, embedding-based vector search (Pinecone), BM25 lexical retrieval, and a cross-encoder reranker. Designed for high-precision legal Q&A, document discovery, and automated report generation with tool calling and guardrails for prompt safety.

### Command to run app
```bash
streamlit run app.py --server.port 8501 --server.address 0.0.0.0
```

### System Architecture
![system architecture diagram](system_architecture_diagram.png)

## Table of contents
- Features & components
- End-to-end data processing & preprocessing pipeline
- Data chunking strategy (implementation & justification)
- Embedding model: all-mpnet-base-v2 (why)
- Vector DB choice: Pinecone vs Elasticsearch / Milvus / FAISS
- Hybrid retrieval: BM25 + dense + reranker (algorithm + justification)
- Why Cross-Encoder / reranking is preferred over BGE-style reranker
- Keyword-based retrieval (BM25) rationale
- SME agent architecture, tools, and examples
- Guardrails & prompt injection protection
- Prompt/tool-calling behavior: variations and examples
- Operational considerations, evaluation, and recommended improvements
- Appendix: key config knobs and recommended experiment logs

---

## Features & components (detailed)
- Streamlit UI: `app.py` — interactive chat, file downloads
- Session Persistence: chat history can be accessed
- Agent orchestration using LangGraph: `llm_agent.py` — tool routing, conditional edges.
- Ingestion pipeline:
  - Extraction: `data_preprocessing.py` available output formats include pdf, docx, txt, pptx
  - Dedup & metadata enrichment: hashing, path-based inference.
  - Verified output: `documents.jsonl`, `data_verification.py`.
- Chunking: `data_chunking.py` — hierarchical token-aware chunker (parent/child/grandchild).
- Sparse index: `build_bm25.py` — BM25 index persisted to `index_output/`.
- Dense index & store: `build_pinecone.py` — batch embedding and Pinecone upserts.
- Hybrid search & rerank: `core/search.py`, `retrieve_rerank.py`.
- Tools: `core/tools.py` — `rag_search_tool`, `generate_report`, `send_email`, tooling glue.
- Guardrails: `core/guardrails.py` — keyword checks + gatekeeper LLM classifier.
- Generated content & logs: `generated_content/`, `logs/`.

Significance points:
- Modular design: ingestion, chunking, indexing, retrieval, reranking, UI and tools are decoupled for independent testing and deployment.
- Reproducibility: jsonl artifacts and index artifacts support deterministic re-indexing.
- Safety-first: guardrails prevent blindly obeying malicious instructions or leaking secrets.
- Web Search: using Tavily API

## End-to-end data processing & preprocessing pipeline
1. Source collection
   - Raw files scanned and normalized; `DocumentPreprocessor` handles format extraction.
2. Text extraction & normalization
   - Charset normalization, whitespace/line-break normalization, removal of boilerplate (configurable).
3. Metadata inference & deduplication
   - File-based metadata (path, filename, size, mtime) and SHA-256 of canonicalized text for dedupe.
4. Chunking
   - Hierarchical token-aware splitting (parent → child → grandchild); each chunk preserved with document provenance and positional metadata.
5. BM25 preparation
   - Tokenization and inverted index and term statistics stored for fast lexical lookup.
6. Embedding generation & vector upsert
   - Batched encoding with `sentence-transformers/all-mpnet-base-v2`, vectors stored in Pinecone with metadata.
7. Validation & audit
   - Data verification checks (lengths, hash consistency) and ingestion audit logs.

Design rationale:
- Token-awareness prevents exceeding embedding and model token budgets.
- Storing provenance (doc id, chunk id, offsets) ensures traceability for legal citations.
- Separating BM25 and vector indexes gives orthogonal retrieval signals (lexical vs semantic).

---

## Data chunking strategy: hierarchical, token-aware splitting

Implementation highlights (from `data_chunking.py`):
- Three-tier hierarchy:
  - Parent: ~2048 tokens (section-level)
  - Child: ~512 tokens (paragraph/group)
  - Grandchild: ~128 tokens (sentence-level / snippet)
- Uses token counting via a tiktoken-compatible TokenCounter to measure true token lengths rather than characters.
- Overlap: configurable overlap on splits (configurable to 10–30% of chunk length).
- Each chunk keeps:
  - chunk_id, parent_id, start_offset, end_offset, token_count, text, metadata (doc id, file path).

Justification (why this strategy):
- Preserves multi-granular context: large chunks retain narrative/structure for synthesis tasks; small chunks improve pinpoint precision for direct answers and snippet attribution.
- Token-awareness aligns with embedding models and LLM prompt budgets — prevents unexpected truncation and optimizes information per token.
- Overlap reduces boundary loss (important for sentences split mid-argument).
- Hierarchy enables flexible retrieval strategies: for an exact quote use grandchild; for context synthesis use parent + top-k children.

Trade-offs:
- More chunks → higher index size and embedding costs. Mitigated by:
  - Configuring granularity per document type (contracts vs short memos).
  - Deduplication across chunks with identical text.


## Embedding generation
We used `sentence-transformers/all-mpnet-base-v2` for embedding generation.

### Justification:
- High semantic fidelity for sentence & paragraph embeddings; strong out-of-the-box performance on semantic search / STS benchmarks.
- Good balance: accuracy vs compute — smaller than large transformer families, but higher quality than older SBERT base models.
- Robust for short-to-medium legal texts (sentences, paragraphs, citations).
- Well-supported by SentenceTransformers for batching, pooling, and fine-grained encoding.

Advantages:
- Lower inference latency and memory requirements compared to very large models (helps batch embedding jobs and cost).
- Sentence-transformers tooling simplifies embedding caching, pooling, and optimizer workflows.


## Vector DB choice: Pinecone

### Pinecone:
- Fully managed service → minimal operational overhead (no sharding, replication concerns).
- Low-latency ANN, metadata filters, upsert & delete semantics, dimensionality management.
- Better abstractions
- In FAISS, when we update the database, a new database is reinitialized, which takes longer
- We also experimented with FAISS, but the results were unsatisfactory.

### Issues with the other alternatives:
- FAISS: No hosted management; requires additional infra for persistence, fault-tolerance, cross-node query routing.
- Milvus: excessive operational complexity for small teams; heavier resource needs and cluster management.
- Elasticsearch: Not as optimized for dense retrieval as dedicated vector DBs; requires tuning and can be expensive for vector workloads.


## Hybrid retrieval & reranking:
This has been implemented in `core/search.py`, `retrieve_rerank.py`.
### Algorithm:
1. Candidate generation
   - Dense retrieval: encode query → query Pinecone → return top-N dense candidates.
   - Sparse retrieval: query BM25 → return top-M lexical candidates.
2. Candidate fusion
   - Normalize dense and BM25 scores using min-max normalization, compute weighted hybrid score:
     `hybrid_score = alpha * dense_norm + (1 - alpha) * bm25_norm`
   - Alpha controlled by `RAG_ALPHA` (config).
3. Reranking
   - Cross-Encoder scores (query, chunk_text) pairs for top-K fused candidates.
   - Final ranking by cross-encoder score (optionally blended with hybrid_score).

### Justification:
- Dense retrieval finds semantically related paraphrases and conceptual matches.
- BM25 captures exact lexical cues like citations, statute numbers, named entities, legal phrases — high recall for precise legal queries.
- Cross-Encoder reranker applies deep joint encoding to refine the final ordering, improving precision on top results where correctness matters.
- Hybrid approach covers both semantics and lexicon; combined with a heavy-weight reranker yields high precision and acceptable latency (reranker runs on a small top-K).


## Why MiniLM for Reranking

- `ms-marco-MiniLM-L-6-v2` uses a smaller model than BGE for reranking, which makes it significantly faster for the task. 
- We take top 50 elements for reranking. This gets extremely slow for a bigger model


## Keyword-based retrieval: BM25 rationale

Why BM25 is included:
- Legal text benefits from exact-match signals: statute sections, case citations, parties' names, dates, and named jargon — BM25 excels at this.
- Semantic encoders may not reliably prioritize exact token matches (e.g., "Section 9(2)" vs paraphrase).
- BM25 provides complementary high-recall lexical signals that improve overall retrieval when fused with dense scores.

Implementation notes:
- BM25 built from tokenized chunks; uses term frequency and document frequency scoring; top candidates merged with dense ones.
- BM25 is fast and interpretable — results help debug and trace why certain documents are retrieved.


## SME Agent & Tools (capabilities, examples, and tool contract)

Available tools (`core/tools.py`):
- rag_search_tool(query: str, k: int = 10) -> structured search results (chunks + scores + provenance).
- generate_report(title: str, content: str, format: str="pdf") -> path to saved artifact.
- send_email(to: str, subject: str, body: str, attachments: List[str]) -> SMTP send status.
- utility tools: `list_documents`, `get_document_text`, `get_chunk_by_id`.

Tool calling contract:
- Tools accept simple JSON-like inputs; agent expects the LLM to either:
  - Call tools explicitly with a structured tool call (preferred), or
  - Describe intent; wrapper will attempt to parse and map to the nearest tool.

Example: rag_search_tool response (abbreviated)
- Returns array of:
  - chunk_id, doc_id, text_snippet, score, source_path, start_offset, end_offset.

Significance:
- Tools are atomic and auditable — essential for legal workflows where provenance and repeatability are required.
- Results from tools are used to build evidence-backed LLM responses and generate downloadable artifacts.

---

## Guardrails & prompt-injection protection

Components:
- Regex/keyword checks: quick blocklist scan for obvious injurious patterns.
- Gatekeeper LLM classifier: lightweight classification via a secondary model to detect subtle instruction injection.
- Operational policy: disallow tool-executing actions when guardrails fail; log and surface warnings.

Design notes:
- Two-layer approach reduces false negatives: cheap deterministic checks + probabilistic model.
- All tool calls and generated artifacts are logged for auditability.

Recommendations:
- Periodically update keyword lists and retrain gatekeeper on new prompt-injection examples.
- Add per-user rate limits and throttling to reduce abuse vectors.

---

## Prompt / Tool-calling behavior: variations and examples

1. Precise tool call (structured)
- LLM returns specific JSON payload:
  - Example: {"tool": "rag_search_tool", "args": {"query": "what are precedents for Section 34 negligence", "k": 10}}
- Tool executed directly by graph node.

2. Casual natural-language intent (less customized prompts)
- LLM replies: "Find all cases mentioning Section 34 negligence and summarize the key holdings."
- Agent wrapper interprets intent using light parsing, maps to `rag_search_tool` + `generate_report`.
- If ambiguous, tool node prompts for clarification.

3. Hybrid (implicit + explicit)
- LLM provides answer then requests a supporting document: "Here's the summary. Please attach top 3 supporting case snippets."
- Wrapper triggers `rag_search_tool` (k=3), then `generate_report` to attach snippets.

Significance:
- The system tolerates both highly structured tool calls and casual prompts; this improves UX while preserving correctness via tool contract parsing and guardrails.
- Less-customized prompts are routed correctly because tool detection inspects returned text for triggers or intent patterns before deciding to invoke a tool.

## Appendix: key config knobs (where to tune)
- EMBEDDING_MODEL — `sentence-transformers/all-mpnet-base-v2`
- RERANKER_MODEL — cross-encoder checkpoint or path
- RAG_ALPHA — weight for dense vs BM25 fusion (0..1)
- CHUNK_SIZES — parent/child/grandchild token sizes and overlaps
- BM25_TOP_K, PINECONE_TOP_K, RERANK_TOP_K
- GUARDRAIL_KEYWORDS and gatekeeper model endpoint
- PINECONE_INDEX_NAME, metric, dimension

## Demo Video
[Demo Video Drive Link](https://drive.google.com/file/d/1GPFns49WkcAvR7_oDPLq-FB_KoWpjz2H/view?usp=sharing)
