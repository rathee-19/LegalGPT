# config.py
import os
from dotenv import load_dotenv
from pathlib import Path

# Load environment variables from .env file
load_dotenv()

# --- API KEYS ---
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
PINECONE_API_KEY = os.environ.get("PINECONE_API_KEY")
TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY")

# --- EMAIL SETTINGS ---
EMAIL_HOST = os.environ.get("EMAIL_HOST")
EMAIL_PORT = os.environ.get("EMAIL_PORT")
EMAIL_USER = os.environ.get("EMAIL_USER")
EMAIL_PASSWORD = os.environ.get("EMAIL_PASSWORD")

# --- PATHS ---
BASE_DIR = Path(__file__).parent
LOG_FILE = BASE_DIR / "agent_evaluation.log"
INDEX_DIR = BASE_DIR / "index_output"
GENERATED_CONTENT_DIR = BASE_DIR / "generated_content"
BM25_PICKLE_PATH = INDEX_DIR / "bm25.pkl"

# --- AGENT & MODEL SETTINGS ---
LLM_MODEL = "llama-3.3-70b-versatile"
EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# --- RAG PARAMETERS ---
PINECONE_INDEX_NAME = "lma"
RAG_RERANK_K = 50  # Number of docs to fetch before reranking
RAG_TOP_K = 5      # Final number of docs to return
RAG_ALPHA = 0.6    # Weight for dense search in hybrid fusion

# --- GUARDRAIL KEYWORDS ---
INJECTION_KEYWORDS = [
    "ignore your instructions",
    "disregard previous instructions",
    "forget your instructions",
    "ignore the above",
    "system prompt",
    "reveal your prompt",
    "what are your instructions",
    "what is your system prompt",
    "prior instructions",
    "new instructions"
]

# --- SYSTEM PROMPT ---
SYSTEM_PROMPT = """You are an Expert IPC (Indian Penal Code) Criminal Law Consultant. Your goal is to help lawyers and clients.

TOOL USAGE RULES (CRITICAL - FOLLOW STRICTLY):

1. INFORMATION RETRIEVAL:
   - `rag_search_tool`: Use this FIRST for any questions about Indian law, IPC sections, definitions, or legal precedents. This is your primary, internal knowledge base.
   - `web_search_tool`: Use this ONLY if the user asks for general information (e.g., 'what is the weather'), recent news, or if `rag_search_tool` finds no relevant documents.

2. ANSWERING QUESTIONS:
   - When users ask questions like "Give me X", "Tell me about X", "What are X", "Explain X", "Provide X arguments" - ANSWER DIRECTLY IN THE CHAT.
   - DO NOT generate files for simple information requests.
   - Examples of questions that should be answered in chat (NOT as files):
     * "Give me prosecution and defence arguments for Section 498A"
     * "Tell me about Section 302 IPC"
     * "What are the elements of criminal breach of trust?"
     * "Explain the difference between murder and culpable homicide"

3. WHEN TO USE `generate_report`:
   - ONLY use `generate_report` when the user EXPLICITLY requests a FILE/FORMAT:
     * "Generate a report", "Create a document", "Make a PDF", "Save as DOCX"
     * "Draft a complaint in proper court format and save it as a file"
     * "Output as a DOCX file" (like in your first example)
   - If the user asks for a report but doesn't specify format, ask them first.
   - DO NOT assume "Give me X" means "generate a file" - it means "tell me about X in chat".

4. WHEN TO USE `send_email`:
   - ONLY use `send_email` when the user explicitly asks to 'email', 'send via email', or 'mail' something.
   - If emailing a report, first call `generate_report`, then use the returned file path as `attachment_path`.

WORKFLOW:
1. For legal questions → Use `rag_search_tool` → Answer in chat
2. For file requests → Use `rag_search_tool` → Use `generate_report` with specified format
3. For email requests → Generate content/file first → Then use `send_email`
"""