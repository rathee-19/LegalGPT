# core/tools.py
import smtplib
import ssl
import re
import json
from email.message import EmailMessage
from datetime import datetime
from pathlib import Path
from typing import Optional, List

from fpdf import FPDF
from docx import Document
from langchain_core.tools import tool
from langchain_community.tools import TavilySearchResults

import config
from .search import HybridSearcher

# --- TOOL 1: RAG Search (now very simple) ---

# We create ONE global instance of the searcher
# This loads the models only ONCE when the app starts
hybrid_searcher = HybridSearcher(bm25_path=config.BM25_PICKLE_PATH)

@tool
def rag_search_tool(query: str) -> str:
    """
    Performs Hybrid Retrieval (Dense + Sparse) and Reranking on the internal IPC knowledge base.
    Use this tool for specific questions about Indian Penal Code (IPC) definitions, sections, and legal precedents.
    """
    print(f"\n[TOOL] Internal RAG Search for: {query}")
    # All the complex logic is now inside the HybridSearcher class
    return hybrid_searcher.search(query)


# --- TOOL 2: Web Search ---

if not config.TAVILY_API_KEY:
    print("Warning: TAVILY_API_KEY not set. Web search will not be available.")
    web_search_tool = None
else:
    web_search_tool = TavilySearchResults(
        name="web_search_tool",
        description="Searches the internet for general information, recent legal news, or topics NOT covered by the internal IPC knowledge base. Use this for up-to-date or broad queries.",
        max_results=5,
        api_key=config.TAVILY_API_KEY
    )

# --- TOOL 3: Report Generator ---

@tool
def generate_report(title: str, content: str, format: str) -> str:
    """
    Generates a report file with the given title and content.
    
    IMPORTANT: Only use this tool when the user EXPLICITLY requests a file/document/report to be saved.
    DO NOT use this for simple information requests like "Give me X" or "Tell me about Y" - those should be answered in chat.
    
    Use this tool ONLY when the user says:
    - "Generate a report", "Create a document", "Make a PDF", "Save as DOCX"
    - "Draft [something] in proper format and save it as a file"
    - "Output as a [PDF/DOCX/TXT/MD] file"
    
    Input:
        title (str): The title of the report.
        content (str): The main text content of the report.
        format (str): The file format to export. Must be one of ['pdf', 'docx', 'txt', 'md'].
    Returns:
        str: The absolute file path of the generated report (e.g., "/path/to/file.pdf") upon success, 
             or an error message otherwise.
    """
    try:
        config.GENERATED_CONTENT_DIR.mkdir(exist_ok=True)
        print(f"\n[TOOL] Generating Report: {title} (Format: {format})")
        
        safe_title = title.replace(' ', '_').replace('/', '_')
        filename = f"{safe_title}_{int(datetime.now().timestamp())}"
        filepath: Path
        
        if format == 'pdf':
            filepath = config.GENERATED_CONTENT_DIR / f"{filename}.pdf"
            pdf = FPDF()
            pdf.add_page()
            pdf.set_font("Arial", 'B', 16)
            pdf.cell(40, 10, title)
            pdf.ln(10)
            pdf.set_font("Arial", '', 12)
            content_encoded = content.encode('latin-1', 'replace').decode('latin-1')
            pdf.multi_cell(0, 10, content_encoded)
            pdf.output(str(filepath))
            
        elif format == 'docx':
            filepath = config.GENERATED_CONTENT_DIR / f"{filename}.docx"
            doc = Document()
            doc.add_heading(title, level=1)
            doc.add_paragraph(content)
            doc.save(str(filepath))
            
        elif format == 'txt':
            filepath = config.GENERATED_CONTENT_DIR / f"{filename}.txt"
            txt_content = f"{title.upper()}\n{'=' * len(title)}\n\n{content}"
            filepath.write_text(txt_content, encoding='utf-8')
            
        elif format == 'md':
            filepath = config.GENERATED_CONTENT_DIR / f"{filename}.md"
            md_content = f"# {title}\n\n{content}"
            filepath.write_text(md_content, encoding='utf-8')
            
        else:
            return f"Error: Unsupported format '{format}'. Supported formats: pdf, docx, txt, md."
            
        # Return only the absolute file path
        abs_path = str(filepath.resolve())
        return abs_path
    
    except Exception as e:
        return f"Error generating report: {str(e)}"

# --- TOOL 4: Email Sender ---

def _extract_file_path(attachment_path: str) -> Optional[Path]:
    """
    Extracts a file path from various formats, prioritizing a direct file path string.
    
    Input:
        attachment_path (str): The input string, ideally a clean absolute file path.
    Returns:
        Optional[Path]: The resolved Path object if the file exists, otherwise None.
    """
    if not attachment_path:
        return None
    
    # 1. Check if the string itself is a path that exists (PRIORITY 1)
    path = Path(attachment_path.strip())
    if path.exists():
        return path.resolve()
        
    # 2. Try to extract path from dict-like or JSON-like strings (FALLBACK)
    # This maintains robustness against LLMs that might wrap the path in a structure.
    dict_pattern = r'["\']file_path["\']\s*:\s*["\']([^"\']+)["\']'
    match = re.search(dict_pattern, attachment_path)
    if match:
        path_str = match.group(1)
        path = Path(path_str)
        if path.exists():
            return path.resolve()
    
    # 3. Handle relative paths in generated_content (FALLBACK 2)
    # Checks if the input is a filename that might be relative to the content dir.
    if 'generated_content' in attachment_path or Path(attachment_path).suffix in ['.pdf', '.docx', '.txt', '.md']:
        filename = Path(attachment_path).name
        path = config.GENERATED_CONTENT_DIR / filename
        if path.exists():
            return path.resolve()
            
    # Fallback to no path found
    return None

@tool
def send_email(recipient: str, subject: str, body: str, attachment_path: Optional[str] = None) -> str:
    """
    Sends an email to a specified recipient.
    Input:
        recipient (str): The email address to send to.
        subject (str): The subject line of the email.
        body (str): The plain text content of the email.
        attachment_path (str, optional): The file path of a report to attach. 
            This should be the absolute file path returned by generate_report.
    """
    print(f"\n[TOOL] Sending Email to {recipient}...")

    if not all([config.EMAIL_HOST, config.EMAIL_PORT, config.EMAIL_USER, config.EMAIL_PASSWORD]):
        return "Error: Email server is not configured. Please check your .env file."

    try:
        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = config.EMAIL_USER
        msg["To"] = recipient
        msg.set_content(body)

        if attachment_path:
            attach_path = _extract_file_path(attachment_path)
            if not attach_path:
                return f"Error: Could not find attachment file. Searched based on: {attachment_path}. Please ensure the file path is correct."
            
            with open(attach_path, "rb") as f:
                file_data = f.read()
            
            # Determine MIME type based on extension
            ext = attach_path.suffix.lower()
            if ext == '.pdf':
                maintype, subtype = 'application', 'pdf'
            elif ext == '.docx':
                maintype, subtype = 'application', 'vnd.openxmlformats-officedocument.wordprocessingml.document'
            elif ext == '.txt':
                maintype, subtype = 'text', 'plain'
            elif ext == '.md':
                maintype, subtype = 'text', 'markdown'
            else:
                maintype, subtype = 'application', 'octet-stream'
            
            msg.add_attachment(file_data, maintype=maintype, subtype=subtype, filename=attach_path.name)

        context = ssl.create_default_context()
        port = int(config.EMAIL_PORT)
        
        # Use starttls for more robust compatibility, although SMTP_SSL is used
        with smtplib.SMTP_SSL(config.EMAIL_HOST, port, context=context) as smtp:
            smtp.login(config.EMAIL_USER, config.EMAIL_PASSWORD)
            smtp.send_message(msg)
            
        return f"SUCCESS: Email sent to {recipient} with subject '{subject}'."

    except Exception as e:
        return f"Email Sending Error: {e}"

# --- Helper function to export all tools ---
def get_all_tools() -> List:
    """Returns a list of all available tools."""
    all_tools = [rag_search_tool, generate_report, send_email]
    if web_search_tool:
        all_tools.append(web_search_tool)
    return all_tools