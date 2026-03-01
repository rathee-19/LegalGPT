import argparse
import json
import logging
import hashlib
import time
from pathlib import Path
from datetime import datetime
from logging.handlers import RotatingFileHandler

import fitz  # PyMuPDF
from docx import Document as DocxDocument
from pptx import Presentation

class DocumentPreprocessor:
    """
    Handles extraction of text from various document formats.
    """
    def __init__(self):
        # Added '.md' to supported formats
        self.supported_formats = {'.pdf', '.txt', '.docx', '.pptx', '.md'}
        
    def extract_text(self, file_path: str, metadata: dict = None) -> dict:
        file_path = Path(file_path)
        if not file_path.exists():
            return {'text': '', 'file_path': str(file_path), 'metadata': metadata or {}, 'success': False, 'error': 'File not found'}
        
        suffix = file_path.suffix.lower()
        if suffix not in self.supported_formats:
            return {'text': '', 'file_path': str(file_path), 'metadata': metadata or {}, 'success': False, 'error': f'Unsupported format: {suffix}'}
        
        try:
            if suffix == '.pdf': text = self._extract_from_pdf(file_path)
            elif suffix == '.txt': text = self._extract_from_txt(file_path)
            elif suffix == '.md': text = self._extract_from_txt(file_path) # Reuse text logic for MD
            elif suffix == '.docx': text = self._extract_from_docx(file_path)
            elif suffix == '.pptx': text = self._extract_from_pptx(file_path)
            else: text = ''
            
            return {'text': text, 'file_path': str(file_path), 'metadata': metadata or {}, 'success': True, 'error': None}
        except Exception as e:
            return {'text': '', 'file_path': str(file_path), 'metadata': metadata or {}, 'success': False, 'error': str(e)}
    
    def _extract_from_pdf(self, file_path: Path) -> str:
        text_parts = []
        try:
            with fitz.open(file_path) as doc:
                for page_num, page in enumerate(doc, 1):
                    page_text = page.get_text()
                    if page_text.strip():
                        text_parts.append(f"\n--- Page {page_num} ---\n{page_text}")
        except Exception as e:
            raise e
        return "\n".join(text_parts)
    
    def _extract_from_txt(self, file_path: Path) -> str:
        encodings = ['utf-8', 'latin-1', 'cp1252']
        for encoding in encodings:
            try:
                with open(file_path, 'r', encoding=encoding) as f:
                    return f.read()
            except UnicodeDecodeError:
                continue
        with open(file_path, 'rb') as f:
            return f.read().decode('utf-8', errors='ignore')
    
    def _extract_from_docx(self, file_path: Path) -> str:
        doc = DocxDocument(file_path)
        text_parts = []
        for para in doc.paragraphs:
            if para.text.strip():
                text_parts.append(para.text)
        for table in doc.tables:
            for row in table.rows:
                row_text = ' | '.join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    text_parts.append(row_text)
        return "\n\n".join(text_parts)
    
    def _extract_from_pptx(self, file_path: Path) -> str:
        prs = Presentation(file_path)
        text_parts = []
        for slide_num, slide in enumerate(prs.slides, 1):
            slide_text = [f"\n--- Slide {slide_num} ---\n"]
            for shape in slide.shapes:
                if hasattr(shape, "text") and shape.text.strip():
                    slide_text.append(shape.text)
                if shape.has_table:
                    for row in shape.table.rows:
                        row_text = ' | '.join(cell.text.strip() for cell in row.cells if cell.text.strip())
                        if row_text:
                            slide_text.append(row_text)
            if len(slide_text) > 1:
                text_parts.extend(slide_text)
        return "\n\n".join(text_parts)

# ---------------------------------------------------------
# UTILITIES & MAIN LOGIC
# ---------------------------------------------------------

def setup_file_logging(log_dir: Path):
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            RotatingFileHandler(log_dir / "preprocessing.log", maxBytes=5_000_000, backupCount=3),
            logging.StreamHandler()
        ]
    )

def sha256_text(s: str):
    return hashlib.sha256(s.encode('utf-8')).hexdigest()

def file_timestamp_info(path: Path):
    st = path.stat()
    return (
        datetime.fromtimestamp(st.st_ctime).isoformat(),
        datetime.fromtimestamp(st.st_mtime).isoformat(),
        st.st_size
    )

def infer_metadata_from_path(root: Path, file_path: Path):
    try:
        rel = file_path.relative_to(root)
        parts = rel.parts[:-1]
        meta = {}
        if len(parts) >= 1: meta['subject'] = parts[0]
        if len(parts) >= 2: meta['source'] = parts[1]
        if len(parts) >= 3: meta['context'] = "/".join(parts[2:])
        return meta
    except Exception:
        return {}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root_dir", help="Root directory of documents")
    parser.add_argument("--output", "-o", default="documents.jsonl")
    parser.add_argument("--no-dedupe", action='store_true')
    args = parser.parse_args()

    root_dir = Path(args.root_dir).resolve()
    output_file = Path(args.output)
    log_dir = Path("logs")
    setup_file_logging(log_dir)

    if not root_dir.exists():
        logging.error(f"Root directory not found: {root_dir}")
        return

    preprocessor = DocumentPreprocessor()
    seen_hashes = set()
    
    stats = {
        "start_time": time.time(),
        "total_processed": 0,
        "success": 0,
        "failed": 0,
        "skipped_dedupe": 0
    }

    # Find all files
    files = [p for p in root_dir.rglob('*') if p.is_file()]
    logging.info(f"Found {len(files)} files in {root_dir}")

    with open(output_file, "w", encoding="utf-8") as f_out:
        for p in files:
            if p.suffix.lower() not in preprocessor.supported_formats:
                continue
            
            stats["total_processed"] += 1
            
            # Infer metadata
            meta = infer_metadata_from_path(root_dir, p)
            
            # Extract
            result = preprocessor.extract_text(str(p), metadata=meta)
            
            if not result['success']:
                logging.warning(f"Failed to process {p.name}: {result.get('error')}")
                stats["failed"] += 1
                continue

            text = result['text']
            if not text.strip():
                logging.warning(f"Empty text extracted from {p.name}")
                stats["failed"] += 1
                continue

            # Deduplication
            if not args.no_dedupe:
                h = sha256_text(text)
                if h in seen_hashes:
                    stats["skipped_dedupe"] += 1
                    continue
                seen_hashes.add(h)
            else:
                h = sha256_text(text)

            # Timestamps
            created, modified, size = file_timestamp_info(p)

            record = {
                "id": h,
                "file_path": str(p),
                "file_name": p.name,
                "text": text,
                "created": created,
                "modified": modified,
                "size_bytes": size,
                "metadata": result['metadata']
            }
            
            f_out.write(json.dumps(record, ensure_ascii=False) + "\n")
            stats["success"] += 1
            
            if stats["total_processed"] % 10 == 0:
                logging.info(f"Processed {stats['total_processed']} files...")

    stats["duration"] = time.time() - stats["start_time"]
    
    # Write audit
    with open("ingestion_audit.json", "w") as f:
        json.dump(stats, f, indent=2)
        
    logging.info(f"Done. Success: {stats['success']}, Failed: {stats['failed']}, Deduped: {stats['skipped_dedupe']}")

if __name__ == "__main__":
    main()