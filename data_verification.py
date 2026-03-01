#!/usr/bin/env python3
"""
show_doc_excerpts.py

Read a documents.jsonl produced by your pipeline and print short START/END excerpts
for each processed document.

Examples:
  # print first/last 3 lines for all docs (default)
  python3 show_doc_excerpts.py documents.jsonl

  # print first/last 5 lines, limit to first 10 documents
  python3 show_doc_excerpts.py documents.jsonl --lines 5 --limit 10

  # print first/last 200 characters instead of lines
  python3 show_doc_excerpts.py documents.jsonl --chars 200

  # write output to a file instead of stdout
  python3 show_doc_excerpts.py documents.jsonl --lines 3 --output excerpts.txt
"""

import argparse
import json
from pathlib import Path
import sys

def excerpt_by_lines(text, n):
    """Return (start_excerpt, end_excerpt) using up to n lines each."""
    if text is None:
        return ("", "")
    lines = text.splitlines()
    if len(lines) == 0:
        # text might be empty string or single-line with no newline
        t = text.strip()
        return (t, t) if t else ("", "")
    if len(lines) <= 2 * n:
        # not enough lines to split cleanly; return full text as both start and end
        joined = "\n".join(lines).strip()
        return (joined, joined)
    start = "\n".join(lines[:n]).strip()
    end = "\n".join(lines[-n:]).strip()
    return (start, end)

def excerpt_by_chars(text, n):
    """Return (start_excerpt, end_excerpt) using up to n characters each."""
    if text is None:
        return ("", "")
    s = text.strip()
    if len(s) <= 2 * n:
        return (s, s)
    start = s[:n].rstrip()
    end = s[-n:].lstrip()
    return (start, end)

def process_jsonl(path, lines=None, chars=None, limit=None, out_file=None):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"{path} not found")

    write_to_file = None
    if out_file:
        write_to_file = open(out_file, "w", encoding="utf-8")

    def print_or_write(s):
        if write_to_file:
            write_to_file.write(s + "\n")
        else:
            print(s)

    count = 0
    with p.open("r", encoding="utf-8") as f:
        for idx, raw in enumerate(f, start=1):
            if limit is not None and count >= limit:
                break
            raw = raw.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError:
                # skip malformed line but continue
                print_or_write(f"[WARN] skipping malformed JSONL line #{idx}")
                continue

            # fields we expect
            file_path = obj.get("file_path") or obj.get("path") or obj.get("file") or "<unknown>"
            file_name = obj.get("file_name") or Path(file_path).name
            text = obj.get("text", "")
            # choose mode: chars or lines
            if chars is not None:
                start_excerpt, end_excerpt = excerpt_by_chars(text, chars)
            else:
                start_excerpt, end_excerpt = excerpt_by_lines(text, lines)

            header = f"---- Document {count+1} ----"
            meta_line = f"File: {file_path}"
            print_or_write(header)
            print_or_write(meta_line)
            print_or_write("START:")
            print_or_write(start_excerpt if start_excerpt else "[EMPTY OR NO EXTRACTED TEXT]")
            print_or_write("")  # blank line
            print_or_write("END:")
            print_or_write(end_excerpt if end_excerpt else "[EMPTY OR NO EXTRACTED TEXT]")
            print_or_write("-" * max(20, len(header)))
            # small separator
            print_or_write("")  

            count += 1

    if write_to_file:
        write_to_file.close()
        print(f"Excerpts written to: {out_file}")
    else:
        print(f"\nDone. Printed excerpts for {count} document(s).")

def main():
    parser = argparse.ArgumentParser(description="Show START and END excerpts from a documents.jsonl file")
    parser.add_argument("jsonl", help="Path to documents.jsonl")
    parser.add_argument("--lines", type=int, default=20, help="Number of lines to show at start/end (default: 3). Ignored if --chars is used.")
    parser.add_argument("--chars", type=int, default=None, help="If set, show this many characters at start/end instead of lines.")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of documents to show (default: all).")
    parser.add_argument("--output", "-o", default=None, help="Optional file to write excerpts to instead of stdout.")
    args = parser.parse_args()

    if args.lines < 1 and args.chars is None:
        parser.error("--lines must be >= 1 (unless using --chars)")

    try:
        process_jsonl(args.jsonl, lines=args.lines, chars=args.chars, limit=args.limit, out_file=args.output)
    except Exception as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        sys.exit(2)

if __name__ == "__main__":
    main()
