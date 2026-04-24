#!/usr/bin/env python3
"""
Generate short summaries and section titles for each chunk in docs.jsonl.

Reads docs.jsonl, sends each chunk's text to a local LLM, and writes
'summary' and (if missing) 'section_title' fields back into the JSONL.
After LLM processing, forward-propagates section titles within each
document so chunks that follow a titled section inherit that title.

Usage:
    # Summarize all chunks (uses llama-server on localhost:8080)
    python preprocess/summarize.py

    # Use a different LLM endpoint with 16 concurrent workers
    python preprocess/summarize.py --llm-url http://localhost:8082/v1 --workers 16

    # Resume from where you left off (skip already-summarized chunks)
    python preprocess/summarize.py --resume

    # Only summarize first 100 chunks (for testing)
    python preprocess/summarize.py --limit 100

    # Custom paths
    python preprocess/summarize.py --input data/docs.jsonl --output data/docs.jsonl
"""
import argparse
import json
import os
import re
import sys
import time
import requests
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock
from typing import Optional, Tuple


SUMMARY_PROMPT = """Analyze this technical text and provide two things:

1. SECTION_TITLE: A short title (3-8 words) describing the topic of this text.
   - Use title case (e.g. "Thermal Protection System Design")
   - Be specific to the content, not generic
   - If the text already starts with a clear section heading, use that

2. SUMMARY: A 1-2 sentence summary of the technical content.
   - Start directly with the technical content
   - Include key numbers and measurements if present
   - Do NOT mention the conference, journal, or publication venue
   - Do NOT invent or fabricate information not in the text

Respond in EXACTLY this format (no other text):
SECTION_TITLE: <title here>
SUMMARY: <summary here>

Text:
{text}"""


def parse_response(response: str) -> Tuple[Optional[str], Optional[str]]:
    """Parse the LLM response into (section_title, summary)."""
    title = None
    summary = None

    for line in response.strip().split("\n"):
        line = line.strip()
        if line.upper().startswith("SECTION_TITLE:"):
            title = line[len("SECTION_TITLE:"):].strip()
            # Clean up quotes or other artifacts
            title = title.strip('"\'')
            if len(title) > 100:
                title = title[:100]
        elif line.upper().startswith("SUMMARY:"):
            summary = line[len("SUMMARY:"):].strip()
            # Clean up common LLM artifacts
            for prefix in ("Here is", "The text"):
                if summary.lower().startswith(prefix.lower()):
                    summary = summary[len(prefix):].strip()

    # If parsing failed, treat the whole response as a summary
    if not summary and not title:
        summary = response.strip()
        for prefix in ("Summary:", "Here is", "The text"):
            if summary.lower().startswith(prefix.lower()):
                summary = summary[len(prefix):].strip()

    return title, summary


def summarize_chunk(text: str, llm_url: str, model: str = "no-retrieval",
                    max_tokens: int = 150, timeout: int = 60) -> Tuple[Optional[str], Optional[str]]:
    """Send a chunk to the LLM and get a section title and summary.

    Returns (section_title, summary).
    """
    # Truncate very long chunks to save tokens
    if len(text) > 2000:
        text = text[:2000] + "..."

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": SUMMARY_PROMPT.format(text=text)}],
        "max_tokens": max_tokens,
        "temperature": 0.2,
        "stream": False,
    }

    try:
        r = requests.post(
            f"{llm_url.rstrip('/')}/chat/completions",
            json=payload,
            timeout=timeout,
        )
        r.raise_for_status()
        data = r.json()
        response = data["choices"][0]["message"]["content"].strip()
        return parse_response(response)
    except Exception as e:
        # Log the response body for 400 errors to diagnose content issues
        if hasattr(e, 'response') and e.response is not None:
            try:
                detail = e.response.text[:200]
            except Exception:
                detail = str(e)
            print(f"  Error ({e.response.status_code}): {detail}", file=sys.stderr)
        else:
            print(f"  Error: {e}", file=sys.stderr)
        return None, None


JUNK_TITLES = {
    "national aeronautics and space administration",
    "accepted manuscript",
    "esa unclassified",
    "esa unclassified – for official use",
    "contents",
    "bibliography",
    "references",
    "alphabetical",
    "iac 2025",
    "table of contents",
}

# Patterns that indicate a bad GROBID section title
JUNK_PATTERNS = [
    re.compile(r'^fig\.?\s+\d', re.IGNORECASE),          # Figure captions
    re.compile(r'^table\s+\d', re.IGNORECASE),            # Table captions
    re.compile(r'^•\s'),                                   # Bullet points
    re.compile(r'^\d+\.\s+[A-Z][a-z]+,\s+[A-Z]'),        # Reference entries ("1. Smith, J., ...")
    re.compile(r'^\[\d+\]'),                               # Bracketed references
    re.compile(r'copyright\s*©', re.IGNORECASE),           # Copyright notices
    re.compile(r'^\d+\s+[A-Z]\.\s+[A-Z][a-z]+,'),        # Numbered author lists
]


def is_clean_title(title: str) -> bool:
    """Check if a section title is usable (not junk from GROBID)."""
    if not title or not title.strip():
        return False
    t = title.strip()
    if t in ("N/A", "—", "-"):
        return False
    if len(t) < 3 or len(t) > 80:
        return False
    if t.lower() in JUNK_TITLES:
        return False
    for pattern in JUNK_PATTERNS:
        if pattern.search(t):
            return False
    return True


def propagate_titles(chunks):
    """Forward-propagate clean section titles within each document.

    If chunk N has a clean section_title but chunk N+1 (same doc) doesn't,
    carry the title forward. Chunks are assumed to be in document order.
    Junk titles (headers, footers, references, figure captions) are skipped.
    """
    propagated = 0
    cleaned = 0
    last_title_by_doc = {}

    for chunk in chunks:
        doc_id = chunk.get("doc_id", "")
        st = chunk.get("section_title")

        if st and is_clean_title(st):
            last_title_by_doc[doc_id] = st
        else:
            if st and not is_clean_title(st):
                # Clear junk title so it doesn't display
                chunk["section_title"] = None
                cleaned += 1
            if doc_id in last_title_by_doc:
                chunk["section_title"] = last_title_by_doc[doc_id]
                propagated += 1

    return propagated, cleaned


def main():
    parser = argparse.ArgumentParser(description="Generate chunk summaries and section titles via LLM")
    parser.add_argument("--input", default="data/docs.jsonl",
                        help="Input docs.jsonl path")
    parser.add_argument("--output", default=None,
                        help="Output path (default: overwrite input)")
    parser.add_argument("--llm-url", default="http://localhost:8080/v1",
                        help="LLM API base URL (OpenAI-compatible)")
    parser.add_argument("--model", default="no-retrieval",
                        help="Model name to use (default: no-retrieval)")
    parser.add_argument("--resume", action="store_true",
                        help="Skip chunks that already have a summary")
    parser.add_argument("--limit", type=int, default=0,
                        help="Only summarize first N chunks (0 = all)")
    parser.add_argument("--batch-save", type=int, default=500,
                        help="Save progress every N chunks")
    parser.add_argument("--workers", type=int, default=1,
                        help="Number of concurrent requests (match --parallel on llama-server)")
    parser.add_argument("--no-titles", action="store_true",
                        help="Only generate summaries, skip section title generation")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output) if args.output else input_path

    if not input_path.exists():
        print(f"Error: {input_path} not found")
        sys.exit(1)

    # Load all chunks
    print(f"Loading {input_path}...")
    chunks = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))

    total = len(chunks)
    print(f"Loaded {total} chunks")

    # Check LLM is reachable
    try:
        r = requests.get(args.llm_url.rstrip("/").replace("/v1", "") + "/health", timeout=5)
        if r.status_code != 200:
            print(f"Warning: LLM at {args.llm_url} returned status {r.status_code}")
    except Exception:
        print(f"Error: Cannot reach LLM at {args.llm_url}")
        print("Make sure the RAG API or llama-server is running.")
        sys.exit(1)

    # Build work list
    work = []
    for i, chunk in enumerate(chunks):
        if args.limit and len(work) >= args.limit:
            break
        if args.resume and chunk.get("summary"):
            continue
        text = chunk.get("text", "")
        if len(text) < 50:
            chunk["summary"] = ""
            continue
        work.append(i)

    already = total - len(work)
    print(f"To summarize: {len(work)} chunks ({already} skipped/already done)")
    print(f"Workers: {args.workers}")

    summarized = 0
    titles_generated = 0
    errors = 0
    start_time = time.time()
    save_lock = Lock()

    def _process(idx):
        text = chunks[idx]["text"]
        return idx, summarize_chunk(text, args.llm_url, args.model)

    if args.workers <= 1:
        # Sequential path
        for count, idx in enumerate(work):
            _, (title, summary) = _process(idx)
            if summary:
                chunks[idx]["summary"] = summary
                summarized += 1
            else:
                errors += 1

            if not args.no_titles and title:
                chunks[idx]["section_title"] = title
                titles_generated += 1

            done = count + 1
            if done % 10 == 0 or done == len(work):
                elapsed = time.time() - start_time
                rate = summarized / elapsed if elapsed > 0 else 0
                remaining = (len(work) - done) / rate if rate > 0 else 0
                print(f"  [{done}/{len(work)}] summarized={summarized} titles={titles_generated} "
                      f"errors={errors} rate={rate:.1f}/s ETA={remaining/60:.0f}m")

            if args.batch_save and summarized > 0 and summarized % args.batch_save == 0:
                _save(chunks, output_path)
                print(f"  Saved checkpoint ({summarized} summaries)")
    else:
        # Concurrent path
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(_process, idx): idx for idx in work}
            done_count = 0

            for future in as_completed(futures):
                idx, (title, summary) = future.result()
                if summary:
                    chunks[idx]["summary"] = summary
                    summarized += 1
                else:
                    errors += 1

                if not args.no_titles and title:
                    chunks[idx]["section_title"] = title
                    titles_generated += 1

                done_count += 1
                if done_count % 50 == 0 or done_count == len(work):
                    elapsed = time.time() - start_time
                    rate = summarized / elapsed if elapsed > 0 else 0
                    remaining = (len(work) - done_count) / rate if rate > 0 else 0
                    print(f"  [{done_count}/{len(work)}] summarized={summarized} titles={titles_generated} "
                          f"errors={errors} rate={rate:.1f}/s ETA={remaining/60:.0f}m")

                if args.batch_save and summarized > 0 and summarized % args.batch_save == 0:
                    with save_lock:
                        _save(chunks, output_path)
                        print(f"  Saved checkpoint ({summarized} summaries)")

    # Forward-propagate clean titles within each document
    propagated, cleaned = propagate_titles(chunks)
    print(f"Cleaned {cleaned} junk GROBID titles")
    print(f"Forward-propagated section titles to {propagated} additional chunks")

    # Final save
    _save(chunks, output_path)

    elapsed = time.time() - start_time
    print(f"\nDone in {elapsed/60:.1f}m")
    print(f"  Summarized: {summarized}")
    print(f"  Titles generated (LLM): {titles_generated}")
    print(f"  Junk GROBID titles cleaned: {cleaned}")
    print(f"  Titles propagated: {propagated}")
    print(f"  Errors: {errors}")
    print(f"  Output: {output_path}")


def _save(chunks, path):
    """Write chunks back to JSONL."""
    tmp = path.with_suffix(".jsonl.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    tmp.rename(path)


if __name__ == "__main__":
    main()
