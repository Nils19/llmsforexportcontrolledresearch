#!/usr/bin/env python3
"""
Enhanced chunking with scientific structure awareness.
Handles figures, tables, equations from GROBID output.
Supports semantic topic-boundary detection for more coherent chunks.
"""
import argparse
import os
import json
import re
from collections import defaultdict
from typing import List, Dict, Any, Tuple, Iterator, Optional
import orjson
import numpy as np


def load_pages(raw_path: str) -> Dict[str, List[Dict[str, Any]]]:
    """Load raw.jsonl and group by doc_id."""
    by_doc = defaultdict(list)
    bad_json_lines = 0
    with open(raw_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                bad_json_lines += 1
                # Keep preprocessing robust: skip malformed lines and continue.
                if bad_json_lines <= 10:
                    print(
                        f"[WARN] Skipping malformed JSONL line {line_no} in {raw_path}: {e}",
                        flush=True,
                    )
                continue
            if "doc_id" not in obj:
                continue
            by_doc[obj["doc_id"]].append(obj)

    if bad_json_lines:
        print(
            f"[WARN] Skipped {bad_json_lines} malformed JSONL lines while loading {raw_path}",
            flush=True,
        )
    
    # Sort pages by page_num within each doc
    for doc_id in by_doc:
        by_doc[doc_id].sort(key=lambda p: p["page_num"])
    
    return dict(by_doc)


def convert_numpy_types(obj):
    """Recursively convert NumPy types to native Python types for JSON serialization."""
    if isinstance(obj, dict):
        return {k: convert_numpy_types(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    elif isinstance(obj, (np.integer, np.int64, np.int32, np.uint8)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    else:
        return obj


_TIKTOKEN_ENC = None

def estimate_tokens(text: str) -> int:
    """Estimate token count using tiktoken (cl100k_base) if available,
    otherwise fall back to a word-based heuristic (~1.3 tokens per word
    for English technical text)."""
    global _TIKTOKEN_ENC
    if _TIKTOKEN_ENC is None:
        try:
            import tiktoken
            _TIKTOKEN_ENC = tiktoken.get_encoding("cl100k_base")
        except Exception:
            _TIKTOKEN_ENC = False  # sentinel: tiktoken not available
    if _TIKTOKEN_ENC:
        return len(_TIKTOKEN_ENC.encode(text, disallowed_special=()))
    # Fallback: 1.3 tokens/word is closer to reality for technical English
    return max(1, int(len(text.split()) * 1.3))


def detect_section_header(text: str) -> Tuple[str, int]:
    """
    Attempt to detect section headers.
    Returns (title, level) where level is 0 if no header detected.
    """
    lines = text.strip().split("\n")
    if not lines:
        return None, 0
    
    first_line = lines[0].strip()
    
    # Pattern: numbered sections like "1.", "1.1", "A.", etc.
    if re.match(r'^[0-9]+(\.[0-9]+)*\.?\s+[A-Z]', first_line):
        level = first_line.count('.') + 1
        return first_line, level
    
    # Pattern: ALL CAPS headers
    if first_line.isupper() and len(first_line) < 100:
        return first_line, 1
    
    # Pattern: Title Case at start
    if first_line[0].isupper() and len(first_line) < 100 and not first_line.endswith('.'):
        words = first_line.split()
        if len(words) <= 10 and sum(1 for w in words if w[0].isupper()) >= len(words) * 0.7:
            return first_line, 2
    
    return None, 0


class SemanticBoundaryDetector:
    """Detects topic boundaries between paragraphs using embedding cosine similarity.

    Paragraphs whose similarity to the next drops below `threshold` trigger
    a forced chunk break, keeping coherent topics together even when they
    would otherwise be merged by the fixed-window chunker.
    """

    def __init__(self, model_name: str = "BAAI/bge-large-en-v1.5",
                 threshold: float = 0.65, device: Optional[str] = None):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name, device=device)
        self.threshold = threshold
        # Cache: paragraph text -> embedding (avoids re-encoding across docs)
        self._cache: Dict[str, np.ndarray] = {}

    def _embed(self, texts: List[str]) -> np.ndarray:
        """Embed a list of texts, using cache where possible."""
        uncached_idxs = [i for i, t in enumerate(texts) if t not in self._cache]
        if uncached_idxs:
            uncached_texts = [texts[i] for i in uncached_idxs]
            vecs = self.model.encode(uncached_texts, normalize_embeddings=True,
                                     show_progress_bar=False, batch_size=64)
            for idx, vec in zip(uncached_idxs, vecs):
                self._cache[texts[idx]] = vec
        return np.array([self._cache[t] for t in texts])

    def find_boundaries(self, paragraphs: List[str]) -> List[bool]:
        """Return a list of booleans, one per paragraph.

        `True` at index *i* means there is a topic boundary **after** paragraph *i*
        (i.e. between paragraph *i* and paragraph *i+1*).
        The last element is always False (no boundary after the last paragraph).
        """
        n = len(paragraphs)
        if n <= 1:
            return [False] * n

        # Only embed paragraphs that are long enough to be meaningful
        vecs = self._embed(paragraphs)
        boundaries = [False] * n
        for i in range(n - 1):
            sim = float(np.dot(vecs[i], vecs[i + 1]))
            if sim < self.threshold:
                boundaries[i] = True
        return boundaries


def resolve_cross_references(
    text: str,
    all_figures: List[Dict[str, Any]],
    all_tables: List[Dict[str, Any]],
    all_equations: List[Dict[str, Any]],
) -> str:
    """Resolve in-text cross-references like 'Figure 3', 'Table 2', 'Eq. (5)'.

    When a chunk says "As shown in Figure 3", the retriever has no way to find
    the actual figure.  This function detects such references and appends the
    caption/content inline so the chunk becomes self-contained.

    Only appends if the referenced content is NOT already in the chunk text
    (avoids duplication for chunks that already contain the figure/table).
    """
    # Build lookup tables from all document-level figures/tables/equations
    fig_captions: Dict[str, str] = {}
    for fig in all_figures:
        # Try to extract figure number from figure_id or caption
        fid = fig.get("figure_id", "")
        caption = ""
        va = fig.get("vision_analysis")
        if va and va.get("description"):
            caption = va["description"]
        elif fig.get("caption"):
            caption = fig["caption"]
        if caption:
            # Map various forms: "fig_1" → "1", "doclayout_fig_p3_0" → page-based
            for part in re.findall(r'\d+', fid):
                fig_captions[part] = caption

    tab_captions: Dict[str, str] = {}
    for tab in all_tables:
        tid = tab.get("table_id", "")
        caption = tab.get("caption", "")
        if not caption and tab.get("data"):
            # Summarize first row as pseudo-caption
            rows = tab["data"]
            if rows and isinstance(rows[0], dict):
                caption = "Columns: " + ", ".join(rows[0].keys())
        if caption:
            for part in re.findall(r'\d+', tid):
                tab_captions[part] = caption

    eq_latex: Dict[str, str] = {}
    for eq in all_equations:
        latex = eq.get("latex", "")
        enum = eq.get("equation_number", "")
        if latex and enum:
            eq_latex[str(enum)] = latex

    appended: List[str] = []

    # Detect "Figure N" / "Fig. N" / "Fig N" references
    for m in re.finditer(r'(?:Figure|Fig\.?)\s*(\d+)', text, re.IGNORECASE):
        num = m.group(1)
        cap = fig_captions.get(num, "")
        if cap and cap not in text:
            appended.append(f"[Referenced Figure {num}: {cap}]")

    # Detect "Table N" references
    for m in re.finditer(r'Table\s*(\d+)', text, re.IGNORECASE):
        num = m.group(1)
        cap = tab_captions.get(num, "")
        if cap and cap not in text:
            appended.append(f"[Referenced Table {num}: {cap}]")

    # Detect "Eq. (N)" / "Equation (N)" / "Equation N" references
    for m in re.finditer(r'(?:Eq(?:uation)?\.?\s*\(?(\d+)\)?)', text, re.IGNORECASE):
        num = m.group(1)
        ltx = eq_latex.get(num, "")
        if ltx and ltx not in text:
            appended.append(f"[Referenced Equation {num}: {ltx}]")

    if appended:
        # Deduplicate
        seen = set()
        unique = []
        for a in appended:
            if a not in seen:
                unique.append(a)
                seen.add(a)
        text = text + "\n\n" + "\n".join(unique)

    return text


def iter_chunks(
    pages: List[Dict[str, Any]],
    min_tok: int,
    max_tok: int,
    overlap_paras: int = 1,
    semantic_detector: Optional[SemanticBoundaryDetector] = None,
) -> Iterator[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """
    Yield chunks from pages with enhanced metadata.
    Each chunk includes figures, tables, equations from the source pages.

    When *semantic_detector* is provided, paragraph-level topic boundaries
    are computed and a chunk break is forced whenever the topic changes,
    even if the current chunk hasn't reached max_tok yet (as long as it
    meets min_tok).  This keeps coherent topics together.

    Args:
        pages: List of page records
        min_tok: Minimum tokens per chunk
        max_tok: Maximum tokens per chunk
        overlap_paras: Number of paragraphs to overlap between chunks
        semantic_detector: Optional SemanticBoundaryDetector instance
    """

    # ---- Pre-compute semantic boundaries across the whole document ----
    # Flatten all paragraphs first so the detector sees the full document.
    all_paras: List[str] = []
    para_page_map: List[Dict[str, Any]] = []  # which page each para came from
    para_section_titles: List[Optional[str]] = []
    para_section_levels: List[int] = []
    para_has_eq: List[bool] = []
    para_figures: List[list] = []
    para_tables: List[list] = []
    para_equations: List[list] = []

    for page in pages:
        text = page.get("text", "").strip()
        if not text:
            continue
        page_section_title = page.get("section_title")
        page_section_level = page.get("section_level", 0)
        page_equations = page.get("equations", [])
        has_eq = bool(page_equations) or bool(
            re.search(r'[∫∑∏√∂∇±×÷≠≤≥]|\\frac|\\int|\\sum', text))
        page_figures = page.get("figures", [])
        page_tables = page.get("tables", [])
        if not page_section_title:
            page_section_title, page_section_level = detect_section_header(text)
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        for para in paragraphs:
            all_paras.append(para)
            para_page_map.append(page)
            para_section_titles.append(page_section_title)
            para_section_levels.append(page_section_level)
            para_has_eq.append(has_eq)
            para_figures.append(page_figures)
            para_tables.append(page_tables)
            para_equations.append(page_equations)

    # Compute semantic boundaries (True = break AFTER this paragraph)
    if semantic_detector and len(all_paras) > 1:
        boundaries = semantic_detector.find_boundaries(all_paras)
    else:
        boundaries = [False] * len(all_paras)

    # ---- Walk paragraphs and build chunks ----
    current_chunk = {
        "text": [],
        "section_title": None,
        "section_level": 0,
        "has_equation": False,
        "figures": [],
        "tables": [],
        "equations": [],
    }
    current_tokens = 0
    primary_page = pages[0] if pages else None
    trailing_buffer: List[str] = []

    def _start_new_chunk(carry: List[str], para: str, pidx: int):
        """Helper to start a fresh chunk with overlap carry + new para."""
        return {
            "text": carry + [para],
            "section_title": para_section_titles[pidx],
            "section_level": para_section_levels[pidx],
            "has_equation": para_has_eq[pidx],
            "figures": list(para_figures[pidx]) if para_figures[pidx] else [],
            "tables": list(para_tables[pidx]) if para_tables[pidx] else [],
            "equations": list(para_equations[pidx]) if para_equations[pidx] else [],
        }

    for pidx, para in enumerate(all_paras):
        para_tokens = estimate_tokens(para)
        page = para_page_map[pidx]

        # Decide whether to break BEFORE adding this paragraph
        should_break = False
        if current_tokens > 0:
            # Hard break: would exceed max_tok
            if current_tokens + para_tokens > max_tok:
                should_break = True
            # Semantic break: topic boundary after the *previous* paragraph,
            # but only if current chunk already meets min_tok
            elif pidx > 0 and boundaries[pidx - 1] and current_tokens >= min_tok:
                should_break = True

        if should_break:
            if current_tokens >= min_tok:
                yield current_chunk, primary_page

            carry = trailing_buffer[-overlap_paras:] if overlap_paras > 0 else []
            current_chunk = _start_new_chunk(carry, para, pidx)
            current_tokens = estimate_tokens("\n\n".join(current_chunk["text"]))
            primary_page = page
        else:
            # Append to current chunk
            current_chunk["text"].append(para)
            current_tokens += para_tokens

            sec_t = para_section_titles[pidx]
            if sec_t and not current_chunk["section_title"]:
                current_chunk["section_title"] = sec_t
                current_chunk["section_level"] = para_section_levels[pidx]
            if para_has_eq[pidx]:
                current_chunk["has_equation"] = True

            # Merge figures, tables, equations (deduplicate by ID)
            if para_figures[pidx]:
                existing_fig_ids = {f.get("figure_id") for f in current_chunk["figures"]}
                for fig in para_figures[pidx]:
                    if fig.get("figure_id") not in existing_fig_ids:
                        current_chunk["figures"].append(fig)
            if para_tables[pidx]:
                existing_tab_ids = {t.get("table_id") for t in current_chunk["tables"]}
                for tab in para_tables[pidx]:
                    if tab.get("table_id") not in existing_tab_ids:
                        current_chunk["tables"].append(tab)
            if para_equations[pidx]:
                for eq in para_equations[pidx]:
                    if eq not in current_chunk["equations"]:
                        current_chunk["equations"].append(eq)

            if primary_page is None:
                primary_page = page

        trailing_buffer = current_chunk["text"][-max(1, overlap_paras):]

    # Yield final chunk if it meets minimum
    if current_tokens >= min_tok:
        yield current_chunk, primary_page


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="input", required=True)
    ap.add_argument("--out-docs", required=True)
    ap.add_argument("--out-meta", required=True)
    ap.add_argument("--min-tok", type=int, default=200)
    ap.add_argument("--max-tok", type=int, default=800)
    ap.add_argument("--overlap", type=int, default=1, help="Number of paragraphs to overlap between chunks")
    ap.add_argument("--dedup", action="store_true", help="Enable simple SimHash dedup")
    ap.add_argument("--simhash-th", type=int, default=3, help="Max Hamming distance to consider duplicate (lower = stricter)")
    ap.add_argument("--hierarchical", action="store_true",
                    help="Enable parent-child chunking: small child chunks for retrieval, "
                         "large parent chunks for LLM context. Writes parent_chunk_id into metadata.")
    ap.add_argument("--parent-max-tok", type=int, default=1200,
                    help="Max tokens per parent chunk in hierarchical mode (default: 1200)")
    ap.add_argument("--child-max-tok", type=int, default=300,
                    help="Max tokens per child chunk in hierarchical mode (default: 300)")
    ap.add_argument("--semantic", action="store_true",
                    help="Enable semantic topic-boundary detection for more coherent chunks")
    ap.add_argument("--semantic-model", default="BAAI/bge-large-en-v1.5",
                    help="Embedding model for semantic boundary detection")
    ap.add_argument("--semantic-threshold", type=float, default=0.65,
                    help="Cosine similarity threshold below which a topic boundary is detected (0-1)")
    ap.add_argument("--semantic-device", default=None,
                    help="Device for semantic model (cuda, cpu, or None=auto)")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out_docs), exist_ok=True)

    by_doc = load_pages(args.input)

    # Initialize semantic boundary detector if requested
    sem_detector = None
    if args.semantic:
        print(f"[INFO] Loading semantic boundary detector (model={args.semantic_model}, "
              f"threshold={args.semantic_threshold})...")
        sem_detector = SemanticBoundaryDetector(
            model_name=args.semantic_model,
            threshold=args.semantic_threshold,
            device=args.semantic_device,
        )
        print("[INFO] Semantic boundary detector ready")

    # SimHash near-duplicate detection (replaces exact MD5)
    seen_simhashes: List[int] = []  # stored SimHash values for Hamming comparison
    dedup_dropped = 0

    def _simhash(text: str, hashbits: int = 64) -> int:
        """Compute a SimHash fingerprint for *text*.

        Uses character-level 3-shingles hashed with Python's built-in hash(),
        then aggregates into a *hashbits*-wide fingerprint. Two texts with
        Hamming distance <= threshold are treated as near-duplicates.
        """
        import hashlib as _hl
        v = [0] * hashbits
        tokens = text.lower().split()
        for i in range(len(tokens) - 2):
            shingle = " ".join(tokens[i:i+3])
            h = int(_hl.md5(shingle.encode("utf-8")).hexdigest(), 16)
            for j in range(hashbits):
                if h & (1 << j):
                    v[j] += 1
                else:
                    v[j] -= 1
        fingerprint = 0
        for j in range(hashbits):
            if v[j] > 0:
                fingerprint |= (1 << j)
        return fingerprint

    def _hamming(a: int, b: int) -> int:
        """Hamming distance between two integers (count of differing bits)."""
        return bin(a ^ b).count("1")

    def _is_near_duplicate(text: str, threshold: int) -> bool:
        """Return True if *text* is a near-duplicate of any previously seen chunk."""
        fp = _simhash(text)
        for seen_fp in seen_simhashes:
            if _hamming(fp, seen_fp) <= threshold:
                return True
        seen_simhashes.append(fp)
        return False

    def _append_vision_text(text: str, chunk: dict) -> str:
        """Append vision analysis descriptions and table data to chunk text,
        making figures and tables searchable by BM25 and dense retrieval."""
        extra_parts = []

        # Figures: append vision analysis descriptions
        for fig in chunk.get("figures", []):
            vision_analysis = fig.get("vision_analysis")
            if vision_analysis:
                if vision_analysis.get("description"):
                    extra_parts.append(f"[Figure: {vision_analysis['description']}]")
                if vision_analysis.get("technical_details"):
                    extra_parts.append(f"[Technical details: {vision_analysis['technical_details']}]")
                if vision_analysis.get("extracted_text"):
                    extra_parts.append(f"[Figure text: {vision_analysis['extracted_text']}]")

        # Tables: flatten table data into searchable text so retrieval can find
        # values that only exist in tables (e.g. "Isp = 445 s" in row 3)
        for tab in chunk.get("tables", []):
            rows = tab.get("data", [])
            if not rows:
                continue
            caption = tab.get("caption", "")
            header = f"[Table{': ' + caption if caption else ''}] "
            # Build compact representation: "col1=val1, col2=val2 | ..."
            row_strs = []
            for row in rows[:20]:  # cap at 20 rows to avoid bloating chunk
                if isinstance(row, dict):
                    cells = ", ".join(f"{k}={v}" for k, v in row.items() if v)
                elif isinstance(row, (list, tuple)):
                    cells = ", ".join(str(c) for c in row if c)
                else:
                    continue
                if cells:
                    row_strs.append(cells)
            if row_strs:
                extra_parts.append(header + " | ".join(row_strs))

        # Equations: include LaTeX so formula terms are searchable
        for eq in chunk.get("equations", []):
            latex = eq.get("latex", "").strip()
            if latex:
                extra_parts.append(f"[Equation: {latex}]")

        if extra_parts:
            text = text + "\n\n" + "\n".join(extra_parts)
        return text

    def _write_chunk(fdocs, meta, doc_id, chunk_id, text, chunk, pm, parent_chunk_id=None):
        """Write a single chunk to docs.jsonl and meta dict."""
        rec = {
            "doc_id": doc_id,
            "chunk_id": chunk_id,
            "text": text,
            "section_title": chunk["section_title"],
            "section_level": int(chunk["section_level"] or 0),
            "page_num": int(pm["page_num"]),
            "lang": pm.get("lang") or "und"
        }
        if parent_chunk_id is not None:
            rec["parent_chunk_id"] = parent_chunk_id
        fdocs.write(orjson.dumps(rec))
        fdocs.write(b"\n")

        meta_rec = {
            "doc_id": doc_id,
            "chunk_id": chunk_id,
            "section_title": chunk["section_title"],
            "section_level": int(chunk["section_level"] or 0),
            "page_num": int(pm["page_num"]),
            "bbox": None,
            "figures": chunk.get("figures", []),
            "tables": chunk.get("tables", []),
            "equations": chunk.get("equations", []),
            "has_equation": bool(chunk["has_equation"]),
            "lang": pm.get("lang") or "und",
            "acl_hash": "open",
        }
        if parent_chunk_id is not None:
            meta_rec["parent_chunk_id"] = parent_chunk_id
        meta[chunk_id] = convert_numpy_types(meta_rec)

    meta = {}
    parent_count = 0
    child_count = 0

    with open(args.out_docs, "wb") as fdocs:
        for doc_id, pages in by_doc.items():
            ordinal = 0

            # Collect all figures/tables/equations for this document
            # so cross-references ("Figure 3", "Table 2") can be resolved
            doc_figures: List[Dict[str, Any]] = []
            doc_tables: List[Dict[str, Any]] = []
            doc_equations: List[Dict[str, Any]] = []
            for pg in pages:
                doc_figures.extend(pg.get("figures", []))
                doc_tables.extend(pg.get("tables", []))
                doc_equations.extend(pg.get("equations", []))

            if args.hierarchical:
                # ---- Hierarchical mode: parent (large) → children (small) ----
                # 1) Build large parent chunks
                for parent_chunk, parent_pm in iter_chunks(
                    pages, args.min_tok, args.parent_max_tok, args.overlap, sem_detector
                ):
                    parent_text = "\n\n".join(parent_chunk["text"]).strip()
                    if not parent_text:
                        continue
                    parent_text = _append_vision_text(parent_text, parent_chunk)
                    parent_text = resolve_cross_references(parent_text, doc_figures, doc_tables, doc_equations)

                    if args.dedup and _is_near_duplicate(parent_text, args.simhash_th):
                        dedup_dropped += 1
                        continue

                    parent_id = f"{doc_id}:P{ordinal:06d}"
                    _write_chunk(fdocs, meta, doc_id, parent_id, parent_text, parent_chunk, parent_pm)
                    parent_count += 1

                    # 2) Split parent into child chunks (small, for retrieval)
                    paragraphs = parent_text.split("\n\n")
                    child_buf: List[str] = []
                    child_tok = 0
                    child_ord = 0

                    for para in paragraphs:
                        pt = estimate_tokens(para)
                        if child_tok + pt > args.child_max_tok and child_buf:
                            child_text = "\n\n".join(child_buf).strip()
                            if child_text and estimate_tokens(child_text) >= args.min_tok // 2:
                                child_id = f"{doc_id}:C{ordinal:06d}_{child_ord:03d}"
                                _write_chunk(fdocs, meta, doc_id, child_id, child_text,
                                             parent_chunk, parent_pm, parent_chunk_id=parent_id)
                                child_count += 1
                                child_ord += 1
                            child_buf = [para]
                            child_tok = pt
                        else:
                            child_buf.append(para)
                            child_tok += pt

                    # Flush remaining child buffer
                    if child_buf:
                        child_text = "\n\n".join(child_buf).strip()
                        if child_text and estimate_tokens(child_text) >= args.min_tok // 2:
                            child_id = f"{doc_id}:C{ordinal:06d}_{child_ord:03d}"
                            _write_chunk(fdocs, meta, doc_id, child_id, child_text,
                                         parent_chunk, parent_pm, parent_chunk_id=parent_id)
                            child_count += 1

                    ordinal += 1
            else:
                # ---- Standard (flat) mode ----
                for chunk, pm in iter_chunks(pages, args.min_tok, args.max_tok, args.overlap, sem_detector):
                    text = "\n\n".join(chunk["text"]).strip()
                    if not text:
                        continue
                    text = _append_vision_text(text, chunk)
                    # Resolve cross-references: inline "Figure 3" → actual caption
                    text = resolve_cross_references(text, doc_figures, doc_tables, doc_equations)

                    if args.dedup and _is_near_duplicate(text, args.simhash_th):
                        dedup_dropped += 1
                        continue

                    chunk_id = f"{doc_id}:{ordinal:06d}"
                    _write_chunk(fdocs, meta, doc_id, chunk_id, text, chunk, pm)
                    ordinal += 1

    # Convert entire meta dict to ensure all numpy types are handled
    meta = convert_numpy_types(meta)
    
    with open(args.out_meta, "w", encoding="utf-8") as fmeta:
        json.dump(meta, fmeta, ensure_ascii=False, indent=2)

    print(f"Wrote docs → {args.out_docs}\nWrote meta → {args.out_meta}\nChunks: {len(meta)}")
    if args.hierarchical:
        print(f"Hierarchical: {parent_count} parents, {child_count} children")
    if args.dedup:
        print(f"SimHash dedup: dropped {dedup_dropped} near-duplicate chunks (threshold={args.simhash_th})")


if __name__ == "__main__":
    main()