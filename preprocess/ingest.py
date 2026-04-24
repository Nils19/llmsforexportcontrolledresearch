#!/usr/bin/env python3
"""
Advanced PDF ingestion with GROBID for scientific structure extraction.
Extracts: sections, figures, tables, equations with proper metadata.
Falls back to basic pdfplumber if GROBID fails.

Dependencies (typical):
  pip install pdfplumber pdf2image pytesseract langdetect orjson numpy
  # optional:
  pip install "camelot-py[cv]" ultralytics pix2tex
  # plus system deps for poppler (pdf2image) and Tesseract OCR
"""
import tempfile
import os
CUSTOM_TMP = os.path.expanduser("~/tmp")
os.makedirs(CUSTOM_TMP, exist_ok=True)
os.environ['TMPDIR'] = CUSTOM_TMP
os.environ['TEMP'] = CUSTOM_TMP
os.environ['TMP'] = CUSTOM_TMP
tempfile.tempdir = CUSTOM_TMP
import re
import argparse
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Optional, Dict, Any, Tuple

import numpy as np
try:
    import orjson
    HAS_ORJSON = True
except ImportError:
    import json as orjson
    HAS_ORJSON = False
    print("[WARN] orjson not available, using standard json (slower)")
import pdfplumber
from pdf2image import convert_from_path
import pytesseract
from langdetect import detect

from grobid_parser import GrobidParser  # your module
from figure_extractor import FigureExtractor  # your modules
from image_cache import get_or_convert_pdf_images  # image caching

# Optional: split large PDFs (requires PyPDF2 or pypdfium2)
try:
    import split_pdf
    from split_pdf import split_pdf_pypdf2, split_pdf_pdfium
    CAN_SPLIT_PDF = getattr(split_pdf, "HAS_PYPDF2", False) or getattr(split_pdf, "HAS_PDFIUM", False)
except ImportError:
    CAN_SPLIT_PDF = False

# NOTE: equation_extractor and vision_analyzer are optional and imported conditionally


# --------------------------- Data model ---------------------------

@dataclass
class PageRecord:
    """Enhanced page record with scientific structure."""
    doc_id: str
    page_num: int
    text: str
    lang: Optional[str]
    section_title: Optional[str] = None
    section_level: int = 0
    figures: List[Dict[str, Any]] = None
    tables: List[Dict[str, Any]] = None
    # equations now keep metadata (latex, bbox, confidence)
    equations: List[Dict[str, Any]] = None

    def __post_init__(self):
        if self.figures is None:
            self.figures = []
        if self.tables is None:
            self.tables = []
        if self.equations is None:
            self.equations = []


# --------------------------- Utilities ---------------------------

def get_pdf_page_count(pdf_path: str) -> int:
    """Get the number of pages in a PDF (lightweight check)."""
    try:
        with pdfplumber.open(pdf_path) as pdf:
            return len(pdf.pages)
    except Exception:
        return 0


def split_large_pdf_and_get_paths(pdf_path: str, output_dir: str, pages_per_file: int = 50) -> List[str]:
    """Split a PDF and return the list of output file paths."""
    if not CAN_SPLIT_PDF:
        return []
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        if getattr(split_pdf, "HAS_PYPDF2", False):
            split_pdf_pypdf2(pdf_path, str(output_dir), pages_per_file)
        elif getattr(split_pdf, "HAS_PDFIUM", False):
            split_pdf_pdfium(pdf_path, str(output_dir), pages_per_file)
        else:
            return []
        return [str(p) for p in output_dir.glob("*.pdf")]
    except Exception as e:
        print(f"[WARN] Failed to split {pdf_path}: {e}", file=sys.stderr)
        return []


def convert_numpy_types(obj):
    """Recursively convert NumPy types to native Python types for JSON serialization."""
    if isinstance(obj, dict):
        return {k: convert_numpy_types(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    elif isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    else:
        return obj


def identify_equation_pages(
    grobid_doc,
    page_texts: Dict[int, str],
    pdf_path: Optional[str] = None,
    max_fraction: float = 0.35,      # don't exceed 35% of pages
    min_pages: int = 4,              # ensure at least a few pages
    include_neighbors: bool = True,
    neighbor_width: int = 1
) -> set:
    """
    Identify pages likely to contain equations.
    - Prefer explicit anchors (GROBID formula coords or Eq.-style mentions).
    - Fall back to page scoring; never default to "all pages".
    """

    # --- bounds ---
    if not page_texts:
        return set()

    pages_all = sorted(page_texts.keys())
    min_p, max_p = min(pages_all), max(pages_all)
    n_pages = len(pages_all)

    # --- 1) anchors from page text (tight regex; no 'see (') ---
    # Matches: Eq. (12), Equation (3.4), eqn. 7, Eqs. (1)–(3)
    anchor_re = re.compile(
        r'\b(?:eqs?|equations?)\.?\s*(?:\(\s*\d+(?:\.\d+)*\s*\)|\d+(?:\.\d+)*)',
        re.IGNORECASE
    )
    anchor_pages = {p for p, t in page_texts.items() if t and anchor_re.search(t)}

    # --- 2) anchors from GROBID (if available) ---
    # Try to read formula elements that carry page references.
    grobid_pages = set()
    try:
        # These attributes vary by wrapper; we attempt a few common ones.
        # TEI often stores facsimile/zone/@ulx.. plus page @n or @xml:id like 'p5'.
        if hasattr(grobid_doc, "formulas_by_page"):
            # expected: Dict[int, List[...]]
            for pg, arr in getattr(grobid_doc, "formulas_by_page").items():
                if arr:
                    grobid_pages.add(int(pg))
        elif hasattr(grobid_doc, "tei"):
            # very light XPath-like scan if tei is lxml Element
            tei = grobid_doc.tei
            try:
                # find any formula with a @facs or @coords carrying page index hints
                for el in tei.xpath("//formula|//tei:formula", namespaces={"tei": "http://www.tei-c.org/ns/1.0"}):
                    pg = None
                    for attr in ("page", "pg", "n", "facs", "coords"):
                        v = el.get(attr)
                        if v:
                            m = re.search(r'(\d+)', v)
                            if m:
                                pg = int(m.group(1))
                                break
                    if pg is not None:
                        grobid_pages.add(pg)
            except Exception:
                pass
    except Exception:
        pass

    pages = anchor_pages | grobid_pages

    # --- 3) fallback to scoring if anchors are sparse or absent ---
    # Use your existing scorer if pdf_path is given; otherwise do a light text mathiness count.
    if (not pages) and pdf_path:
        scores = score_pages_for_equations(pdf_path) or {}
        if scores:
            # dynamic threshold using percentile; avoids selecting everything when scores are flat
            vals = sorted(scores.values())
            p75 = vals[int(0.75 * (len(vals)-1))] if vals else 0.0
            dyn_thr = max(2.0, p75)
            picked = {p for p, s in scores.items() if s >= dyn_thr}
            pages |= picked

    if not pages:
        # very light fallback: pick pages with most mathy tokens in text
        def text_mathiness(t: str) -> int:
            return len(re.findall(r'(\\[A-Za-z]+|[=+\-*/^_{}]|\\\(|\\\[|\$)', t or ""))
        ranked = sorted(page_texts.items(), key=lambda kv: text_mathiness(kv[1]), reverse=True)
        pages = {p for p, _ in ranked[:max(min_pages, int(0.2 * n_pages))]}

    # --- 4) neighbor expansion (bounded & compact) ---
    if include_neighbors and pages:
        neigh = set()
        for p in pages:
            for d in range(1, neighbor_width+1):
                if min_p <= p - d <= max_p:
                    neigh.add(p - d)
                if min_p <= p + d <= max_p:
                    neigh.add(p + d)
        pages |= neigh

    # --- 5) cap to fraction of doc, keep the strongest blocky coverage ---
    cap = max(min_pages, int(max_fraction * n_pages))
    if len(pages) > cap:
        # Keep a compact selection around the densest cluster to avoid sprinkling
        sel = sorted(pages)
        # simple sliding window to find densest run of size `cap`
        best_i, best_span, best_len = 0, (sel[0], sel[0]), 0
        for i in range(len(sel)):
            j = i
            while j < len(sel) and (sel[j] - sel[i] + 1) <= max(cap, min_pages) * 2:
                j += 1
            span = sel[i:j]
            if len(span) > best_len:
                best_len = len(span)
                best_span = (span[0], span[-1])
        pages = {p for p in sel if best_span[0] <= p <= best_span[1]}
        # enforce cap
        if len(pages) > cap:
            pages = set(sorted(pages)[:cap])

    return set(sorted(pages))



# --------------------------- Extraction paths ---------------------------

def extract_basic(
    pdf_path: str, 
    ocr: bool = False, 
    dpi: int = 300,
    figure_extractor: Optional[FigureExtractor] = None,
    table_extractor: Optional["TableExtractor"] = None,
    vision_analyzer: Optional["DeepSeekVisionAnalyzer"] = None,
    figure_dpi: int = 300,
    vision_max_figures: Optional[int] = None,
    use_cache: bool = True
) -> List[PageRecord]:
    """Basic extraction fallback using pdfplumber only (with optional OCR, figures, tables, and vision analysis)."""
    doc_id = os.path.splitext(os.path.basename(pdf_path))[0]
    pages: List[PageRecord] = []

    images_cache = None  # render once if OCR needed

    try:
        with pdfplumber.open(pdf_path) as pdf:
            for i, page in enumerate(pdf.pages, start=1):
                try:
                    txt = page.extract_text(x_tolerance=1.5, y_tolerance=2.0) or ""
                except Exception:
                    txt = ""

                if not txt and ocr:
                    try:
                        if images_cache is None:
                            images_cache = get_or_convert_pdf_images(pdf_path, dpi=dpi, use_cache=use_cache)
                        if 0 <= (i - 1) < len(images_cache):
                            txt = pytesseract.image_to_string(images_cache[i - 1]) or ""
                    except Exception:
                        txt = ""

                # Language detection
                lang = None
                snippet = (txt or "").strip()
                if len(snippet) > 20:
                    try:
                        lang = detect(snippet)
                    except Exception:
                        lang = None

                pages.append(PageRecord(
                    doc_id=doc_id,
                    page_num=i,
                    text=txt or "",
                    lang=lang
                ))
    except Exception as e:
        print(f"[WARN] Failed to open {pdf_path}: {e}", file=sys.stderr)

    # Add figure detection even in basic mode
    yolo_figures = []
    if figure_extractor:
        try:
            print(f"[INFO] Running DocLayout-YOLO figure detection on {pdf_path}")
            # Use cached images if available, otherwise convert
            figure_images = get_or_convert_pdf_images(pdf_path, dpi=figure_dpi, use_cache=use_cache)
            yolo_figures = figure_extractor.extract_figures_with_cv(pdf_path, dpi=figure_dpi, images=figure_images)
            print(f"[INFO] Detected {len(yolo_figures)} figures with DocLayout-YOLO")
        except Exception as e:
            print(f"[WARN] DocLayout-YOLO figure detection failed: {e}")
            # Fallback to original method if new method doesn't exist
            try:
                yolo_figures = figure_extractor.extract_figures_with_cv(pdf_path, dpi=figure_dpi)
            except Exception:
                pass

    # Vision analysis on detected figures
    vision_analyses = {}
    if vision_analyzer and yolo_figures:
        try:
            figures_for_vision = [
                asdict(fig) for fig in yolo_figures 
                if fig.page_num is not None and fig.bbox is not None
            ]
            
            if figures_for_vision:
                print(f"[INFO] Running vision analysis on {len(figures_for_vision)} figures")
                vision_results = vision_analyzer.analyze_pdf_figures(
                    pdf_path, 
                    figures_for_vision, 
                    max_figures=vision_max_figures,
                    dpi=figure_dpi,
                    save_examples=False  # Disabled to save disk space
                )
                
                # Store vision analysis results in memory only (no file saving)
                for analysis in vision_results:
                    vision_analyses[analysis.figure_id] = {
                        "description": analysis.description,
                        "technical_details": analysis.technical_details,
                        "extracted_text": analysis.extracted_text,
                        "key_elements": analysis.key_elements,
                        "confidence": analysis.confidence,
                        "reasoning_trace": analysis.reasoning_trace
                    }
                
                print(f"[INFO] Vision analysis completed for {len(vision_results)} figures")
        except Exception as e:
            print(f"[WARN] Vision analysis failed: {e}")

    # Extract tables with Camelot
    camelot_tables = []
    if table_extractor:
        try:
            print(f"[INFO] Extracting tables with Camelot from {pdf_path}")
            camelot_tables = table_extractor.extract_tables_from_pdf(pdf_path)
            print(f"[INFO] Camelot extracted {len(camelot_tables)} tables")
        except Exception as e:
            print(f"[WARN] Camelot table extraction failed: {e}")

    # Add figures and tables to pages
    for page in pages:
        page_figures = [asdict(fig) for fig in yolo_figures if fig.page_num == page.page_num]
        
        # Enrich with vision analysis
        for fig in page_figures:
            fig_id = fig.get("figure_id")
            if fig_id and fig_id in vision_analyses:
                fig["vision_analysis"] = vision_analyses[fig_id]
        
        page.figures = page_figures
        
        # Add tables for this page
        page_tables = [
            {
                "table_id": tab.table_id,
                "page_num": tab.page_num,
                "data": tab.data,
                "bbox": tab.bbox,
                "accuracy": tab.accuracy,
                "source": "camelot"
            }
            for tab in camelot_tables if tab.page_num == page.page_num
        ]
        page.tables = page_tables

    return pages


def extract_with_grobid(
    pdf_path: str,
    grobid: GrobidParser,
    figure_extractor: Optional[FigureExtractor] = None,
    equation_extractor: Optional["EquationExtractor"] = None,
    table_extractor: Optional["TableExtractor"] = None,
    vision_analyzer: Optional["DeepSeekVisionAnalyzer"] = None,
    ocr: bool = False,
    dpi: int = 300,
    figure_dpi: int = 300,
    equation_dpi: int = 300,
    equation_confidence: float = 0.65,
    vision_max_figures: Optional[int] = None,
    use_cache: bool = True
) -> List[PageRecord]:
    """
    Extract structured content using GROBID.
    Falls back to pdfplumber for page-level text if needed.
    """
    doc_id = os.path.splitext(os.path.basename(pdf_path))[0]

    # Parse with GROBID
    grobid_doc = grobid.parse_pdf(pdf_path)
    if grobid_doc is None or not grobid_doc.sections:
        print(f"[INFO] GROBID parsing failed or empty, falling back to basic extraction for {pdf_path}")
        return extract_basic(
            pdf_path, 
            ocr, 
            dpi,
            figure_extractor=figure_extractor,
            table_extractor=table_extractor,
            vision_analyzer=vision_analyzer,
            figure_dpi=figure_dpi,
            vision_max_figures=vision_max_figures
        )

    # Page-level text (for language + anchors)
    page_texts: Dict[int, str] = {}
    images_cache = None  # for OCR fallback only
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for i, page in enumerate(pdf.pages, start=1):
                try:
                    txt = page.extract_text(x_tolerance=1.5, y_tolerance=2.0) or ""
                except Exception:
                    txt = ""

                if not txt and ocr:
                    try:
                        if images_cache is None:
                            images_cache = get_or_convert_pdf_images(pdf_path, dpi=dpi, use_cache=use_cache)
                        if 0 <= (i - 1) < len(images_cache):
                            txt = pytesseract.image_to_string(images_cache[i - 1]) or ""
                    except Exception:
                        txt = ""

                page_texts[i] = txt
    except Exception as e:
        print(f"[WARN] pdfplumber extraction failed for {pdf_path}: {e}")

    # Language (from abstract or first section)
    lang = None
    text_sample = getattr(grobid_doc, "abstract", "") or (grobid_doc.sections[0].content if grobid_doc.sections else "")
    if len(text_sample) > 20:
        try:
            lang = detect(text_sample)
        except Exception:
            lang = None

    # Optional figure detection (DocLayout-YOLO)
    yolo_figures = []
    if figure_extractor:
        try:
            print(f"[INFO] Running DocLayout-YOLO figure detection on {pdf_path}")
            # Use cached images if available
            figure_images = get_or_convert_pdf_images(pdf_path, dpi=figure_dpi, use_cache=use_cache)
            yolo_figures = figure_extractor.extract_figures_with_cv(pdf_path, dpi=figure_dpi, images=figure_images)
            print(f"[INFO] Detected {len(yolo_figures)} figures with DocLayout-YOLO")
        except Exception as e:
            print(f"[WARN] DocLayout-YOLO figure detection failed: {e}")

    # Use only DocLayout-YOLO figures (skip GROBID merge)
    # Convert DetectedFigure objects to dicts for consistency
    yolo_figures_dict = [asdict(fig) for fig in yolo_figures] if yolo_figures else []

    # Optional vision analysis (DeepSeek R1)
    vision_analyses = {}
    if vision_analyzer and yolo_figures_dict:
        try:
            # Filter figures that have valid page numbers and bboxes (needed for vision analysis)
            figures_for_vision = [
                fig for fig in yolo_figures_dict 
                if fig.get('page_num') is not None and fig.get('bbox') is not None
            ]
            
            skipped = len(yolo_figures_dict) - len(figures_for_vision)
            if skipped > 0:
                print(f"[INFO] Skipping {skipped} figures without page numbers or bboxes")
            
            if figures_for_vision:
                print(f"[INFO] Running vision analysis on {len(figures_for_vision)} figures with valid locations")
                vision_results = vision_analyzer.analyze_pdf_figures(
                    pdf_path, 
                    figures_for_vision, 
                    max_figures=vision_max_figures,
                    dpi=figure_dpi,
                    save_examples=False  # Disabled to save disk space
                )
                
                # Store vision analysis results in memory only (no file saving)
                for analysis in vision_results:
                    vision_analyses[analysis.figure_id] = {
                        "description": analysis.description,
                        "technical_details": analysis.technical_details,
                        "extracted_text": analysis.extracted_text,
                        "key_elements": analysis.key_elements,
                        "confidence": analysis.confidence,
                        "reasoning_trace": analysis.reasoning_trace
                    }
                
                print(f"[INFO] Vision analysis completed for {len(vision_results)} figures")
            else:
                print(f"[INFO] No figures with valid page numbers/bboxes for vision analysis")
        except Exception as e:
            print(f"[WARN] Vision analysis failed: {e}")
            import traceback
            traceback.print_exc()

    # Optional tables via Camelot
    camelot_tables = []
    if table_extractor:
        try:
            print(f"[INFO] Extracting tables with Camelot from {pdf_path}")
            camelot_tables = table_extractor.extract_tables_from_pdf(pdf_path)
            print(f"[INFO] Camelot extracted {len(camelot_tables)} tables")
        except Exception as e:
            print(f"[WARN] Camelot table extraction failed: {e}")

    # Equations (pix2tex; keep bbox & confidence)
    equations_by_page: Dict[int, List[Dict[str, Any]]] = {}  # {page_num: [{"latex":..., "bbox":..., "confidence":...}]}
    if equation_extractor:
        try:
            print(f"[INFO] Extracting equations with pix2tex")
            equation_pages = identify_equation_pages(grobid_doc, page_texts)
            if equation_pages:
                print(f"[INFO] Pages selected for equation OCR: {sorted(equation_pages)}")
                extracted_equations = equation_extractor.extract_from_pdf(
    pdf_path,
    dpi=equation_dpi,
    confidence_threshold=equation_confidence,
    pages=sorted(list(equation_pages))
)
            else:
                print(f"[INFO] No pages identified; skipping pix2tex")
                extracted_equations = []

            print(f"[INFO] pix2tex extracted {len(extracted_equations)} equations")
            for eq in extracted_equations:
                if getattr(eq, "confidence", 1.0) >= equation_confidence:
                    equations_by_page.setdefault(eq.page_num, []).append({
                        "latex": eq.latex,
                        "bbox": getattr(eq, "bbox", None),
                        "confidence": eq.confidence
                    })
        except Exception as e:
            print(f"[ERROR] Equation extraction failed: {e}")
            import traceback
            traceback.print_exc()
    else:
        print(f"[DEBUG] equation_extractor is None, skipping equation extraction")

    # Fallback to GROBID equations if pix2tex found nothing
    if not equations_by_page:
        if getattr(grobid_doc, "equations", None):
            print(f"[INFO] pix2tex found nothing, falling back to GROBID equations (unassigned)")
            # Store as unassigned so they don't all land on page 1
            equations_by_page[-1] = [{"latex": s, "bbox": None, "confidence": 0.5}
                                     for s in grobid_doc.equations]
        else:
            print(f"[INFO] No equations found by either GROBID or pix2tex")

    # ------------------------------------------------------------------
    # Inject a synthetic "page 0" with the paper's title, authors, year,
    # and abstract.  This ensures the most information-dense metadata is
    # always present in the corpus and searchable.  Without this, a
    # query like "What did Smith et al. 2021 find?" has nothing to match.
    # ------------------------------------------------------------------
    doc_header_parts: List[str] = []
    if grobid_doc.title:
        doc_header_parts.append(f"Title: {grobid_doc.title}")
    meta = grobid_doc.metadata or {}
    if meta.get("authors"):
        doc_header_parts.append(f"Authors: {', '.join(meta['authors'])}")
    if meta.get("year"):
        doc_header_parts.append(f"Year: {meta['year']}")
    if meta.get("journal"):
        doc_header_parts.append(f"Published in: {meta['journal']}")
    if grobid_doc.abstract:
        doc_header_parts.append(f"\nAbstract:\n{grobid_doc.abstract}")

    # Build per-page records
    pages: List[PageRecord] = []

    # Synthetic page 0: title + authors + abstract
    if doc_header_parts:
        pages.append(PageRecord(
            doc_id=doc_id,
            page_num=0,
            text="\n".join(doc_header_parts),
            lang=lang,
            section_title="Abstract",
            section_level=0,
            figures=[],
            tables=[],
            equations=[],
        ))

    for page_num, text in page_texts.items():
        # Heuristic: match a section title to this page if the start of its content appears on the page
        section_title: Optional[str] = None
        section_level: int = 0
        for section in grobid_doc.sections:
            if section.content and (section.content[:200] in text):
                section_title = section.title
                section_level = section.level
                break

        # Figures for this page (using only DocLayout-YOLO figures)
        page_figures = [fig for fig in yolo_figures_dict if fig.get("page_num") == page_num]

        # Enrich figures with vision analysis if available
        for fig in page_figures:
            fig_id = fig.get("figure_id")
            if fig_id and fig_id in vision_analyses:
                fig["vision_analysis"] = vision_analyses[fig_id]

        # Tables for this page (GROBID + Camelot)
        page_tables: List[Dict[str, Any]] = []
        for tab in getattr(grobid_doc, "tables", []):
            if getattr(tab, "page_num", None) == page_num:
                page_tables.append(asdict(tab))
        for tab in camelot_tables:
            if tab.page_num == page_num:
                page_tables.append({
                    "table_id": tab.table_id,
                    "page_num": tab.page_num,
                    "data": tab.data,
                    "bbox": tab.bbox,
                    "accuracy": tab.accuracy,
                    "source": "camelot"
                })

        # Equations for this page (plus unassigned, if any)
        page_equations: List[Dict[str, Any]] = []
        page_equations += equations_by_page.get(page_num, [])
        # Optionally include unassigned GROBID equations on every page during debugging:
        page_equations += equations_by_page.get(-1, [])

        pages.append(PageRecord(
            doc_id=doc_id,
            page_num=page_num,
            text=text or "",
            lang=lang,
            section_title=section_title,
            section_level=section_level,
            figures=page_figures,
            tables=page_tables,
            equations=page_equations
        ))

    return pages


# --------------------------- CLI ---------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Advanced PDF ingestion with GROBID for scientific structure",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic extraction (pdfplumber only)
  python ingest.py --in_dir ./pdfs --out ./data/raw.jsonl

  # With GROBID structure extraction
  python ingest.py --in_dir ./pdfs --out ./data/raw.jsonl --use-grobid

  # Full pipeline: GROBID + DocLayout-YOLO + Equations + OCR
  python ingest.py --in_dir ./pdfs --out ./data/raw.jsonl \
    --use-grobid --use-figure-detection --use-equation-extraction --ocr

  # With vision analysis for detailed figure descriptions
  python ingest.py --in_dir ./pdfs --out ./data/raw.jsonl \
    --use-grobid --use-figure-detection --use-vision-analysis --vision-mode local
        """
    )

    # Required args
    ap.add_argument("--in_dir", required=True, help="Folder containing PDFs")
    ap.add_argument("--out", required=True, help="Output raw jsonl (per-page)")

    # Basic extraction options
    ap.add_argument("--ocr", action="store_true", help="Enable OCR fallback via Tesseract for scanned pages")
    ap.add_argument("--dpi", type=int, default=300, help="DPI for OCR rendering (default: 300)")

    # GROBID options
    ap.add_argument("--use-grobid", action="store_true", help="Use GROBID for structure extraction (sections, citations, etc.)")
    ap.add_argument("--grobid-url",
                    default=os.environ.get("GROBID_URL", "http://localhost:8070"),
                    help="GROBID service URL (default: http://localhost:8070)")

    # Figure detection options
    ap.add_argument("--use-figure-detection", action="store_true",
                    help="Enable DocLayout-YOLO figure detection (requires doclayout-yolo)")
    ap.add_argument("--doclayout-model", default='docstructbench', 
                    choices=['docstructbench', 'docsynth300k'],
                    help="DocLayout-YOLO model: docstructbench (default, best for figures/charts), docsynth300k (pre-trained)")
    ap.add_argument("--doclayout-weights", type=str,
                    help="Path to custom DocLayout-YOLO weights. Overrides --doclayout-model")
    ap.add_argument("--figure-dpi", type=int, default=300,
                    help="DPI for figure detection rendering (default: 300)")

    # Equation extraction options
    ap.add_argument("--use-equation-extraction", action="store_true",
                    help="Enable Im2LaTeX equation extraction (requires pix2tex)")
    ap.add_argument("--equation-dpi", type=int, default=300,
                    help="DPI for equation rendering (default: 300)")
    ap.add_argument("--equation-confidence", type=float, default=0.65,
                    help="Minimum confidence threshold for equation extraction (default: 0.65)")

    # Table extraction options
    ap.add_argument("--use-camelot", action="store_true",
                    help="Use Camelot for advanced table extraction (in addition to GROBID)")

    # Vision analysis options (DeepSeek R1 or local models)
    ap.add_argument("--use-vision-analysis", action="store_true",
                    help="Enable vision analysis for figures")
    ap.add_argument("--vision-mode", default="local", choices=["local", "api"],
                    help="Use local llama.cpp server (default) or DeepSeek API")
    ap.add_argument("--vision-server-url",
                    default=os.environ.get("VISION_SERVER_URL", "http://localhost:8080"),
                    help="Local llama.cpp server URL (default: http://localhost:8080)")
    ap.add_argument("--vision-model-path",
                    default=os.environ.get("VISION_MODEL_PATH"),
                    help="Path to local vision model GGUF file")
    ap.add_argument("--deepseek-api-key", 
                    default=os.environ.get("DEEPSEEK_API_KEY"),
                    help="DeepSeek API key for API mode (or set DEEPSEEK_API_KEY env var)")
    ap.add_argument("--deepseek-base-url",
                    default="https://api.deepseek.com",
                    help="DeepSeek API base URL (for API mode)")
    ap.add_argument("--vision-max-figures", type=int,
                    help="Maximum number of figures to analyze with vision (for cost control)")
    ap.add_argument("--vision-max-cost", type=float, default=1.0,
                    help="Maximum cost budget for vision analysis in USD (only for API mode)")
    ap.add_argument("--use-cache", action="store_true", default=True,
                    help="Use image cache to avoid redundant PDF conversions (default: True)")
    ap.add_argument("--no-cache", dest="use_cache", action="store_false",
                    help="Disable image caching")
    ap.add_argument("--split-threshold", type=int, default=50,
                    help="Auto-split PDFs with more than this many pages into 50-page chunks (default: 50). Requires PyPDF2 or pypdfium2.")
    ap.add_argument("--no-auto-split", dest="auto_split", action="store_false", default=True,
                    help="Disable automatic splitting of large PDFs")

    args = ap.parse_args()
    args.in_dir = os.path.abspath(args.in_dir)
    args.out    = os.path.abspath(args.out)

    if args.auto_split and CAN_SPLIT_PDF:
        print(f"[INFO] Auto-split enabled: PDFs with >{args.split_threshold} pages will be split into 50-page chunks", file=sys.stderr)
    elif args.auto_split and not CAN_SPLIT_PDF:
        print(f"[WARN] Auto-split disabled: PyPDF2 or pypdfium2 not available. Install one: pip install PyPDF2", file=sys.stderr)

    # Input checks
    if not os.path.exists(args.in_dir):
        print(f"[ERROR] Directory does not exist: {args.in_dir}", file=sys.stderr)
        sys.exit(1)
    if not os.path.isdir(args.in_dir):
        print(f"[ERROR] Not a directory: {args.in_dir}", file=sys.stderr)
        sys.exit(1)

    # Initialize GROBID
    grobid = None
    if args.use_grobid:
        grobid = GrobidParser(grobid_url=args.grobid_url)
        if not grobid.is_alive():
            print(f"[WARN] GROBID service not available at {args.grobid_url}")
            print("[WARN] Falling back to basic extraction")
            grobid = None
        else:
            print(f"[INFO] GROBID service connected at {args.grobid_url}")

    # Optional figure detector
    figure_extractor = None
    if args.use_figure_detection:
        try:
            if args.doclayout_weights:
                print(f"[INFO] Loading custom DocLayout-YOLO weights: {args.doclayout_weights}")
                figure_extractor = FigureExtractor(custom_weights=args.doclayout_weights)
            else:
                print(f"[INFO] Loading DocLayout-YOLO model: {args.doclayout_model}")
                figure_extractor = FigureExtractor(model_size=args.doclayout_model)
            print("[INFO] DocLayout-YOLO figure detector initialized successfully")
        except Exception as e:
            print(f"[WARN] Failed to initialize DocLayout-YOLO: {e}")
            print("[WARN] Install with: pip install doclayout-yolo")
            print("[WARN] Continuing without figure detection")

    # Optional table extractor
    table_extractor = None
    if args.use_camelot:
        try:
            print("[INFO] Initializing Camelot table extractor")
            from table_extractor import TableExtractor
            table_extractor = TableExtractor()
            print("[INFO] Camelot table extractor initialized successfully")
        except ImportError:
            print("[WARN] Camelot not installed. Install with: pip install 'camelot-py[cv]'")
            print("[WARN] Continuing without Camelot table extraction")
        except Exception as e:
            print(f"[WARN] Failed to initialize Camelot: {e}")
            print("[WARN] Continuing without Camelot table extraction")

    # Optional equation extractor (pix2tex)
    equation_extractor = None
    if getattr(args, "use_equation_extraction", False):
        try:
            print("[INFO] Initializing equation extractor")
            from equation_extractor import EquationExtractor
        except (ImportError, ModuleNotFoundError) as e:
            print(f"[ERROR] Could not import equation_extractor: {e}")
            if "frontend" in str(e) or "fitz" in str(e):
                print("[ERROR] Broken fitz package detected. Please fix:")
                print("[ERROR]   rm -rf ./llm/lib/python3.12/site-packages/fitz")
                print("[ERROR]   pip install PyMuPDF")
            raise ImportError(
                "Could not import 'equation_extractor'. Is equation_extractor.py on PYTHONPATH?"
            ) from e
        try:
            equation_extractor = EquationExtractor()  # may fail if deps missing
            print("[INFO] Equation extractor initialized successfully")
        except Exception as e:
            raise RuntimeError(
                f"Failed to initialize EquationExtractor: {e}\n"
                "Check that required system deps and Python packages are installed."
            ) from e

    # Optional vision analyzer (local or API)
    vision_analyzer = None
    if args.use_vision_analysis:
        try:
            print(f"[INFO] Initializing Vision analyzer ({args.vision_mode} mode)")
            from vision_analyzer import DeepSeekVisionAnalyzer
            
            if args.vision_mode == "local":
                vision_analyzer = DeepSeekVisionAnalyzer(
                    mode="local",
                    llama_server_url=args.vision_server_url,
                    model_path=args.vision_model_path,
                    max_tokens=800,
                    temperature=0.3
                )
                print(f"[INFO] Local vision analyzer initialized: {args.vision_server_url}")
                
                # Test connection
                try:
                    import requests
                    test_url = args.vision_server_url.rstrip('/') + '/health'
                    response = requests.get(test_url, timeout=2)
                    print(f"[INFO] Vision server is accessible (status: {response.status_code})")
                except Exception as e:
                    print(f"[WARN] Could not connect to vision server at {args.vision_server_url}")
                    print(f"[WARN] Vision analysis will fail. Start the server or disable --use-vision-analysis")
                    print(f"[WARN] Error: {e}")
            else:
                if not args.deepseek_api_key:
                    print("[ERROR] --deepseek-api-key required for API mode (or set DEEPSEEK_API_KEY)")
                    sys.exit(1)
                
                vision_analyzer = DeepSeekVisionAnalyzer(
                    mode="api",
                    api_key=args.deepseek_api_key,
                    base_url=args.deepseek_base_url,
                    model="deepseek-reasoner",
                    max_tokens=800,
                    temperature=0.3
                )
                print("[INFO] DeepSeek API vision analyzer initialized successfully")
        except ImportError as e:
            print(f"[ERROR] Could not import vision_analyzer: {e}")
            print("[ERROR] Install with: pip install pdf2image pillow")
            print("[ERROR] For API mode also: pip install openai")
            sys.exit(1)
        except Exception as e:
            print(f"[ERROR] Failed to initialize vision analyzer: {e}")
            sys.exit(1)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    # Load already-processed doc_ids from existing raw.jsonl
    processed_doc_ids = set()
    processed_parent_ids = set()  # Parent PDFs whose split parts have been processed
    if os.path.exists(args.out):
        print(f"[INFO] Loading already-processed PDFs from {args.out}")
        try:
            with open(args.out, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        try:
                            entry = orjson.loads(line)
                            doc_id = entry.get("doc_id")
                            if doc_id:
                                processed_doc_ids.add(doc_id)
                                # If this is a split PDF (e.g. "Doc Name_part001_pages1-50"),
                                # record the parent so we skip the original large PDF
                                if "_part" in doc_id and "_pages" in doc_id:
                                    idx = doc_id.rfind("_part")
                                    if idx > 0:
                                        parent = doc_id[:idx]
                                        processed_parent_ids.add(parent)
                        except Exception:
                            continue
            print(f"[INFO] Found {len(processed_doc_ids)} already-processed PDFs")
            if processed_parent_ids:
                print(f"[INFO] {len(processed_parent_ids)} parent PDFs have processed splits (will skip originals)")
            if processed_doc_ids:
                print(f"[INFO] Will skip: {', '.join(sorted(processed_doc_ids)[:5])}{'...' if len(processed_doc_ids) > 5 else ''}")
        except Exception as e:
            print(f"[WARN] Could not load processed doc_ids: {e}")

    written = 0
    pdf_count = 0
    skipped_count = 0
    failed_pdfs = []  # PDFs that produced 0 page records (corrupted/invalid)

    with open(args.out, "ab") as fout:  # Changed to append mode
        for root, _, files in os.walk(args.in_dir):
            for fname in files:
                if not fname.lower().endswith(".pdf"):
                    continue

                # Extract doc_id from filename
                doc_id = os.path.splitext(fname)[0]
                
                # Skip if already processed
                if doc_id in processed_doc_ids:
                    skipped_count += 1
                    print(f"[SKIP] Already processed: {fname}", file=sys.stderr)
                    continue

                # Skip if this is a parent PDF whose split parts have been processed
                if doc_id in processed_parent_ids:
                    skipped_count += 1
                    print(f"[SKIP] Parent PDF has processed splits: {fname}", file=sys.stderr)
                    continue

                fpath = os.path.join(root, fname)

                # Auto-split large PDFs (> split_threshold pages) into smaller chunks
                files_to_process = [fpath]
                if args.auto_split and CAN_SPLIT_PDF and "_part" not in doc_id:
                    n_pages = get_pdf_page_count(fpath)
                    if n_pages > args.split_threshold:
                        output_dir = Path(root) / "split" / doc_id
                        split_paths = split_large_pdf_and_get_paths(fpath, str(output_dir), pages_per_file=50)
                        if split_paths:
                            print(f"[INFO] Split {fname} ({n_pages} pages) into {len(split_paths)} parts", file=sys.stderr)
                            files_to_process = split_paths
                        elif n_pages > 0:
                            print(f"[WARN] Split failed for {fname}, processing whole PDF", file=sys.stderr)

                pdf_count += 1
                for process_path in files_to_process:
                    process_fname = os.path.basename(process_path)
                    print(f"[INFO] Processing: {process_path}", file=sys.stderr)

                    if grobid:
                        records = extract_with_grobid(
                            process_path,
                            grobid,
                            figure_extractor=figure_extractor,
                            equation_extractor=equation_extractor,
                            table_extractor=table_extractor,
                            vision_analyzer=vision_analyzer,
                            ocr=args.ocr,
                            dpi=args.dpi,
                            figure_dpi=args.figure_dpi,
                            equation_dpi=args.equation_dpi,
                            equation_confidence=args.equation_confidence,
                            vision_max_figures=args.vision_max_figures,
                            use_cache=args.use_cache
                        )
                    else:
                        records = extract_basic(
                            process_path,
                            ocr=args.ocr,
                            dpi=args.dpi,
                            figure_extractor=figure_extractor,
                            table_extractor=table_extractor,
                            vision_analyzer=vision_analyzer,
                            figure_dpi=args.figure_dpi,
                            vision_max_figures=args.vision_max_figures,
                            use_cache=args.use_cache
                        )

                    print(f"[DEBUG] Extracted {len(records)} pages from {process_fname}", file=sys.stderr)

                    if len(records) == 0:
                        failed_pdfs.append(process_path)

                    for r in records:
                        record_dict = asdict(r)
                        record_dict = convert_numpy_types(record_dict)
                        if HAS_ORJSON:
                            fout.write(orjson.dumps(record_dict, option=orjson.OPT_SERIALIZE_NUMPY))
                        else:
                            fout.write(orjson.dumps(record_dict).encode('utf-8'))
                        fout.write(b"\n")
                        written += 1

    total_pdfs = pdf_count + skipped_count
    print(f"Found {total_pdfs} PDF files total", file=sys.stderr)
    print(f"Skipped {skipped_count} already-processed PDFs", file=sys.stderr)
    print(f"Processed {pdf_count} new PDFs", file=sys.stderr)
    print(f"Wrote {written} page records → {args.out}", file=sys.stderr)
    if failed_pdfs:
        print(f"[WARN] {len(failed_pdfs)} PDF(s) produced 0 pages (corrupted/invalid):", file=sys.stderr)
        for p in failed_pdfs:
            print(f"  - {p}", file=sys.stderr)


if __name__ == "__main__":
    main()
