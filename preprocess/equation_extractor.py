#!/usr/bin/env python3
"""
Enhanced equation extraction from PDFs using multiple approaches:
1) Layout detection gates + geometry heuristics for display equations
2) Pix2tex for LaTeX OCR, with Tesseract fallback and a consensus scorer
3) Inline-math detection from page text AND span windows
4) PyMuPDF spans for better text positioning and equation-number binding
5) Post-processing to repair mangled LaTeX (CID, ligatures, scientific notation)
6) Selective page rendering (auto-select math-heavy pages or user-chosen)
7) Structure-aware deduplication using a canonical key
8) Optional lightweight evaluation (precision/recall, CER, IoU) for regression tests

+ Small precision & recall boosts (minimal code):
- Junk guards for OMB/date/phone/authors and prose-only spans
- Line-level LHS=RHS detection (e.g., F_tot = F_th - F_s + F_b)
- Confidence scoring applied consistently
"""

from __future__ import annotations

import re
import json
import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, asdict
try:
    # Try importing PyMuPDF as fitz
    import fitz  # PyMuPDF
    # Test that it's actually PyMuPDF, not a broken package
    # Check if it has the open method (PyMuPDF has this)
    if hasattr(fitz, 'open'):
        HAS_PYMUPDF = True
    else:
        HAS_PYMUPDF = False
        print("[WARN] Broken fitz package detected. Please remove it and install PyMuPDF.")
        print("[WARN] Try: pip uninstall fitz && pip install PyMuPDF")
        fitz = None
except (ImportError, ModuleNotFoundError) as e:
    # This catches both missing package and broken package (ModuleNotFoundError: No module named 'frontend')
    HAS_PYMUPDF = False
    print(f"[WARN] PyMuPDF (fitz) not available: {e}")
    if "frontend" in str(e):
        print("[WARN] Broken fitz package detected. Please remove it and install PyMuPDF.")
        print("[WARN] Try: pip uninstall fitz && pip install PyMuPDF")
    else:
        print("[WARN] Some equation extraction features will be limited.")
        print("[WARN] Install with: pip install PyMuPDF")
    fitz = None
from pdf2image import convert_from_path
from PIL import Image
import pytesseract
import argparse
from concurrent.futures import ThreadPoolExecutor

# ---------------- Optional dependencies ----------------
try:
    import layoutparser as lp
    HAS_LAYOUT_PARSER = True
except Exception:
    HAS_LAYOUT_PARSER = False
    print("[WARN] layoutparser not installed, layout gating limited")

try:
    from ultralytics import YOLO
    HAS_YOLO = True
except Exception:
    HAS_YOLO = False
    print("[WARN] ultralytics not installed, visual detection limited")

try:
    from pix2tex.cli import LatexOCR
    HAS_PIX2TEX = True
except Exception:
    HAS_PIX2TEX = False
    print("[WARN] pix2tex not installed, LaTeX OCR disabled")


# ---------------- Data model ----------------
@dataclass
class Equation:
    equation_id: str
    page_num: int
    latex: str
    bbox: Optional[Tuple[float, float, float, float]] = None  # x1,y1,x2,y2 normalized
    confidence: float = 1.0
    equation_type: str = "display"  # "display" or "inline"
    context: Optional[str] = None
    equation_number: Optional[str] = None  # e.g., "(12)"


# -------------- Text & LaTeX sanitizers --------------
_CID_LIGATURE_MAP = {
    "(cid:11)": "ff", "(cid:12)": "fi", "(cid:13)": "fl",
    "(cid:14)": "ffi", "(cid:15)": "ffl",
    "—": "-", "–": "-", "−": "-", "­": "",  # minus & soft hyphen
}

_GREEK_MAP = {
    "α": r"\alpha", "β": r"\beta", "γ": r"\gamma", "δ": r"\delta", "ε": r"\epsilon",
    "ζ": r"\zeta", "η": r"\eta", "θ": r"\theta", "ι": r"\iota", "κ": r"\kappa",
    "λ": r"\lambda", "μ": r"\mu", "ν": r"\nu", "ξ": r"\xi", "π": r"\pi", "ρ": r"\rho",
    "σ": r"\sigma", "τ": r"\tau", "υ": r"\upsilon", "φ": r"\phi", "χ": r"\chi",
    "ψ": r"\psi", "ω": r"\omega", "Γ": r"\Gamma", "Δ": r"\Delta", "Θ": r"\Theta",
    "Λ": r"\Lambda", "Ξ": r"\Xi", "Π": r"\Pi", "Σ": r"\Sigma", "Φ": r"\Phi",
    "Ψ": r"\Psi", "Ω": r"\Omega",
}

_SYMBOL_MAP = {
    "≈": r"\approx", "≠": r"\neq", "≤": r"\leq", "≥": r"\geq", "±": r"\pm",
    "×": r"\times", "÷": r"\div", "∑": r"\sum", "∏": r"\prod", "∫": r"\int",
    "√": r"\sqrt{}", "∂": r"\partial", "∇": r"\nabla", "∈": r"\in", "∉": r"\notin",
    "⊂": r"\subset", "⊃": r"\supset", "∪": r"\cup", "∩": r"\cap",
    "∧": r"\wedge", "∨": r"\vee", "¬": r"\neg", "∀": r"\forall", "∃": r"\exists",
    "·": r"\cdot", "∘": r"\circ", "′": r"'", "″": r"''",
}

MATH_TOKENS = set(list("=+-*/^_{}[]()<>|\\") + ['∑','∏','∫','√','±','≈','≠','≤','≥','∂','∇'])

_INLINE_ENV_PATTERNS = [
    r'\$\$(.+?)\$\$',
    r'\$(.+?)\$',
    r'\\\[(.+?)\\\]',
    r'\\\((.+?)\\\)',
    r'\\begin\{equation\*?\}(.+?)\\end\{equation\*?\}',
    r'\\begin\{align\*?\}(.+?)\\end\{align\*?\}',
]

EQNUM_RE = re.compile(r'^\s*[\(\[]\s*\d+(?:\.\d+)*\s*[\)\]]\s*$')  # "(12)" or "[3.4]"

# ---- NEW: simple math filter + junk guards ----
UNIT_TOKENS = {"K","Pa","N","s","m","cm","mm","kg","W","J","Hz","deg","°C","°F"}
STRONG_MATH_MACROS = {"\\frac","\\sqrt","\\int","\\sum","\\times","\\cdot","\\pm","\\leq","\\geq"}

DATE_RE   = re.compile(r"\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b")
PHONE_RE  = re.compile(r"\(\d{3}\)\s*\d{3}[-\s]?\d{4}")
OMB_RE    = re.compile(r"\bOMB\s*No\.?\s*\d+", re.IGNORECASE)
NAMEY_RE  = re.compile(r"^[A-Z][a-z]+(?:\s+[A-Z]\.)?(?:\s+[A-Z][a-z]+)+(?:,\s*[A-Z][a-z]+.*)*$")

def clean_cid_and_ligatures(s: str) -> str:
    for k, v in _CID_LIGATURE_MAP.items():
        s = s.replace(k, v)
    return re.sub(r'[\u200b-\u200f\u202a-\u202e]', '', s)

def repair_scientific_notation(s: str) -> str:
    s = s.replace("−", "-")
    s = re.sub(r'(\d)\s*[x×⋅·]\s*10\^?\s*([\-]?\d+)', r'\1\\times 10^{\2}', s)
    s = re.sub(r'\\times\s*10\s*\^{?\s*([\-]?\d+)\s*}?', r'\\times 10^{\1}', s)
    return s

def latexify_symbols(s: str) -> str:
    for gk, gv in _GREEK_MAP.items():
        s = s.replace(gk, gv)
    for sk, sv in _SYMBOL_MAP.items():
        s = s.replace(sk, sv)
    return s

def tighten_latex(s: str) -> str:
    # only subscript digits when we’re already in math-y strings
    if re.search(r'(\\[A-Za-z]+|[_^=+\-*/]|\\\(|\\\[|\$)', s):
        s = re.sub(r'([A-Za-z])(\d+)(?![A-Za-z])', r'\1_{\2}', s)
    s = re.sub(r'\^([A-Za-z0-9+\-*/=])', r'^{\1}', s)
    return s

LATEX_FIXES = [
    (r'\\frac\s*{?\s*([A-Za-z0-9.+\-*/() ]+)\s*}?{?\s*([A-Za-z0-9.+\-*/() ]+)\s*}?', r'\\frac{\1}{\2}'),
    (r'\\sqrt\s*([A-Za-z0-9(])', r'\\sqrt{\1}'),
    (r'(\d)\s*[x×⋅·]\s*10\^?\s*([\-−]?\d+)', r'\1\\times 10^{\2}'),
    (r'\\times\s*10\s*([\-−]?\d+)', r'\\times 10^{\1}'),
    (r'(?<!\\)([α-ωΑ-Ω])', lambda m: _GREEK_MAP.get(m.group(1), m.group(1))),
    (r'([^\\])([≤≥±≈≠∑∏∫∂∇])', lambda m: m.group(1) + _SYMBOL_MAP[m.group(2)]),
    (r'\^{([A-Za-z0-9+\-*/=])}', r'^{\1}'),
    (r'([A-Za-z])(\d+)', r'\1_{\2}'),
    (r'\\sqrt\s*\{', r'\\sqrt{'),
    (r'\\sqrt\s*\(([^)]+)\)', r'\\sqrt{\1}'),
    (r'\\sqrt\s+([A-Za-z0-9]+)', r'\\sqrt{\1}'),
]

def sanitize_latex(s: str) -> str:
    s = clean_cid_and_ligatures(s or "")
    s = repair_scientific_notation(s)
    s = latexify_symbols(s)
    s = tighten_latex(s)
    for pat, rep in LATEX_FIXES:
        s = re.sub(pat, rep, s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s

def looks_like_text(s: str) -> bool:
    if any(tok in s for tok in MATH_TOKENS):
        return False
    letters = sum(c.isalpha() for c in s)
    nonletters = sum(not (c.isalpha() or c.isspace()) for c in s)
    return letters >= 8 and nonletters <= 1

# ---- NEW: mathiness + junk guards ----
def _looks_mathy_core(s: str) -> bool:
    if not s:
        return False
    s = s.strip()
    if any(m in s for m in STRONG_MATH_MACROS):
        return True
    if any(ch in s for ch in "=^_\\<>|"):
        return True
    if re.search(r"\d", s) and any((" " + u) in s or s.endswith(u) for u in UNIT_TOKENS):
        return True
    return False

def _should_reject_junk(s: str) -> bool:
    if not s:
        return True
    if DATE_RE.search(s) or PHONE_RE.search(s) or OMB_RE.search(s):
        return True
    if looks_like_text(s) and not _looks_mathy_core(s):
        return True
    if s.count(",") >= 2 and not re.search(r"[0-9=^_\\]", s):
        return True
    if NAMEY_RE.match(s) and not re.search(r"[=^_\\0-9]", s):
        return True
    return False

def is_equation_candidate(s: str) -> bool:
    s = sanitize_latex(s)
    return _looks_mathy_core(s) and not _should_reject_junk(s)

def canonical_key(s: str) -> str:
    s = sanitize_latex(s)
    s = re.sub(r'\s+', '', s)
    s = re.sub(r'\\left|\\right', '', s)
    s = re.sub(r'\\,|\\;|\\!|\\:', '', s)
    s = s.replace('\\mathrm', '')
    return s.lower()

def normalize_latex_for_compare(s: str) -> str:
    return re.sub(r'\s+', '', s).lower()


# -------------- Equation extractor --------------
class EquationExtractor:
    def __init__(self, use_yolo: bool = False, use_pix2tex: bool = True,
                 yolo_model_path: Optional[str] = None, max_workers: int = 4):
        self.yolo_model = None
        self.latex_ocr = None
        self.layout_model = None
        self.max_workers = max_workers

        if HAS_YOLO and use_yolo:
            if yolo_model_path and Path(yolo_model_path).exists():
                self.yolo_model = YOLO(yolo_model_path)
                print(f"[INFO] Loaded custom YOLO model: {yolo_model_path}")
            else:
                self.yolo_model = YOLO('yolov8n.pt')
                print("[WARN] Using generic YOLO (not math-trained)")

        if HAS_LAYOUT_PARSER:
            try:
                self.layout_model = lp.Detectron2LayoutModel(
                    'lp://PubLayNet/mask_rcnn_X_101_32x8d_FPN_3x/config',
                    extra_config=["MODEL.ROI_HEADS.SCORE_THRESH_TEST", 0.5]
                )
                print("[INFO] Loaded LayoutParser model")
            except Exception as e:
                print(f"[WARN] LayoutParser load failed: {e}")

        if HAS_PIX2TEX and use_pix2tex:
            try:
                self.latex_ocr = LatexOCR()
                print("[INFO] Initialized pix2tex")
            except Exception as e:
                print(f"[WARN] pix2tex init failed: {e}")

    # ---- public API ----
    def extract_from_pdf(self, pdf_path: str, dpi: int = 300,
                         confidence_threshold: float = 0.55,
                         pages: Optional[List[int]] = None) -> List[Equation]:
        pages_set = set(pages) if pages else None
        print(f"\n[INFO] Extracting equations: {pdf_path} (DPI={dpi}) pages={sorted(pages_set) if pages_set else 'ALL'}")
        eqs: List[Equation] = []
        eqs.extend(self._extract_text_equations(pdf_path, pages_set))
        eqs.extend(self._extract_inline_equations_from_regex(pdf_path, pages_set))
        eqs.extend(self._extract_inline_equations_from_span_windows(pdf_path, pages_set))
        eqs.extend(self._extract_visual_equations(pdf_path, dpi, confidence_threshold, pages_set))
        eqs = self._bind_equation_numbers(pdf_path, eqs)
        print(f"[INFO] Total before dedup: {len(eqs)}")
        eqs = self._deduplicate_equations(eqs)
        print(f"[INFO] Total after dedup: {len(eqs)}")
        return eqs

    def extract_specific_pages(self, pdf_path: str, pages: List[int], dpi: int = 450) -> List[Equation]:
        return self.extract_from_pdf(pdf_path, dpi=dpi, pages=sorted(set(pages)))

    # ---- text/span pass (math-like spans) ----
    def _extract_text_equations(self, pdf_path: str, pages_set: Optional[set]) -> List[Equation]:
        out: List[Equation] = []
        if not HAS_PYMUPDF:
            return out
        try:
            doc = fitz.open(pdf_path)
            for page_idx, page in enumerate(doc, start=1):
                if pages_set and page_idx not in pages_set:
                    continue
                blocks = page.get_text("dict").get("blocks", [])
                for block in blocks:
                    if block.get("type") != 0:
                        continue
                    for line in block.get("lines", []):
                        spans = line.get("spans", [])
                        # per-span capture
                        for span in spans:
                            text = span.get("text", "")
                            size = span.get("size", 10.0)
                            if not text.strip():
                                continue
                            cleaned = sanitize_latex(text)
                            if self._span_is_mathlike(cleaned) and size >= 9 and not _should_reject_junk(cleaned):
                                bbox = span.get("bbox", None)
                                norm_bbox = self._normalize_bbox(page.rect, bbox) if bbox else None
                                out.append(Equation(
                                    equation_id=f"text_p{page_idx}_{len(out)}",
                                    page_num=page_idx,
                                    latex=cleaned,
                                    bbox=norm_bbox,
                                    confidence=float(self._score_latex(cleaned)),
                                    equation_type="inline" if len(cleaned) < 50 else "display"
                                ))
                        # ---- NEW: line-level LHS=RHS capture ----
                        if spans:
                            line_text = " ".join((sp.get("text","") or "").strip() for sp in spans)
                            # optional de-hyphenation helps line merges
                            line_text = line_text.replace("-\n", "").replace("-\r", "").replace("- ", "")
                            line_clean = sanitize_latex(line_text)
                            if self._is_lhs_rhs_equation_line(line_clean):
                                # union bbox for the line
                                bbs = [sp.get("bbox") for sp in spans if sp.get("bbox")]
                                if bbs:
                                    x1 = min(bb[0] for bb in bbs); y1 = min(bb[1] for bb in bbs)
                                    x2 = max(bb[2] for bb in bbs); y2 = max(bb[3] for bb in bbs)
                                    nb = self._normalize_bbox(page.rect, (x1, y1, x2, y2))
                                else:
                                    nb = None
                                sc = float(self._score_latex(line_clean))
                                out.append(Equation(
                                    equation_id=f"textline_p{page_idx}_{len(out)}",
                                    page_num=page_idx,
                                    latex=line_clean,
                                    bbox=nb,
                                    confidence=max(0.6, sc),
                                    equation_type="display",
                                    context=line_clean[:200]
                                ))
        except Exception as e:
            print(f"[WARN] PyMuPDF text extraction failed: {e}")
        print(f"[INFO] Text pass found {len(out)} candidates")
        return out

    # ---- inline pattern pass (regex on text) ----
    def _extract_inline_equations_from_regex(self, pdf_path: str, pages_set: Optional[set]) -> List[Equation]:
        out: List[Equation] = []
        if not HAS_PYMUPDF or fitz is None:
            return out
        try:
            doc = fitz.open(pdf_path)
            for page_idx, page in enumerate(doc, start=1):
                if pages_set and page_idx not in pages_set:
                    continue
                text = page.get_text() or ""
                if not text:
                    continue
                for pat in _INLINE_ENV_PATTERNS:
                    for m in re.finditer(pat, text, re.DOTALL):
                        latex = m.group(1).strip() if m.groups() else m.group(0).strip()
                        latex = sanitize_latex(latex)
                        if _should_reject_junk(latex):
                            continue
                        s = max(0, m.start() - 80); e = min(len(text), m.end() + 80)
                        context = clean_cid_and_ligatures(text[s:e])
                        out.append(Equation(
                            equation_id=f"inline_regex_p{page_idx}_{len(out)}",
                            page_num=page_idx,
                            latex=latex,
                            confidence=float(self._score_latex(latex)),
                            equation_type="inline",
                            context=context
                        ))
        except Exception as e:
            print(f"[WARN] Inline regex pass failed: {e}")
        print(f"[INFO] Inline regex pass found {len(out)} candidates")
        return out

    # ---- inline pass from span windows (captures split spans) ----
    def _extract_inline_equations_from_span_windows(self, pdf_path: str, pages_set: Optional[set],
                                                    win_size: int = 7) -> List[Equation]:
        out: List[Equation] = []
        if not HAS_PYMUPDF:
            return out
        try:
            doc = fitz.open(pdf_path)
            for page_idx, page in enumerate(doc, start=1):
                if pages_set and page_idx not in pages_set:
                    continue
                blocks = page.get_text("dict").get("blocks", [])
                for block in blocks:
                    if block.get("type") != 0:
                        continue
                    for line in block.get("lines", []):
                        spans = line.get("spans", [])
                        N = len(spans)
                        if N == 0:
                            continue
                        # sliding window
                        for i in range(N):
                            j = min(N, i + win_size)
                            chunk = "".join((spans[k].get("text", "") or "") for k in range(i, j))
                            # optional de-hyphenation
                            chunk = chunk.replace("-\n", "").replace("-\r", "").replace("- ", "")
                            chunk_clean = sanitize_latex(chunk)
                            if self._inline_window_is_mathlike(chunk_clean) and not _should_reject_junk(chunk_clean):
                                # union bbox
                                boxes = [spans[k].get("bbox", None) for k in range(i, j) if spans[k].get("bbox")]
                                if boxes:
                                    x1 = min(b[0] for b in boxes); y1 = min(b[1] for b in boxes)
                                    x2 = max(b[2] for b in boxes); y2 = max(b[3] for b in boxes)
                                    nb = self._normalize_bbox(page.rect, (x1, y1, x2, y2))
                                else:
                                    nb = None
                                out.append(Equation(
                                    equation_id=f"inline_span_p{page_idx}_{len(out)}",
                                    page_num=page_idx,
                                    latex=chunk_clean,
                                    bbox=nb,
                                    confidence=float(self._score_latex(chunk_clean)),
                                    equation_type="inline"
                                ))
        except Exception as e:
            print(f"[WARN] Inline span-window pass failed: {e}")
        print(f"[INFO] Inline span-window pass found {len(out)} candidates")
        return out

    # ---- visual pass (selective rendering) ----
    def _extract_visual_equations(self, pdf_path: str, dpi: int, confidence_threshold: float,
                                  pages_set: Optional[set]) -> List[Equation]:
        out: List[Equation] = []
        targets = sorted(pages_set) if pages_set else None
        try:
            if targets:
                for page_idx in targets:
                    imgs = convert_from_path(pdf_path, dpi=dpi, first_page=page_idx, last_page=page_idx)
                    if not imgs:
                        continue
                    out.extend(self._ocr_regions_on_image(imgs[0], page_idx, confidence_threshold))
            else:
                for page_idx, pil_im in enumerate(convert_from_path(pdf_path, dpi=dpi), start=1):
                    out.extend(self._ocr_regions_on_image(pil_im, page_idx, confidence_threshold))
        except Exception as e:
            print(f"[WARN] PDF->image conversion failed: {e}")
        print(f"[INFO] Visual pass found {len(out)} candidates")
        return out

    def _ocr_regions_on_image(self, pil_im: Image.Image, page_idx: int, confidence_threshold: float) -> List[Equation]:
        img = cv2.cvtColor(np.array(pil_im), cv2.COLOR_RGB2BGR)
        h, w = img.shape[:2]
        regions = self._detect_equation_regions(img, page_idx)
        out: List[Equation] = []
        futures = []
        with ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            for r in regions:
                if r.get("confidence", 0) < confidence_threshold:
                    continue
                x1, y1, x2, y2 = r["bbox"]
                crop = img[y1:y2, x1:x2]
                pil_crop = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                futures.append((r, ex.submit(self._ocr_equation_ensemble, pil_crop)))
            for r, fut in futures:
                try:
                    latex = fut.result()
                except Exception:
                    latex = None
                if not latex or not is_equation_candidate(latex):
                    continue
                norm_bbox = (r["bbox"][0]/w, r["bbox"][1]/h, r["bbox"][2]/w, r["bbox"][3]/h)
                out.append(Equation(
                    equation_id=f"visual_p{page_idx}_{len(out)}",
                    page_num=page_idx,
                    latex=latex,
                    bbox=norm_bbox,
                    confidence=float(r.get("confidence", 0.7)),
                    equation_type="display"
                ))
        return out

    # ---- helpers ----
    def _span_is_mathlike(self, s: str) -> bool:
        return is_equation_candidate(s)

    def _inline_window_is_mathlike(self, s: str) -> bool:
        if not s:
            return False
        if re.search(r'(\$.*\$|\\\(.*\\\)|\\\[.*\\\]|\\begin\{(equation|align)\*?\})', s):
            return not _should_reject_junk(s)
        token_hits = len(re.findall(r'(\\[A-Za-z]+|[=\^_{}])', s))
        return token_hits >= 3 and not _should_reject_junk(s)

    @staticmethod
    def _normalize_bbox(page_rect: fitz.Rect, bbox) -> Tuple[float, float, float, float]:
        x1, y1, x2, y2 = bbox
        return (x1/page_rect.width, y1/page_rect.height, x2/page_rect.width, y2/page_rect.height)

    # -------- Ensemble OCR with scoring --------
    def _score_latex(self, s: str) -> float:
        if not s:
            return 0.0
        # structural sanity
        if s.count('{') != s.count('}') or s.count('(') != s.count(')'):
            return 0.2
        if any(bad in s for bad in ['\n\n', '   ', '..', '\\\\']):
            return 0.4
        macro_hits = len(re.findall(r'\\[A-Za-z]+', s))
        sym_hits = len(re.findall(r'[=\^_{}]|\\times|\\frac|\\sqrt', s))
        penalty_text = 0.0 if not looks_like_text(s) else 0.3
        return min(1.0, 0.55 + 0.04*macro_hits + 0.03*sym_hits - penalty_text)

    def _ocr_equation_ensemble(self, img: Image.Image) -> Optional[str]:
        # quick probe to rule out plain text
        try:
            probe = pytesseract.image_to_string(img, config="--psm 6 --oem 1").strip()
        except Exception:
            probe = ""
        if probe and looks_like_text(probe):
            return None

        candidates = []

        # pix2tex
        if self.latex_ocr:
            try:
                p2t = self.latex_ocr(img)
                if p2t and len(p2t.strip()) >= 2:
                    p2t = sanitize_latex(p2t.strip())
                    candidates.append(("pix2tex", p2t, self._score_latex(p2t)))
            except Exception as e:
                print(f"[WARN] pix2tex OCR failed: {e}")

        # tesseract fallback, symbol-latexified
        try:
            tsv = pytesseract.image_to_string(img, config="--psm 6 --oem 1")
            if tsv.strip():
                tsv = sanitize_latex(tsv)
                candidates.append(("tesseract", tsv, self._score_latex(tsv)))
        except Exception as e:
            print(f"[WARN] tesseract OCR failed: {e}")

        if not candidates:
            return None
        best = max(candidates, key=lambda x: x[2])
        return best[1] if best[2] >= 0.5 else None

    # ---- NEW: detect simple displayed equations in a line ----
    def _is_lhs_rhs_equation_line(self, s: str) -> bool:
        return _is_lhs_rhs_equation_line(s)

    # -------- Region detection with tighter gating --------
    def _detect_equation_regions(self, img: np.ndarray, page_num: int) -> List[Dict]:
        regions: List[Dict] = []
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        H, W = gray.shape
        TOP, BOTTOM = int(0.08*H), int(0.92*H)
        MIN_W, MIN_H, MAX_AR = 150, 40, 25.0

        # Detect text blocks to avoid captions and paragraphs
        textish_boxes = []
        if self.layout_model is not None:
            try:
                layout = self.layout_model.detect(img)
                TYPE_MAP = {0: "Text", 1: "Title", 2: "List", 3: "Table", 4: "Figure"}
                for blk in layout:
                    btype = TYPE_MAP.get(getattr(blk, "type", None), None)
                    if blk.score < 0.5 or btype is None:
                        continue
                    x1, y1, x2, y2 = map(int, [blk.block.x_1, blk.block.y_1, blk.block.x_2, blk.block.y_2])
                    if btype in ("Text", "Title", "List"):
                        textish_boxes.append((x1, y1, x2, y2))
            except Exception as e:
                print(f"[WARN] LayoutParser detection failed: {e}")

        thr = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY_INV, 21, 10)
        hproj = np.sum(thr, axis=1)
        cutoff = np.mean(hproj) + 0.5*np.std(hproj)

        # centered-band heuristic for display math
        in_line, start_y = False, 0
        for y, val in enumerate(hproj):
            if val > cutoff and not in_line:
                in_line = True
                start_y = y
            elif val <= cutoff and in_line:
                in_line = False
                y1, y2 = start_y, y
                if (y2 - y1) < 15:
                    continue
                band = thr[y1:y2, :]
                vproj = np.sum(band, axis=0)
                nz = np.nonzero(vproj)[0]
                if len(nz) == 0:
                    continue
                x1, x2 = nz[0], nz[-1]

                page_center = W/2
                center = (x1+x2)/2
                if abs(center - page_center) > W*0.25:
                    continue  # tighter centering
                x1, y1 = max(0, x1-10), max(0, y1-10)
                x2, y2 = min(W, x2+10), min(H, y2+10)
                if y1 < TOP or y2 > BOTTOM:
                    continue
                if (x2-x1) < MIN_W or (y2-y1) < MIN_H:
                    continue
                if (x2-x1)/max(1, (y2-y1)) > MAX_AR:
                    continue
                if self._overlaps_any((x1, y1, x2, y2), textish_boxes, thr_iou=0.2):
                    continue

                # vertical whitespace band check (display math often isolated)
                pad = int(0.02*H)
                above = thr[max(0, y1-pad):y1, x1:x2]
                below = thr[y2:min(H, y2+pad), x1:x2]
                if above.size and below.size:
                    if np.mean(above) > 0.25*255 or np.mean(below) > 0.25*255:
                        continue

                regions.append({"bbox": (x1, y1, x2, y2), "confidence": 0.72, "method": "centered"})

        # connected components + mathiness probe
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (30, 8))
        conn = cv2.morphologyEx(thr, cv2.MORPH_CLOSE, kernel)
        cnts, _ = cv2.findContours(conn, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            x, y, w, h = cv2.boundingRect(c)
            if w <= 50 or h <= 10 or h >= 150:
                continue
            x1, y1, x2, y2 = x, y, x+w, y+h
            if y1 < TOP or y2 > BOTTOM:
                continue
            if w < MIN_W or h < MIN_H:
                continue
            if (w/max(1, h)) > MAX_AR:
                continue
            if self._overlaps_any((x1, y1, x2, y2), textish_boxes, thr_iou=0.2):
                continue
            if self._region_is_mathy(gray[y1:y2, x1:x2]):
                regions.append({"bbox": (x1, y1, x2, y2), "confidence": 0.66, "method": "math_chars"})

        regions = self._merge_overlapping_regions(regions, iou_threshold=0.3)
        return regions

    def _region_is_mathy(self, region_gray: np.ndarray) -> bool:
        if region_gray.size == 0:
            return False
        try:
            _, binary = cv2.threshold(region_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            num_labels, _, stats, cents = cv2.connectedComponentsWithStats(binary)
            if num_labels < 3:
                return False
            heights = [stats[i, cv2.CC_STAT_HEIGHT] for i in range(1, min(num_labels, 12))]
            if len(heights) < 2:
                return False
            h_std, h_mean = np.std(heights), np.mean(heights)
            cond1 = h_mean > 0 and (h_std / h_mean) > 0.35
            ys = [cents[i][1] for i in range(1, min(num_labels, 12))]
            cond2 = len(ys) > 2 and np.std(ys) > h_mean * 0.35
            if cond1 or cond2:
                try:
                    txt = pytesseract.image_to_string(Image.fromarray(region_gray), config="--psm 6 --oem 1").strip()
                    token_hits = len(re.findall(r'(\\[A-Za-z]+|[=\^_{}])', txt))
                    if token_hits >= 2:
                        return True
                except Exception:
                    pass
        except Exception:
            pass
        return False

    def _overlaps_any(self, box, boxes, thr_iou=0.2) -> bool:
        return any(self._iou(box, b) > thr_iou for b in boxes)

    @staticmethod
    def _merge_overlapping_regions(regions: List[Dict], iou_threshold: float = 0.3) -> List[Dict]:
        if not regions:
            return []
        regions = sorted(regions, key=lambda r: r.get("confidence", 0), reverse=True)
        merged: List[Dict] = []
        for r in regions:
            rb = r["bbox"]
            merged_any = False
            for i, m in enumerate(merged):
                mb = m["bbox"]
                if EquationExtractor._iou(rb, mb) > iou_threshold:
                    nx1 = min(rb[0], mb[0]); ny1 = min(rb[1], mb[1])
                    nx2 = max(rb[2], mb[2]); ny2 = max(rb[3], mb[3])
                    merged[i]["bbox"] = (nx1, ny1, nx2, ny2)
                    merged[i]["confidence"] = max(m.get("confidence", 0), r.get("confidence", 0))
                    merged_any = True
                    break
            if not merged_any:
                merged.append(r)
        return merged

    @staticmethod
    def _iou(a, b) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        x1, y1 = max(ax1, bx1), max(ay1, by1)
        x2, y2 = min(ax2, bx2), min(ay2, by2)
        inter = max(0, x2-x1) * max(0, y2-y1)
        if inter <= 0:
            return 0.0
        area_a = (ax2-ax1)*(ay2-ay1)
        area_b = (bx2-bx1)*(by2-by1)
        return inter / (area_a + area_b - inter)

    # -------- Equation number binding (right margin) --------
    def _bind_equation_numbers(self, pdf_path: str, equations: List[Equation]) -> List[Equation]:
        if not equations:
            return equations
        if not HAS_PYMUPDF:
            return equations
        try:
            doc = fitz.open(pdf_path)
            by_page: Dict[int, List[Tuple[Tuple[float,float,float,float], str]]] = {}
            for page_idx, page in enumerate(doc, start=1):
                hits = []
                blocks = page.get_text("dict").get("blocks", [])
                page_w = page.rect.width
                for block in blocks:
                    if block.get("type") != 0:
                        continue
                    for line in block.get("lines", []):
                        for span in line.get("spans", []):
                            txt = (span.get("text", "") or "").strip()
                            if not txt:
                                continue
                            if EQNUM_RE.match(txt):
                                bx = span.get("bbox", None)
                                if bx:
                                    # prefer right margin numbers
                                    x1, y1, x2, y2 = bx
                                    if x1 > 0.65 * page_w:
                                        hits.append((bx, txt))
                by_page[page_idx] = hits

            # attach closest right-margin number to display equations
            for eq in equations:
                if eq.page_num not in by_page:
                    continue
                if eq.equation_type != "display" or not eq.bbox:
                    continue
                # convert normalized bbox to absolute for distance
                page = doc[eq.page_num - 1]
                px, py = page.rect.width, page.rect.height
                ex1, ey1, ex2, ey2 = (eq.bbox[0]*px, eq.bbox[1]*py, eq.bbox[2]*px, eq.bbox[3]*py)
                center_y = 0.5*(ey1+ey2)
                best_num, best_d = None, 1e9
                for (bx1, by1, bx2, by2), txt in by_page.get(eq.page_num, []):
                    dy = abs((by1+by2)/2 - center_y)
                    dx = max(0.0, bx1 - ex2)  # distance to right
                    d = 0.7*dy + 1.0*dx
                    if d < best_d:
                        best_d, best_num = d, txt
                if best_num and best_d < 0.25*px:
                    eq.equation_number = best_num
        except Exception as e:
            print(f"[WARN] Equation-number binding failed: {e}")
        return equations

    def _deduplicate_equations(self, equations: List[Equation]) -> List[Equation]:
        if not equations:
            return []
        uniq: List[Equation] = []
        seen_by_page_key: Dict[int, set[str]] = {}        # page_num -> set of canonical keys
        best_on_page_key: Dict[Tuple[int, str], Equation] = {}

        for eq in equations:
            key = canonical_key(eq.latex)
            if not key:
                continue
            page_keys = seen_by_page_key.setdefault(eq.page_num, set())
            if key in page_keys:
                prev = best_on_page_key.get((eq.page_num, key))
                if prev and prev.bbox and eq.bbox and self._iou(prev.bbox, eq.bbox) > 0.4:
                    if eq.confidence > prev.confidence:
                        try: uniq.remove(prev)
                        except ValueError: pass
                        uniq.append(eq)
                        best_on_page_key[(eq.page_num, key)] = eq
                else:
                    # allow same latex again if it’s a different location on the same page
                    uniq.append(eq)
                continue

            page_keys.add(key)
            best_on_page_key[(eq.page_num, key)] = eq
            uniq.append(eq)
        return uniq

    def _denorm(self, page_num: int, nb: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
        # For IoU we can treat normalized bboxes as-is since both are in [0,1]
        return nb


# ---------- Page scoring (optional auto-selection) ----------
MATHY_RE = re.compile(r'(\\[A-Za-z]+|[=:+\-*/^_{}]|[0-9]\s*[+\-*/]\s*[0-9])')

def score_pages_for_equations(pdf_path: str) -> Dict[int, float]:
    scores = {}
    if not HAS_PYMUPDF:
        return scores
    try:
        doc = fitz.open(pdf_path)
        for i, page in enumerate(doc, start=1):
            s = 0.0
            blocks = page.get_text("dict").get("blocks", [])
            page_w = page.rect.width
            for b in blocks:
                if b.get("type") != 0:
                    continue
                for line in b.get("lines", []):
                    for span in line.get("spans", []):
                        txt = span.get("text", "") or ""
                        if not txt.strip():
                            continue
                        tok = len(MATHY_RE.findall(txt)); s += min(tok, 10)*0.5
                        font = (span.get("font", "") or "").lower()
                        if any(k in font for k in ("cm", "stix", "symbol", "math")):
                            s += 0.5
                        (x1, y1, x2, y2) = span.get("bbox", (0, 0, 0, 0))
                        width = x2 - x1
                        # centered, short-ish lines often are display math remnants
                        if width > 0.4*page_w and abs((x1+x2)/2 - page_w/2) < 0.15*page_w and len(txt) < 120:
                            s += 1.0
                        # right-margin equation numbers
                        if width < 0.15*page_w and x1 > 0.75*page_w and EQNUM_RE.match(txt.strip()):
                            s += 1.0
            scores[i] = s
    finally:
        try:
            doc.close()
        except Exception:
            pass
    return scores

def choose_equation_pages(pdf_path: str, base_text_by_page: Optional[Dict[int, str]] = None,
                          top_k: int = 0, threshold: float = 2.0, include_neighbors: bool = True) -> List[int]:
    anchor_pages = set()
    for p, t in (base_text_by_page or {}).items():
        if not t:
            continue
        tl = t.lower()
        if any(k in tl for k in (" eq.", "eqn", "equation", "see (", "in eq.(")):
            anchor_pages.add(p)
    scores = score_pages_for_equations(pdf_path)
    if not scores:
        return []
    max_s = max(scores.values())
    dyn_thr = max(threshold, 0.6*max_s)
    picked = {p for p, s in scores.items() if s >= dyn_thr}
    if top_k > 0:
        picked |= {p for p, _ in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]}
    else:
        # choose at least top 25% pages
        k_auto = max(3, int(0.25*len(scores)))
        picked |= {p for p, _ in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:k_auto]}
    pages = picked | anchor_pages
    if include_neighbors:
        neigh = set()
        for p in pages:
            neigh |= {p-1, p+1}
        pages |= {q for q in neigh if q in scores}
    return sorted(pages) if pages else list(scores.keys())


# ---------- Lightweight evaluator (optional) ----------
def _cer(a: str, b: str) -> float:
    # character error rate on canonicalized latex
    a = canonical_key(a)
    b = canonical_key(b)
    dp = np.zeros((len(a)+1, len(b)+1), dtype=int)
    for i in range(len(a)+1):
        dp[i, 0] = i
    for j in range(len(b)+1):
        dp[0, j] = j
    for i in range(1, len(a)+1):
        for j in range(1, len(b)+1):
            dp[i, j] = min(
                dp[i-1, j] + 1,
                dp[i, j-1] + 1,
                dp[i-1, j-1] + (0 if a[i-1] == b[j-1] else 1)
            )
    return dp[len(a), len(b)] / max(1, len(b))

def evaluate(pred: List[Equation], gold_path: str) -> Dict[str, float]:
    gold = json.loads(Path(gold_path).read_text(encoding="utf-8"))
    g_by_p: Dict[int, List[dict]] = {}
    for g in gold:
        g_by_p.setdefault(g["page"], []).append(g)

    tp = fp = fn = 0
    cer_acc = miou_acc = cer_n = miou_n = 0

    pred_by_p: Dict[int, List[Equation]] = {}
    for e in pred:
        pred_by_p.setdefault(e.page_num, []).append(e)

    for p, glist in g_by_p.items():
        preds = pred_by_p.get(p, [])
        used_pred_idx: set[int] = set()

        for g in glist:
            gk = canonical_key(g["latex"])
            best_i, best = None, None
            for i, pr in enumerate(preds):
                if i in used_pred_idx:
                    continue
                if canonical_key(pr.latex) == gk:
                    best_i, best = i, pr
                    break
            if best is not None:
                tp += 1
                used_pred_idx.add(best_i)
                cer_acc += _cer(best.latex, g["latex"]); cer_n += 1
                if best.bbox and g.get("bbox"):
                    miou_acc += EquationExtractor._iou(best.bbox, tuple(g["bbox"])); miou_n += 1
            else:
                fn += 1

        fp += max(0, len(preds) - len(used_pred_idx))

    prec = tp / max(1, tp + fp)
    rec  = tp / max(1, tp + fn)
    cer  = cer_acc / max(1, cer_n)
    miou = miou_acc / max(1, miou_n)
    return {"precision": prec, "recall": rec, "cer": cer, "miou": miou}


# ---- NEW: LHS=RHS line detection (module-level, used by class) ----
LHS_RHS_RE = re.compile(r"""
    ^\s*
    ([A-Za-z\\][A-Za-z0-9_\\{}^]*(?:\s*,\s*[A-Za-z\\][A-Za-z0-9_\\{}^]*)*)   # LHS (allow multiple, comma-separated)
    \s*=\s*
    (.+)                                                                     # RHS must look mathy
    $
""", re.VERBOSE)

def _is_lhs_rhs_equation_line(s: str) -> bool:
    m = LHS_RHS_RE.match(s)
    if not m:
        return False
    rhs = m.group(2)
    return bool(re.search(r"[0-9()/_^+*\-\\=]|\\times|\\frac|\\sqrt", rhs)) and not _should_reject_junk(s)


# ---------- CLI ----------
def parse_pages(spec: Optional[str]) -> Optional[List[int]]:
    if not spec:
        return None
    parts = [s.strip() for s in spec.split(",")]
    pages: List[int] = []
    for part in parts:
        if "-" in part:
            a, b = part.split("-", 1)
            pages.extend(list(range(int(a), int(b)+1)))
        else:
            pages.append(int(part))
    return sorted(set(pages))

def main():
    p = argparse.ArgumentParser(description="Upgraded equation extractor with ensemble OCR and span-window inline detection")
    p.add_argument("pdf_path", type=str, help="Path to PDF")
    p.add_argument("--dpi", type=int, default=450)
    p.add_argument("--confidence", type=float, default=0.55)
    p.add_argument("--pages", type=str, default=None, help="comma list or ranges: e.g. 2,5-7")
    p.add_argument("--auto-pages", action="store_true", help="auto-select mathy pages (top quartile + neighbors)")
    p.add_argument("--no-pix2tex", action="store_true")
    p.add_argument("--use-yolo", action="store_true")
    p.add_argument("--yolo-model", type=str, default=None)
    p.add_argument("--json-out", type=str, default=None)
    p.add_argument("--eval", type=str, default=None, help="path to gold JSON for quick evaluation")
    args = p.parse_args()

    pages = parse_pages(args.pages)
    extractor = EquationExtractor(
        use_yolo=args.use_yolo,
        use_pix2tex=not args.no_pix2tex,
        yolo_model_path=args.yolo_model,
        max_workers=4,
    )

    if args.auto-pages and not pages:
        # light page text to help anchors (optional)
        page_texts = {}
        try:
            doc = fitz.open(args.pdf_path)
            for i, page in enumerate(doc, start=1):
                page_texts[i] = page.get_text() or ""
        except Exception:
            page_texts = {}
        finally:
            try:
                doc.close()
            except Exception:
                pass
        pages = choose_equation_pages(args.pdf_path, page_texts, top_k=0, threshold=2.0, include_neighbors=True)

    equations = extractor.extract_from_pdf(
        args.pdf_path,
        dpi=args.dpi,
        confidence_threshold=args.confidence,
        pages=pages
    )

    print(f"\nFound {len(equations)} equations:")
    for eq in equations:
        print(f"\nPage {eq.page_num} ({eq.equation_type}, conf={eq.confidence:.2f}):")
        print(f"  LaTeX: {eq.latex}")
        if eq.equation_number:
            print(f"  Number: {eq.equation_number}")
        if eq.bbox:
            print(f"  BBox (norm): {tuple(round(v,4) for v in eq.bbox)}")
        if eq.context:
            c = (eq.context[:120]+'...') if len(eq.context) > 120 else eq.context
            print(f"  Context: ...{c}")

    if args.json_out:
        payload = [asdict(e) for e in equations]
        Path(args.json_out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\n[INFO] Wrote JSON to {args.json_out}")

    if args.eval:
        metrics = evaluate(equations, args.eval)
        print("\n[EVAL]", json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
