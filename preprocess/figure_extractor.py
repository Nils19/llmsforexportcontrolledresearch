#!/usr/bin/env python3
"""
Figure extraction using DocLayout-YOLO for document layout analysis.
Specifically trained for detecting figures, charts, tables in documents.
Complements GROBID's text-based figure identification.
"""
import tempfile
import os
CUSTOM_TMP = os.path.expanduser("~/tmp")
os.makedirs(CUSTOM_TMP, exist_ok=True)
os.environ['TMPDIR'] = CUSTOM_TMP
os.environ['TEMP'] = CUSTOM_TMP
os.environ['TMP'] = CUSTOM_TMP
tempfile.tempdir = CUSTOM_TMP
os.makedirs(CUSTOM_TMP, exist_ok=True)
import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, asdict
from pdf2image import convert_from_path

try:
    from doclayout_yolo import YOLOv10
    from huggingface_hub import hf_hub_download
    HAS_DOCLAYOUT = True
except ImportError:
    HAS_DOCLAYOUT = False
    print("[WARN] doclayout-yolo not installed. Install with: pip install doclayout-yolo huggingface-hub")


@dataclass
class DetectedFigure:
    figure_id: str
    page_num: int
    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2 in page coordinates
    confidence: float
    figure_type: str  # "chart", "diagram", "photo", etc.


class FigureExtractor:
    def __init__(self, model_size: str = "docstructbench", custom_weights: str = None):
        """
        Initialize DocLayout-YOLO figure detector.
        
        Args:
            model_size: 'docstructbench' (default, fine-tuned on DocStructBench),
                       'docsynth300k' (pre-trained on DocSynth300K)
                       or path to custom weights
            custom_weights: Path to custom YOLO weights (overrides model_size)
        """
        if not HAS_DOCLAYOUT:
            self.model = None
            return
        
        if custom_weights:
            # Use custom weights
            self.model = YOLOv10(custom_weights)
            print(f"Loaded custom DocLayout-YOLO model: {custom_weights}")
        else:
            # Use pre-trained DocLayout-YOLO model from HuggingFace
            try:
                if model_size == "docstructbench":
                    # Fine-tuned model for document structure (best for charts/figures)
                    print("Loading DocLayout-YOLO-DocStructBench from HuggingFace...")
                    model_path = hf_hub_download(
                        repo_id="juliozhao/DocLayout-YOLO-DocStructBench",
                        filename="doclayout_yolo_docstructbench_imgsz1024.pt"
                    )
                    self.model = YOLOv10(model_path)
                elif model_size == "docsynth300k":
                    # Pre-trained model
                    print("Loading DocLayout-YOLO-DocSynth300K from HuggingFace...")
                    model_path = hf_hub_download(
                        repo_id="juliozhao/DocLayout-YOLO-DocSynth300K-pretrain",
                        filename="doclayout_yolo_docsynth300k.pt"
                    )
                    self.model = YOLOv10(model_path)
                else:
                    # Assume it's a local path
                    self.model = YOLOv10(model_size)
                print(f"Loaded DocLayout-YOLO for document layout detection")
            except Exception as e:
                print(f"[ERROR] Failed to load model: {e}")
                self.model = None
    
    def extract_figures_with_cv(
        self, 
        pdf_path: str, 
        dpi: int = 300,
        confidence_threshold: float = 0.3,
        images: Optional[List] = None
    ) -> List[DetectedFigure]:
        """
        Extract figures from PDF using computer vision.
        
        Args:
            pdf_path: Path to PDF file
            dpi: Resolution for PDF rendering
            confidence_threshold: Minimum confidence for detections
            images: Optional pre-converted images (to avoid redundant conversion)
            
        Returns:
            List of detected figures with bounding boxes
        """
        if self.model is None:
            return []
        
        figures = []
        
        # Use provided images or convert PDF pages to images
        if images is None:
            print(f"Converting PDF to images at {dpi} DPI...")
            images = convert_from_path(pdf_path, dpi=dpi, output_folder=TEMP_DIR)
        else:
            print(f"Using provided images for figure detection at {dpi} DPI...")
        
        for page_num, img in enumerate(images, start=1):
            # Convert PIL to OpenCV format
            img_cv = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
            
            # Run DocLayout-YOLO detection
            # imgsz=1024 is optimal for document layout detection
            results = self.model.predict(
                img_cv,
                imgsz=1024,
                conf=confidence_threshold,
                device="cuda:0" if cv2.cuda.getCudaEnabledDeviceCount() > 0 else "cpu",
                verbose=False
            )
            
            for result in results:
                boxes = result.boxes
                for i, box in enumerate(boxes):
                    confidence = float(box.conf[0])
                    
                    # Get bounding box coordinates
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    
                    # Normalize to page coordinates (0-1 range)
                    height, width = img_cv.shape[:2]
                    bbox_normalized = (
                        x1 / width,
                        y1 / height,
                        x2 / width,
                        y2 / height
                    )
                    
                    # Get class name
                    class_id = int(box.cls[0])
                    class_name = self.model.names[class_id]
                    
                    # Filter for figure-like objects (charts, diagrams, images)
                    # DocLayout-YOLO classes: Text, Title, Figure, Table, Caption, etc.
                    if self._is_figure_class(class_name):
                        figures.append(DetectedFigure(
                            figure_id=f"doclayout_fig_p{page_num}_{i}",
                            page_num=page_num,
                            bbox=bbox_normalized,
                            confidence=confidence,
                            figure_type=class_name
                        ))
            
            print(f"Page {page_num}: Found {len([f for f in figures if f.page_num == page_num])} figures")
        
        return figures
    
    def _is_figure_class(self, class_name: str) -> bool:
        """Determine if detected object is a figure/chart/diagram."""
        # DocLayout-YOLO trained classes for document layout
        # Common classes: Text, Title, Figure, Table, Caption, Formula, etc.
        figure_classes = {
            'figure', 'chart', 'diagram', 'image', 'graph', 
            'picture', 'illustration', 'plot', 'photo'
        }
        return class_name.lower() in figure_classes


def merge_grobid_and_yolo_figures(
    grobid_figures: List[Dict],
    yolo_figures: List[Dict],  # These are actually DetectedFigure objects!
    iou_threshold: float = 0.3
) -> List[Dict]:
    """
    Merge GROBID and DocLayout-YOLO figures.
    - Match by IoU on same page
    - Keep GROBID caption + DocLayout-YOLO bbox if matched
    - Add unmatched figures from both sources
    """
    from dataclasses import asdict
    
    # ✅ Convert DetectedFigure objects to dicts first
    yolo_dicts = [asdict(yfig) if not isinstance(yfig, dict) else yfig for yfig in yolo_figures]
    
    merged = []
    matched_yolo_indices = set()
    
    # For each GROBID figure, try to find matching YOLOv8 detection
    for gfig in grobid_figures:
        g_page = gfig.get('page_num')
        g_bbox = gfig.get('bbox')
        
        best_match = None
        best_iou = 0.0
        best_idx = -1
        
        # Find YOLOv8 figures on same page
        for i, yfig in enumerate(yolo_dicts):  # ✅ Use yolo_dicts instead
            if yfig.get('page_num') == g_page and i not in matched_yolo_indices:
                y_bbox = yfig.get('bbox')
                if g_bbox and y_bbox:
                    iou = _calculate_bbox_iou(g_bbox, y_bbox)
                    if iou > best_iou:
                        best_iou = iou
                        best_match = yfig
                        best_idx = i
        
        # If good match found, merge them
        if best_match and best_iou >= iou_threshold:
            matched_yolo_indices.add(best_idx)
            merged.append({
                'figure_id': gfig.get('figure_id'),
                'caption': gfig.get('caption'),
                'bbox': [float(x) for x in best_match.get('bbox')],  # Use DocLayout-YOLO bbox (more accurate)
                'page_num': int(g_page),
                'vision_confidence': float(best_match.get('confidence', 0.0)),
                'figure_type': best_match.get('figure_type'),
                'source': 'merged'
            })
        else:
            # Keep GROBID figure even without visual detection
            merged.append({
                'figure_id': gfig.get('figure_id'),
                'caption': gfig.get('caption'),
                'bbox': [float(x) for x in g_bbox] if g_bbox else None,
                'page_num': int(g_page) if g_page else None,
                'vision_confidence': None,
                'figure_type': None,
                'source': 'grobid_only'
            })
    
    # Add DocLayout-YOLO-only figures (those not matched to GROBID)
    grobid_page_nums = {f.get('page_num') for f in grobid_figures}
    for i, yfig in enumerate(yolo_dicts):  # ✅ Use yolo_dicts instead
        if i not in matched_yolo_indices:
            # Simple heuristic: if page has no GROBID figures, add all DocLayout-YOLO detections
            if yfig.get('page_num') not in grobid_page_nums:
                merged.append({
                    'figure_id': yfig.get('figure_id'),
                    'caption': None,  # No caption from vision-only detection
                    'bbox': [float(x) for x in yfig.get('bbox')],
                    'page_num': int(yfig.get('page_num')),
                    'vision_confidence': float(yfig.get('confidence', 0.0)),
                    'figure_type': yfig.get('figure_type'),
                    'source': 'doclayout_only'
                })
    
    return merged

def _calculate_bbox_iou(box1: Tuple[float, float, float, float], 
                        box2: Tuple[float, float, float, float]) -> float:
    """Calculate Intersection over Union (IoU) between two bounding boxes."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0


def _find_best_bbox_match(
    grobid_bbox: Tuple[float, float, float, float],
    yolo_figures: List[DetectedFigure]
) -> DetectedFigure:
    """Find DocLayout-YOLO detection with highest IoU overlap with GROBID bbox."""
    best_iou = 0
    best_match = None
    
    for yfig in yolo_figures:
        iou = _calculate_bbox_iou(grobid_bbox, yfig.bbox)
        if iou > best_iou:
            best_iou = iou
            best_match = yfig
    
    return best_match if best_iou > 0.3 else None