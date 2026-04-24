#!/usr/bin/env python3

"""
DeepSeek R1 Vision Model integration for advanced figure/diagram analysis.
Provides detailed descriptions of figures, charts, diagrams, and equations.
"""
import os
import tempfile
CUSTOM_TMP = os.path.expanduser("~/tmp")
os.makedirs(CUSTOM_TMP, exist_ok=True)
os.environ['TMPDIR'] = CUSTOM_TMP
os.environ['TEMP'] = CUSTOM_TMP
os.environ['TMP'] = CUSTOM_TMP
tempfile.tempdir = CUSTOM_TMP
import base64
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, asdict
import json

try:
    from openai import OpenAI
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False
    print("[WARN] openai package not installed. Install: pip install openai")

try:
    from pdf2image import convert_from_path
    from PIL import Image
    import io
    HAS_IMAGING = True
except ImportError:
    HAS_IMAGING = False
    print("[WARN] pdf2image or PIL not installed")


@dataclass
class VisionAnalysis:
    """Result from vision model analysis."""
    figure_id: str
    page_num: int
    description: str
    technical_details: Optional[str] = None
    extracted_text: Optional[str] = None  # OCR from figure
    key_elements: Optional[List[str]] = None  # identified components
    confidence: float = 0.0
    reasoning_trace: Optional[str] = None  # DeepSeek R1's reasoning
    example_image_filename: Optional[str] = None  # Filename of saved example image
    example_image_path: Optional[str] = None  # Full path of saved example image


class DeepSeekVisionAnalyzer:
    """
    Wrapper for DeepSeek R1 Vision model to analyze figures, charts, and diagrams.
    
    Supports both API and local deployment (llama.cpp server or vLLM).
    """
    
    def __init__(
        self, 
        mode: str = "local",
        model_path: Optional[str] = None,
        llama_server_url: str = "http://localhost:8080",
        api_key: Optional[str] = None,
        base_url: str = "https://api...com",
        model: str = "deepseek-reasoner",
        max_tokens: int = 300,
        temperature: float = 0.1
    ):
        """
        Initialize DeepSeek Vision analyzer.
        
        Args:
            mode: "local" for llama.cpp/vLLM server, "api" for DeepSeek cloud API
            model_path: Path to local GGUF model file (for local mode)
            llama_server_url: URL of llama.cpp server (default: http://localhost:8080)
            api_key: DeepSeek API key (for API mode)
            base_url: API endpoint (for API mode)
            model: Model name
            max_tokens: Maximum response tokens
            temperature: Sampling temperature (lower = more focused)
        """
        if not HAS_IMAGING:
            raise ImportError("pdf2image and PIL required. Install: pip install pdf2image pillow")
        
        self.mode = mode
        self.max_tokens = max_tokens
        self.temperature = temperature
        
        if mode == "local":
            # Local llama.cpp server or vLLM
            self.llama_server_url = llama_server_url
            self.model_path = model_path or os.getenv("VISION_MODEL_PATH")
            
            if not HAS_OPENAI:
                print("[WARN] openai package not installed. Using requests for local API.")
                self.client = None
            else:
                # Use OpenAI client with local endpoint
                self.client = OpenAI(
                    api_key="dummy",  # Not needed for local
                    base_url=llama_server_url.rstrip('/') + '/v1'
                )
                print("[INFO] Using OpenAI-compatible API with repeat_penalty via extra_body")
            
            self.model = model or "local-vision-model"
            print(f"Initialized Local Vision Analyzer: {self.llama_server_url}")
            print(f"Model path: {self.model_path or 'using server model'}")
            
        elif mode == "api":
            if not HAS_OPENAI:
                raise ImportError("openai package required for API mode. Install: pip install openai")
            
            self.api_key = api_key or os.getenv("DEEPSEEK_API_KEY")
            if not self.api_key:
                raise ValueError("DeepSeek API key required. Set DEEPSEEK_API_KEY env var or pass api_key")
            
            self.client = OpenAI(
                api_key=self.api_key,
                base_url=base_url
            )
            self.model = model
            print(f"Initialized DeepSeek API Vision Analyzer: {model} @ {base_url}")
        else:
            raise ValueError(f"Invalid mode: {mode}. Use 'local' or 'api'")
    
    def encode_image(self, image_path: str) -> str:
        """Encode image to base64 for API."""
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode('utf-8')
    
    def extract_page_as_image(
        self, 
        pdf_path: str, 
        page_num: int,
        dpi: int = 300
    ) -> Optional[str]:
        """
        Extract a specific page from PDF as image.
        
        Args:
            pdf_path: Path to PDF file
            page_num: Page number (1-indexed, as pdf2image expects)
            dpi: Resolution for rendering
        
        Returns:
            Path to temporary image file
        """
        # Validate page number (pdf2image uses 1-indexed)
        if page_num < 1:
            print(f"[WARN] Invalid page_num {page_num}, expected >= 1 (1-indexed). Adjusting to 1.")
            page_num = 1
        
        images = convert_from_path(
            pdf_path, 
            dpi=dpi,
            first_page=page_num,
            last_page=page_num
        )
        
        if not images:
            print(f"[WARN] Could not extract page {page_num} from {pdf_path} at {dpi} DPI")
            return None
        
        # Save to temp file
        temp_path = f"{CUSTOM_TMP}/page_{page_num}_{os.getpid()}.png"
        images[0].save(temp_path, "PNG")
        return temp_path
    
    def crop_figure_region(
        self,
        image_path: str,
        bbox: Tuple[float, float, float, float],
        output_path: Optional[str] = None,
        figure_id: Optional[str] = None
    ) -> str:
        """
        Crop a specific region from an image using normalized coordinates.
        
        Args:
            image_path: Path to full page image
            bbox: (x1, y1, x2, y2) in normalized 0-1 coordinates
            output_path: Optional output path
            figure_id: Optional figure identifier for generating output filename
            
        Returns:
            Path to cropped image
        """
        img = Image.open(image_path)
        width, height = img.size
        
        # Validate bbox is normalized (0-1 range)
        if any(coord < 0 or coord > 1 for coord in bbox):
            print(f"[WARN] Bbox coordinates may not be normalized: {bbox}")
            print(f"[WARN] Expected values in 0-1 range, got: {bbox}")
        
        # Convert normalized coords to pixels
        x1 = int(bbox[0] * width)
        y1 = int(bbox[1] * height)
        x2 = int(bbox[2] * width)
        y2 = int(bbox[3] * height)
        
        # Validate crop coordinates
        if x1 >= x2 or y1 >= y2:
            print(f"[ERROR] Invalid crop coordinates: x1={x1}, y1={y1}, x2={x2}, y2={y2}")
            print(f"[ERROR] Image size: {width}x{height}, bbox: {bbox}")
            raise ValueError(f"Invalid crop coordinates: ({x1}, {y1}, {x2}, {y2})")
        
        # Ensure coordinates are within image bounds
        x1 = max(0, min(x1, width - 1))
        y1 = max(0, min(y1, height - 1))
        x2 = max(x1 + 1, min(x2, width))
        y2 = max(y1 + 1, min(y2, height))
        
        crop_width = x2 - x1
        crop_height = y2 - y1
        
        # Warn if crop is very small (might indicate wrong bbox or low DPI)
        if crop_width < 50 or crop_height < 50:
            print(f"[WARN] Cropped image is very small: {crop_width}x{crop_height} pixels")
            print(f"[WARN] This might indicate low DPI or incorrect bbox coordinates")
        
        cropped = img.crop((x1, y1, x2, y2))
        
        if output_path is None:
            # Use figure_id if provided, otherwise use a generic identifier
            if figure_id:
                output_path = f"{CUSTOM_TMP}/crop_{figure_id}_{os.getpid()}.png"
            else:
                import time
                output_path = f"{CUSTOM_TMP}/crop_{int(time.time() * 1000)}_{os.getpid()}.png"
        
        cropped.save(output_path, "PNG")
        return output_path
    
    def analyze_figure(
        self,
        image_path: str,
        figure_id: str,
        page_num: int,
        context: Optional[str] = None,
        prompt_type: str = "detailed"
    ) -> VisionAnalysis:
        """
        Analyze a figure/diagram using vision model (local or API).
        
        Args:
            image_path: Path to image file
            figure_id: Unique identifier for the figure
            page_num: Page number in document
            context: Optional surrounding text context
            prompt_type: "detailed", "technical", or "ocr"
            
        Returns:
            VisionAnalysis with description and extracted information
        """
        if self.mode == "local":
            return self._analyze_figure_local(image_path, figure_id, page_num, context, prompt_type)
        else:
            return self._analyze_figure_api(image_path, figure_id, page_num, context, prompt_type)
    
    def _analyze_figure_local(
        self,
        image_path: str,
        figure_id: str,
        page_num: int,
        context: Optional[str] = None,
        prompt_type: str = "detailed"
    ) -> VisionAnalysis:
        """Analyze figure using local llama.cpp server."""
        import requests
        
        # Encode image
        image_base64 = self.encode_image(image_path)
        
        # Build prompt based on type - optimized for Qwen2-VL's advanced capabilities
        prompts = {
            "detailed": """Analyze this technical figure comprehensively. Provide a detailed, accurate description focusing on:

1. **Figure Type**: What kind of diagram, chart, graph, or illustration is this? (e.g., block diagram, flowchart, schematic, plot, etc.)

2. **Main Components**: List and describe the key elements, components, or objects visible in the figure.

3. **Text Content**: Transcribe all visible text, labels, captions, axis labels, legends, and annotations exactly as they appear.

4. **Relationships**: Explain how the components are connected or related to each other.

5. **Technical Details**: Note any technical specifications, measurements, scales, units, or engineering details.

6. **Purpose**: What does this figure demonstrate or illustrate in the context of aerospace engineering?

Be precise, factual, and comprehensive. Only describe what you actually see in the image.""",
            
            "technical": """This is a technical engineering figure. Provide a precise, technical description:

- **Diagram Type**: Specify the exact type of technical diagram (schematic, block diagram, flowchart, wiring diagram, etc.)

- **Components & Parts**: List all identifiable components, parts, subsystems, or elements with their labels.

- **Connections & Flow**: Describe how components are connected, signal flow, data flow, or relationships.

- **Text & Labels**: Transcribe all text, numbers, symbols, and annotations exactly.

- **Technical Specifications**: Note any measurements, tolerances, standards, or engineering details.

- **System Context**: What engineering system or process does this represent?

Focus on accuracy and technical precision. Base your description only on visible content.""",
            
            "ocr": """Extract all text content from this technical figure. Transcribe exactly:

- All written text, labels, and captions
- Numbers, symbols, mathematical expressions, and equations
- Axis labels, legends, and scale information
- Component names and identifiers
- Any annotations, notes, or markings

List them clearly and completely, preserving exact formatting and notation."""
        }
        
        prompt = prompts.get(prompt_type, prompts["detailed"])
        
        if context:
            prompt = f"Context from document: {context}\n\n{prompt}"
        
        try:
            # Call local llama.cpp server
            if self.client:
                # Use OpenAI-compatible interface
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/png;base64,{image_base64}"
                                    }
                                }
                            ]
                        }
                    ],
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                    stop=["\n\n\n", "```\n```", "A. B. Scott", "A. P. Scott"],
                    extra_body={
                        "repeat_penalty": 1.5,
                        "repeat_last_n": 128
                    }
                )
                content = response.choices[0].message.content
            else:
                # Direct HTTP request
                import requests
                response = requests.post(
                    f"{self.llama_server_url}/completion",
                    json={
                        "prompt": prompt,
                        "image_data": [{"data": image_base64, "id": 0}],
                        "n_predict": self.max_tokens,
                        "temperature": self.temperature,
                        "cache_prompt": True,
                        "stop": ["\n\n\n", "```\n```", "A. B. Scott", "A. P. Scott", "\nA. B.", "\nA. P."],
                        "repeat_penalty": 1.5,
                        "repeat_last_n": 128
                    },
                    timeout=300
                )
                response.raise_for_status()
                content = response.json().get("content", "")
            
            # For LLaVA, just use the content directly (no reasoning traces)
            description = content.strip()
            reasoning_trace = None
            
            return VisionAnalysis(
                figure_id=figure_id,
                page_num=page_num,
                description=description,
                confidence=1.0,
                reasoning_trace=reasoning_trace
            )
            
        except Exception as e:
            print(f"[ERROR] Local vision analysis failed for {figure_id}: {e}")
            return VisionAnalysis(
                figure_id=figure_id,
                page_num=page_num,
                description=f"[Local analysis failed: {str(e)}]",
                confidence=0.0
            )
    
    def _analyze_figure_api(
        self,
        image_path: str,
        figure_id: str,
        page_num: int,
        context: Optional[str] = None,
        prompt_type: str = "detailed"
    ) -> VisionAnalysis:
        """Analyze figure using DeepSeek cloud API."""
        # Encode image
        image_base64 = self.encode_image(image_path)
        
        # Build prompt based on type
        prompts = {
            "detailed": """Analyze this scientific/technical figure in detail. Provide:
1. A comprehensive description of what the figure shows
2. Technical details (axes labels, data trends, key values if visible)
3. Any text, labels, or annotations visible in the figure
4. Key technical elements or components

Be precise and technical. Focus on information that would be useful for research and analysis.""",
            
            "technical": """You are analyzing a technical diagram or chart. Extract:
1. Type of visualization (graph, diagram, flowchart, etc.)
2. All visible text, labels, and numerical values
3. Axes labels and units (if applicable)
4. Main findings or trends shown
5. Technical terminology used

Be thorough and precise.""",
            
            "ocr": """Extract ALL visible text from this image. Include:
- Labels and annotations
- Axis labels and units
- Legend text
- Numerical values
- Equations or formulas
- Caption text

Preserve the layout and structure where possible."""
        }
        
        prompt = prompts.get(prompt_type, prompts["detailed"])
        
        if context:
            prompt = f"Context from document: {context}\n\n{prompt}"
        
        try:
            # Call DeepSeek API
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{image_base64}"
                                }
                            }
                        ]
                    }
                ],
                max_tokens=self.max_tokens,
                temperature=self.temperature
            )
            
            # Extract response
            message = response.choices[0].message
            content = message.content
            
            # For R1 model, extract reasoning trace if available
            reasoning_trace = None
            if hasattr(message, 'reasoning_content') and message.reasoning_content:
                reasoning_trace = message.reasoning_content
            
            # Parse response (you can make this more structured)
            return VisionAnalysis(
                figure_id=figure_id,
                page_num=page_num,
                description=content,
                confidence=1.0,  # API doesn't return confidence
                reasoning_trace=reasoning_trace
            )
            
        except Exception as e:
            print(f"[ERROR] Vision analysis failed for {figure_id}: {e}")
            return VisionAnalysis(
                figure_id=figure_id,
                page_num=page_num,
                description=f"[Analysis failed: {str(e)}]",
                confidence=0.0
            )
    
    def analyze_pdf_figures(
        self,
        pdf_path: str,
        figures: List[Dict[str, Any]],
        max_figures: Optional[int] = None,
        dpi: int = 300,
        save_examples: bool = True,
        examples_dir: Optional[str] = None
    ) -> List[VisionAnalysis]:
        """
        Analyze multiple figures from a PDF.
        
        Args:
            pdf_path: Path to PDF file
            figures: List of figure metadata with bbox and page_num
            max_figures: Limit number of figures to analyze (for cost control)
            dpi: Resolution for page rendering
            
        Returns:
            List of VisionAnalysis results
        """
        results = []
        
        # Sort by page for efficiency (handle None page_num from GROBID)
        figures_sorted = sorted(figures, key=lambda f: f.get('page_num') or 0)
        
        if max_figures:
            figures_sorted = figures_sorted[:max_figures]
        
        print(f"Analyzing {len(figures_sorted)} figures from {pdf_path}...")
        
        current_page = None
        current_page_image = None
        saved_example_path = None  # Track first saved example
        temp_files_to_cleanup = []  # Track all temp files for cleanup
        
        # Set up examples directory
        if save_examples:
            if examples_dir is None:
                # Use project root directory instead of cwd (which may change)
                # Try to find project root (look for preprocess/ parent)
                script_dir = os.path.dirname(os.path.abspath(__file__))
                if os.path.basename(script_dir) == "preprocess":
                    project_root = os.path.dirname(script_dir)
                else:
                    # Fallback to current working directory
                    project_root = os.getcwd()
                examples_dir = os.path.join(project_root, "vision_analysis_examples")
            os.makedirs(examples_dir, exist_ok=True)
        
        disk_full_error = False  # Flag to stop processing on disk full errors
        
        try:
            for i, fig in enumerate(figures_sorted, 1):
                # Stop if disk full error encountered
                if disk_full_error:
                    print(f"    [SKIP] Stopping vision analysis due to previous disk full error")
                    break
                
                page_num = fig.get('page_num', 1)
                bbox = fig.get('bbox')
                figure_id = fig.get('figure_id', f"fig_{page_num}_{i}")
                
                # Validate page number is 1-indexed (as expected by pdf2image)
                if page_num is None or page_num < 1:
                    print(f"    [SKIP] Invalid page_num {page_num} for {figure_id} (expected >= 1, 1-indexed)")
                    continue
                
                print(f"  [{i}/{len(figures_sorted)}] Analyzing {figure_id} on page {page_num} (1-indexed)...")
                
                figure_image = None
                try:
                    # Extract page if needed
                    if current_page != page_num:
                        if current_page_image and os.path.exists(current_page_image):
                            try:
                                os.remove(current_page_image)
                                if current_page_image in temp_files_to_cleanup:
                                    temp_files_to_cleanup.remove(current_page_image)
                            except Exception as e:
                                print(f"    [WARN] Failed to remove temp page image: {e}")
                        
                        current_page_image = self.extract_page_as_image(pdf_path, page_num, dpi)
                        if current_page_image:
                            temp_files_to_cleanup.append(current_page_image)
                        current_page = page_num
                    
                    if not current_page_image:
                        print(f"    [SKIP] Could not extract page {page_num}")
                        continue
                    
                    # Validate bbox before cropping
                    if bbox:
                        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                            print(f"    [SKIP] Invalid bbox format for {figure_id}: {bbox}")
                            continue
                        # Ensure bbox is tuple of floats
                        bbox = tuple(float(v) for v in bbox)
                        figure_image = self.crop_figure_region(current_page_image, bbox, figure_id=figure_id)
                        if figure_image and figure_image != current_page_image:
                            temp_files_to_cleanup.append(figure_image)
                    else:
                        print(f"    [WARN] No bbox for {figure_id}, using full page")
                        figure_image = current_page_image
                    
                    # Analyze
                    analysis = self.analyze_figure(
                        figure_image,
                        figure_id,
                        page_num,
                        context=fig.get('caption'),
                        prompt_type="technical"
                    )
                    
                    # Save first example image per PDF (disabled by default now)
                    if save_examples and saved_example_path is None and os.path.exists(figure_image):
                        # Generate filename from PDF name and figure ID
                        pdf_basename = os.path.splitext(os.path.basename(pdf_path))[0]
                        # Sanitize filename
                        safe_pdf_name = "".join(c for c in pdf_basename if c.isalnum() or c in ('-', '_'))[:50]
                        safe_fig_id = "".join(c for c in figure_id if c.isalnum() or c in ('-', '_'))[:30]
                        example_filename = f"{safe_pdf_name}_{safe_fig_id}.png"
                        saved_example_path = os.path.join(examples_dir, example_filename)
                        
                        # Copy the cropped figure image
                        try:
                            import shutil
                            shutil.copy2(figure_image, saved_example_path)
                            print(f"    [EXAMPLE] Saved example image: {saved_example_path}")
                            # Store path in analysis for JSON mapping
                            analysis.example_image_path = saved_example_path
                            analysis.example_image_filename = example_filename
                        except Exception as e:
                            print(f"    [WARN] Failed to save example image: {e}")
                    
                    results.append(analysis)
                    
                except Exception as e:
                    error_str = str(e)
                    print(f"    [ERROR] Failed to analyze {figure_id}: {error_str}")
                    
                    # Check if it's a disk space error
                    if "No space left" in error_str or "ENOSPC" in error_str:
                        disk_full_error = True
                        print(f"    [ERROR] Disk full error detected. Stopping vision analysis.")
                        break
                    continue
                
                finally:
                    # Cleanup cropped image immediately after use (if different from page image)
                    if figure_image and figure_image != current_page_image:
                        try:
                            if os.path.exists(figure_image):
                                os.remove(figure_image)
                                if figure_image in temp_files_to_cleanup:
                                    temp_files_to_cleanup.remove(figure_image)
                        except Exception as e:
                            print(f"    [WARN] Failed to remove temp crop image: {e}")
        
        finally:
            # Cleanup all remaining temp files
            for temp_file in temp_files_to_cleanup:
                try:
                    if os.path.exists(temp_file):
                        os.remove(temp_file)
                except Exception as e:
                    print(f"    [WARN] Failed to cleanup temp file {temp_file}: {e}")
            
            # Also cleanup final page image if still exists
            if current_page_image and os.path.exists(current_page_image):
                try:
                    os.remove(current_page_image)
                except Exception as e:
                    print(f"    [WARN] Failed to cleanup final page image: {e}")
        
        print(f"Completed vision analysis: {len(results)} figures processed")
        return results
    
    def batch_analyze_with_cost_limit(
        self,
        pdf_path: str,
        figures: List[Dict[str, Any]],
        max_cost_usd: float = 1.0,
        cost_per_image: float = 0.01  # Adjust based on DeepSeek pricing
    ) -> List[VisionAnalysis]:
        """
        Analyze figures with a cost budget limit.
        
        Args:
            pdf_path: Path to PDF
            figures: List of figures to analyze
            max_cost_usd: Maximum cost budget in USD
            cost_per_image: Estimated cost per image analysis
            
        Returns:
            List of analyses within budget
        """
        max_figures = int(max_cost_usd / cost_per_image)
        print(f"Cost limit: ${max_cost_usd:.2f} → analyzing up to {max_figures} figures")
        
        return self.analyze_pdf_figures(pdf_path, figures, max_figures=max_figures)


def main():
    """Example usage."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Analyze PDF figures with DeepSeek R1 Vision")
    parser.add_argument("--pdf", required=True, help="Path to PDF file")
    parser.add_argument("--figures_json", help="JSON file with figure metadata")
    parser.add_argument("--output", required=True, help="Output JSON file")
    parser.add_argument("--max_figures", type=int, help="Max figures to analyze")
    parser.add_argument("--max_cost", type=float, default=1.0, help="Max cost in USD")
    parser.add_argument("--mode", default="local", choices=["local", "api"], 
                        help="Use local llama.cpp server or DeepSeek API")
    parser.add_argument("--llama_server", default="http://localhost:8080", 
                        help="Local llama.cpp server URL")
    parser.add_argument("--model_path", help="Path to local GGUF model")
    parser.add_argument("--api_key", help="DeepSeek API key (for API mode)")
    parser.add_argument("--base_url", default="https://api.deepseek.com", help="API base URL (for API mode)")
    
    args = parser.parse_args()
    
    # Initialize analyzer
    if args.mode == "local":
        analyzer = DeepSeekVisionAnalyzer(
            mode="local",
            llama_server_url=args.llama_server,
            model_path=args.model_path
        )
    else:
        analyzer = DeepSeekVisionAnalyzer(
            mode="api",
            api_key=args.api_key,
            base_url=args.base_url
        )
    
    # Load figures metadata if provided
    if args.figures_json:
        with open(args.figures_json, 'r') as f:
            figures = json.load(f)
    else:
        # Dummy: analyze full pages
        figures = [{"page_num": 1, "figure_id": "page_1"}]
    
    # Analyze
    if args.max_figures:
        results = analyzer.analyze_pdf_figures(args.pdf, figures, max_figures=args.max_figures)
    else:
        results = analyzer.batch_analyze_with_cost_limit(args.pdf, figures, max_cost_usd=args.max_cost)
    
    # Save results
    output_data = [asdict(r) for r in results]
    with open(args.output, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    print(f"\nSaved {len(results)} vision analyses to {args.output}")


if __name__ == "__main__":
    main()
