#!/usr/bin/env python3
"""
Table extraction using Camelot for better accuracy than GROBID.
"""
from dataclasses import dataclass
from typing import List, Dict, Any
import camelot
import pandas as pd

@dataclass
class ExtractedTable:
    table_id: str
    page_num: int
    data: List[Dict[str, Any]]  # List of row dictionaries
    bbox: tuple  # (x1, y1, x2, y2)
    accuracy: float
    method: str  # 'lattice' or 'stream'
    caption: str = ""

class TableExtractor:
    """Extract tables using Camelot."""
    
    def __init__(self):
        """Initialize Camelot table extractor."""
        try:
            # Test if Camelot works
            import camelot
            self.available = True
            print("[INFO] Camelot table extractor initialized")
        except ImportError:
            print("[WARN] Camelot not installed. Install with: pip install 'camelot-py[cv]'")
            self.available = False
        except Exception as e:
            print(f"[WARN] Camelot initialization failed: {e}")
            self.available = False

    def extract_tables_from_pdf(
        self,
        pdf_path: str,
        pages: str = 'all',
        min_accuracy: float = 70.0
    ) -> List[ExtractedTable]:
        """
        Extract tables from PDF using Camelot.
        
        Args:
            pdf_path: Path to PDF file
            pages: Page numbers to process ('all', '1', '1-3', '1,3,5')
            min_accuracy: Minimum table accuracy threshold (0-100)
        
        Returns:
            List of extracted tables
        """
        if not self.available:
            return []
        
        all_tables = []
        
        try:
            # Try lattice method first (for tables with borders)
            print(f"[INFO] Extracting tables with Camelot (lattice method)...")
            tables_lattice = camelot.read_pdf(
                pdf_path,
                pages=pages,
                flavor='lattice',
                line_scale=40  # Adjust sensitivity
            )
            
            for idx, table in enumerate(tables_lattice):
                if table.accuracy >= min_accuracy:
                    all_tables.append(self._convert_table(
                        table, idx, 'lattice'
                    ))
            
            print(f"[INFO] Found {len(all_tables)} tables with lattice method")
            
            # Try stream method (for tables without borders)
            print(f"[INFO] Extracting tables with Camelot (stream method)...")
            tables_stream = camelot.read_pdf(
                pdf_path,
                pages=pages,
                flavor='stream',
                edge_tol=50  # Tolerance for detecting cell boundaries
            )
            
            # Only add stream tables if they don't overlap with lattice tables
            for idx, table in enumerate(tables_stream):
                if table.accuracy >= min_accuracy:
                    if not self._overlaps_existing(table, all_tables):
                        all_tables.append(self._convert_table(
                            table, idx + len(tables_lattice), 'stream'
                        ))
            
            print(f"[INFO] Total tables found: {len(all_tables)}")
            
        except Exception as e:
            print(f"[ERROR] Camelot table extraction failed: {e}")
            import traceback
            traceback.print_exc()
        
        return all_tables
    
    def _convert_table(
        self,
        camelot_table,
        idx: int,
        method: str
    ) -> ExtractedTable:
        """Convert Camelot table to ExtractedTable."""
        
        # Get page number
        page_num = camelot_table.page
        
        # Convert DataFrame to list of dicts
        df = camelot_table.df
        
        # ✅ FIX: Convert all column names to strings
        df.columns = [str(col) for col in df.columns]
        
        # ✅ FIX: Handle duplicate column names
        # Make column names unique by appending numbers
        cols = df.columns.tolist()
        new_cols = []
        seen = {}
        for col in cols:
            if col in seen:
                seen[col] += 1
                new_cols.append(f"{col}_{seen[col]}")
            else:
                seen[col] = 0
                new_cols.append(col)
        df.columns = new_cols
        
        # Use first row as headers if it looks like headers
        if len(df) > 0 and self._is_header_row(df.iloc[0]):
            # ✅ FIX: Convert header row to strings too
            new_headers = [str(h).strip() for h in df.iloc[0]]
            
            # Make headers unique
            seen_headers = {}
            final_headers = []
            for h in new_headers:
                if not h or h == 'nan':
                    h = f'col_{len(final_headers)}'
                if h in seen_headers:
                    seen_headers[h] += 1
                    final_headers.append(f"{h}_{seen_headers[h]}")
                else:
                    seen_headers[h] = 0
                    final_headers.append(h)
            
            df.columns = final_headers
            df = df[1:]  # Remove header row from data
        
        # ✅ FIX: Convert all data to strings to ensure JSON serialization
        df = df.astype(str)
        
        # Convert to dict
        data = df.to_dict('records')
        
        # Get bounding box
        x1, y1, x2, y2 = camelot_table._bbox
        bbox = (float(x1), float(y1), float(x2), float(y2))  # ✅ Convert to float
        
        return ExtractedTable(
            table_id=f'camelot_p{page_num}_t{idx}',
            page_num=int(page_num),  # ✅ Ensure int
            data=data,
            bbox=bbox,
            accuracy=float(camelot_table.accuracy),  # ✅ Ensure float
            method=method
        )
    
    def _is_header_row(self, row: pd.Series) -> bool:
        """Heuristic to detect if row is a header."""
        # Check if row has mostly text (not numbers)
        text_count = sum(1 for val in row if isinstance(val, str) and not val.replace('.', '').replace('-', '').isdigit())
        return text_count > len(row) * 0.5
    
    def _overlaps_existing(
        self,
        new_table,
        existing_tables: List[ExtractedTable]
    ) -> bool:
        """Check if table overlaps with existing tables."""
        new_page = new_table.page
        new_bbox = new_table._bbox
        
        for existing in existing_tables:
            if existing.page_num == new_page:
                # Simple overlap check
                if self._bbox_iou(new_bbox, existing.bbox) > 0.3:
                    return True
        
        return False
    
    def _bbox_iou(self, bbox1: tuple, bbox2: tuple) -> float:
        """Calculate IoU between two bounding boxes."""
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2
        
        # Intersection
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)
        
        if x2_i < x1_i or y2_i < y1_i:
            return 0.0
        
        intersection = (x2_i - x1_i) * (y2_i - y1_i)
        
        # Union
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0