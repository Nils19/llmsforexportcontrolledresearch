#!/usr/bin/env python3
"""
GROBID parser for extracting structured scientific content from PDFs.
Extracts: title, abstract, sections, figures, tables, equations, references.
"""
import requests
import time
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from bs4 import BeautifulSoup
from lxml import etree


@dataclass
class Figure:
    figure_id: str
    caption: str
    page_num: Optional[int] = None
    bbox: Optional[List[float]] = None


@dataclass
class Table:
    table_id: str
    caption: str
    content: Optional[str] = None
    page_num: Optional[int] = None
    bbox: Optional[List[float]] = None


@dataclass
class Section:
    title: str
    level: int
    content: str
    page_num: Optional[int] = None


@dataclass
class GrobidDocument:
    title: str
    abstract: str
    sections: List[Section]
    figures: List[Figure]
    tables: List[Table]
    equations: List[str]
    references: List[Dict[str, str]]
    metadata: Dict[str, Any]


class GrobidParser:
    """Parser for GROBID TEI XML output."""
    
    def __init__(self, grobid_url: str = "http://localhost:8070"):
        self.url = grobid_url
        self.session = requests.Session()
        self.namespaces = {'tei': 'http://www.tei-c.org/ns/1.0'}
    
    def is_alive(self) -> bool:
        """Check if GROBID service is available."""
        try:
            resp = self.session.get(f"{self.url}/api/isalive", timeout=5)
            return resp.status_code == 200
        except Exception:
            return False
    
    def parse_pdf(self, pdf_path: str, max_retries: int = 3) -> Optional[GrobidDocument]:
        """
        Parse a PDF using GROBID and extract structured content.
        
        Args:
            pdf_path: Path to PDF file
            max_retries: Number of retry attempts
            
        Returns:
            GrobidDocument or None if parsing fails
        """
        for attempt in range(max_retries):
            try:
                with open(pdf_path, 'rb') as f:
                    files = {'input': f}
                    data = {
                        'consolidateHeader': '0',  # CHANGED: No online lookups
                        'consolidateCitations': '0',  # CHANGED: No online lookups
                        'includeRawCitations': '1',
                        'teiCoordinates': ['figure', 'table', 'formula']
                    }
                    
                    resp = self.session.post(
                        f"{self.url}/api/processFulltextDocument",
                        files=files,
                        data=data,
                        timeout=120
                    )
                
                if resp.status_code == 200:
                    return self._parse_tei_xml(resp.text)
                elif resp.status_code == 503:
                    # Service unavailable, retry
                    time.sleep(2 ** attempt)
                    continue
                else:
                    print(f"[WARN] GROBID returned status {resp.status_code}")
                    return None
                    
            except requests.exceptions.Timeout:
                print(f"[WARN] GROBID timeout on attempt {attempt + 1}")
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
            except Exception as e:
                print(f"[ERROR] GROBID parsing failed: {e}")
                return None
        
        return None
    
    def _parse_tei_xml(self, xml_str: str) -> GrobidDocument:
        """Parse TEI XML from GROBID into structured document."""
        try:
            root = etree.fromstring(xml_str.encode('utf-8'))
        except Exception as e:
            print(f"[ERROR] Failed to parse XML: {e}")
            return self._empty_document()
        
        # Extract components
        title = self._extract_title(root)
        abstract = self._extract_abstract(root)
        sections = self._extract_sections(root)
        figures = self._extract_figures(root)
        tables = self._extract_tables(root)
        equations = self._extract_equations(root)
        references = self._extract_references(root)
        metadata = self._extract_metadata(root)
        
        return GrobidDocument(
            title=title,
            abstract=abstract,
            sections=sections,
            figures=figures,
            tables=tables,
            equations=equations,
            references=references,
            metadata=metadata
        )
    
    def _extract_title(self, root) -> str:
        """Extract document title."""
        title_elem = root.find('.//tei:titleStmt/tei:title[@type="main"]', self.namespaces)
        if title_elem is not None and title_elem.text:
            return title_elem.text.strip()
        return ""
    
    def _extract_abstract(self, root) -> str:
        """Extract abstract."""
        abstract_elem = root.find('.//tei:profileDesc/tei:abstract', self.namespaces)
        if abstract_elem is not None:
            paragraphs = abstract_elem.findall('.//tei:p', self.namespaces)
            text = ' '.join(p.text.strip() for p in paragraphs if p.text)
            return text
        return ""
    
    def _extract_sections(self, root) -> List[Section]:
        """Extract document sections with hierarchy."""
        sections = []
        body = root.find('.//tei:text/tei:body', self.namespaces)
        
        if body is None:
            return sections
        
        for div in body.findall('.//tei:div', self.namespaces):
            head = div.find('tei:head', self.namespaces)
            if head is None:
                continue
            
            # Get section title
            title = ''.join(head.itertext()).strip()
            
            # Determine level from @n attribute or depth
            level = 1
            n_attr = div.get('n')
            if n_attr:
                level = n_attr.count('.') + 1
            
            # Extract content (all paragraphs in this div)
            paragraphs = div.findall('.//tei:p', self.namespaces)
            content = '\n\n'.join(''.join(p.itertext()).strip() for p in paragraphs)
            
            if content:
                sections.append(Section(
                    title=title,
                    level=level,
                    content=content,
                    page_num=None  # GROBID doesn't reliably provide page numbers
                ))
        
        return sections
    
    def _extract_figures(self, root) -> List[Figure]:
        """Extract figure captions and metadata."""
        figures = []
        
        for idx, fig in enumerate(root.findall('.//tei:figure[@type="table"]', self.namespaces)):
            # Skip tables (they have type="table")
            continue
        
        for idx, fig in enumerate(root.findall('.//tei:figure', self.namespaces)):
            if fig.get('type') == 'table':
                continue
            
            # Extract caption
            head = fig.find('tei:head', self.namespaces)
            figdesc = fig.find('tei:figDesc', self.namespaces)
            
            caption_parts = []
            if head is not None and head.text:
                caption_parts.append(head.text.strip())
            if figdesc is not None and figdesc.text:
                caption_parts.append(figdesc.text.strip())
            
            caption = ' '.join(caption_parts)
            
            # Extract bounding box if available
            bbox = self._extract_bbox(fig)
            
            figure_id = f"fig_{idx}"
            if head is not None:
                # Try to extract figure number from head
                xml_id = fig.get('{http://www.w3.org/XML/1998/namespace}id')
                if xml_id:
                    figure_id = xml_id
            
            figures.append(Figure(
                figure_id=figure_id,
                caption=caption,
                bbox=bbox
            ))
        
        return figures
    
    def _extract_tables(self, root) -> List[Table]:
        """Extract table captions and content."""
        tables = []
        
        for idx, table in enumerate(root.findall('.//tei:figure[@type="table"]', self.namespaces)):
            # Extract caption
            head = table.find('tei:head', self.namespaces)
            figdesc = table.find('tei:figDesc', self.namespaces)
            
            caption_parts = []
            if head is not None and head.text:
                caption_parts.append(head.text.strip())
            if figdesc is not None and figdesc.text:
                caption_parts.append(figdesc.text.strip())
            
            caption = ' '.join(caption_parts)
            
            # Try to extract table content (if available)
            content = None
            table_elem = table.find('tei:table', self.namespaces)
            if table_elem is not None:
                content = ''.join(table_elem.itertext()).strip()
            
            # Extract bounding box
            bbox = self._extract_bbox(table)
            
            table_id = f"tab_{idx}"
            xml_id = table.get('{http://www.w3.org/XML/1998/namespace}id')
            if xml_id:
                table_id = xml_id
            
            tables.append(Table(
                table_id=table_id,
                caption=caption,
                content=content,
                bbox=bbox
            ))
        
        return tables
    
    def _extract_equations(self, root) -> List[str]:
        """Extract equations (as LaTeX or text)."""
        equations = []
        
        for formula in root.findall('.//tei:formula', self.namespaces):
            # GROBID can extract LaTeX if available
            eq_text = ''.join(formula.itertext()).strip()
            if eq_text:
                equations.append(eq_text)
        
        return equations
    
    def _extract_references(self, root) -> List[Dict[str, str]]:
        """Extract bibliography references."""
        references = []
        
        for bibl in root.findall('.//tei:listBibl/tei:biblStruct', self.namespaces):
            ref = {}
            
            # Title
            title = bibl.find('.//tei:title[@level="a"]', self.namespaces)
            if title is not None and title.text:
                ref['title'] = title.text.strip()
            
            # Authors
            authors = []
            for author in bibl.findall('.//tei:author', self.namespaces):
                persname = author.find('.//tei:persName', self.namespaces)
                if persname is not None:
                    name_parts = []
                    forename = persname.find('tei:forename', self.namespaces)
                    surname = persname.find('tei:surname', self.namespaces)
                    if forename is not None and forename.text:
                        name_parts.append(forename.text.strip())
                    if surname is not None and surname.text:
                        name_parts.append(surname.text.strip())
                    if name_parts:
                        authors.append(' '.join(name_parts))
            
            if authors:
                ref['authors'] = ', '.join(authors)
            
            # Year
            date = bibl.find('.//tei:date[@type="published"]', self.namespaces)
            if date is not None:
                year = date.get('when')
                if year:
                    ref['year'] = year
            
            if ref:
                references.append(ref)
        
        return references
    
    def _extract_metadata(self, root) -> Dict[str, Any]:
        """Extract document metadata."""
        metadata = {}
        
        # Authors
        authors = []
        for author in root.findall('.//tei:titleStmt/tei:author', self.namespaces):
            persname = author.find('.//tei:persName', self.namespaces)
            if persname is not None:
                name_parts = []
                forename = persname.find('tei:forename', self.namespaces)
                surname = persname.find('tei:surname', self.namespaces)
                if forename is not None and forename.text:
                    name_parts.append(forename.text.strip())
                if surname is not None and surname.text:
                    name_parts.append(surname.text.strip())
                if name_parts:
                    authors.append(' '.join(name_parts))
        
        if authors:
            metadata['authors'] = authors
        
        # Publication info
        source_desc = root.find('.//tei:sourceDesc', self.namespaces)
        if source_desc is not None:
            bibl = source_desc.find('.//tei:biblStruct', self.namespaces)
            if bibl is not None:
                # Journal/venue
                journal = bibl.find('.//tei:title[@level="j"]', self.namespaces)
                if journal is not None and journal.text:
                    metadata['journal'] = journal.text.strip()
                
                # Year
                date = bibl.find('.//tei:date[@type="published"]', self.namespaces)
                if date is not None:
                    year = date.get('when')
                    if year:
                        metadata['year'] = year
        
        return metadata
    
    def _extract_bbox(self, elem) -> Optional[List[float]]:
        """Extract bounding box coordinates if available."""
        coords = elem.get('coords')
        if coords:
            try:
                # Format: "x1,y1,x2,y2" or similar
                parts = coords.split(',')
                if len(parts) >= 4:
                    return [float(p) for p in parts[:4]]
            except ValueError:
                pass
        return None
    
    def _empty_document(self) -> GrobidDocument:
        """Return an empty document structure."""
        return GrobidDocument(
            title="",
            abstract="",
            sections=[],
            figures=[],
            tables=[],
            equations=[],
            references=[],
            metadata={}
        )