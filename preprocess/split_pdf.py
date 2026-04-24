#!/usr/bin/env python3
"""
Split large PDFs into smaller chunks for processing.
Splits PDFs into files of N pages each.
"""
import argparse
import os
from pathlib import Path

try:
    import PyPDF2
    HAS_PYPDF2 = True
except ImportError:
    try:
        import pypdfium2 as pdfium
        HAS_PDFIUM = True
        HAS_PYPDF2 = False
    except ImportError:
        HAS_PYPDF2 = False
        HAS_PDFIUM = False
        print("[ERROR] Neither PyPDF2 nor pypdfium2 installed. Install one:")
        print("  pip install PyPDF2")
        print("  or")
        print("  pip install pypdfium2")
        exit(1)


def split_pdf_pypdf2(pdf_path: str, output_dir: str, pages_per_file: int = 50):
    """Split PDF using PyPDF2."""
    pdf_name = Path(pdf_path).stem
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    with open(pdf_path, 'rb') as file:
        reader = PyPDF2.PdfReader(file)
        total_pages = len(reader.pages)
        
        print(f"Splitting {pdf_path} ({total_pages} pages) into chunks of {pages_per_file} pages...")
        
        chunk_num = 1
        for start_page in range(0, total_pages, pages_per_file):
            end_page = min(start_page + pages_per_file, total_pages)
            
            writer = PyPDF2.PdfWriter()
            for page_num in range(start_page, end_page):
                writer.add_page(reader.pages[page_num])
            
            output_path = output_dir / f"{pdf_name}_part{chunk_num:03d}_pages{start_page+1}-{end_page}.pdf"
            with open(output_path, 'wb') as output_file:
                writer.write(output_file)
            
            print(f"  Created: {output_path.name} (pages {start_page+1}-{end_page})")
            chunk_num += 1
        
        print(f"Split into {chunk_num - 1} files")


def split_pdf_pdfium(pdf_path: str, output_dir: str, pages_per_file: int = 50):
    """Split PDF using pypdfium2."""
    pdf_name = Path(pdf_path).stem
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    pdf = pdfium.PdfDocument(pdf_path)
    total_pages = len(pdf)
    
    print(f"Splitting {pdf_path} ({total_pages} pages) into chunks of {pages_per_file} pages...")
    
    chunk_num = 1
    for start_page in range(0, total_pages, pages_per_file):
        end_page = min(start_page + pages_per_file, total_pages)
        
        new_pdf = pdfium.PdfDocument.new()
        new_pdf.import_pages(pdf, pages=range(start_page, end_page))
        
        output_path = output_dir / f"{pdf_name}_part{chunk_num:03d}_pages{start_page+1}-{end_page}.pdf"
        new_pdf.save(str(output_path))
        new_pdf.close()
        
        print(f"  Created: {output_path.name} (pages {start_page+1}-{end_page})")
        chunk_num += 1
    
    pdf.close()
    print(f"Split into {chunk_num - 1} files")


def main():
    parser = argparse.ArgumentParser(description="Split large PDFs into smaller chunks")
    parser.add_argument("input_path", help="Path to PDF file or directory containing PDFs")
    parser.add_argument("--output-dir", "-o", default=None,
                       help="Output directory (default: creates 'split' subdirectory in input directory)")
    parser.add_argument("--pages", "-p", type=int, default=50,
                       help="Number of pages per chunk (default: 50)")
    
    args = parser.parse_args()
    
    input_path = Path(args.input_path)
    if not input_path.exists():
        print(f"[ERROR] Path not found: {input_path}")
        exit(1)
    
    # Collect PDF files
    pdf_files = []
    if input_path.is_file():
        if input_path.suffix.lower() == '.pdf':
            pdf_files = [input_path]
        else:
            print(f"[ERROR] Not a PDF file: {input_path}")
            exit(1)
    elif input_path.is_dir():
        pdf_files = list(input_path.glob("*.pdf"))
        if not pdf_files:
            print(f"[ERROR] No PDF files found in: {input_path}")
            exit(1)
        print(f"Found {len(pdf_files)} PDF file(s) to process")
    else:
        print(f"[ERROR] Invalid path: {input_path}")
        exit(1)
    
    # Process each PDF
    for pdf_path in pdf_files:
        print(f"\n{'='*60}")
        print(f"Processing: {pdf_path.name}")
        print(f"{'='*60}")
        
        if args.output_dir:
            # Use specified output directory, create subdirectory for each PDF
            output_dir = Path(args.output_dir) / pdf_path.stem
        else:
            # Create split directory next to the PDF
            output_dir = pdf_path.parent / "split" / pdf_path.stem
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            if HAS_PYPDF2:
                split_pdf_pypdf2(str(pdf_path), str(output_dir), args.pages)
            elif HAS_PDFIUM:
                split_pdf_pdfium(str(pdf_path), str(output_dir), args.pages)
            else:
                print("[ERROR] No PDF library available")
                exit(1)
        except Exception as e:
            print(f"[ERROR] Failed to split {pdf_path.name}: {e}")
            continue
    
    print(f"\n{'='*60}")
    print(f"Completed processing {len(pdf_files)} PDF(s)")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
