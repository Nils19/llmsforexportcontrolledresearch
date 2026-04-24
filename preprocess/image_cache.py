#!/usr/bin/env python3
"""
Image caching system for PDF processing.
Caches rendered PDF pages to avoid redundant conversions.
"""
import os
import hashlib
import pickle
from pathlib import Path
from typing import List, Optional
from pdf2image import convert_from_path
from PIL import Image

# Cache directory
CACHE_DIR = Path(os.getenv("IMAGE_CACHE_DIR", "/tmp/pdf_image_cache"))

# Cache size limits
MAX_CACHE_SIZE_GB = float(os.getenv("MAX_CACHE_SIZE_GB", "5.0"))  # Default 5GB max
MAX_CACHE_ENTRIES = int(os.getenv("MAX_CACHE_ENTRIES", "50"))  # Max number of cached PDFs


def get_cache_key(pdf_path: str, dpi: int) -> str:
    """Generate cache key from PDF path and DPI."""
    # Use file path + modification time + DPI as key
    stat = os.stat(pdf_path)
    key_data = f"{pdf_path}:{stat.st_mtime}:{dpi}"
    return hashlib.md5(key_data.encode()).hexdigest()


def get_cache_path(pdf_path: str, dpi: int) -> Path:
    """Get cache file path for a PDF."""
    cache_key = get_cache_key(pdf_path, dpi)
    return CACHE_DIR / f"{cache_key}.pkl"


def has_cached_images(pdf_path: str, dpi: int) -> bool:
    """Check if images are cached for this PDF and DPI."""
    cache_path = get_cache_path(pdf_path, dpi)
    return cache_path.exists()


def load_cached_images(pdf_path: str, dpi: int) -> Optional[List[Image.Image]]:
    """Load cached images for a PDF."""
    cache_path = get_cache_path(pdf_path, dpi)
    
    if not cache_path.exists():
        return None
    
    try:
        with open(cache_path, 'rb') as f:
            images = pickle.load(f)
        print(f"[CACHE] Loaded {len(images)} cached images for {os.path.basename(pdf_path)} at {dpi} DPI")
        return images
    except Exception as e:
        print(f"[WARN] Failed to load cache: {e}")
        return None


def save_cached_images(pdf_path: str, dpi: int, images: List[Image.Image]) -> None:
    """Save images to cache with size management."""
    cache_path = get_cache_path(pdf_path, dpi)
    
    # Check cache size and clean up if needed
    _cleanup_cache_if_needed()
    
    # Ensure cache directory exists
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    
    try:
        with open(cache_path, 'wb') as f:
            pickle.dump(images, f)
        print(f"[CACHE] Saved {len(images)} images to cache for {os.path.basename(pdf_path)} at {dpi} DPI")
    except Exception as e:
        print(f"[WARN] Failed to save cache: {e}")
        # If disk is full, try to clean up and retry once
        if "No space left" in str(e) or "ENOSPC" in str(e):
            print("[WARN] Disk full, cleaning cache...")
            clear_cache()
            try:
                with open(cache_path, 'wb') as f:
                    pickle.dump(images, f)
                print(f"[CACHE] Saved after cleanup")
            except Exception as e2:
                print(f"[ERROR] Still failed after cleanup: {e2}")


def get_or_convert_pdf_images(
    pdf_path: str, 
    dpi: int = 300,
    first_page: Optional[int] = None,
    last_page: Optional[int] = None,
    use_cache: bool = True
) -> List[Image.Image]:
    """
    Get PDF images from cache or convert from PDF.
    
    Args:
        pdf_path: Path to PDF file
        dpi: Resolution for rendering
        first_page: First page to convert (1-indexed, None = all)
        last_page: Last page to convert (1-indexed, None = all)
        use_cache: Whether to use cache
    
    Returns:
        List of PIL Images
    """
    # If specific pages requested, can't use full cache (would need page-specific cache)
    # For now, only cache full PDF conversions
    if first_page is not None or last_page is not None:
        # Convert specific pages (no caching for partial pages)
        images = convert_from_path(
            pdf_path,
            dpi=dpi,
            first_page=first_page,
            last_page=last_page
        )
        return images
    
    # Try to load from cache
    if use_cache:
        cached = load_cached_images(pdf_path, dpi)
        if cached is not None:
            return cached
    
    # Convert from PDF
    print(f"[INFO] Converting PDF to images at {dpi} DPI (this may take a moment)...")
    images = convert_from_path(pdf_path, dpi=dpi)
    
    # Save to cache
    if use_cache:
        save_cached_images(pdf_path, dpi, images)
    
    return images


def clear_cache(pdf_path: Optional[str] = None, dpi: Optional[int] = None) -> None:
    """Clear cache for a specific PDF/DPI or all caches."""
    if pdf_path and dpi:
        cache_path = get_cache_path(pdf_path, dpi)
        if cache_path.exists():
            cache_path.unlink()
            print(f"[CACHE] Cleared cache for {os.path.basename(pdf_path)} at {dpi} DPI")
    else:
        # Clear all caches
        if CACHE_DIR.exists():
            for cache_file in CACHE_DIR.glob("*.pkl"):
                cache_file.unlink()
            print(f"[CACHE] Cleared all cached images")


def get_cache_size() -> int:
    """Get total size of cache in bytes."""
    if not CACHE_DIR.exists():
        return 0
    
    total = 0
    for cache_file in CACHE_DIR.glob("*.pkl"):
        total += cache_file.stat().st_size
    
    return total


def _cleanup_cache_if_needed() -> None:
    """Clean up cache if it exceeds size or entry limits."""
    if not CACHE_DIR.exists():
        return
    
    cache_files = list(CACHE_DIR.glob("*.pkl"))
    
    # Check entry count
    if len(cache_files) > MAX_CACHE_ENTRIES:
        print(f"[CACHE] Too many cache entries ({len(cache_files)} > {MAX_CACHE_ENTRIES}), cleaning up...")
        # Sort by modification time, remove oldest
        cache_files.sort(key=lambda p: p.stat().st_mtime)
        for old_file in cache_files[:-MAX_CACHE_ENTRIES]:
            try:
                old_file.unlink()
                print(f"[CACHE] Removed old cache: {old_file.name}")
            except Exception as e:
                print(f"[WARN] Failed to remove cache file {old_file}: {e}")
        cache_files = list(CACHE_DIR.glob("*.pkl"))
    
    # Check total size
    total_size = sum(f.stat().st_size for f in cache_files)
    max_size_bytes = MAX_CACHE_SIZE_GB * 1024 * 1024 * 1024
    
    if total_size > max_size_bytes:
        print(f"[CACHE] Cache too large ({total_size / 1024**3:.2f}GB > {MAX_CACHE_SIZE_GB}GB), cleaning up...")
        # Sort by modification time, remove oldest until under limit
        cache_files.sort(key=lambda p: p.stat().st_mtime)
        for old_file in cache_files:
            if total_size <= max_size_bytes:
                break
            try:
                file_size = old_file.stat().st_size
                old_file.unlink()
                total_size -= file_size
                print(f"[CACHE] Removed large cache entry: {old_file.name} ({file_size / 1024**2:.1f}MB)")
            except Exception as e:
                print(f"[WARN] Failed to remove cache file {old_file}: {e}")

