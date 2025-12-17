"""
Citation and PDF annotation system for RAG responses.
Highlights relevant text passages in PDF documents with colored annotations.
"""

import fitz  # PyMuPDF
import colorsys
import os
from typing import List, Dict, Tuple
from src.document import Document


def generate_color(index: int) -> Tuple[float, float, float]:
    """
    Generate a distinct color for each source using HSV color space.
    
    Args:
        index: Source index (0-based)
        
    Returns:
        RGB color tuple with values in range [0, 1]
    """
    hue = (index * 37) % 360  # Prime number for better distribution
    h = hue / 360
    s = 0.9  # High saturation for vibrant colors
    v = 0.9  # High value for brightness
    r, g, b = colorsys.hsv_to_rgb(h, s, v)
    return (r, g, b)


def annotate_pdf(
    file_path: str,
    sources: List[Dict],
    output_dir: str = "data/annotated"
) -> str:
    """
    Annotate a PDF file by highlighting source passages with colored rectangles.
    
    Args:
        file_path: Path to the original PDF file
        sources: List of source dictionaries containing:
            - page_content: Text content to highlight
            - metadata: Dict with 'page' number
            - color_index: Index for color generation
        output_dir: Directory to save annotated PDF
        
    Returns:
        Path to the annotated PDF file
        
    Raises:
        ValueError: If file_path doesn't exist
        RuntimeError: If annotation fails
    """
    if not os.path.exists(file_path):
        raise ValueError(f"PDF file not found: {file_path}")
    
    try:
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Open PDF document
        doc = fitz.open(file_path)
        
        # Process each source
        for idx, source in enumerate(sources):
            color = generate_color(idx)
            
            # Get page number (1-based to 0-based)
            page_number = source["metadata"].get("page", 1) - 1
            
            # Validate page number
            if page_number < 0 or page_number >= len(doc):
                print(f"⚠️ Warning: Page {page_number + 1} out of range, skipping")
                continue
            
            # Load page
            page = doc.load_page(page_number)
            
            # Get text to highlight (clean it for better matching)
            text = source["page_content"].replace('\n', ' ').strip()
            
            # Try to find exact text match
            text_instances = page.search_for(text)
            
            if text_instances:
                # Highlight exact matches
                for inst in text_instances:
                    page.draw_rect(inst, color=color, width=2)
                print(f"✓ Highlighted source {idx + 1} on page {page_number + 1} (exact match)")
            else:
                # Fallback: highlight individual words
                words = text.split()
                highlighted_count = 0
                
                for word in words:
                    if len(word) < 3:  # Skip very short words
                        continue
                    
                    matches = page.search_for(word)
                    for inst in matches:
                        page.draw_rect(inst, color=color, width=1)
                        highlighted_count += 1
                
                if highlighted_count > 0:
                    print(f"✓ Highlighted source {idx + 1} on page {page_number + 1} ({highlighted_count} word matches)")
                else:
                    print(f"⚠️ Warning: Could not find text for source {idx + 1} on page {page_number + 1}")
        
        # Save annotated PDF
        filename = os.path.basename(file_path)
        output_path = os.path.join(output_dir, f"annotated_{filename}")
        doc.save(output_path)
        doc.close()
        
        print(f"✅ Annotated PDF saved: {output_path}")
        return output_path
        
    except Exception as e:
        raise RuntimeError(f"Failed to annotate PDF: {str(e)}")


def format_sources_for_response(
    documents_with_scores: List[Tuple[Document, float]],
    max_sources: int = 5
) -> List[Dict]:
    """
    Format source documents for API response with metadata.
    
    Args:
        documents_with_scores: List of (Document, score) tuples from vector search
        max_sources: Maximum number of sources to include
        
    Returns:
        List of formatted source dictionaries
    """
    sources = []
    seen_content = set()  # Avoid duplicate content
    
    for idx, (doc, score) in enumerate(documents_with_scores[:max_sources]):
        # Skip duplicates
        content_hash = hash(doc.page_content)
        if content_hash in seen_content:
            continue
        
        seen_content.add(content_hash)
        
        # Convert distance to percentage match (ChromaDB uses L2 distance, lower is better)
        # Normalize score: 0 distance = 100% match, higher distance = lower match
        # Using exponential decay for better visualization
        relevance_percentage = round(max(0, 100 * (1 - min(score, 2) / 2)), 2)
        
        # Format source with all fields expected by frontend
        source = {
            "color_index": idx,
            "page_content": doc.page_content,
            "filename": doc.metadata.get("source", "Unknown"),
            "page": doc.metadata.get("page", "Unknown"),
            "chunk_index": doc.metadata.get("chunk_index", idx),
            "relevance_score": relevance_percentage,
            "distance": float(score),  # Raw distance for debugging
            "excerpt": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
            # Keep metadata for compatibility
            "metadata": {
                "page": doc.metadata.get("page", "Unknown"),
                "source": doc.metadata.get("source", "Unknown"),
                "chunk_index": doc.metadata.get("chunk_index", idx)
            }
        }
        
        sources.append(source)
    
    return sources


def create_citation_summary(sources: List[Dict]) -> str:
    """
    Create a formatted citation summary for display.
    
    Args:
        sources: List of formatted source dictionaries
        
    Returns:
        Formatted string with citation information
    """
    if not sources:
        return "No sources cited."
    
    summary_parts = [f"\n📚 Sources ({len(sources)} citations):\n"]
    
    for idx, source in enumerate(sources, 1):
        page = source.get("page", source.get("metadata", {}).get("page", "Unknown"))
        excerpt = source.get("excerpt", source.get("page_content", "")[:200])
        score = source.get("relevance_score", 0)
        
        summary_parts.append(
            f"[{idx}] Page {page} (relevance: {score:.2f}%)\n"
            f"    {excerpt}\n"
        )
    
    return "\n".join(summary_parts)
