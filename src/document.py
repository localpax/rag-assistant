"""
Custom Document class to replace LangChain's Document.
Simple dataclass for storing text chunks with metadata.
"""

from dataclasses import dataclass, field
from typing import Dict, Any


@dataclass
class Document:
    """
    A document chunk with content and metadata.
    
    Attributes:
        page_content: The text content of the document chunk
        metadata: Dictionary containing document metadata (source, page, etc.)
    """
    page_content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __repr__(self) -> str:
        meta_str = ', '.join(f"{k}={v}" for k, v in self.metadata.items())
        content_preview = self.page_content[:50] + "..." if len(self.page_content) > 50 else self.page_content
        return f"Document(content='{content_preview}', {meta_str})"
