"""
Custom text splitter to replace LangChain's RecursiveCharacterTextSplitter.
Implements recursive splitting with overlap for better context preservation.
"""

from typing import List


class TextSplitter:
    """
    Splits text into chunks with overlap, trying to split on sentence/paragraph boundaries.
    """
    
    def __init__(
        self,
        chunk_size: int = 2000,
        chunk_overlap: int = 400,
        separators: List[str] = None
    ):
        """
        Initialize the text splitter.
        
        Args:
            chunk_size: Maximum size of each chunk in characters
            chunk_overlap: Number of characters to overlap between chunks
            separators: List of separators to try in order (default: paragraphs, sentences, spaces)
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", ". ", " ", ""]
    
    def split_text(self, text: str) -> List[str]:
        """
        Split text into chunks using recursive separation.
        
        Args:
            text: The text to split
            
        Returns:
            List of text chunks
        """
        if not text:
            return []
        
        # If text is small enough, return as-is
        if len(text) <= self.chunk_size:
            return [text]
        
        chunks = []
        
        # Try each separator in order
        for separator in self.separators:
            if separator == "":
                # Last resort: split by characters
                chunks = self._split_by_characters(text)
                break
            
            if separator in text:
                # Split by this separator
                splits = text.split(separator)
                
                # Reconstruct chunks respecting size limits
                current_chunk = []
                current_size = 0
                
                for split in splits:
                    split_with_sep = split + separator if split != splits[-1] else split
                    split_len = len(split_with_sep)
                    
                    # If single split is too large, recursively split it
                    if split_len > self.chunk_size:
                        # Save current chunk if any
                        if current_chunk:
                            chunks.append("".join(current_chunk))
                            current_chunk = []
                            current_size = 0
                        
                        # Recursively split the large piece
                        sub_chunks = self._split_large_text(split_with_sep, self.separators[self.separators.index(separator)+1:])
                        chunks.extend(sub_chunks)
                        continue
                    
                    # If adding this split exceeds chunk_size, save current chunk
                    if current_size + split_len > self.chunk_size and current_chunk:
                        chunks.append("".join(current_chunk))
                        
                        # Start new chunk with overlap
                        overlap_text = "".join(current_chunk)[-self.chunk_overlap:]
                        current_chunk = [overlap_text] if overlap_text else []
                        current_size = len(overlap_text)
                    
                    current_chunk.append(split_with_sep)
                    current_size += split_len
                
                # Add remaining chunk
                if current_chunk:
                    chunks.append("".join(current_chunk))
                
                break
        
        return [chunk.strip() for chunk in chunks if chunk.strip()]
    
    def _split_large_text(self, text: str, remaining_separators: List[str]) -> List[str]:
        """Recursively split text that's too large using remaining separators."""
        if not remaining_separators:
            return self._split_by_characters(text)
        
        splitter = TextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=remaining_separators
        )
        return splitter.split_text(text)
    
    def _split_by_characters(self, text: str) -> List[str]:
        """Split text by characters as last resort."""
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + self.chunk_size
            chunk = text[start:end]
            chunks.append(chunk)
            
            # Move start forward with overlap
            start = end - self.chunk_overlap if end < len(text) else end
        
        return chunks
