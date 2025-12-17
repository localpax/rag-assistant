from typing import List
from pathlib import Path
from pypdf import PdfReader
from src.vector_store import get_vector_store
from src.document import Document
from src.text_splitter import TextSplitter

def ingest_file(file_path: str) -> bool:
    """
    Process a PDF file, chunk its text, and add the chunks to the vector store.

    Args:
        file_path (str): Path to the PDF file.

    Returns:
        bool: True if ingestion is successful, False otherwise.
    """
    try:
        # Ensure the file exists
        pdf_path = Path(file_path)
        if not pdf_path.is_file():
            raise FileNotFoundError(f"File not found: {file_path}")

        # Read the PDF page by page to preserve page numbers
        reader = PdfReader(file_path)
        filename = pdf_path.name
        
        documents = []
        # Custom text splitter with larger chunks for better context retention
        text_splitter = TextSplitter(
            chunk_size=2000,      # Increased from 1500 for more complete context
            chunk_overlap=400,    # Increased from 300 for better continuity
            separators=["\n\n", "\n", ". ", " ", ""]  # Prioritize paragraph breaks
        )
        
        # Process each page individually to maintain page metadata
        for page_num, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text()
            if not page_text.strip():
                continue
            
            # Split page text into chunks with larger size for better context
            chunks = text_splitter.split_text(page_text)
            
            # Create documents with metadata for each chunk
            for chunk_idx, chunk in enumerate(chunks):
                doc = Document(
                    page_content=chunk,
                    metadata={
                        "source": filename,
                        "page": page_num,
                        "chunk_index": chunk_idx,
                        "total_chunks_in_page": len(chunks)
                    }
                )
                documents.append(doc)

        # Add chunks to the vector store with the filename
        vector_store = get_vector_store()
        vector_store.add_documents(documents, filename)

        print(f"✅ Ingested {len(documents)} chunks from {filename}")
        return True
    except Exception as e:
        print(f"Error during ingestion: {e}")
        return False