"""
Custom vector store implementation using ChromaDB directly (no LangChain).
Manages document embeddings with collection-based isolation.
"""

import os
import shutil
import hashlib
from typing import List, Tuple, Optional
from pathlib import Path
import chromadb
from chromadb.config import Settings

from src.document import Document
from config import Config


class SimpleEmbeddings:
    """
    Simple wrapper for sentence-transformers models.
    Fast loading and inference, perfect for CPU usage.
    """
    def __init__(self, model_name: str, device: str = "cpu"):
        from sentence_transformers import SentenceTransformer
        
        print(f"🤖 Loading embedding model: {model_name} (device: {device})")
        self.model = SentenceTransformer(model_name, device=device)
        print(f"✅ Model loaded successfully")
        
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed documents for storage."""
        return self.model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=True,
            batch_size=32  # Larger batch for speed
        ).tolist()
    
    def embed_query(self, text: str) -> List[float]:
        """Embed single query for search."""
        return self.model.encode(
            [text],
            convert_to_numpy=True
        )[0].tolist()


class VectorStoreManager:
    """
    Manages ChromaDB collections for document storage and retrieval.
    Uses singleton pattern for single database connection.
    """
    _instance = None
    _current_collection = None
    _current_collection_name = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(VectorStoreManager, cls).__new__(cls)
            cls._instance._initialize()
        return cls._instance

    def _initialize(self):
        print(f"📂 Initializing Vector Store Manager")
        
        # Initialize embedding model (fast and lightweight)
        self.embeddings = SimpleEmbeddings(
            model_name=Config.EMBEDDING_MODEL_NAME,
            device='cpu'
        )
        
        # Initialize ChromaDB client with persistent storage
        self.client = chromadb.PersistentClient(
            path=str(Config.CHROMA_DB_DIR),
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )
        
        self._current_collection = None
        self._current_collection_name = None
    
    def _get_collection_name(self, filename: str) -> str:
        """Generate unique collection name from filename."""
        file_hash = hashlib.md5(filename.encode()).hexdigest()[:8]
        clean_name = filename.replace('.pdf', '').replace('.', '_').replace(' ', '_')[:30]
        return f"doc_{clean_name}_{file_hash}"
    
    def collection_exists(self, filename: str) -> bool:
        """Check if collection for this document exists."""
        collection_name = self._get_collection_name(filename)
        try:
            self.client.get_collection(name=collection_name)
            return True
        except:
            return False
    
    def get_collection_info(self, filename: str) -> Optional[dict]:
        """Get information about an existing collection."""
        collection_name = self._get_collection_name(filename)
        
        try:
            collection = self.client.get_collection(name=collection_name)
            return {
                "collection_name": collection_name,
                "exists": True,
                "is_active": self._current_collection_name == collection_name,
                "document_count": collection.count()
            }
        except:
            return None
    
    def set_active_document(self, filename: str):
        """Set active document collection, creating if necessary."""
        collection_name = self._get_collection_name(filename)
        
        if self._current_collection_name != collection_name:
            print(f"🔄 Switching to collection: {collection_name}")
            
            # Get or create collection
            try:
                self._current_collection = self.client.get_collection(
                    name=collection_name
                )
            except:
                self._current_collection = self.client.create_collection(
                    name=collection_name,
                    metadata={"filename": filename}
                )
            
            self._current_collection_name = collection_name
            print(f"✅ Active collection: {collection_name}")

    def add_documents(self, documents: List[Document], filename: str):
        """Add documents to the collection."""
        if not documents:
            return
        
        # Set active collection
        self.set_active_document(filename)
        
        print(f"💾 Adding {len(documents)} chunks to collection '{self._current_collection_name}'...")
        
        # Extract texts and metadata
        texts = [doc.page_content for doc in documents]
        metadatas = [doc.metadata for doc in documents]
        
        # Generate embeddings
        embeddings = self.embeddings.embed_documents(texts)
        
        # Generate IDs
        ids = [f"{self._current_collection_name}_{i}" for i in range(len(documents))]
        
        # Add to collection
        self._current_collection.add(
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids
        )
        
        print("✅ Database updated.")

    def search(self, query: str, k: int = 3) -> List[Document]:
        """Perform semantic search and return documents."""
        if not self._current_collection:
            print("⚠️ No active collection. Please upload a document first.")
            return []
        
        print(f"🔍 Searching in collection '{self._current_collection_name}' for: '{query}'")
        
        # Embed query
        query_embedding = self.embeddings.embed_query(query)
        
        # Search
        results = self._current_collection.query(
            query_embeddings=[query_embedding],
            n_results=k
        )
        
        # Convert to Document objects
        documents = []
        if results['documents'] and results['documents'][0]:
            for text, metadata in zip(results['documents'][0], results['metadatas'][0]):
                documents.append(Document(
                    page_content=text,
                    metadata=metadata
                ))
        
        print(f"Found {len(documents)} results")
        return documents
    
    def search_with_scores(self, query: str, k: int = 3) -> List[Tuple[Document, float]]:
        """Perform semantic search and return documents with relevance scores."""
        if not self._current_collection:
            print("⚠️ No active collection. Please upload a document first.")
            return []
        
        print(f"🔍 Searching in collection '{self._current_collection_name}' for: '{query}' (with scores)")
        
        # Embed query
        query_embedding = self.embeddings.embed_query(query)
        
        # Search
        results = self._current_collection.query(
            query_embeddings=[query_embedding],
            n_results=k
        )
        
        # Convert to (Document, score) tuples
        documents_with_scores = []
        if results['documents'] and results['documents'][0]:
            for text, metadata, distance in zip(
                results['documents'][0],
                results['metadatas'][0],
                results['distances'][0]
            ):
                doc = Document(page_content=text, metadata=metadata)
                # ChromaDB returns distance (lower = better)
                # We keep it as-is since lower distance = higher relevance
                documents_with_scores.append((doc, distance))
        
        return documents_with_scores

    def clear(self):
        """Clear all collections."""
        try:
            # Get all collections
            collections = self.client.list_collections()
            for collection in collections:
                self.client.delete_collection(name=collection.name)
            
            print("🗑️ All collections cleared.")
            self._current_collection = None
            self._current_collection_name = None
        except Exception as e:
            print(f"⚠️ Error clearing collections: {e}")


def get_vector_store() -> VectorStoreManager:
    """Get singleton instance of vector store manager."""
    return VectorStoreManager()
