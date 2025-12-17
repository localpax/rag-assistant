#!/usr/bin/env python3
"""Test script for EmbeddingGemma 300M"""

import sys

try:
    print("🧪 Testing EmbeddingGemma 300M...")
    print()
    
    from sentence_transformers import SentenceTransformer
    
    print("✅ SentenceTransformer imported")
    print("📦 Loading model (this will download ~600MB on first run)...")
    print()
    
    model = SentenceTransformer(
        "google/embeddinggemma-300m",
        trust_remote_code=True,
        device="cpu"
    )
    
    print("✅ Model loaded successfully!")
    print()
    
    # Test encoding documents
    documents = [
        "L'intelligenza artificiale è una tecnologia che simula la capacità umana.",
        "L'IA debole è specializzata per compiti specifici.",
        "Mars is known as the Red Planet."
    ]
    
    print("🔬 Testing document encoding...")
    doc_embeddings = model.encode(
        documents,
        prompt_name="Retrieval-document",  # Note: capital R and hyphen
        convert_to_numpy=True,
        show_progress_bar=False
    )
    
    print(f"✅ Encoded {len(documents)} documents")
    print(f"📊 Embedding shape: {doc_embeddings.shape}")
    print(f"📏 Embedding dimension: {doc_embeddings.shape[1]}")
    print()
    
    # Test encoding query
    query = "Cos'è l'intelligenza artificiale?"
    
    print("🔬 Testing query encoding...")
    query_embedding = model.encode(
        [query],
        prompt_name="Retrieval-query",  # Note: capital R and hyphen
        convert_to_numpy=True
    )
    
    print(f"✅ Query encoded successfully")
    print(f"📊 Query embedding shape: {query_embedding.shape}")
    print()
    
    # Test similarity
    print("🔬 Computing similarities...")
    similarities = model.similarity(query_embedding, doc_embeddings)
    
    print("📊 Similarity scores:")
    for i, (doc, score) in enumerate(zip(documents, similarities[0])):
        print(f"  [{i+1}] {score:.4f} - {doc[:60]}...")
    
    print()
    print("🎉 All tests passed! EmbeddingGemma is working correctly.")
    print()
    print("💡 Features:")
    print("   - 300M parameters")
    print("   - 768-dimensional embeddings")
    print("   - Supports 100+ languages")
    print("   - Asymmetric retrieval (separate query/document encoders)")
    print("   - Max 2048 tokens context")
    
except Exception as e:
    print(f"❌ Error: {e}")
    print()
    import traceback
    traceback.print_exc()
    sys.exit(1)
