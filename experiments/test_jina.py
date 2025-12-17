#!/usr/bin/env python3
"""Test script for Jina Embeddings v3"""

import sys

try:
    print("🧪 Testing Jina Embeddings v3...")
    print()
    
    from sentence_transformers import SentenceTransformer
    
    print("✅ SentenceTransformer imported")
    print("📦 Loading model...")
    
    model = SentenceTransformer(
        "jinaai/jina-embeddings-v3",
        trust_remote_code=True,
        device="cpu"
    )
    
    print("✅ Model loaded successfully!")
    print()
    
    # Test encoding
    test_texts = [
        "Cos'è l'intelligenza artificiale?",
        "L'intelligenza artificiale è una tecnologia che simula la capacità umana."
    ]
    
    print("🔬 Testing passage encoding...")
    embeddings = model.encode(
        test_texts,
        task="retrieval.passage",
        prompt_name="retrieval.passage",
        convert_to_numpy=True,
        show_progress_bar=False
    )
    
    print(f"✅ Encoded {len(test_texts)} texts")
    print(f"📊 Embedding shape: {embeddings.shape}")
    print(f"📏 Embedding dimension: {embeddings.shape[1]}")
    print()
    
    print("🔬 Testing query encoding...")
    query_embedding = model.encode(
        ["test query"],
        task="retrieval.query",
        prompt_name="retrieval.query",
        convert_to_numpy=True
    )
    
    print(f"✅ Query encoded successfully")
    print(f"📊 Query embedding shape: {query_embedding.shape}")
    print()
    
    print("🎉 All tests passed! Jina v3 is working correctly.")
    
except Exception as e:
    print(f"❌ Error: {e}")
    print()
    import traceback
    traceback.print_exc()
    sys.exit(1)
