"""
Example script demonstrating the citation system.
Run after uploading a PDF document.
"""

import requests
import json

# Configuration
API_BASE = "http://localhost:5000"

def test_chat_with_citations():
    """Test chat endpoint with citations."""
    print("Testing chat with citations...")
    
    query = "What is machine learning?"
    
    response = requests.post(
        f"{API_BASE}/api/chat",
        json={"message": query, "include_citations": True},
        stream=True
    )
    
    print(f"\nQuery: {query}\n")
    print("Response:")
    print("-" * 80)
    
    sources = None
    answer = ""
    
    for line in response.iter_lines():
        if line:
            line = line.decode('utf-8')
            if line.startswith('data: '):
                data = json.loads(line[6:])
                
                if 'sources' in data:
                    sources = data['sources']
                    print(f"\n📚 Found {len(sources)} sources\n")
                
                elif 'token' in data:
                    token = data['token']
                    print(token, end='', flush=True)
                    answer += token
                
                elif 'done' in data:
                    print("\n")
                    break
    
    print("-" * 80)
    
    if sources:
        print("\n📌 Citations:")
        for idx, source in enumerate(sources, 1):
            page = source['metadata']['page']
            preview = source['preview']
            score = source['relevance_score']
            print(f"\n[{idx}] Page {page} (score: {score:.3f})")
            print(f"    {preview}")
    
    return sources

def test_annotate_pdf():
    """Test PDF annotation endpoint."""
    print("\n" + "="*80)
    print("Testing PDF annotation...")
    
    # You need to replace with actual filename
    filename = "your-document.pdf"
    query = "What is machine learning?"
    
    response = requests.post(
        f"{API_BASE}/api/annotate-pdf",
        json={"filename": filename, "query": query}
    )
    
    if response.status_code == 200:
        result = response.json()
        print(f"✅ PDF annotated: {result['annotated_filename']}")
        print(f"   Sources highlighted: {result['sources_count']}")
        print(f"   Download: {API_BASE}/api/annotated/{result['annotated_filename']}")
    else:
        print(f"❌ Error: {response.json()}")

if __name__ == "__main__":
    # Test chat with citations
    sources = test_chat_with_citations()
    
    # Uncomment to test PDF annotation
    # test_annotate_pdf()
