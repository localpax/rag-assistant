# 🤖 RAG Assistant - Advanced Document Intelligence System

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Flask](https://img.shields.io/badge/Flask-3.0+-green.svg)](https://flask.palletsprojects.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A production-ready **Retrieval-Augmented Generation (RAG)** system with a modern web interface, featuring multi-provider LLM support, vector search capabilities, and privacy-focused local inference options.

## 🎯 Project Overview

RAG Assistant is a sophisticated document intelligence platform that combines semantic search with generative AI to provide accurate, context-aware answers from your document corpus. Built with enterprise-grade architecture and designed for both cloud and on-premise deployments.

### Key Features

- 🔒 **Privacy-First Architecture**: Full local inference support with llama.cpp - your data never leaves your machine
- 🌐 **Multi-Provider LLM Support**: Seamlessly switch between Local (GGUF), OpenAI, and Groq backends
- 📊 **Advanced Vector Search**: ChromaDB with optimized embedding models for semantic retrieval
- 🎨 **Modern Glassmorphism UI**: Professional, responsive interface with real-time streaming responses
- 📄 **Smart PDF Processing**: Intelligent chunking with semantic splitting and context preservation
- 🔍 **Source Attribution**: Automatic citation generation with clickable references to original documents
- 📈 **Performance Analytics**: Real-time token generation stats, relevance scores, and response metrics
- 🚀 **Production Ready**: Modular architecture, error handling, and comprehensive logging

---

## 🏗️ Architecture

### System Components

```
┌─────────────────────────────────────────────────────────────┐
│                     Web Interface (Flask)                    │
│          Glassmorphism UI • SSE Streaming • Bootstrap 5      │
└────────────────────────────┬────────────────────────────────┘
                             │
                ┌────────────┴────────────┐
                │                         │
     ┌──────────▼──────────┐   ┌─────────▼──────────┐
     │   Document Pipeline  │   │   Query Pipeline    │
     │  • PDF Extraction    │   │  • Vector Search    │
     │  • Text Splitting    │   │  • Context Building │
     │  • Embedding         │   │  • LLM Generation   │
     └──────────┬──────────┘   └─────────┬──────────┘
                │                         │
                └────────────┬────────────┘
                             │
              ┌──────────────▼───────────────┐
              │      Vector Store Layer       │
              │  ChromaDB • Sentence-BERT    │
              └──────────────┬───────────────┘
                             │
              ┌──────────────▼───────────────┐
              │        LLM Backends           │
              │  Local • OpenAI • Groq       │
              └──────────────────────────────┘
```

### Technology Stack

**Backend:**
- **Flask 3.0+**: Modern Python web framework with async support
- **ChromaDB**: Vector database with efficient similarity search
- **llama-cpp-python**: Local inference with quantized GGUF models
- **PyMuPDF (fitz)**: High-performance PDF text extraction
- **Sentence Transformers**: State-of-the-art embedding models

**Frontend:**
- **Bootstrap 5.3**: Responsive component library
- **Vanilla JavaScript ES6+**: No heavy frameworks, fast loading
- **Server-Sent Events (SSE)**: Real-time streaming responses
- **Custom CSS**: Glassmorphism design system with gradient themes

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10 or higher
- 4GB+ RAM (8GB+ recommended for local models)
- GPU optional but recommended for local inference

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/localpax/rag-assistant.git
cd rag-assistant
```

2. **Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Configure environment**
```bash
cp .env.example .env
# Edit .env with your settings (see Configuration section)
```

5. **Download a local model (optional)**
```bash
# Example: Download Gemma 2 9B quantized
cd models/
wget https://huggingface.co/bartowski/gemma-2-9b-it-GGUF/resolve/main/gemma-2-9b-it-Q4_K_M.gguf
```

6. **Run the application**
```bash
python app.py
```

Visit `http://localhost:5000` in your browser.

---

## ⚙️ Configuration

### Environment Variables

Create a `.env` file in the root directory:

```env
# LLM Provider Selection
# Options: 'local', 'openai', 'groq'
LLM_PROVIDER=local

# OpenAI Configuration (if using OpenAI)
OPENAI_API_KEY=sk-your-api-key-here
OPENAI_MODEL_NAME=gpt-4o-mini
OPENAI_BASE_URL=https://api.openai.com/v1  # Optional: for compatible APIs

# Groq Configuration (if using Groq)
GROQ_API_KEY=gsk_your-api-key-here
GROQ_MODEL_NAME=llama-3.1-8b-instant
```

### LLM Provider Comparison

| Provider | Privacy | Speed | Cost | Quality | Use Case |
|----------|---------|-------|------|---------|----------|
| **Local (GGUF)** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | Privacy-critical, offline, cost-sensitive |
| **OpenAI** | ⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐ | ⭐⭐⭐⭐⭐ | Production apps, best quality |
| **Groq** | ⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | Real-time apps, ultra-fast inference |

### Local Model Configuration

Edit `config.py` to customize local model settings:

```python
# Local LLM Configuration
LOCAL_MODEL_FILENAME = "gemma-2-9b-it-Q4_K_M.gguf"  # Model file name
MODEL_N_CTX = 8192          # Context window size
MODEL_N_GPU_LAYERS = -1     # GPU layers (-1 = all, 0 = CPU only)
```

**Recommended Local Models:**

For satisfactory results, we recommend **8B+ parameter models** with 4-bit quantization:

| Model | Size | VRAM | Quality | Notes |
|-------|------|------|---------|-------|
| **Gemma 2 9B Q4_K_M** | ~5.5GB | 6GB | ⭐⭐⭐⭐⭐ | Best quality/performance ratio |
| **Llama 3.1 8B Q4_K_M** | ~4.9GB | 5GB | ⭐⭐⭐⭐ | Excellent general performance |
| **Mistral 7B Q4_K_M** | ~4.4GB | 5GB | ⭐⭐⭐⭐ | Fast, efficient |
| **Gemma 2 2B Q4_K_M** | ~1.8GB | 2GB | ⭐⭐⭐ | CPU-friendly, basic queries |

**Note**: Smaller models (2B-3B) work but may produce less coherent or detailed responses. For production use, 8B+ models are strongly recommended.

### Embedding Model Configuration

The system uses **sentence-transformers/all-MiniLM-L6-v2** by default for optimal speed/quality balance.

**Available Embedding Models** (see `config.py` for alternatives):

```python
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"  # Default: Fast & Efficient

# Alternative options:
# "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"  # Multilingual support
# "jinaai/jina-embeddings-v3"  # Task-specific embeddings
# "google/embeddinggemma-300m"  # High-quality, slower
```

**Embedding Model Comparison:**

| Model | Size | Dimensions | Speed | Quality | Multilingual |
|-------|------|------------|-------|---------|--------------|
| **all-MiniLM-L6-v2** | 80MB | 384 | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | Limited |
| **paraphrase-multilingual-MiniLM** | 420MB | 384 | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| **jina-embeddings-v3** | 1.1GB | 1024 | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | Yes |
| **embeddinggemma-300m** | 1.2GB | 768 | ⭐⭐ | ⭐⭐⭐⭐⭐ | Limited |

**Test results** for alternative models are available in the `experiments/` directory.

### OpenAI-Compatible APIs

**Why Multiple API Endpoints?**

The system supports any OpenAI-compatible API endpoint via `OPENAI_BASE_URL`:

```bash
# Official OpenAI (recommended for production)
OPENAI_BASE_URL=https://api.openai.com/v1

# Alternative providers:
OPENAI_BASE_URL=https://api.together.xyz          # Together AI (open source models)
OPENAI_BASE_URL=https://openrouter.ai/api/v1      # OpenRouter (multiple providers)
OPENAI_BASE_URL=https://api.openai.azure.com      # Azure OpenAI Service (enterprise)
```

**Benefits:**
- Cost optimization through alternative providers
- Regional access (useful for restricted regions)
- Different rate limits and quotas
- Full API compatibility

---

## 📁 Project Structure

```
rag-assistant/
├── app.py                      # Flask application entry point
├── config.py                   # Configuration management
├── requirements.txt            # Python dependencies
├── .env                        # Environment variables (not in repo)
├── .gitignore                 # Git ignore rules
│
├── data/                       # Uploaded PDF documents
│   ├── *.pdf                  # Original documents
│   └── annotated/             # Generated annotated PDFs
│
├── models/                     # Local GGUF model files
│   └── *.gguf
│
├── chroma_db/                  # ChromaDB vector database
│   └── collections/
│
├── src/                        # Source code modules
│   ├── document.py            # Document processing
│   ├── ingestion.py           # PDF ingestion pipeline
│   ├── text_splitter.py       # Semantic text chunking
│   ├── vector_store.py        # Vector database manager
│   ├── citations.py           # PDF annotation & citation system
│   └── llm/                   # LLM backend implementations
│       ├── base.py            # Abstract base class
│       ├── factory.py         # Provider factory pattern
│       ├── local_llm.py       # llama.cpp integration
│       ├── openai_gpt.py      # OpenAI API integration
│       └── groq_llm.py        # Groq API integration
│
├── templates/                  # HTML templates
│   └── index.html             # Main UI (850+ lines)
│
├── experiments/                # Embedding model experiments
│   ├── test_embeddinggemma.py # Google EmbeddingGemma benchmarks
│   ├── test_jina.py           # Jina Embeddings v3 benchmarks
│
└── tests/                      # Unit & integration tests
    └── test_citations.py      # Citation system tests
```

---

## 🎨 User Interface Features

### Modern Glassmorphism Design

- **Gradient Color Scheme**: Professional blue-purple gradients (#4a9eff → #a78bff)
- **Backdrop Filters**: Blur effects for depth and visual hierarchy
- **Custom Scrollbars**: Themed scrollbars matching the design system
- **Responsive Layout**: Mobile-first design with Bootstrap 5 grid
- **Dark Theme**: Optimized for extended reading sessions

### Interactive Components

1. **Document Upload**
   - Drag & drop support via styled file input
   - Pre-upload duplicate detection
   - Progress bar with shimmer animation
   - Success/error notifications with auto-dismiss

2. **Chat Interface**
   - Real-time streaming responses (SSE)
   - Typing indicators during generation
   - Message history with smooth animations
   - Auto-scroll to latest message

3. **Source Citations**
   - Inline clickable citations [1], [2], etc.
   - Collapsible sources panel
   - Relevance scores and page numbers
   - PDF viewer modal with highlighting

4. **Performance Metrics**
   - Token count display
   - Generation time tracking
   - Tokens/second throughput
   - LLM provider identification

---

## 🔧 Advanced Features

### Document Processing Pipeline

**1. PDF Extraction**
```python
# High-fidelity text extraction with PyMuPDF
text = extract_text_from_pdf(pdf_path)
```

**2. Intelligent Chunking**
```python
# Semantic splitting with overlap for context preservation
chunks = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    separators=["\n\n", "\n", ". ", " ", ""]
)
```

**3. Embedding & Storage**
```python
# Generate embeddings and store in ChromaDB
vector_store.ingest_document(chunks, metadata={
    "filename": "document.pdf",
    "pages": [1, 2, 3]
})
```

### Retrieval Strategy

**Hybrid Search Approach:**
- **Vector Similarity**: L2 distance in embedding space
- **Metadata Filtering**: Document-specific queries
- **Relevance Scoring**: Distance-to-percentage conversion
- **Context Window**: Top-k results with adaptive k (default: 15)

**Query Enhancement:**
```python
# Retrieve with scores for transparency
results = vector_store.search_with_scores(query, k=15)
# Filter by relevance threshold (optional)
filtered = [r for r, score in results if score > 0.7]
```

### Citation System Architecture

**1. Source Extraction**
```python
# Extract sources from vector search with scores
results_with_scores = vector_store.search_with_scores(query, k=15)
sources = format_sources_for_response(results_with_scores, max_sources=5)
```

**2. PDF Annotation**
```python
# Highlight cited text in PDF with color-coded rectangles
from src.citations import annotate_pdf

annotated_path = annotate_pdf(
    file_path="data/document.pdf",
    sources=sources,
    output_dir="data/annotated"
)
```

**3. Deduplication & Diversity**
- Content-based deduplication using hashing
- Page diversity constraints (max chunks per page)
- Relevance-based ranking and filtering

### Response Generation

**Streaming Architecture:**
```javascript
// Server-Sent Events for real-time updates
const reader = response.body.getReader();
while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    // Process token-by-token
    updateUI(token);
}
```

**Prompt Engineering:**
- Contextual instruction tuning
- Citation enforcement with [1], [2] notation
- Language matching (Italian/English)
- Hallucination prevention
- "No information available" fallback for irrelevant queries
- Source attribution requirements

---

## 🔒 Privacy & Security

### Privacy-Focused Design

✅ **Full Local Inference**: All processing on-device when using local models  
✅ **No Data Transmission**: Documents never leave your infrastructure  
✅ **Offline Capability**: Works without internet (local mode)  
✅ **No Telemetry**: No usage tracking or analytics  
✅ **Data Sovereignty**: Complete control over your data  

**Why Local Models Matter:**
- **GDPR Compliance**: No data sharing with third parties
- **Enterprise Security**: Sensitive documents stay on-premise
- **Cost Control**: No API fees, unlimited queries
- **Customization**: Fine-tune models for domain-specific tasks

### Security Best Practices

- Environment variable management (`.env`)
- API key protection (never committed)
- File upload validation (PDF only)
- SQL injection prevention (parameterized queries)
- XSS protection (HTML escaping)
- CORS configuration for API endpoints

---

## 📊 Performance Optimization

### Vector Search Optimizations

- **Pre-computed Embeddings**: Cached in ChromaDB for instant retrieval
- **Batch Processing**: Efficient bulk operations for large documents
- **Lazy Loading**: Models loaded on-demand to reduce memory footprint
- **Index Optimization**: HNSW algorithm for O(log N) search complexity

### LLM Inference Optimizations

**Local Models:**
- **Quantization**: 4-bit (Q4_K_M) reduces size by 75% with minimal quality loss
- **GPU Acceleration**: CUDA/Metal support for 10-50x speedup
- **Context Caching**: Reuse computed attention for faster subsequent tokens
- **Batch Processing**: Process multiple queries concurrently

**Cloud APIs:**
- **Connection Pooling**: Reuse HTTP connections
- **Streaming**: Start displaying results immediately
- **Timeout Handling**: Graceful degradation on API failures

### Benchmark Results

**Local Inference (RTX 3060 12GB):**
- Gemma 2 9B Q4_K_M: ~20-25 tokens/sec
- Llama 3.1 8B Q4_K_M: ~25-30 tokens/sec
- Context window: 8192 tokens

**Cloud APIs:**
- OpenAI GPT-4o-mini: ~50-80 tokens/sec
- Groq Llama 3.1: ~200-300 tokens/sec (fastest)

---

## 🧪 Testing & Experiments

### Embedding Model Experiments

See `experiments/` directory for detailed testing of alternative embedding models:

**Tested Models:**
1. **sentence-transformers/all-MiniLM-L6-v2** ✅ Selected
   - Best speed/quality balance
   - 384-dimensional embeddings
   - 80MB model size

2. **jinaai/jina-embeddings-v3**
   - Task-specific embeddings
   - 1024-dimensional vectors
   - Higher quality, slower inference

3. **google/embeddinggemma-300m**
   - State-of-the-art quality
   - 768-dimensional embeddings
   - Slow loading time (1.2GB)

**Run benchmarks:**
```bash
cd experiments/
python test_jina.py
python test_embeddinggemma.py
```

---

## 🐛 Troubleshooting

### Common Issues

**1. Out of Memory (OOM)**
```bash
# Solution: Reduce model size or GPU layers
MODEL_N_GPU_LAYERS = 20  # Instead of -1
# Or use smaller model
LOCAL_MODEL_FILENAME = "gemma-2-2b-it-Q4_K_M.gguf"
```

**2. Slow Inference**
```bash
# Check if GPU is being used
nvidia-smi  # Should show python process using GPU
# If not, reinstall llama-cpp-python with GPU support:
CMAKE_ARGS="-DLLAMA_CUBLAS=on" pip install llama-cpp-python --force-reinstall --no-cache-dir
```

**3. ChromaDB Errors**
```bash
# Clear and rebuild database
rm -rf chroma_db/
python app.py  # Will auto-recreate on next upload
```

**4. API Key Issues**
```bash
# Verify environment variables are loaded
python -c "from dotenv import load_dotenv; load_dotenv(); import os; print(os.getenv('OPENAI_API_KEY'))"
```

---

## 🚀 Usage

### Web Interface

1. **Start the application**
```bash
python app.py
```

2. **Open browser** to `http://localhost:5000`

3. **Upload PDF** using the upload form

4. **Ask questions** in the chat interface

5. **Click citations** to view highlighted sources in PDF

### API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/upload` | POST | Upload and ingest PDF document |
| `/api/check-document` | POST | Check if document exists |
| `/api/use-existing` | POST | Switch to existing document |
| `/api/update-document` | POST | Re-ingest document |
| `/api/chat` | POST | Query with streaming SSE response |
| `/api/annotate-pdf` | POST | Generate annotated PDF with highlights |
| `/api/pdf/<filename>` | GET | Serve original PDF |
| `/api/annotated/<filename>` | GET | Serve annotated PDF |

### Example: Query with cURL

```bash
curl -X POST http://localhost:5000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "What is machine learning?"}'
```

**Response** (Server-Sent Events):
```
data: {"llm_info": {"provider": "Groq", "model": "llama-3.1-8b-instant"}}

data: {"sources": [{...}]}

data: {"token": "Machine"}
data: {"token": " learning"}
...
data: {"done": true}
```

---

## 🚀 Deployment

### Docker Deployment

```dockerfile
# Dockerfile
FROM python:3.10-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
EXPOSE 5000

CMD ["python", "app.py"]
```

```bash
# Build and run
docker build -t rag-assistant .
docker run -p 5000:5000 -v $(pwd)/data:/app/data rag-assistant
```

### Production Considerations

- **WSGI Server**: Use Gunicorn or uWSGI instead of Flask dev server
- **Reverse Proxy**: Nginx for SSL termination and load balancing
- **Monitoring**: Prometheus + Grafana for metrics
- **Logging**: Structured logging with ELK stack
- **Database**: Persistent volume for ChromaDB
- **Scaling**: Horizontal scaling with shared vector store

---

## 📈 Future Enhancements

**Planned Features:**
- [ ] Multi-document chat with cross-referencing
- [ ] Support for Word docs, Excel, PowerPoint
- [ ] Advanced filtering (date, author, tags)
- [ ] User authentication and document permissions
- [ ] Conversation history and bookmarks
- [ ] Export chat to PDF/Markdown
- [ ] API endpoints for programmatic access
- [ ] Kubernetes deployment manifests
- [ ] Unit and integration test suite
- [ ] CI/CD pipeline with GitHub Actions

**Research Directions:**
- [ ] Hybrid search (vector + keyword BM25)
- [ ] Query expansion and reformulation
- [ ] Multi-hop reasoning for complex questions
- [ ] Fine-tuning embeddings on domain data
- [ ] Agent-based document analysis

---

## 🤝 Contributing

Contributions are welcome! Please follow these guidelines:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

**Code Style:**
- PEP 8 for Python code
- ESLint for JavaScript
- Type hints for all Python functions
- Docstrings for classes and methods

---

## 📄 License

This project is licensed under the **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License** (CC BY-NC-SA 4.0).

**You are free to:**
- ✅ Share and redistribute the code
- ✅ Adapt and build upon the code

**Under these terms:**
- 📝 **Attribution**: You must give appropriate credit
- 🚫 **NonCommercial**: No commercial use without permission
- 🔄 **ShareAlike**: Modifications must use the same license

See the [LICENSE](LICENSE) file for full details or visit [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

---

## 👤 Author

**localpax**
- GitHub: [@localpax](https://github.com/localpax)
- LinkedIn: [LinkedIn](https://www.linkedin.com/in/localpax/)
- Email: localpax@gmail.com

*Feel free to reach out for questions, suggestions, or collaborations!*

---

## 🙏 Acknowledgments

- **LangChain Community** for RAG architecture patterns
- **ChromaDB Team** for excellent vector database
- **llama.cpp Contributors** for enabling local LLM inference
- **Hugging Face** for open-source model hosting
- **Bootstrap Team** for UI component library

---

## 📚 References

- [Retrieval-Augmented Generation Paper](https://arxiv.org/abs/2005.11401)
- [Sentence-BERT Paper](https://arxiv.org/abs/1908.10084)
- [ChromaDB Documentation](https://docs.trychroma.com/)
- [llama.cpp Repository](https://github.com/ggerganov/llama.cpp)

---

<div align="center">
  <strong>Built with ❤️ for intelligent document processing</strong>
  <br>
  <sub>Production-ready • Privacy-focused • Open Source</sub>
</div>
