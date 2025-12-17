import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Define base directories
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
CHROMA_DB_DIR = BASE_DIR / "chroma_db"

# Ensure directories exist
MODELS_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

class Config:
    # --- EMBEDDINGS CONFIGURATION ---
    # Using all-MiniLM-L6-v2: Fast, lightweight (80MB), efficient
    # - 384-dimensional embeddings
    # - Optimized for semantic similarity
    # - Very fast loading and inference on CPU
    # - Good performance on English and reasonable on Italian
    
    # Previously tested models:
    #   - "google/embeddinggemma-300m" (1.2GB, slow loading, 768-dim)
    #   - "jinaai/jina-embeddings-v3" (1.1GB, task-specific, 1024-dim)
    #   - "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2" (420MB, multilingual)
    
    EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
    
    # --- LLM CONFIGURATION ---
    # Options: 'local', 'openai', 'groq', 'google'
    LLM_PROVIDER = os.getenv("LLM_PROVIDER")
    
    # Local LLM Configuration (Gemma/Llama GGUF)
    # Ensure the .gguf model file is downloaded into the /models directory
    # Example: https://huggingface.co/bartowski/gemma-2-2b-it-GGUF/resolve/main/gemma-2-2b-it-Q4_K_M.gguf
    LOCAL_MODEL_FILENAME = "gemma-2-9b-it-Q4_K_M.gguf" # "gemma-2-2b-it-Q4_K_M.gguf" 
    LOCAL_MODEL_PATH = MODELS_DIR / LOCAL_MODEL_FILENAME
    
    # Parameters for running on 4GB VRAM
    MODEL_N_CTX = 8192      # Context window size (increased from 2048)
    MODEL_N_GPU_LAYERS = -1 # -1 = Load everything on GPU (if it fits). 
                            # If using Gemma 9b and it crashes, set a fixed number (e.g., 20)

    # Cloud API Keys (loaded from .env)
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL")
    OPENAI_MODEL_NAME = os.getenv("OPENAI_MODEL_NAME", "gpt-4o-mini")  # Default model
    
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    GROQ_MODEL_NAME = os.getenv("GROQ_MODEL_NAME", "llama-3.1-8b-instant")  # Default model
    
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

    # --- DATABASE CONFIGURATION ---
    CHROMA_DB_DIR = BASE_DIR / "chroma_db"