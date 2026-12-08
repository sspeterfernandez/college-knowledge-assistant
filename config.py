
from pathlib import Path

# Project directories
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DB_DIR = DATA_DIR / "chroma_db"

# Local AI models
OLLAMA_MODEL = "qwen3.5:4b"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# RAG configuration
COLLECTION_NAME = "college_documents"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
TOP_K = 3

# Create data directory if it doesn't exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
