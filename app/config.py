from pathlib import Path


APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
STATIC_DIR = APP_DIR / "static"
DATA_DIR = PROJECT_ROOT / "data" / "data_processed"

MAX_TOKENS = 8196
CHUNK_SIZE = 100
CHUNK_OVERLAP = 40
MAX_CHUNKS = 10

CORS_ORIGINS = ["*"]
API_TITLE = "Hierarchical RAG Demo API"
