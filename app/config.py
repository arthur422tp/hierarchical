import os
from pathlib import Path


APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
STATIC_DIR = APP_DIR / "static"
DATA_DIR = PROJECT_ROOT / "data" / "data_processed"


def _get_env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    try:
        return int(value)
    except ValueError:
        return default


MAX_TOKENS = _get_env_int("OPENAI_MAX_TOKENS", 8196)
MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "intfloat/multilingual-e5-large")
CHUNK_SIZE = _get_env_int("CHUNK_SIZE", 100)
CHUNK_OVERLAP = _get_env_int("CHUNK_OVERLAP", 40)
MAX_CHUNKS = _get_env_int("MAX_CHUNKS", 10)
MAX_RESULTS = _get_env_int("MAX_RESULTS", 70)
TOP_K = _get_env_int("TOP_K", 10)

_cors_env = os.getenv("CORS_ORIGINS")
CORS_ORIGINS = _cors_env.split(",") if _cors_env and _cors_env.strip() != "" else ["*"]
API_TITLE = os.getenv("API_TITLE", "Hierarchical RAG Demo API")
