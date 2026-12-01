"""Research defaults and opt-in post-publication reranker."""
import os

MODEL_NAME = "intfloat/multilingual-e5-large"
MAX_RESULTS = 70
TOP_K = 10

def _enabled(name):
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}

RERANKER_ENABLE_IN_PIPELINE = _enabled("RERANKER_ENABLE_IN_PIPELINE")
RERANKER_USE_CROSS_ENCODER = _enabled("RERANKER_USE_CROSS_ENCODER")
RERANKER_MODEL_NAME = os.getenv(
    "RERANKER_MODEL_NAME", "cross-encoder/ms-marco-MiniLM-L-6-v2"
)
