"""Package-facing embedding implementation."""

import torch
from sentence_transformers import SentenceTransformer

from .config import DEFAULT_MODEL_NAME


class WordEmbedding:
    def __init__(self):
        self.model = None
        self.device = self._determine_device()

    def _determine_device(self):
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def load_model(self):
        if self.model is None:
            self.model = SentenceTransformer(DEFAULT_MODEL_NAME)
            self.model = self.model.to(self.device)
        return self.model

    def embedding(self, text):
        self.load_model()
        if isinstance(text, list) and len(text) == 1:
            text = text[0]
        return self.model.encode(text, device=self.device)
