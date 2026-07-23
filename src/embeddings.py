"""
embeddings.py  —  Task 2: Embedding model wrapper.

Classes:
    EmbeddingModel  — wraps sentence-transformers for consistent embed() interface.

Why all-MiniLM-L6-v2?
  - 384-dim normalised embeddings; cosine similarity == dot product.
  - ~80 MB footprint; runs on CPU with reasonable throughput.
  - Top SBERT benchmark performance at this size — strong semantic similarity.
  - Widely used in production RAG pipelines; well-understood quality floor.
"""

import logging
import numpy as np
from typing import List, Union

from sentence_transformers import SentenceTransformer
from src.config import EMBEDDING_MODEL

logger = logging.getLogger(__name__)


class EmbeddingModel:
    """Thin wrapper around SentenceTransformer for the RAG pipeline."""

    def __init__(self, model_name: str = EMBEDDING_MODEL):
        logger.info("Loading embedding model: %s …", model_name)
        self.model_name = model_name
        self._model     = SentenceTransformer(model_name)
        self.dimension  = self._model.get_sentence_embedding_dimension()
        logger.info("Embedding model ready. Dimension: %d.", self.dimension)

    def embed(
        self,
        texts: Union[str, List[str]],
        batch_size: int = 64,
        show_progress: bool = True,
    ) -> np.ndarray:
        """
        Embed one or more texts.
        Returns np.ndarray of shape (n_texts, dim), dtype float32.
        Embeddings are L2-normalised (cosine similarity == dot product).
        """
        if isinstance(texts, str):
            texts = [texts]
        embeddings = self._model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return embeddings.astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query string. Returns shape (1, dim)."""
        return self.embed([query], show_progress=False)
