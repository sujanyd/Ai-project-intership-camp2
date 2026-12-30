import logging

import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class EmbedderError(Exception):
    """Raised when embedding generation fails."""


class Embedder:
    """Generates normalized dense vector embeddings using SentenceTransformers."""

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        batch_size: int = 32,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self._model: SentenceTransformer | None = None

    def _get_model(self) -> SentenceTransformer:
        if self._model is None:
            try:
                logger.info("Loading SentenceTransformer model '%s'...", self.model_name)
                self._model = SentenceTransformer(self.model_name)
            except Exception as exc:
                raise EmbedderError(
                    f"Failed to load embedding model '{self.model_name}': {exc}"
                ) from exc
        return self._model

    @property
    def dimension(self) -> int:
        """Return the output embedding dimension of the configured model."""
        dim = self._get_model().get_sentence_embedding_dimension()
        if dim is None:
            raise EmbedderError(f"Could not determine embedding dimension for '{self.model_name}'.")
        return int(dim)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Batch-encode a list of texts into L2-normalized float32 embeddings."""
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)

        model = self._get_model()
        try:
            vectors = model.encode(
                texts,
                batch_size=self.batch_size,
                show_progress_bar=False,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            return np.asarray(vectors, dtype=np.float32)
        except Exception as exc:
            raise EmbedderError(f"Failed to generate embeddings: {exc}") from exc

    def embed_query(self, query: str) -> np.ndarray:
        """Encode a single query string into a 2D (1, dim) float32 embedding."""
        if not query or not query.strip():
            raise EmbedderError("Query text must not be empty.")
        return self.embed_texts([query.strip()])
