import logging
from pathlib import Path

import numpy as np
from PIL import Image
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class ImageEmbedderError(Exception):
    """Raised when CLIP image or text embedding generation fails."""


class ImageEmbedder:
    """Generates L2-normalized multimodal embeddings in a shared CLIP space."""

    def __init__(
        self,
        model_name: str = "clip-ViT-B-32",
        batch_size: int = 16,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self._model: SentenceTransformer | None = None

    def _get_model(self) -> SentenceTransformer:
        if self._model is None:
            try:
                logger.info("Loading CLIP model '%s'...", self.model_name)
                self._model = SentenceTransformer(self.model_name)
            except Exception as exc:
                raise ImageEmbedderError(
                    f"Failed to load CLIP model '{self.model_name}': {exc}"
                ) from exc
        return self._model

    def embed_images(self, image_paths: list[Path]) -> np.ndarray:
        """Batch-encode image files into normalized float32 CLIP embeddings."""
        if not image_paths:
            return np.empty((0, 512), dtype=np.float32)

        model = self._get_model()
        pil_images: list[Image.Image] = []
        try:
            for path in image_paths:
                with Image.open(path) as img:
                    pil_images.append(img.convert("RGB"))

            vectors = model.encode(
                pil_images,
                batch_size=self.batch_size,
                show_progress_bar=False,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            return np.asarray(vectors, dtype=np.float32)
        except Exception as exc:
            raise ImageEmbedderError(f"Failed to embed images: {exc}") from exc
        finally:
            for img in pil_images:
                img.close()

    def embed_query(self, query: str) -> np.ndarray:
        """Encode a natural-language query into the shared CLIP embedding space."""
        if not query or not query.strip():
            raise ImageEmbedderError("Query text must not be empty.")

        model = self._get_model()
        try:
            vectors = model.encode(
                [query.strip()],
                show_progress_bar=False,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            return np.asarray(vectors, dtype=np.float32)
        except Exception as exc:
            raise ImageEmbedderError(f"Failed to embed image search query: {exc}") from exc
