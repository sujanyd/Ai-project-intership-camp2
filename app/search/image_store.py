from dataclasses import dataclass
import json
import logging
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from app.processing.image_processor import ProcessedImage

logger = logging.getLogger(__name__)


class ImageStoreError(Exception):
    """Raised when image vector store indexing or search fails."""


@dataclass(frozen=True)
class ImageSearchResult:
    """Represents a retrieved image with its metadata and similarity score."""

    file_id: str
    file_name: str
    metadata: dict[str, Any]
    score: float


class ImageVectorStore:
    """Persistent FAISS vector store for CLIP image embeddings and image metadata."""

    def __init__(self, index_dir: Path) -> None:
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.index_file = self.index_dir / "image_faiss.index"
        self.metadata_file = self.index_dir / "image_metadata.json"

        self._index: faiss.IndexFlatIP | None = None
        self._records: list[dict[str, Any]] = []
        self._load()

    @property
    def total_images(self) -> int:
        return len(self._records)

    @property
    def is_empty(self) -> bool:
        return self._index is None or self._index.ntotal == 0 or len(self._records) == 0

    def _load(self) -> None:
        if not self.index_file.exists() or not self.metadata_file.exists():
            return

        try:
            index = faiss.read_index(str(self.index_file))
            records = json.loads(self.metadata_file.read_text(encoding="utf-8"))
            if index.ntotal != len(records):
                logger.warning(
                    "Image FAISS count (%d) != metadata count (%d); ignoring stale index.",
                    index.ntotal,
                    len(records),
                )
                return
            self._index = index
            self._records = records
            logger.info("Loaded image FAISS index with %d image(s) from '%s'.", len(records), self.index_dir)
        except Exception as exc:
            logger.warning("Failed to load persisted image FAISS index: %s", exc)
            self._index = None
            self._records = []

    def _save(self) -> None:
        if self._index is None:
            if self.index_file.exists():
                self.index_file.unlink()
            if self.metadata_file.exists():
                self.metadata_file.unlink()
            return

        try:
            faiss.write_index(self._index, str(self.index_file))
            self.metadata_file.write_text(
                json.dumps(self._records, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            logger.info("Saved image FAISS index with %d image(s).", len(self._records))
        except Exception as exc:
            raise ImageStoreError(f"Failed to persist image FAISS index: {exc}") from exc

    def upsert_images(
        self,
        images: list[ProcessedImage],
        embeddings: np.ndarray,
        remove_file_ids: set[str] | None = None,
    ) -> None:
        """Incrementally add/update/remove image embeddings and metadata."""
        if len(images) != len(embeddings):
            raise ImageStoreError(
                f"Image count ({len(images)}) does not match embedding count ({len(embeddings)})."
            )

        remove_ids = set(remove_file_ids or set())
        for img in images:
            remove_ids.add(img.file_id)

        kept_records: list[dict[str, Any]] = []
        kept_vectors: list[np.ndarray] = []

        if self._index is not None and self._index.ntotal > 0:
            existing_vectors = self._index.reconstruct_n(0, self._index.ntotal)
            for idx, rec in enumerate(self._records):
                if rec.get("file_id") not in remove_ids:
                    kept_records.append(rec)
                    kept_vectors.append(existing_vectors[idx])

        new_records = [img.metadata for img in images]
        all_records = kept_records + new_records

        if not all_records:
            self._index = None
            self._records = []
            self._save()
            return

        if kept_vectors and len(embeddings) > 0:
            all_vectors = np.vstack([np.asarray(kept_vectors, dtype=np.float32), embeddings])
        elif kept_vectors:
            all_vectors = np.asarray(kept_vectors, dtype=np.float32)
        else:
            all_vectors = np.asarray(embeddings, dtype=np.float32)

        all_vectors = np.ascontiguousarray(all_vectors, dtype=np.float32)
        index = faiss.IndexFlatIP(all_vectors.shape[1])
        index.add(all_vectors)

        self._index = index
        self._records = all_records
        self._save()

    def get_by_file_id(self, file_id: str) -> dict[str, Any] | None:
        """Return stored image metadata for a specific Google Drive file ID."""
        for rec in self._records:
            if rec.get("file_id") == file_id:
                return rec
        return None

    def get_indexed_image_manifest(self) -> dict[str, str | None]:
        """Return a mapping of indexed image file_id -> modified_time."""
        return {
            rec["file_id"]: rec.get("modified_time")
            for rec in self._records
            if rec.get("file_id")
        }

    def list_all(self) -> list[dict[str, Any]]:
        """Return all indexed image metadata records."""
        return list(self._records)

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 4,
        min_score: float = 0.0,
    ) -> list[ImageSearchResult]:
        """Search the CLIP image index for the top_k most similar images."""
        if self.is_empty or self._index is None:
            return []

        query_vec = np.ascontiguousarray(query_embedding, dtype=np.float32)
        if query_vec.ndim == 1:
            query_vec = query_vec.reshape(1, -1)

        if query_vec.shape[1] != self._index.d:
            raise ImageStoreError(
                f"Query embedding dimension ({query_vec.shape[1]}) does not match "
                f"image FAISS index dimension ({self._index.d})."
            )

        search_k = min(top_k, self._index.ntotal)
        scores, indices = self._index.search(query_vec, search_k)

        results: list[ImageSearchResult] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self._records):
                continue
            score_val = float(score)
            if score_val < min_score:
                continue

            rec = self._records[idx]
            results.append(
                ImageSearchResult(
                    file_id=rec["file_id"],
                    file_name=rec["file_name"],
                    metadata=rec,
                    score=score_val,
                )
            )
        return results
