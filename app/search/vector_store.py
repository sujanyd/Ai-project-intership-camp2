from dataclasses import dataclass
import json
import logging
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from app.processing.document_processor import DocumentChunk

logger = logging.getLogger(__name__)


class VectorStoreError(Exception):
    """Raised when vector store indexing, persistence, or search fails."""


@dataclass(frozen=True)
class SearchResult:
    """Represents a single retrieved chunk with its similarity score."""

    text: str
    metadata: dict[str, Any]
    score: float


class FAISSVectorStore:
    """Persistent FAISS vector store using cosine similarity (inner product on normalized vectors)."""

    def __init__(self, index_dir: Path) -> None:
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.index_file = self.index_dir / "faiss.index"
        self.metadata_file = self.index_dir / "metadata.json"

        self._index: faiss.IndexFlatIP | None = None
        self._records: list[dict[str, Any]] = []
        self._load()

    @property
    def total_chunks(self) -> int:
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
                    "FAISS index count (%d) != metadata count (%d); ignoring stale index.",
                    index.ntotal,
                    len(records),
                )
                return
            self._index = index
            self._records = records
            logger.info("Loaded FAISS index with %d chunk(s) from '%s'.", len(records), self.index_dir)
        except Exception as exc:
            logger.warning("Failed to load persisted FAISS index: %s", exc)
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
            logger.info("Saved FAISS index with %d chunk(s) to '%s'.", len(self._records), self.index_dir)
        except Exception as exc:
            raise VectorStoreError(f"Failed to persist FAISS index: {exc}") from exc

    def rebuild(self, chunks: list[DocumentChunk], embeddings: np.ndarray) -> None:
        """Replace the entire vector store with new chunks and embeddings."""
        if len(chunks) != len(embeddings):
            raise VectorStoreError(
                f"Chunk count ({len(chunks)}) does not match embedding count ({len(embeddings)})."
            )

        if not chunks:
            self._index = None
            self._records = []
            self._save()
            return

        vectors = np.ascontiguousarray(embeddings, dtype=np.float32)
        dim = vectors.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(vectors)

        self._index = index
        self._records = [
            {"text": chunk.text, "metadata": chunk.metadata}
            for chunk in chunks
        ]
        self._save()

    def upsert_chunks(
        self,
        chunks: list[DocumentChunk],
        embeddings: np.ndarray,
        remove_doc_ids: set[str] | None = None,
    ) -> None:
        """Incrementally update the index by removing specified doc_ids and adding new chunks."""
        if len(chunks) != len(embeddings):
            raise VectorStoreError(
                f"Chunk count ({len(chunks)}) does not match embedding count ({len(embeddings)})."
            )

        remove_ids = set(remove_doc_ids or set())
        for chunk in chunks:
            doc_id = chunk.metadata.get("doc_id")
            if doc_id:
                remove_ids.add(doc_id)

        kept_records: list[dict[str, Any]] = []
        kept_vectors: list[np.ndarray] = []

        if self._index is not None and self._index.ntotal > 0:
            existing_vectors = self._index.reconstruct_n(0, self._index.ntotal)
            for idx, rec in enumerate(self._records):
                if rec.get("metadata", {}).get("doc_id") not in remove_ids:
                    kept_records.append(rec)
                    kept_vectors.append(existing_vectors[idx])

        new_records = [{"text": c.text, "metadata": c.metadata} for c in chunks]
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

    def get_indexed_doc_manifest(self) -> dict[str, str | None]:
        """Return a mapping of indexed doc_id -> modified_time for incremental sync."""
        manifest: dict[str, str | None] = {}
        for rec in self._records:
            meta = rec.get("metadata", {})
            doc_id = meta.get("doc_id")
            if doc_id and doc_id not in manifest:
                manifest[doc_id] = meta.get("modified_time")
        return manifest

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        min_score: float = 0.0,
        file_name_filter: str | None = None,
    ) -> list[SearchResult]:
        """Search the FAISS index for the top_k most similar chunks."""
        if self.is_empty or self._index is None:
            return []

        query_vec = np.ascontiguousarray(query_embedding, dtype=np.float32)
        if query_vec.ndim == 1:
            query_vec = query_vec.reshape(1, -1)

        if query_vec.shape[1] != self._index.d:
            raise VectorStoreError(
                f"Query embedding dimension ({query_vec.shape[1]}) does not match "
                f"FAISS index dimension ({self._index.d})."
            )

        # Fetch extra candidates if metadata filtering is active
        search_k = self._index.ntotal if file_name_filter else min(top_k, self._index.ntotal)
        scores, indices = self._index.search(query_vec, search_k)

        results: list[SearchResult] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self._records):
                continue
            score_val = float(score)
            if score_val < min_score:
                continue

            record = self._records[idx]
            metadata = record["metadata"]
            if file_name_filter and metadata.get("file_name") != file_name_filter:
                continue

            results.append(
                SearchResult(
                    text=record["text"],
                    metadata=metadata,
                    score=score_val,
                )
            )
            if len(results) >= top_k:
                break

        return results
