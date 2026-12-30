from dataclasses import dataclass
import logging
from pathlib import Path
import re
from typing import Any
import unicodedata

from pypdf import PdfReader

from app.connectors.drive import DriveDocument, MIME_GDOC, MIME_PDF, MIME_TXT

logger = logging.getLogger(__name__)


class DocumentProcessingError(Exception):
    """Raised when text extraction or chunking fails for a document."""


@dataclass(frozen=True)
class DocumentChunk:
    """Represents a cleaned text chunk with its provenance metadata."""

    text: str
    metadata: dict[str, Any]


class DocumentProcessor:
    """Extracts, cleans, normalizes, and chunks text from Drive documents."""

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 150) -> None:
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size.")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def extract_text(self, document: DriveDocument) -> str:
        """Extract raw text from a PDF, Google Doc export, or TXT file."""
        path = document.local_path
        if not path.exists():
            raise DocumentProcessingError(f"Local file not found: '{path}'.")

        mime_type = document.mime_type
        suffix = path.suffix.lower()

        if mime_type == MIME_PDF or suffix == ".pdf":
            return self._extract_pdf(path)
        if mime_type in (MIME_GDOC, MIME_TXT) or suffix == ".txt":
            return self._extract_txt(path)

        raise DocumentProcessingError(
            f"Unsupported document format '{mime_type}' ({suffix}) for '{document.file_name}'."
        )

    def _extract_pdf(self, path: Path) -> str:
        try:
            reader = PdfReader(str(path))
            pages: list[str] = []
            for page in reader.pages:
                page_text = page.extract_text() or ""
                if page_text.strip():
                    pages.append(page_text)
            return "\n\n".join(pages)
        except Exception as exc:
            raise DocumentProcessingError(f"Failed to extract PDF '{path}': {exc}") from exc

    def _extract_txt(self, path: Path) -> str:
        try:
            raw_bytes = path.read_bytes()
            for encoding in ("utf-8-sig", "utf-8", "latin-1"):
                try:
                    return raw_bytes.decode(encoding)
                except UnicodeDecodeError:
                    continue
            return raw_bytes.decode("utf-8", errors="replace")
        except OSError as exc:
            raise DocumentProcessingError(f"Failed to read text file '{path}': {exc}") from exc

    @staticmethod
    def clean_text(text: str) -> str:
        """Normalize Unicode, remove control chars, and collapse excess whitespace."""
        if not text:
            return ""

        normalized = unicodedata.normalize("NFKC", text)
        normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
        # Remove non-printable control characters except newline and tab
        normalized = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", normalized)
        # Rejoin words hyphenated across PDF line breaks
        normalized = re.sub(r"(\w)-\n(\w)", r"\1\2", normalized)
        # Collapse horizontal whitespace on each line
        lines = [re.sub(r"[ \t]+", " ", line).strip() for line in normalized.split("\n")]
        cleaned = "\n".join(lines)
        # Collapse 3+ consecutive newlines to paragraph breaks
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        return cleaned.strip()

    def chunk_text(self, text: str) -> list[str]:
        """Split cleaned text into overlapping chunks while preserving paragraph/sentence boundaries."""
        if not text:
            return []

        paragraphs = [p.strip() for p in re.split(r"\n\n+", text) if p.strip()]
        units: list[str] = []
        for para in paragraphs:
            if len(para) <= self.chunk_size:
                units.append(para)
            else:
                units.extend(self._split_long_paragraph(para))

        chunks: list[str] = []
        current_parts: list[str] = []
        current_len = 0

        for unit in units:
            separator_len = 2 if current_parts else 0
            if current_len + separator_len + len(unit) <= self.chunk_size:
                current_parts.append(unit)
                current_len += separator_len + len(unit)
            else:
                if current_parts:
                    chunk = "\n\n".join(current_parts)
                    chunks.append(chunk)
                    overlap_text = self._tail_overlap(chunk)
                    current_parts = [overlap_text] if overlap_text else []
                    current_len = len(overlap_text)
                if current_len + (2 if current_parts else 0) + len(unit) <= self.chunk_size:
                    current_parts.append(unit)
                    current_len += (2 if len(current_parts) > 1 else 0) + len(unit)
                else:
                    if current_parts:
                        # Start fresh with the oversized unit if overlap + unit exceeds chunk_size
                        current_parts = []
                    chunks.append(unit[: self.chunk_size])
                    current_len = 0

        if current_parts:
            chunks.append("\n\n".join(current_parts))

        return [c.strip() for c in chunks if c.strip()]

    def _split_long_paragraph(self, paragraph: str) -> list[str]:
        """Split a long paragraph along sentence boundaries, falling back to word boundaries."""
        sentences = re.split(r"(?<=[.!?])\s+", paragraph)
        segments: list[str] = []
        buffer = ""

        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            if len(sentence) > self.chunk_size:
                if buffer:
                    segments.append(buffer)
                    buffer = ""
                segments.extend(self._split_by_words(sentence))
                continue

            candidate = f"{buffer} {sentence}".strip() if buffer else sentence
            if len(candidate) <= self.chunk_size:
                buffer = candidate
            else:
                if buffer:
                    segments.append(buffer)
                buffer = sentence

        if buffer:
            segments.append(buffer)

        return segments

    def _split_by_words(self, text: str) -> list[str]:
        words = text.split()
        parts: list[str] = []
        current: list[str] = []
        current_len = 0

        for word in words:
            extra = len(word) + (1 if current else 0)
            if current_len + extra <= self.chunk_size:
                current.append(word)
                current_len += extra
            else:
                if current:
                    parts.append(" ".join(current))
                current = [word[: self.chunk_size]]
                current_len = len(current[0])

        if current:
            parts.append(" ".join(current))
        return parts

    def _tail_overlap(self, chunk: str) -> str:
        if self.chunk_overlap <= 0 or len(chunk) <= self.chunk_overlap:
            return ""
        tail = chunk[-self.chunk_overlap :]
        # Advance to the next word boundary so we don't start mid-word
        first_space = tail.find(" ")
        if first_space != -1 and first_space + 1 < len(tail):
            return tail[first_space + 1 :].strip()
        return tail.strip()

    def process_document(self, document: DriveDocument) -> list[DocumentChunk]:
        """Run full extraction, cleaning, chunking, and metadata attachment for one document."""
        raw_text = self.extract_text(document)
        cleaned = self.clean_text(raw_text)
        if not cleaned:
            logger.warning("No extractable text found in '%s' (%s).", document.file_name, document.doc_id)
            return []

        text_chunks = self.chunk_text(cleaned)
        result: list[DocumentChunk] = []
        for idx, chunk_text in enumerate(text_chunks):
            result.append(
                DocumentChunk(
                    text=chunk_text,
                    metadata={
                        "doc_id": document.doc_id,
                        "file_name": document.file_name,
                        "source": document.source,
                        "chunk_index": idx,
                        "modified_time": document.modified_time,
                    },
                )
            )
        logger.info(
            "Processed '%s' into %d chunk(s).",
            document.file_name,
            len(result),
        )
        return result

    def process_documents(self, documents: list[DriveDocument]) -> list[DocumentChunk]:
        """Process a list of DriveDocuments into DocumentChunks."""
        all_chunks: list[DocumentChunk] = []
        for doc in documents:
            all_chunks.extend(self.process_document(doc))
        return all_chunks
