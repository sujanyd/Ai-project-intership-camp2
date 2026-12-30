from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Any, Protocol

from PIL import Image, UnidentifiedImageError

from app.connectors.drive import DriveDocument
from app.processing.document_processor import DocumentChunk

logger = logging.getLogger(__name__)


class ImageProcessingError(Exception):
    """Raised when image validation, metadata extraction, or vision analysis fails."""


class VisionAnalyzerProtocol(Protocol):
    """Protocol for vision-capable image analysis."""

    def analyze_image(self, image_path: Path, file_name: str) -> dict[str, Any]:
        ...


@dataclass(frozen=True)
class ProcessedImage:
    """Represents a validated image with extracted dimensions and vision metadata."""

    file_id: str
    file_name: str
    local_path: Path
    metadata: dict[str, Any]

    def to_searchable_chunk(self) -> DocumentChunk:
        """Convert image description, OCR text, and summary into a searchable text chunk."""
        parts = [f"Image file: {self.file_name}"]
        if self.metadata.get("description"):
            parts.append(f"Description: {self.metadata['description']}")
        if self.metadata.get("visual_summary"):
            parts.append(f"Visual Summary: {self.metadata['visual_summary']}")
        if self.metadata.get("objects"):
            objs = ", ".join(str(o) for o in self.metadata["objects"])
            parts.append(f"Visible Objects: {objs}")
        if self.metadata.get("ocr_text"):
            parts.append(f"Visible Text (OCR): {self.metadata['ocr_text']}")

        return DocumentChunk(
            text="\n".join(parts),
            metadata={
                "doc_id": self.file_id,
                "file_name": self.file_name,
                "source": self.metadata.get("source", "gdrive"),
                "file_type": "image",
                "chunk_index": 0,
                "modified_time": self.metadata.get("modified_time"),
                "web_view_link": self.metadata.get("web_view_link"),
            },
        )


class ImageProcessor:
    """Validates downloaded images, extracts dimensions, and runs vision understanding."""

    def extract_dimensions(self, image_path: Path) -> tuple[int, int, str]:
        """Return (width, height, format) for a local image file."""
        if not image_path.exists():
            raise ImageProcessingError(f"Image file not found: '{image_path}'.")

        try:
            with Image.open(image_path) as img:
                width, height = img.size
                fmt = (img.format or image_path.suffix.lstrip(".")).upper()
                return width, height, fmt
        except (UnidentifiedImageError, OSError) as exc:
            raise ImageProcessingError(f"Invalid or corrupted image '{image_path}': {exc}") from exc

    def process_image(
        self,
        document: DriveDocument,
        vision_analyzer: VisionAnalyzerProtocol | None = None,
    ) -> ProcessedImage:
        """Extract dimensions and vision-based understanding for one Drive image."""
        width, height, fmt = self.extract_dimensions(document.local_path)

        vision_data: dict[str, Any] = {
            "description": f"Image file {document.file_name} ({width}x{height} {fmt}).",
            "objects": [],
            "ocr_text": "",
            "visual_summary": "",
        }
        if vision_analyzer is not None:
            vision_data = vision_analyzer.analyze_image(document.local_path, document.file_name)

        metadata: dict[str, Any] = {
            "file_id": document.doc_id,
            "file_name": document.file_name,
            "source": document.source,
            "file_type": "image",
            "image_format": fmt,
            "description": vision_data.get("description", ""),
            "ocr_text": vision_data.get("ocr_text", ""),
            "objects": vision_data.get("objects", []),
            "visual_summary": vision_data.get("visual_summary", ""),
            "width": width,
            "height": height,
            "local_path": str(document.local_path),
            "web_view_link": document.web_view_link,
            "modified_time": document.modified_time,
            "folder_path": document.folder_path,
        }

        logger.info(
            "Processed image '%s' (%dx%d %s).",
            document.file_name,
            width,
            height,
            fmt,
        )
        return ProcessedImage(
            file_id=document.doc_id,
            file_name=document.file_name,
            local_path=document.local_path,
            metadata=metadata,
        )
