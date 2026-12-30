import base64
from dataclasses import dataclass, field
import json
import logging
import mimetypes
from pathlib import Path
from typing import Any

from openai import OpenAI, OpenAIError

from app.config import Settings
from app.search.image_store import ImageSearchResult
from app.search.vector_store import SearchResult

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a helpful AI assistant answering questions strictly based on the provided company documents and images from Google Drive.

Rules:
1. Use ONLY the information explicitly present in the provided document excerpts, image metadata/OCR, and attached images.
2. Do NOT invent, assume, or extrapolate facts, policies, numbers, or procedures that are not in the retrieved evidence.
3. If the provided evidence does not contain enough information to answer the question, clearly state: "I could not find the answer to this question in the available documents or images."
4. Cite the relevant source filenames naturally when helpful, and keep your answer clear, concise, and accurate."""

IMAGE_ANALYSIS_PROMPT = """Analyze this image carefully so it can be indexed for multimodal search and question answering.
Return a JSON object with exactly these keys:
- "description": A detailed, specific description of what the image shows (layout, UI elements, architecture components, people, data trends, etc.). Do not write generic filler.
- "objects": A JSON array of strings naming the important visible objects, UI components, icons, or diagram nodes.
- "ocr_text": All visible text transcribed accurately from the image (empty string "" if no text is visible).
- "visual_summary": If the image is a chart, diagram, screenshot, or flowchart, summarize its structure, flow, or key takeaways (empty string "" if not applicable)."""


class AnswerGenerationError(Exception):
    """Raised when LLM answer generation or vision analysis fails."""


@dataclass(frozen=True)
class AnswerResult:
    """Generated answer and the unique source document names used."""

    answer: str
    sources: list[str]


@dataclass(frozen=True)
class MultimodalAnswerResult:
    """Generated multimodal answer with source names and rich source metadata."""

    answer: str
    sources: list[str]
    source_details: list[dict[str, Any]] = field(default_factory=list)


def _encode_image_data_url(image_path: Path) -> str:
    mime_type, _ = mimetypes.guess_type(str(image_path))
    if not mime_type:
        mime_type = "image/png"
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{b64}"


class AnswerGenerator:
    """Generates grounded answers and vision-based image analyses using an LLM."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._client: OpenAI | None = None

    def _get_client(self) -> OpenAI:
        if not self.settings.openai_api_key and not self.settings.openai_base_url:
            raise AnswerGenerationError(
                "OPENAI_API_KEY is not configured. Set it in your .env file (or set OPENAI_BASE_URL for Ollama)."
            )
        if self._client is None:
            kwargs: dict[str, str] = {
                "api_key": self.settings.openai_api_key or "ollama",
            }
            if self.settings.openai_base_url:
                kwargs["base_url"] = self.settings.openai_base_url
            self._client = OpenAI(**kwargs)
        return self._client

    @staticmethod
    def _build_context(results: list[SearchResult]) -> tuple[str, list[str]]:
        context_blocks: list[str] = []
        sources: list[str] = []
        seen_sources: set[str] = set()

        for idx, item in enumerate(results, start=1):
            file_name = str(item.metadata.get("file_name", "unknown"))
            if file_name not in seen_sources:
                seen_sources.add(file_name)
                sources.append(file_name)
            context_blocks.append(
                f"[Excerpt {idx} | Source: {file_name} | Relevance: {item.score:.3f}]\n{item.text}"
            )

        return "\n\n---\n\n".join(context_blocks), sources

    def analyze_image(self, image_path: Path, file_name: str) -> dict[str, Any]:
        """Use a vision-capable LLM to extract description, objects, OCR text, and visual summary."""
        if not image_path.exists():
            raise AnswerGenerationError(f"Image file not found for analysis: '{image_path}'.")

        client = self._get_client()
        data_url = _encode_image_data_url(image_path)

        try:
            response = client.chat.completions.create(
                model=self.settings.openai_vision_model or self.settings.openai_model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": f"Filename: {file_name}\n\n{IMAGE_ANALYSIS_PROMPT}",
                            },
                            {
                                "type": "image_url",
                                "image_url": {"url": data_url, "detail": "high"},
                            },
                        ],
                    }
                ],
                response_format={"type": "json_object"},
                temperature=0.1,
                max_tokens=700,
            )
            raw_content = (response.choices[0].message.content or "{}").strip()
            if raw_content.startswith("```"):
                raw_content = raw_content.strip("`")
                if raw_content.startswith("json"):
                    raw_content = raw_content[4:].strip()
            parsed = json.loads(raw_content)
            return {
                "description": str(parsed.get("description", "")).strip(),
                "objects": list(parsed.get("objects", [])) if isinstance(parsed.get("objects"), list) else [],
                "ocr_text": str(parsed.get("ocr_text", "")).strip(),
                "visual_summary": str(parsed.get("visual_summary", "")).strip(),
            }
        except OpenAIError as exc:
            raise AnswerGenerationError(f"Vision API error analyzing '{file_name}': {exc}") from exc
        except (json.JSONDecodeError, ValueError) as exc:
            logger.warning("Vision response for '%s' was not valid JSON: %s", file_name, exc)
            return {
                "description": f"Visual content of {file_name}.",
                "objects": [],
                "ocr_text": "",
                "visual_summary": "",
            }

    def generate_answer(self, query: str, results: list[SearchResult]) -> AnswerResult:
        """Generate a grounded answer from retrieved text chunks."""
        if not results:
            return AnswerResult(
                answer="I could not find relevant information in the available documents.",
                sources=[],
            )

        context_text, sources = self._build_context(results)
        user_prompt = (
            f"Context from Google Drive documents:\n\n{context_text}\n\n"
            f"Question: {query}\n\n"
            "Answer the question using only the context above."
        )

        client = self._get_client()
        try:
            response = client.chat.completions.create(
                model=self.settings.openai_model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=self.settings.llm_temperature,
                max_tokens=self.settings.llm_max_tokens,
            )
            answer_text = (response.choices[0].message.content or "").strip()
            if not answer_text:
                answer_text = "I could not find relevant information in the available documents."
            return AnswerResult(answer=answer_text, sources=sources)
        except OpenAIError as exc:
            raise AnswerGenerationError(f"LLM API error: {exc}") from exc
        except Exception as exc:
            raise AnswerGenerationError(f"Unexpected error generating answer: {exc}") from exc

    def generate_multimodal_answer(
        self,
        query: str,
        text_results: list[SearchResult],
        image_results: list[ImageSearchResult],
    ) -> MultimodalAnswerResult:
        """Generate a grounded answer using text chunks, image metadata, and actual images."""
        if not text_results and not image_results:
            return MultimodalAnswerResult(
                answer="I could not find relevant information in the available documents or images.",
                sources=[],
                source_details=[],
            )

        # If no images were retrieved, use the standard text path and build source_details
        if not image_results:
            text_answer = self.generate_answer(query=query, results=text_results)
            details = self._collect_source_details(text_results, [])
            return MultimodalAnswerResult(
                answer=text_answer.answer,
                sources=text_answer.sources,
                source_details=details,
            )

        context_parts: list[str] = []
        if text_results:
            text_ctx, _ = self._build_context(text_results)
            context_parts.append(f"Document & Text Excerpts:\n\n{text_ctx}")

        image_ctx_blocks: list[str] = []
        user_content: list[dict[str, Any]] = []
        attached_images = 0

        for idx, img_res in enumerate(image_results, start=1):
            meta = img_res.metadata
            image_ctx_blocks.append(
                f"[Image {idx} | Filename: {img_res.file_name} | Relevance: {img_res.score:.3f}]\n"
                f"Description: {meta.get('description', '')}\n"
                f"OCR Text: {meta.get('ocr_text', '')}\n"
                f"Visual Summary: {meta.get('visual_summary', '')}"
            )

        context_parts.append("Retrieved Images:\n\n" + "\n\n---\n\n".join(image_ctx_blocks))

        user_content.append(
            {
                "type": "text",
                "text": (
                    "\n\n".join(context_parts)
                    + f"\n\nQuestion: {query}\n\n"
                    "Answer the question using only the retrieved document excerpts, "
                    "image metadata, and the attached images."
                ),
            }
        )

        # Attach actual image bytes to the vision model (up to 4 images)
        for img_res in image_results[:4]:
            local_path_str = img_res.metadata.get("local_path")
            if not local_path_str:
                continue
            local_path = Path(local_path_str)
            if local_path.exists():
                user_content.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": _encode_image_data_url(local_path),
                            "detail": "auto",
                        },
                    }
                )
                attached_images += 1

        source_details = self._collect_source_details(text_results, image_results)
        sources = [item["file_name"] for item in source_details]

        client = self._get_client()
        model_name = (
            self.settings.openai_vision_model or self.settings.openai_model
            if attached_images > 0
            else self.settings.openai_model
        )
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                ],
                temperature=self.settings.llm_temperature,
                max_tokens=self.settings.llm_max_tokens,
            )
            answer_text = (response.choices[0].message.content or "").strip()
            if not answer_text:
                answer_text = "I could not find relevant information in the available documents or images."
            return MultimodalAnswerResult(
                answer=answer_text,
                sources=sources,
                source_details=source_details,
            )
        except OpenAIError as exc:
            raise AnswerGenerationError(f"Multimodal LLM API error: {exc}") from exc
        except Exception as exc:
            raise AnswerGenerationError(f"Unexpected error generating multimodal answer: {exc}") from exc

    @staticmethod
    def _collect_source_details(
        text_results: list[SearchResult],
        image_results: list[ImageSearchResult],
    ) -> list[dict[str, Any]]:
        details: list[dict[str, Any]] = []
        seen_names: set[str] = set()

        for img in image_results:
            if img.file_name in seen_names:
                continue
            seen_names.add(img.file_name)
            meta = img.metadata
            details.append(
                {
                    "file_id": img.file_id,
                    "file_name": img.file_name,
                    "file_type": "image",
                    "description": meta.get("description", ""),
                    "ocr_text": meta.get("ocr_text", ""),
                    "image_url": f"/api/images/{img.file_id}",
                    "web_view_link": meta.get("web_view_link"),
                    "score": round(img.score, 4),
                }
            )

        for item in text_results:
            meta = item.metadata
            file_name = str(meta.get("file_name", "unknown"))
            if file_name in seen_names:
                continue
            seen_names.add(file_name)
            file_type = str(meta.get("file_type", "document"))
            doc_id = str(meta.get("doc_id", ""))
            details.append(
                {
                    "file_id": doc_id,
                    "file_name": file_name,
                    "file_type": file_type,
                    "description": None,
                    "ocr_text": None,
                    "image_url": f"/api/images/{doc_id}" if file_type == "image" and doc_id else None,
                    "web_view_link": meta.get("web_view_link"),
                    "score": round(item.score, 4),
                }
            )

        return details
