import logging
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Body, Depends, HTTPException, Request, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.config import Settings, get_settings
from app.connectors.drive import (
    SUPPORTED_MIME_TYPES,
    DriveConnectorError,
    GoogleDriveConnector,
    classify_mime_type,
)
from app.embedding.embedder import Embedder, EmbedderError
from app.embedding.image_embedder import ImageEmbedder, ImageEmbedderError
from app.llm.answer_generator import AnswerGenerationError, AnswerGenerator
from app.processing.document_processor import DocumentChunk, DocumentProcessingError, DocumentProcessor
from app.processing.image_processor import ImageProcessingError, ImageProcessor, ProcessedImage
from app.search.image_store import ImageSearchResult, ImageStoreError, ImageVectorStore
from app.search.vector_store import FAISSVectorStore, SearchResult, VectorStoreError

logger = logging.getLogger(__name__)

router = APIRouter()


class SyncDriveRequest(BaseModel):
    folder_id: str | None = Field(
        default=None,
        description="Optional Google Drive folder ID to override GOOGLE_DRIVE_FOLDER_ID.",
    )
    incremental: bool = Field(
        default=True,
        description="When true, only new or modified files are re-downloaded and re-indexed.",
    )


class SyncDriveResponse(BaseModel):
    status: str
    documents_found: int
    documents_processed: int
    documents_skipped: int
    documents_removed: int
    chunks_indexed: int
    total_chunks_in_index: int
    files: list[str]


class ResolveSelectionRequest(BaseModel):
    item_ids: list[str] = Field(..., min_length=1, description="Selected Google Drive file or folder IDs.")
    access_token: str | None = Field(default=None, description="Google OAuth 2.0 access token from browser.")


class ResolvedDriveItem(BaseModel):
    file_id: str
    file_name: str
    mime_type: str
    category: str
    size: int | None = None
    thumbnail_link: str | None = None
    web_view_link: str | None = None
    folder_path: str = ""
    modified_time: str | None = None


class ResolveSelectionResponse(BaseModel):
    items: list[ResolvedDriveItem]
    total_items: int


class SyncSelectedRequest(BaseModel):
    item_ids: list[str] = Field(..., min_length=1, description="Selected Drive file/folder IDs to sync.")
    access_token: str | None = Field(default=None, description="Google OAuth 2.0 access token from browser.")
    incremental: bool = Field(default=True, description="Skip unchanged files already indexed.")


class SyncSelectedResponse(BaseModel):
    status: str
    total_selected: int
    documents_downloaded: int
    images_downloaded: int
    documents_processed: int
    images_processed: int
    documents_skipped: int
    images_skipped: int
    chunks_created: int
    embeddings_generated: int
    failures: int
    failure_details: list[str] = Field(default_factory=list)
    total_chunks_in_index: int
    total_images_in_index: int


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1, description="User question to answer from indexed documents/images.")
    top_k: int | None = Field(default=None, ge=1, le=20, description="Optional override for retrieved text chunks.")
    top_k_images: int | None = Field(default=None, ge=0, le=10, description="Optional override for retrieved images.")
    file_name: str | None = Field(default=None, description="Optional file name filter for retrieval.")


class SourceDetail(BaseModel):
    file_id: str = ""
    file_name: str
    file_type: str = "document"
    description: str | None = None
    ocr_text: str | None = None
    image_url: str | None = None
    web_view_link: str | None = None
    score: float = 0.0


class AskResponse(BaseModel):
    answer: str
    sources: list[str]
    source_details: list[SourceDetail] = Field(default_factory=list)


class ImageSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Natural-language image search query.")
    top_k: int = Field(default=5, ge=1, le=20)


class ImageSearchItem(BaseModel):
    file_id: str
    file_name: str
    description: str = ""
    ocr_text: str = ""
    visual_summary: str = ""
    width: int | None = None
    height: int | None = None
    image_url: str
    web_view_link: str | None = None
    score: float


class ImageSearchResponse(BaseModel):
    results: list[ImageSearchItem]


class HealthResponse(BaseModel):
    status: str
    indexed_documents: int
    indexed_chunks: int
    indexed_images: int


class PublicConfigResponse(BaseModel):
    google_oauth_client_id: str
    google_api_key: str
    supported_mime_types: list[str]
    picker_configured: bool


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_drive_connector(request: Request) -> GoogleDriveConnector:
    return request.app.state.drive_connector


def get_document_processor(request: Request) -> DocumentProcessor:
    return request.app.state.document_processor


def get_image_processor(request: Request) -> ImageProcessor:
    return request.app.state.image_processor


def get_embedder(request: Request) -> Embedder:
    return request.app.state.embedder


def get_image_embedder(request: Request) -> ImageEmbedder:
    return request.app.state.image_embedder


def get_vector_store(request: Request) -> FAISSVectorStore:
    return request.app.state.vector_store


def get_image_store(request: Request) -> ImageVectorStore:
    return request.app.state.image_store


def get_answer_generator(request: Request) -> AnswerGenerator:
    return request.app.state.answer_generator


@router.get("/health", response_model=HealthResponse, tags=["System"])
def health_check(
    vector_store: Annotated[FAISSVectorStore, Depends(get_vector_store)],
    image_store: Annotated[ImageVectorStore, Depends(get_image_store)],
) -> HealthResponse:
    """Return service health and current text/image index statistics."""
    manifest = vector_store.get_indexed_doc_manifest()
    return HealthResponse(
        status="ok",
        indexed_documents=len(manifest),
        indexed_chunks=vector_store.total_chunks,
        indexed_images=image_store.total_images,
    )


@router.get("/api/config", response_model=PublicConfigResponse, tags=["System"])
def get_public_config(
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> PublicConfigResponse:
    """Return non-secret OAuth/Picker configuration needed by the frontend."""
    configured = bool(settings.google_oauth_client_id and settings.google_api_key)
    return PublicConfigResponse(
        google_oauth_client_id=settings.google_oauth_client_id,
        google_api_key=settings.google_api_key,
        supported_mime_types=list(SUPPORTED_MIME_TYPES.keys()),
        picker_configured=configured,
    )


@router.post("/api/drive/resolve-selection", response_model=ResolveSelectionResponse, tags=["Drive"])
def resolve_drive_selection(
    payload: ResolveSelectionRequest,
    drive_connector: Annotated[GoogleDriveConnector, Depends(get_drive_connector)],
) -> ResolveSelectionResponse:
    """Expand selected Google Drive file and folder IDs (including nested folders) into supported files."""
    try:
        expanded = drive_connector.expand_selected_items(
            item_ids=payload.item_ids,
            access_token=payload.access_token,
        )
    except DriveConnectorError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc

    items = [
        ResolvedDriveItem(
            file_id=meta["id"],
            file_name=meta["name"],
            mime_type=meta["mimeType"],
            category=meta.get("category") or classify_mime_type(meta["mimeType"]) or "document",
            size=int(meta["size"]) if meta.get("size") is not None else None,
            thumbnail_link=meta.get("thumbnailLink"),
            web_view_link=meta.get("webViewLink"),
            folder_path=meta.get("folderPath", ""),
            modified_time=meta.get("modifiedTime"),
        )
        for meta in expanded
    ]
    return ResolveSelectionResponse(items=items, total_items=len(items))


@router.post("/api/sync-selected", response_model=SyncSelectedResponse, tags=["Sync"])
def sync_selected_items(
    payload: SyncSelectedRequest,
    drive_connector: Annotated[GoogleDriveConnector, Depends(get_drive_connector)],
    doc_processor: Annotated[DocumentProcessor, Depends(get_document_processor)],
    image_processor: Annotated[ImageProcessor, Depends(get_image_processor)],
    embedder: Annotated[Embedder, Depends(get_embedder)],
    image_embedder: Annotated[ImageEmbedder, Depends(get_image_embedder)],
    vector_store: Annotated[FAISSVectorStore, Depends(get_vector_store)],
    image_store: Annotated[ImageVectorStore, Depends(get_image_store)],
    answer_generator: Annotated[AnswerGenerator, Depends(get_answer_generator)],
) -> SyncSelectedResponse:
    """Download, process, embed, and index user-selected Drive documents and images."""
    try:
        expanded = drive_connector.expand_selected_items(
            item_ids=payload.item_ids,
            access_token=payload.access_token,
        )
    except DriveConnectorError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

    all_indexed_docs = vector_store.get_indexed_doc_manifest()
    all_indexed_imgs = image_store.get_indexed_image_manifest()
    doc_manifest = all_indexed_docs if payload.incremental else {}
    img_manifest = all_indexed_imgs if payload.incremental else {}
    selected_ids = {meta["id"] for meta in expanded}
    removed_text_doc_ids = set(all_indexed_docs.keys()) - selected_ids
    removed_image_ids = set(all_indexed_imgs.keys()) - selected_ids

    docs_downloaded = 0
    images_downloaded = 0
    docs_processed = 0
    images_processed = 0
    docs_skipped = 0
    images_skipped = 0
    failures: list[str] = []

    new_text_chunks: list[DocumentChunk] = []
    updated_text_doc_ids: set[str] = set()
    new_processed_images: list[ProcessedImage] = []
    updated_image_ids: set[str] = set()

    for meta in expanded:
        file_id = meta["id"]
        file_name = meta["name"]
        mod_time = meta.get("modifiedTime")
        category = meta.get("category") or classify_mime_type(meta["mimeType"])

        if category == "document":
            if payload.incremental and file_id in doc_manifest and doc_manifest[file_id] == mod_time:
                docs_skipped += 1
                continue
            try:
                drive_doc = drive_connector.download_file(
                    meta,
                    access_token=payload.access_token,
                    skip_if_unchanged=payload.incremental,
                )
                docs_downloaded += 1
                chunks = doc_processor.process_document(drive_doc)
                new_text_chunks.extend(chunks)
                updated_text_doc_ids.add(file_id)
                docs_processed += 1
            except (DriveConnectorError, DocumentProcessingError) as exc:
                failures.append(f"{file_name}: {exc}")

        elif category == "image":
            if payload.incremental and file_id in img_manifest and img_manifest[file_id] == mod_time:
                images_skipped += 1
                continue
            try:
                drive_img = drive_connector.download_file(
                    meta,
                    access_token=payload.access_token,
                    skip_if_unchanged=payload.incremental,
                )
                images_downloaded += 1
                processed_img = image_processor.process_image(
                    drive_img,
                    vision_analyzer=answer_generator,
                )
                new_processed_images.append(processed_img)
                updated_image_ids.add(file_id)
                # Also index image description + OCR into text FAISS store for OCR/text search
                new_text_chunks.append(processed_img.to_searchable_chunk())
                updated_text_doc_ids.add(file_id)
                images_processed += 1
            except (DriveConnectorError, ImageProcessingError, AnswerGenerationError) as exc:
                failures.append(f"{file_name}: {exc}")

    embeddings_generated = 0
    try:
        if new_text_chunks or updated_text_doc_ids or removed_text_doc_ids:
            text_embeddings = embedder.embed_texts([c.text for c in new_text_chunks])
            vector_store.upsert_chunks(
                chunks=new_text_chunks,
                embeddings=text_embeddings,
                remove_doc_ids=updated_text_doc_ids | removed_text_doc_ids,
            )
            embeddings_generated += len(new_text_chunks)

        if new_processed_images or updated_image_ids or removed_image_ids:
            img_embeddings = image_embedder.embed_images([img.local_path for img in new_processed_images])
            image_store.upsert_images(
                images=new_processed_images,
                embeddings=img_embeddings,
                remove_file_ids=updated_image_ids | removed_image_ids,
            )
            embeddings_generated += len(new_processed_images)
    except (EmbedderError, ImageEmbedderError, VectorStoreError, ImageStoreError) as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc

    return SyncSelectedResponse(
        status="success" if not failures else "partial_success",
        total_selected=len(expanded),
        documents_downloaded=docs_downloaded,
        images_downloaded=images_downloaded,
        documents_processed=docs_processed,
        images_processed=images_processed,
        documents_skipped=docs_skipped,
        images_skipped=images_skipped,
        chunks_created=len(new_text_chunks),
        embeddings_generated=embeddings_generated,
        failures=len(failures),
        failure_details=failures,
        total_chunks_in_index=vector_store.total_chunks,
        total_images_in_index=image_store.total_images,
    )


@router.post("/sync-drive", response_model=SyncDriveResponse, tags=["Sync"])
def sync_drive(
    drive_connector: Annotated[GoogleDriveConnector, Depends(get_drive_connector)],
    processor: Annotated[DocumentProcessor, Depends(get_document_processor)],
    embedder: Annotated[Embedder, Depends(get_embedder)],
    vector_store: Annotated[FAISSVectorStore, Depends(get_vector_store)],
    payload: SyncDriveRequest = Body(default_factory=SyncDriveRequest),
) -> SyncDriveResponse:
    """Fetch documents from Google Drive, extract text, chunk, embed, and index in FAISS."""
    try:
        file_metas = drive_connector.list_supported_files(folder_id=payload.folder_id)
    except DriveConnectorError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc

    existing_manifest = vector_store.get_indexed_doc_manifest() if payload.incremental else {}
    drive_ids = {meta["id"] for meta in file_metas}
    removed_doc_ids = set(existing_manifest.keys()) - drive_ids

    files_to_process = []
    skipped_count = 0
    for meta in file_metas:
        doc_id = meta["id"]
        mod_time = meta.get("modifiedTime")
        if payload.incremental and doc_id in existing_manifest and existing_manifest[doc_id] == mod_time:
            skipped_count += 1
        else:
            files_to_process.append(meta)

    try:
        downloaded_docs = [drive_connector.download_file(meta) for meta in files_to_process]
        chunks = processor.process_documents(downloaded_docs)

        if payload.incremental:
            if chunks or removed_doc_ids:
                texts = [chunk.text for chunk in chunks]
                embeddings = embedder.embed_texts(texts)
                updated_ids = {doc.doc_id for doc in downloaded_docs}
                vector_store.upsert_chunks(
                    chunks=chunks,
                    embeddings=embeddings,
                    remove_doc_ids=removed_doc_ids | updated_ids,
                )
        else:
            texts = [chunk.text for chunk in chunks]
            embeddings = embedder.embed_texts(texts)
            vector_store.rebuild(chunks=chunks, embeddings=embeddings)

    except DriveConnectorError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc
    except (DocumentProcessingError, EmbedderError, VectorStoreError) as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc

    return SyncDriveResponse(
        status="success",
        documents_found=len(file_metas),
        documents_processed=len(downloaded_docs),
        documents_skipped=skipped_count,
        documents_removed=len(removed_doc_ids),
        chunks_indexed=len(chunks),
        total_chunks_in_index=vector_store.total_chunks,
        files=[meta["name"] for meta in file_metas],
    )


@router.post("/api/search-images", response_model=ImageSearchResponse, tags=["RAG"])
def search_images(
    payload: ImageSearchRequest,
    settings: Annotated[Settings, Depends(get_app_settings)],
    image_embedder: Annotated[ImageEmbedder, Depends(get_image_embedder)],
    image_store: Annotated[ImageVectorStore, Depends(get_image_store)],
) -> ImageSearchResponse:
    """Search indexed images using a natural-language query via CLIP."""
    if image_store.is_empty:
        return ImageSearchResponse(results=[])

    try:
        query_vec = image_embedder.embed_query(payload.query)
        hits = image_store.search(
            query_embedding=query_vec,
            top_k=payload.top_k,
            min_score=settings.min_image_similarity_score,
        )
    except (ImageEmbedderError, ImageStoreError) as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc

    return ImageSearchResponse(
        results=[
            ImageSearchItem(
                file_id=hit.file_id,
                file_name=hit.file_name,
                description=hit.metadata.get("description", ""),
                ocr_text=hit.metadata.get("ocr_text", ""),
                visual_summary=hit.metadata.get("visual_summary", ""),
                width=hit.metadata.get("width"),
                height=hit.metadata.get("height"),
                image_url=f"/api/images/{hit.file_id}",
                web_view_link=hit.metadata.get("web_view_link"),
                score=round(hit.score, 4),
            )
            for hit in hits
        ]
    )


@router.get("/api/images/{file_id}", tags=["RAG"])
def serve_indexed_image(
    file_id: str,
    image_store: Annotated[ImageVectorStore, Depends(get_image_store)],
) -> FileResponse:
    """Serve a downloaded local image file for frontend preview."""
    meta = image_store.get_by_file_id(file_id)
    if not meta or not meta.get("local_path"):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image not found.")

    local_path = Path(meta["local_path"])
    if not local_path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image file missing on disk.")

    return FileResponse(path=local_path, filename=meta.get("file_name"))


@router.post("/ask", response_model=AskResponse, tags=["RAG"])
def ask_question(
    payload: AskRequest,
    settings: Annotated[Settings, Depends(get_app_settings)],
    embedder: Annotated[Embedder, Depends(get_embedder)],
    image_embedder: Annotated[ImageEmbedder, Depends(get_image_embedder)],
    vector_store: Annotated[FAISSVectorStore, Depends(get_vector_store)],
    image_store: Annotated[ImageVectorStore, Depends(get_image_store)],
    answer_generator: Annotated[AnswerGenerator, Depends(get_answer_generator)],
) -> AskResponse:
    """Answer a user question using retrieved documents and/or images."""
    query = payload.query.strip()
    if not query:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Query must not be empty.",
        )

    if vector_store.is_empty and image_store.is_empty:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The knowledge base is empty. Sync documents or images first.",
        )

    top_k = payload.top_k or settings.top_k_results
    top_k_images = payload.top_k_images if payload.top_k_images is not None else settings.top_k_images

    try:
        text_results: list[SearchResult] = []
        if not vector_store.is_empty:
            query_embedding = embedder.embed_query(query)
            text_results = vector_store.search(
                query_embedding=query_embedding,
                top_k=top_k,
                min_score=settings.min_similarity_score,
                file_name_filter=payload.file_name,
            )
            # Fall back to top-K nearest chunks when strict threshold filters everything out
            # (e.g. broad summary queries like "what is inside this file?").
            if not text_results:
                text_results = vector_store.search(
                    query_embedding=query_embedding,
                    top_k=top_k,
                    min_score=-1.0,
                    file_name_filter=payload.file_name,
                )

        image_results: list[ImageSearchResult] = []
        seen_image_ids: set[str] = set()

        if not image_store.is_empty and top_k_images > 0:
            clip_query = image_embedder.embed_query(query)
            clip_hits = image_store.search(
                query_embedding=clip_query,
                top_k=top_k_images,
                min_score=settings.min_image_similarity_score,
            )
            for hit in clip_hits:
                if payload.file_name and hit.file_name != payload.file_name:
                    continue
                image_results.append(hit)
                seen_image_ids.add(hit.file_id)

        # Also promote any image whose OCR/description chunk matched in text search
        for txt_hit in text_results:
            if txt_hit.metadata.get("file_type") == "image":
                img_id = txt_hit.metadata.get("doc_id")
                if img_id and img_id not in seen_image_ids:
                    img_meta = image_store.get_by_file_id(img_id)
                    if img_meta:
                        image_results.append(
                            ImageSearchResult(
                                file_id=img_id,
                                file_name=img_meta["file_name"],
                                metadata=img_meta,
                                score=txt_hit.score,
                            )
                        )
                        seen_image_ids.add(img_id)

        mm_result = answer_generator.generate_multimodal_answer(
            query=query,
            text_results=text_results,
            image_results=image_results,
        )
    except (EmbedderError, ImageEmbedderError, VectorStoreError, ImageStoreError) as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc
    except AnswerGenerationError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc

    return AskResponse(
        answer=mm_result.answer,
        sources=mm_result.sources,
        source_details=[SourceDetail(**d) for d in mm_result.source_details],
    )
