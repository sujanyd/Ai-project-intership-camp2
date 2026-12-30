from contextlib import asynccontextmanager
import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import router
from app.config import Settings, get_settings
from app.connectors.drive import GoogleDriveConnector
from app.embedding.embedder import Embedder
from app.embedding.image_embedder import ImageEmbedder
from app.llm.answer_generator import AnswerGenerator
from app.processing.document_processor import DocumentProcessor
from app.processing.image_processor import ImageProcessor
from app.search.image_store import ImageVectorStore
from app.search.vector_store import FAISSVectorStore

STATIC_DIR = Path(__file__).resolve().parent / "static"


def configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application with all multimodal RAG components."""
    cfg = settings or get_settings()
    cfg.ensure_directories()
    configure_logging(cfg.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = cfg
        app.state.drive_connector = GoogleDriveConnector(cfg)
        app.state.document_processor = DocumentProcessor(
            chunk_size=cfg.chunk_size,
            chunk_overlap=cfg.chunk_overlap,
        )
        app.state.image_processor = ImageProcessor()
        app.state.embedder = Embedder(
            model_name=cfg.embedding_model_name,
            batch_size=cfg.embedding_batch_size,
        )
        app.state.image_embedder = ImageEmbedder(
            model_name=cfg.clip_model_name,
        )
        app.state.vector_store = FAISSVectorStore(index_dir=cfg.index_path)
        app.state.image_store = ImageVectorStore(index_dir=cfg.image_index_path)
        app.state.answer_generator = AnswerGenerator(cfg)
        yield

    app = FastAPI(
        title=cfg.app_name,
        version="2.0.0",
        description="Multimodal Retrieval-Augmented Generation (RAG) system over Google Drive documents and images.",
        lifespan=lifespan,
    )
    app.include_router(router)

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

        @app.get("/", include_in_schema=False)
        def serve_frontend() -> FileResponse:
            return FileResponse(STATIC_DIR / "index.html")

    return app


app = create_app()
