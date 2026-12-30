from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Highwatch AI - Multimodal Google Drive RAG"
    log_level: str = "INFO"

    # Google Drive backend settings
    google_auth_mode: Literal["service_account", "oauth"] = "service_account"
    google_service_account_file: str = "credentials/service_account.json"
    google_oauth_client_secrets_file: str = "credentials/client_secret.json"
    google_oauth_token_file: str = "credentials/token.json"
    google_drive_folder_id: str | None = None

    # Google Picker & Frontend OAuth settings
    google_oauth_client_id: str = ""
    google_api_key: str = ""

    # Local storage paths
    data_dir: str = "data"
    raw_docs_dir: str = "data/raw"
    raw_images_dir: str = "data/raw/images"
    index_dir: str = "data/index"
    image_index_dir: str = "data/index/images"

    # Chunking parameters
    chunk_size: int = Field(default=800, ge=100, le=4000)
    chunk_overlap: int = Field(default=150, ge=0, le=1000)

    # Text embedding model
    embedding_model_name: str = "all-MiniLM-L6-v2"
    embedding_batch_size: int = Field(default=32, ge=1, le=256)

    # Image embedding model (CLIP)
    clip_model_name: str = "clip-ViT-B-32"

    # Vector retrieval
    top_k_results: int = Field(default=5, ge=1, le=20)
    min_similarity_score: float = Field(default=0.25, ge=0.0, le=1.0)
    top_k_images: int = Field(default=4, ge=1, le=20)
    min_image_similarity_score: float = Field(default=0.20, ge=0.0, le=1.0)

    # LLM & Vision configuration
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    openai_vision_model: str = "gpt-4o-mini"
    openai_base_url: str = ""
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=900, ge=64, le=4096)

    @property
    def raw_docs_path(self) -> Path:
        return Path(self.raw_docs_dir)

    @property
    def raw_images_path(self) -> Path:
        return Path(self.raw_images_dir)

    @property
    def index_path(self) -> Path:
        return Path(self.index_dir)

    @property
    def image_index_path(self) -> Path:
        return Path(self.image_index_dir)

    def ensure_directories(self) -> None:
        """Create required local storage directories if they do not exist."""
        self.raw_docs_path.mkdir(parents=True, exist_ok=True)
        self.raw_images_path.mkdir(parents=True, exist_ok=True)
        self.index_path.mkdir(parents=True, exist_ok=True)
        self.image_index_path.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    settings = Settings()
    settings.ensure_directories()
    return settings
