from dataclasses import dataclass
import io
import json
import logging
from pathlib import Path
import re
from typing import Any

from google.auth.transport.requests import Request
from google.oauth2 import service_account
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaIoBaseDownload

from app.config import Settings

logger = logging.getLogger(__name__)

DRIVE_SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]

MIME_PDF = "application/pdf"
MIME_GDOC = "application/vnd.google-apps.document"
MIME_TXT = "text/plain"
MIME_FOLDER = "application/vnd.google-apps.folder"

SUPPORTED_DOCUMENT_MIME_TYPES = {
    MIME_PDF: ".pdf",
    MIME_GDOC: ".txt",  # Exported as plain text
    MIME_TXT: ".txt",
}

SUPPORTED_IMAGE_MIME_TYPES = {
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
    "image/gif": ".gif",
    "image/bmp": ".bmp",
    "image/tiff": ".tiff",
}

SUPPORTED_MIME_TYPES = {
    **SUPPORTED_DOCUMENT_MIME_TYPES,
    **SUPPORTED_IMAGE_MIME_TYPES,
}

DRIVE_FILE_FIELDS = (
    "id, name, mimeType, modifiedTime, size, thumbnailLink, webViewLink, parents"
)


class DriveConnectorError(Exception):
    """Raised when Google Drive authentication or file retrieval fails."""


@dataclass(frozen=True)
class DriveDocument:
    """Represents a document or image downloaded/exported from Google Drive."""

    doc_id: str
    file_name: str
    mime_type: str
    local_path: Path
    modified_time: str | None = None
    source: str = "gdrive"
    category: str = "document"
    size: int | None = None
    thumbnail_link: str | None = None
    web_view_link: str | None = None
    folder_path: str | None = None


def _sanitize_filename(name: str) -> str:
    """Replace characters unsafe for local filesystems."""
    cleaned = re.sub(r"[^\w.\- ]+", "_", name).strip()
    return cleaned or "untitled"


def classify_mime_type(mime_type: str) -> str | None:
    """Return 'document', 'image', or None if unsupported."""
    if mime_type in SUPPORTED_DOCUMENT_MIME_TYPES:
        return "document"
    if mime_type in SUPPORTED_IMAGE_MIME_TYPES:
        return "image"
    return None


class GoogleDriveConnector:
    """Connects to Google Drive, lists/expands supported documents & images, and downloads them."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._service: Any | None = None

    def _authenticate_service_account(self) -> Any:
        cred_path = Path(self.settings.google_service_account_file)
        if not cred_path.exists():
            raise DriveConnectorError(
                f"Service account credentials file not found at '{cred_path}'. "
                "Place your Google service account JSON key there or set GOOGLE_SERVICE_ACCOUNT_FILE."
            )
        try:
            return service_account.Credentials.from_service_account_file(
                str(cred_path),
                scopes=DRIVE_SCOPES,
            )
        except Exception as exc:
            raise DriveConnectorError(
                f"Failed to load service account credentials from '{cred_path}': {exc}"
            ) from exc

    def _authenticate_oauth(self) -> Any:
        token_path = Path(self.settings.google_oauth_token_file)
        client_secrets_path = Path(self.settings.google_oauth_client_secrets_file)
        creds: Credentials | None = None

        if token_path.exists():
            creds = Credentials.from_authorized_user_file(str(token_path), DRIVE_SCOPES)

        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                try:
                    creds.refresh(Request())
                except Exception as exc:
                    raise DriveConnectorError(f"Failed to refresh OAuth token: {exc}") from exc
            else:
                if not client_secrets_path.exists():
                    raise DriveConnectorError(
                        f"OAuth client secrets file not found at '{client_secrets_path}'. "
                        "Provide client_secret.json or switch GOOGLE_AUTH_MODE=service_account."
                    )
                flow = InstalledAppFlow.from_client_secrets_file(
                    str(client_secrets_path),
                    DRIVE_SCOPES,
                )
                creds = flow.run_local_server(port=0)

            token_path.parent.mkdir(parents=True, exist_ok=True)
            token_path.write_text(creds.to_json(), encoding="utf-8")

        return creds

    def get_service(self, access_token: str | None = None) -> Any:
        """Build a Google Drive v3 API client (using user OAuth token if provided)."""
        if access_token:
            try:
                creds = Credentials(token=access_token)
                return build("drive", "v3", credentials=creds, cache_discovery=False)
            except Exception as exc:
                raise DriveConnectorError(
                    f"Failed to initialize Google Drive client with OAuth token: {exc}"
                ) from exc

        if self._service is not None:
            return self._service

        if self.settings.google_auth_mode == "service_account":
            creds = self._authenticate_service_account()
        elif self.settings.google_auth_mode == "oauth":
            creds = self._authenticate_oauth()
        else:
            raise DriveConnectorError(
                f"Unsupported GOOGLE_AUTH_MODE: {self.settings.google_auth_mode}"
            )

        try:
            self._service = build("drive", "v3", credentials=creds, cache_discovery=False)
            return self._service
        except Exception as exc:
            raise DriveConnectorError(f"Failed to initialize Google Drive client: {exc}") from exc

    def list_supported_files(
        self,
        folder_id: str | None = None,
        include_images: bool = False,
        access_token: str | None = None,
    ) -> list[dict[str, Any]]:
        """List all non-trashed supported files in Drive or a target folder."""
        service = self.get_service(access_token=access_token)
        target_folder = folder_id if folder_id is not None else self.settings.google_drive_folder_id

        mime_map = SUPPORTED_MIME_TYPES if include_images else SUPPORTED_DOCUMENT_MIME_TYPES
        mime_clauses = " or ".join(f"mimeType = '{mime}'" for mime in mime_map)
        query_parts = [f"({mime_clauses})", "trashed = false"]
        if target_folder:
            query_parts.append(f"'{target_folder}' in parents")
        query = " and ".join(query_parts)

        return self._execute_list_query(service, query)

    def _execute_list_query(self, service: Any, query: str) -> list[dict[str, Any]]:
        files: list[dict[str, Any]] = []
        page_token: str | None = None

        try:
            while True:
                response = (
                    service.files()
                    .list(
                        q=query,
                        spaces="drive",
                        fields=f"nextPageToken, files({DRIVE_FILE_FIELDS})",
                        pageSize=100,
                        pageToken=page_token,
                        supportsAllDrives=True,
                        includeItemsFromAllDrives=True,
                    )
                    .execute()
                )
                files.extend(response.get("files", []))
                page_token = response.get("nextPageToken")
                if not page_token:
                    break
        except HttpError as exc:
            raise DriveConnectorError(
                f"Google Drive API error while listing files: {exc}"
            ) from exc

        return files

    def get_file_metadata(
        self,
        file_id: str,
        access_token: str | None = None,
    ) -> dict[str, Any]:
        """Fetch metadata for a single Google Drive file or folder by ID."""
        service = self.get_service(access_token=access_token)
        try:
            return (
                service.files()
                .get(
                    fileId=file_id,
                    fields=DRIVE_FILE_FIELDS,
                    supportsAllDrives=True,
                )
                .execute()
            )
        except HttpError as exc:
            raise DriveConnectorError(
                f"Google Drive API error fetching metadata for '{file_id}': {exc}"
            ) from exc

    def expand_selected_items(
        self,
        item_ids: list[str],
        access_token: str | None = None,
    ) -> list[dict[str, Any]]:
        """Resolve selected file and folder IDs (including nested folders) into supported files."""
        service = self.get_service(access_token=access_token)
        resolved: dict[str, dict[str, Any]] = {}
        visited_folders: set[str] = set()

        def _walk_folder(folder_id: str, folder_path: str) -> None:
            if folder_id in visited_folders:
                return
            visited_folders.add(folder_id)

            query = f"'{folder_id}' in parents and trashed = false"
            children = self._execute_list_query(service, query)
            for child in children:
                child_id = child["id"]
                child_mime = child.get("mimeType", "")
                if child_mime == MIME_FOLDER:
                    nested_path = f"{folder_path}/{child.get('name', child_id)}"
                    _walk_folder(child_id, nested_path)
                elif classify_mime_type(child_mime) is not None and child_id not in resolved:
                    child_copy = dict(child)
                    child_copy["folderPath"] = folder_path
                    child_copy["category"] = classify_mime_type(child_mime)
                    resolved[child_id] = child_copy

        for item_id in item_ids:
            meta = self.get_file_metadata(item_id, access_token=access_token)
            mime_type = meta.get("mimeType", "")
            if mime_type == MIME_FOLDER:
                _walk_folder(item_id, meta.get("name", item_id))
            elif classify_mime_type(mime_type) is not None and item_id not in resolved:
                meta_copy = dict(meta)
                meta_copy["folderPath"] = ""
                meta_copy["category"] = classify_mime_type(mime_type)
                resolved[item_id] = meta_copy

        logger.info(
            "Expanded %d selected item(s) into %d unique supported file(s).",
            len(item_ids),
            len(resolved),
        )
        return list(resolved.values())

    def download_file(
        self,
        file_meta: dict[str, Any],
        destination_dir: Path | None = None,
        access_token: str | None = None,
        skip_if_unchanged: bool = True,
    ) -> DriveDocument:
        """Download or export a single supported Drive document or image to local disk."""
        doc_id = file_meta["id"]
        file_name = file_meta["name"]
        mime_type = file_meta["mimeType"]
        modified_time = file_meta.get("modifiedTime")
        category = classify_mime_type(mime_type)

        if category is None:
            raise DriveConnectorError(f"Unsupported MIME type '{mime_type}' for '{file_name}'.")

        if destination_dir is not None:
            dest_dir = destination_dir
        elif category == "image":
            dest_dir = self.settings.raw_images_path
        else:
            dest_dir = self.settings.raw_docs_path
        dest_dir.mkdir(parents=True, exist_ok=True)

        ext = SUPPORTED_MIME_TYPES[mime_type]
        safe_name = _sanitize_filename(file_name)
        if not safe_name.lower().endswith(ext):
            local_filename = f"{doc_id}_{safe_name}{ext}"
        else:
            local_filename = f"{doc_id}_{safe_name}"
        local_path = dest_dir / local_filename
        stamp_path = dest_dir / f".{doc_id}.stamp.json"

        # Skip re-downloading if unchanged on disk
        if skip_if_unchanged and local_path.exists() and stamp_path.exists() and modified_time:
            try:
                stamp = json.loads(stamp_path.read_text(encoding="utf-8"))
                if stamp.get("modified_time") == modified_time:
                    logger.info("Skipping unchanged file '%s' (%s).", file_name, doc_id)
                    return self._build_drive_document(file_meta, local_path, category)
            except Exception:
                pass

        service = self.get_service(access_token=access_token)
        try:
            if mime_type == MIME_GDOC:
                request = service.files().export_media(fileId=doc_id, mimeType="text/plain")
            else:
                request = service.files().get_media(fileId=doc_id, supportsAllDrives=True)

            buffer = io.BytesIO()
            downloader = MediaIoBaseDownload(buffer, request)
            done = False
            while not done:
                _, done = downloader.next_chunk()

            local_path.write_bytes(buffer.getvalue())
            if modified_time:
                stamp_path.write_text(
                    json.dumps({"modified_time": modified_time}),
                    encoding="utf-8",
                )
        except HttpError as exc:
            raise DriveConnectorError(
                f"Google Drive API error downloading '{file_name}' ({doc_id}): {exc}"
            ) from exc
        except OSError as exc:
            raise DriveConnectorError(
                f"Failed to write '{file_name}' to '{local_path}': {exc}"
            ) from exc

        logger.info("Downloaded '%s' (%s) to '%s'.", file_name, mime_type, local_path)
        return self._build_drive_document(file_meta, local_path, category)

    @staticmethod
    def _build_drive_document(
        file_meta: dict[str, Any],
        local_path: Path,
        category: str,
    ) -> DriveDocument:
        raw_size = file_meta.get("size")
        size_val = int(raw_size) if raw_size is not None else None
        return DriveDocument(
            doc_id=file_meta["id"],
            file_name=file_meta["name"],
            mime_type=file_meta["mimeType"],
            local_path=local_path,
            modified_time=file_meta.get("modifiedTime"),
            category=category,
            size=size_val,
            thumbnail_link=file_meta.get("thumbnailLink"),
            web_view_link=file_meta.get("webViewLink"),
            folder_path=file_meta.get("folderPath"),
        )

    def fetch_documents(
        self,
        folder_id: str | None = None,
        access_token: str | None = None,
    ) -> list[DriveDocument]:
        """List and download all supported documents from Google Drive."""
        file_metas = self.list_supported_files(
            folder_id=folder_id,
            include_images=False,
            access_token=access_token,
        )
        return [self.download_file(meta, access_token=access_token) for meta in file_metas]
