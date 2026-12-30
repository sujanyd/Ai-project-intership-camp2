from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image

from app.config import Settings
from app.connectors.drive import DriveDocument, GoogleDriveConnector, MIME_FOLDER, MIME_PDF, MIME_TXT
from app.embedding.embedder import Embedder
from app.embedding.image_embedder import ImageEmbedder
from app.main import create_app
from app.processing.image_processor import ImageProcessor
from app.search.image_store import ImageVectorStore


def _create_test_image(path: Path, size: tuple[int, int] = (320, 200), color: str = "navy") -> None:
    img = Image.new("RGB", size, color=color)
    img.save(path, format="PNG")


def test_expand_selected_items_nested_folders_and_deduplication(tmp_path: Path) -> None:
    settings = Settings(raw_docs_dir=str(tmp_path / "raw"), index_dir=str(tmp_path / "idx"))
    connector = GoogleDriveConnector(settings)

    metadata_map = {
        "folder-root": {"id": "folder-root", "name": "Engineering", "mimeType": MIME_FOLDER},
        "doc-direct": {"id": "doc-direct", "name": "policy.txt", "mimeType": MIME_TXT},
    }
    children_map = {
        "folder-root": [
            {"id": "folder-sub", "name": "Diagrams", "mimeType": MIME_FOLDER},
            {"id": "doc-direct", "name": "policy.txt", "mimeType": MIME_TXT},  # duplicate of direct selection
        ],
        "folder-sub": [
            {"id": "img-1", "name": "architecture.png", "mimeType": "image/png", "size": "1024"},
        ],
    }

    connector.get_file_metadata = lambda file_id, access_token=None: metadata_map[file_id]  # type: ignore[method-assign]
    connector._execute_list_query = lambda service, query: next(  # type: ignore[method-assign]
        (items for fid, items in children_map.items() if f"'{fid}' in parents" in query),
        [],
    )
    connector.get_service = lambda access_token=None: MagicMock()  # type: ignore[method-assign]

    resolved = connector.expand_selected_items(["folder-root", "doc-direct"], access_token="fake-token")
    ids = {item["id"] for item in resolved}
    assert ids == {"doc-direct", "img-1"}
    img_item = next(item for item in resolved if item["id"] == "img-1")
    assert img_item["folderPath"] == "Engineering/Diagrams"
    assert img_item["category"] == "image"


def test_image_processor_and_image_store_persistence(tmp_path: Path) -> None:
    img_path = tmp_path / "architecture.png"
    _create_test_image(img_path, size=(640, 480))

    drive_img = DriveDocument(
        doc_id="img-123",
        file_name="architecture.png",
        mime_type="image/png",
        local_path=img_path,
        modified_time="2026-03-01T00:00:00Z",
        category="image",
        web_view_link="https://drive.google.com/file/d/img-123/view",
    )

    fake_vision = MagicMock()
    fake_vision.analyze_image.return_value = {
        "description": "Architecture diagram showing a document processing pipeline.",
        "objects": ["API Gateway", "FAISS Index", "Worker"],
        "ocr_text": "Document Processing Pipeline",
        "visual_summary": "Flowchart from Drive ingestion to vector indexing.",
    }

    processor = ImageProcessor()
    processed = processor.process_image(drive_img, vision_analyzer=fake_vision)

    assert processed.metadata["file_id"] == "img-123"
    assert processed.metadata["file_type"] == "image"
    assert processed.metadata["width"] == 640
    assert processed.metadata["height"] == 480
    assert processed.metadata["ocr_text"] == "Document Processing Pipeline"

    # Persist in ImageVectorStore and reload
    idx_dir = tmp_path / "img_index"
    store = ImageVectorStore(index_dir=idx_dir)
    vec = np.array([[0.6, 0.8, 0.0]], dtype=np.float32)
    store.upsert_images([processed], vec)
    assert store.total_images == 1

    reloaded = ImageVectorStore(index_dir=idx_dir)
    assert reloaded.total_images == 1
    hits = reloaded.search(vec, top_k=1)
    assert len(hits) == 1
    assert hits[0].file_id == "img-123"


def test_multimodal_end_to_end_api(tmp_path: Path) -> None:
    raw_docs = tmp_path / "raw_docs"
    raw_imgs = tmp_path / "raw_imgs"
    txt_idx = tmp_path / "txt_idx"
    img_idx = tmp_path / "img_idx"
    for d in (raw_docs, raw_imgs, txt_idx, img_idx):
        d.mkdir()

    policy_file = raw_docs / "refund_policy.txt"
    policy_file.write_text(
        "Refund Policy: Full refunds are issued within 30 days. "
        "See the refund_flow.png diagram for escalation steps.",
        encoding="utf-8",
    )
    diagram_file = raw_imgs / "refund_flow.png"
    _create_test_image(diagram_file, size=(800, 600))

    settings = Settings(
        raw_docs_dir=str(raw_docs),
        raw_images_dir=str(raw_imgs),
        index_dir=str(txt_idx),
        image_index_dir=str(img_idx),
        google_oauth_client_id="test-client-id",
        google_api_key="test-api-key",
        openai_api_key="test-openai-key",
        min_similarity_score=0.1,
        min_image_similarity_score=0.1,
    )
    app = create_app(settings)

    expanded_items = [
        {
            "id": "doc-1",
            "name": "refund_policy.txt",
            "mimeType": MIME_TXT,
            "category": "document",
            "modifiedTime": "2026-03-01T12:00:00Z",
            "size": "120",
            "webViewLink": "https://drive.google.com/file/d/doc-1/view",
            "folderPath": "Policies",
        },
        {
            "id": "img-1",
            "name": "refund_flow.png",
            "mimeType": "image/png",
            "category": "image",
            "modifiedTime": "2026-03-01T12:00:00Z",
            "size": "2048",
            "thumbnailLink": "https://example.com/thumb.png",
            "webViewLink": "https://drive.google.com/file/d/img-1/view",
            "folderPath": "Policies/Diagrams",
        },
    ]

    with TestClient(app) as client:
        # Mock Drive connector
        mock_drive = MagicMock()
        mock_drive.expand_selected_items.return_value = expanded_items
        mock_drive.download_file.side_effect = [
            DriveDocument(
                doc_id="doc-1",
                file_name="refund_policy.txt",
                mime_type=MIME_TXT,
                local_path=policy_file,
                modified_time="2026-03-01T12:00:00Z",
                category="document",
                web_view_link="https://drive.google.com/file/d/doc-1/view",
            ),
            DriveDocument(
                doc_id="img-1",
                file_name="refund_flow.png",
                mime_type="image/png",
                local_path=diagram_file,
                modified_time="2026-03-01T12:00:00Z",
                category="image",
                web_view_link="https://drive.google.com/file/d/img-1/view",
            ),
        ]
        app.state.drive_connector = mock_drive

        # Deterministic text & CLIP embedders
        class FakeTextEmbedder(Embedder):
            def embed_texts(self, texts: list[str]) -> np.ndarray:
                vecs = []
                for t in texts:
                    tl = t.lower()
                    v = np.array(
                        [1.0 if "refund" in tl else 0.1, 1.0 if "diagram" in tl or "flow" in tl else 0.1, 0.1],
                        dtype=np.float32,
                    )
                    v /= np.linalg.norm(v)
                    vecs.append(v)
                return np.vstack(vecs)

        class FakeClipEmbedder(ImageEmbedder):
            def embed_images(self, image_paths: list[Path]) -> np.ndarray:
                v = np.array([[0.8, 0.6, 0.0] for _ in image_paths], dtype=np.float32)
                return v

            def embed_query(self, query: str) -> np.ndarray:
                return np.array([[0.8, 0.6, 0.0]], dtype=np.float32)

        app.state.embedder = FakeTextEmbedder()
        app.state.image_embedder = FakeClipEmbedder()

        # Mock OpenAI vision analysis + multimodal answer
        mock_openai = MagicMock()
        mock_openai.chat.completions.create.side_effect = [
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content='{"description": "Flowchart of the 30-day refund escalation process.", "objects": ["Start", "Manager Approval"], "ocr_text": "30-Day Refund Flow", "visual_summary": "Shows step-by-step refund approval."}'
                        )
                    )
                ]
            ),
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content="Refunds are issued within 30 days, and refund_flow.png shows the manager approval escalation step."
                        )
                    )
                ]
            ),
        ]
        app.state.answer_generator._client = mock_openai

        # 1. Frontend & Config
        assert client.get("/").status_code == 200
        cfg_res = client.get("/api/config")
        assert cfg_res.status_code == 200
        assert cfg_res.json()["picker_configured"] is True

        # 2. Resolve selection
        res_sel = client.post(
            "/api/drive/resolve-selection",
            json={"item_ids": ["folder-1"], "access_token": "tok"},
        )
        assert res_sel.status_code == 200
        assert res_sel.json()["total_items"] == 2

        # 3. Sync selected documents + images
        sync_res = client.post(
            "/api/sync-selected",
            json={"item_ids": ["folder-1"], "access_token": "tok", "incremental": True},
        )
        assert sync_res.status_code == 200
        sync_data = sync_res.json()
        assert sync_data["documents_processed"] == 1
        assert sync_data["images_processed"] == 1
        assert sync_data["failures"] == 0
        assert sync_data["total_images_in_index"] == 1

        # 4. Search images via natural language
        img_search = client.post("/api/search-images", json={"query": "flowchart showing refund process"})
        assert img_search.status_code == 200
        assert len(img_search.json()["results"]) == 1
        assert img_search.json()["results"][0]["file_name"] == "refund_flow.png"

        # 5. Serve local image preview
        img_serve = client.get("/api/images/img-1")
        assert img_serve.status_code == 200
        assert img_serve.headers["content-type"].startswith("image/")

        # 6. Multimodal Ask combining document + image
        ask_res = client.post("/ask", json={"query": "Compare the refund policy with its diagram"})
        assert ask_res.status_code == 200
        ask_data = ask_res.json()
        assert "30 days" in ask_data["answer"]
        assert "refund_flow.png" in ask_data["sources"]
        assert "refund_policy.txt" in ask_data["sources"]
        assert any(s["image_url"] == "/api/images/img-1" for s in ask_data["source_details"])


def test_sync_selected_removes_deselected_documents(tmp_path: Path) -> None:
    """Syncing a new selection must prune previously indexed files not in the new selection."""
    raw_docs = tmp_path / "raw_docs"
    raw_imgs = tmp_path / "raw_imgs"
    txt_idx = tmp_path / "txt_idx"
    img_idx = tmp_path / "img_idx"
    for d in (raw_docs, raw_imgs, txt_idx, img_idx):
        d.mkdir()

    old_file = raw_docs / "hostel_feedback.txt"
    old_file.write_text("Hostel feedback from 51 students about water and safety.", encoding="utf-8")

    new_file = raw_docs / "nimbus_readme.txt"
    new_file.write_text("Nimbus Retail sample data. Sample questions about refund policy.", encoding="utf-8")

    settings = Settings(
        raw_docs_dir=str(raw_docs),
        raw_images_dir=str(raw_imgs),
        index_dir=str(txt_idx),
        image_index_dir=str(img_idx),
        openai_api_key="test-key",
        min_similarity_score=0.0,
    )
    app = create_app(settings)

    with TestClient(app) as client:
        class FakeTextEmbedder(Embedder):
            def embed_texts(self, texts: list[str]) -> np.ndarray:
                return np.array([[1.0, 0.0] for _ in texts], dtype=np.float32)

        app.state.embedder = FakeTextEmbedder()
        mock_drive = MagicMock()
        app.state.drive_connector = mock_drive

        # First sync: old hostel file
        mock_drive.expand_selected_items.return_value = [
            {"id": "old-1", "name": "hostel_feedback.txt", "mimeType": MIME_TXT, "category": "document"}
        ]
        mock_drive.download_file.return_value = DriveDocument(
            doc_id="old-1",
            file_name="hostel_feedback.txt",
            mime_type=MIME_TXT,
            local_path=old_file,
            category="document",
        )
        res1 = client.post("/api/sync-selected", json={"item_ids": ["old-1"], "access_token": "tok"})
        assert res1.status_code == 200
        assert app.state.vector_store.get_indexed_doc_manifest() == {"old-1": None}

        # Second sync: user selects ONLY nimbus_readme.txt
        mock_drive.expand_selected_items.return_value = [
            {"id": "new-1", "name": "nimbus_readme.txt", "mimeType": MIME_TXT, "category": "document"}
        ]
        mock_drive.download_file.return_value = DriveDocument(
            doc_id="new-1",
            file_name="nimbus_readme.txt",
            mime_type=MIME_TXT,
            local_path=new_file,
            category="document",
        )
        res2 = client.post("/api/sync-selected", json={"item_ids": ["new-1"], "access_token": "tok"})
        assert res2.status_code == 200
        assert app.state.vector_store.get_indexed_doc_manifest() == {"new-1": None}
        assert res2.json()["total_chunks_in_index"] == 1


def test_ask_broad_query_falls_back_when_threshold_filters_all(tmp_path: Path) -> None:
    """Broad questions like 'what is inside this file' should still retrieve top-K chunks."""
    raw_docs = tmp_path / "raw_docs"
    txt_idx = tmp_path / "txt_idx"
    img_idx = tmp_path / "img_idx"
    for d in (raw_docs, txt_idx, img_idx):
        d.mkdir()

    readme = raw_docs / "README.txt"
    readme.write_text("Nimbus Retail sample data with compliance and leave policies.", encoding="utf-8")

    settings = Settings(
        raw_docs_dir=str(raw_docs),
        index_dir=str(txt_idx),
        image_index_dir=str(img_idx),
        openai_api_key="test-key",
        min_similarity_score=0.95,  # intentionally high so initial search returns 0
    )
    app = create_app(settings)

    with TestClient(app) as client:
        class OrthogonalEmbedder(Embedder):
            def embed_texts(self, texts: list[str]) -> np.ndarray:
                vecs = []
                for t in texts:
                    if "what is inside" in t.lower():
                        vecs.append(np.array([0.0, 1.0], dtype=np.float32))
                    else:
                        vecs.append(np.array([1.0, 0.0], dtype=np.float32))
                return np.vstack(vecs)

        app.state.embedder = OrthogonalEmbedder()
        mock_drive = MagicMock()
        mock_drive.expand_selected_items.return_value = [
            {"id": "readme-1", "name": "README.txt", "mimeType": MIME_TXT, "category": "document"}
        ]
        mock_drive.download_file.return_value = DriveDocument(
            doc_id="readme-1",
            file_name="README.txt",
            mime_type=MIME_TXT,
            local_path=readme,
            category="document",
        )
        app.state.drive_connector = mock_drive

        mock_openai = MagicMock()
        mock_openai.chat.completions.create.return_value = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="The file contains Nimbus Retail sample data.")
                )
            ]
        )
        app.state.answer_generator._client = mock_openai

        assert client.post("/api/sync-selected", json={"item_ids": ["readme-1"]}).status_code == 200
        ask_res = client.post("/ask", json={"query": "what is inside this file"})
        assert ask_res.status_code == 200
        assert "Nimbus Retail" in ask_res.json()["answer"]
        assert ask_res.json()["sources"] == ["README.txt"]
