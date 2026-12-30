from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import numpy as np
import pytest

from app.config import Settings
from app.connectors.drive import DriveDocument, MIME_GDOC, MIME_PDF, MIME_TXT
from app.embedding.embedder import Embedder
from app.main import create_app
from app.processing.document_processor import DocumentProcessor
from app.search.vector_store import FAISSVectorStore


def _create_minimal_pdf(path: Path, text: str) -> None:
    """Write a valid single-page PDF containing the given ASCII text."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")

    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n"
        ),
        (
            f"4 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("latin-1")
            + stream
            + b"\nendstream\nendobj\n"
        ),
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj)

    xref_offset = len(pdf)
    pdf.extend(f"xref\n0 {len(offsets)}\n".encode("latin-1"))
    pdf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))

    pdf.extend(
        (
            f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n"
        ).encode("latin-1")
    )
    path.write_bytes(bytes(pdf))


def test_document_processor_cleaning_and_chunking(tmp_path: Path) -> None:
    txt_file = tmp_path / "policy.txt"
    txt_file.write_text(
        "Refund   Policy\r\n\r\n\r\nCustomers can request a full re-\nfund within 30 days.\n\n"
        "All requests must include an order receipt. " * 15,
        encoding="utf-8",
    )

    doc = DriveDocument(
        doc_id="doc-123",
        file_name="company_policy.txt",
        mime_type=MIME_TXT,
        local_path=txt_file,
        modified_time="2026-01-01T00:00:00Z",
    )

    processor = DocumentProcessor(chunk_size=220, chunk_overlap=40)
    chunks = processor.process_document(doc)

    assert len(chunks) > 1
    assert "full refund within 30 days" in chunks[0].text
    for idx, chunk in enumerate(chunks):
        assert chunk.metadata["doc_id"] == "doc-123"
        assert chunk.metadata["file_name"] == "company_policy.txt"
        assert chunk.metadata["source"] == "gdrive"
        assert chunk.metadata["chunk_index"] == idx


def test_document_processor_pdf_extraction(tmp_path: Path) -> None:
    pdf_file = tmp_path / "handbook.pdf"
    _create_minimal_pdf(pdf_file, "Compliance requires annual security training.")

    doc = DriveDocument(
        doc_id="pdf-1",
        file_name="handbook.pdf",
        mime_type=MIME_PDF,
        local_path=pdf_file,
    )
    processor = DocumentProcessor(chunk_size=500, chunk_overlap=50)
    chunks = processor.process_document(doc)

    assert len(chunks) == 1
    assert "Compliance requires annual security training." in chunks[0].text
    assert chunks[0].metadata["file_name"] == "handbook.pdf"


def test_faiss_vector_store_persistence_and_incremental_upsert(tmp_path: Path) -> None:
    index_dir = tmp_path / "index"
    store = FAISSVectorStore(index_dir=index_dir)

    processor = DocumentProcessor(chunk_size=500, chunk_overlap=50)
    doc1_path = tmp_path / "doc1.txt"
    doc1_path.write_text("Refunds are processed within 5 business days.", encoding="utf-8")
    doc2_path = tmp_path / "doc2.txt"
    doc2_path.write_text("Employees get 20 days of paid vacation per year.", encoding="utf-8")

    chunks1 = processor.process_document(
        DriveDocument("id1", "refunds.txt", MIME_TXT, doc1_path, "2026-01-01T00:00:00Z")
    )
    chunks2 = processor.process_document(
        DriveDocument("id2", "pto.txt", MIME_GDOC, doc2_path, "2026-01-01T00:00:00Z")
    )

    all_chunks = chunks1 + chunks2
    # Deterministic unit-normalized orthogonal-ish vectors
    v1 = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    v2 = np.array([[0.0, 1.0, 0.0, 0.0]], dtype=np.float32)
    embeddings = np.vstack([v1, v2])

    store.rebuild(all_chunks, embeddings)
    assert store.total_chunks == 2

    # Reload from disk to verify persistence across restarts
    reloaded = FAISSVectorStore(index_dir=index_dir)
    assert reloaded.total_chunks == 2
    hits = reloaded.search(v1, top_k=1)
    assert len(hits) == 1
    assert hits[0].metadata["file_name"] == "refunds.txt"

    # Incremental removal of id1
    reloaded.upsert_chunks([], np.empty((0, 4), dtype=np.float32), remove_doc_ids={"id1"})
    assert reloaded.total_chunks == 1
    assert reloaded.get_indexed_doc_manifest() == {"id2": "2026-01-01T00:00:00Z"}


def test_end_to_end_api_sync_and_ask(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw_dir = tmp_path / "raw"
    index_dir = tmp_path / "index"
    raw_dir.mkdir()
    index_dir.mkdir()

    refund_file = raw_dir / "refund_policy.txt"
    refund_file.write_text(
        "Highwatch AI Refund Policy: Customers may request a full refund within 30 days of purchase. "
        "Enterprise annual contracts require 15 days notice prior to renewal.",
        encoding="utf-8",
    )
    compliance_file = raw_dir / "compliance.pdf"
    _create_minimal_pdf(compliance_file, "All employees must complete SOC2 compliance training yearly.")

    settings = Settings(
        raw_docs_dir=str(raw_dir),
        index_dir=str(index_dir),
        openai_api_key="test-key",
        min_similarity_score=0.1,
    )
    app = create_app(settings)

    drive_metas = [
        {
            "id": "gdoc-1",
            "name": "Refund Policy",
            "mimeType": MIME_GDOC,
            "modifiedTime": "2026-02-01T10:00:00Z",
        },
        {
            "id": "pdf-2",
            "name": "compliance.pdf",
            "mimeType": MIME_PDF,
            "modifiedTime": "2026-02-01T10:00:00Z",
        },
    ]

    with TestClient(app) as client:
        # Mock Google Drive connector
        mock_drive = MagicMock()
        mock_drive.list_supported_files.return_value = drive_metas
        mock_drive.download_file.side_effect = [
            DriveDocument("gdoc-1", "Refund Policy", MIME_GDOC, refund_file, "2026-02-01T10:00:00Z"),
            DriveDocument("pdf-2", "compliance.pdf", MIME_PDF, compliance_file, "2026-02-01T10:00:00Z"),
        ]
        app.state.drive_connector = mock_drive

        # Mock Embedder with deterministic keyword-sensitive embeddings (avoids network download in CI)
        class FakeEmbedder(Embedder):
            def embed_texts(self, texts: list[str]) -> np.ndarray:
                vecs = []
                for t in texts:
                    tl = t.lower()
                    vec = np.array(
                        [
                            1.0 if "refund" in tl else 0.05,
                            1.0 if "compliance" in tl or "soc2" in tl else 0.05,
                            0.1,
                        ],
                        dtype=np.float32,
                    )
                    vec /= np.linalg.norm(vec)
                    vecs.append(vec)
                return np.vstack(vecs) if vecs else np.empty((0, 3), dtype=np.float32)

        app.state.embedder = FakeEmbedder()

        # Mock OpenAI chat completion
        mock_openai = MagicMock()
        mock_openai.chat.completions.create.return_value = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="Customers may request a full refund within 30 days of purchase."
                    )
                )
            ]
        )
        app.state.answer_generator._client = mock_openai

        # 1. Sync Drive
        sync_resp = client.post("/sync-drive")
        assert sync_resp.status_code == 200
        sync_data = sync_resp.json()
        assert sync_data["status"] == "success"
        assert sync_data["documents_processed"] == 2
        assert sync_data["chunks_indexed"] == 2

        # 2. Incremental sync skips unchanged files
        sync_resp_2 = client.post("/sync-drive")
        assert sync_resp_2.status_code == 200
        assert sync_resp_2.json()["documents_skipped"] == 2
        assert sync_resp_2.json()["documents_processed"] == 0

        # 3. Ask question
        ask_resp = client.post("/ask", json={"query": "What is our refund policy?"})
        assert ask_resp.status_code == 200
        ask_data = ask_resp.json()
        assert "30 days" in ask_data["answer"]
        assert "Refund Policy" in ask_data["sources"]

        # 4. Health check
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["indexed_documents"] == 2
