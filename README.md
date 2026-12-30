# Highwatch AI – Multimodal Google Drive RAG Platform

A full-stack Multimodal Retrieval-Augmented Generation (RAG) platform built with **FastAPI**, **Google Drive API**, **Google Picker API**, **SentenceTransformers** (`all-MiniLM-L6-v2` + `clip-ViT-B-32`), **FAISS**, **Pillow**, and **OpenAI Vision**.

It lets users connect their Google Drive visually (like macOS Finder), select individual files, multiple files, or nested folders (including Shared Drives), synchronize both documents (PDF, Google Docs, TXT) and images (JPG, JPEG, PNG, WEBP, GIF, BMP, TIFF), and ask questions grounded in both text and visual evidence.

## Demo Video

- [Watch Demo Video (Google Drive)](https://drive.google.com/file/d/1Yo0aDUh_zJ4lxG1uIlEpdPGoCh-tS8vp/view?usp=sharing)

---

## Architecture

```text
Web UI (app/static/)
  ├── Google Identity Services (OAuth 2.0) + Google Picker API
  ├── Selected Files & Sync Progress Dashboard
  └── Multimodal Chat + Image Search + Source Previews
          │
          ▼  FastAPI (app/api/routes.py)
GoogleDriveConnector (app/connectors/drive.py)
  ├── Recursive nested folder & Shared Drive expansion
  ├── Documents (PDF / Google Docs / TXT) ──▶ DocumentProcessor ──▶ all-MiniLM-L6-v2 ──▶ Text FAISS Index
  └── Images (JPG / PNG / WEBP / etc.)     ──▶ ImageProcessor (Pillow + Vision OCR/Summary)
                                                ├── CLIP (clip-ViT-B-32) ──▶ Image FAISS Index
                                                └── Description + OCR    ──▶ Text FAISS Index
          │
          ▼  POST /ask  &  POST /api/search-images
Multimodal Retrieval + OpenAI Vision Answering (app/llm/answer_generator.py)
  └── Passes retrieved text chunks, image OCR/descriptions, AND actual images to GPT Vision
```

---

## Google Cloud & OAuth Setup

### 1. Enable APIs
In [Google Cloud Console](https://console.cloud.google.com/):
1. Create or select a project.
2. Enable **Google Drive API**.
3. Enable **Google Picker API**.

### 2. Create OAuth 2.0 Client ID (Required for Visual Picker)
1. Go to **APIs & Services → Credentials → Create Credentials → OAuth client ID**.
2. Application type: **Web application**.
3. Add **Authorized JavaScript origins**:
   - `http://localhost:8000`
   - `http://127.0.0.1:8000`
4. Copy the **Client ID** into `GOOGLE_OAUTH_CLIENT_ID` in `.env`.

### 3. Create API Key (Required by Google Picker)
1. Go to **APIs & Services → Credentials → Create Credentials → API key**.
2. Restrict the key to **Google Picker API** (recommended) and copy it into `GOOGLE_API_KEY` in `.env`.

### 4. Backend Service Account (Optional, for `POST /sync-drive`)
If you also use the headless `POST /sync-drive` endpoint without the browser Picker:
1. Create a Service Account, download its JSON key to `credentials/service_account.json`, and share your Drive folder with its `client_email`.

---

## Environment Configuration

Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

Key variables:

```env
# Frontend Google Picker & OAuth
GOOGLE_OAUTH_CLIENT_ID=your_client_id.apps.googleusercontent.com
GOOGLE_API_KEY=your_picker_api_key

# OpenAI LLM & Vision
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini
OPENAI_VISION_MODEL=gpt-4o-mini

# Embedding Models
EMBEDDING_MODEL_NAME=all-MiniLM-L6-v2
CLIP_MODEL_NAME=clip-ViT-B-32
```

---

## Backend & Frontend Setup

1. **Install dependencies:**
   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. **Start the server:**
   ```bash
   uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
   ```
3. **Open the web UI:**
   Visit `http://127.0.0.1:8000` (API Swagger docs at `http://127.0.0.1:8000/docs`).

---

## Using the Platform

### Selecting Files & Folders
1. Click **Connect Google Drive** and authorize read-only Drive access.
2. In **Google Picker**, browse My Drive, Shared Drives, or nested folders and select any combination of documents, images, or folders.
3. Review the **Selected Files** list (remove items, select more, or clear) and click **Sync Selected Files**.
4. Watch the **Sync Progress** metrics update (`Total Selected`, `Docs/Images Downloaded`, `Docs/Images Processed`, `Chunks Created`, `Embeddings`, `Failures`).

### Asking Questions & Searching Images
- **Ask AI (Docs + Images)** (`POST /ask`):
  - Document questions: *"What is our refund policy?"*
  - Image questions: *"Explain the architecture diagram in my Drive."* / *"What text is visible in this screenshot?"*
  - Combined questions: *"Compare the refund policy document with its related diagram."*
- **Search Images** (`POST /api/search-images`):
  - Natural-language visual search: *"Find the image containing a login page"* or *"Find images showing flowcharts"*.

---

## API Endpoints

| Endpoint | Method | Responsibility |
|---|---|---|
| `/` | GET | Serves the Multimodal RAG web frontend |
| `/health` | GET | Health check + indexed docs, chunks, and images count |
| `/api/config` | GET | Public Google OAuth Client ID & Picker API key status |
| `/api/drive/resolve-selection` | POST | Expands selected Drive file & nested folder IDs |
| `/api/sync-selected` | POST | Downloads, processes, and indexes selected docs & images |
| `/api/search-images` | POST | Natural-language CLIP semantic image search |
| `/api/images/{file_id}` | GET | Serves locally cached image for previews |
| `/sync-drive` | POST | Headless Drive sync (original Phase 1 endpoint) |
| `/ask` | POST | Multimodal RAG question answering (`answer`, `sources`, `source_details`) |

---

## Running Tests

```bash
pytest -v
```
