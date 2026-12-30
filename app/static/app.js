const state = {
  config: null,
  accessToken: null,
  tokenClient: null,
  pickerReady: false,
  selectedItems: new Map(), // file_id -> ResolvedDriveItem
  queryMode: "ask", // "ask" | "images"
};

const els = {
  connectBtn: document.getElementById("connectDriveBtn"),
  openPickerBtn: document.getElementById("openPickerBtn"),
  selectMoreBtn: document.getElementById("selectMoreBtn"),
  clearBtn: document.getElementById("clearSelectionBtn"),
  syncBtn: document.getElementById("syncSelectedBtn"),
  driveStatus: document.getElementById("driveStatus"),
  pickerConfigHint: document.getElementById("pickerConfigHint"),
  selectedCount: document.getElementById("selectedCount"),
  selectedList: document.getElementById("selectedList"),
  syncStatePill: document.getElementById("syncStatePill"),
  syncErrors: document.getElementById("syncErrors"),
  chatMessages: document.getElementById("chatMessages"),
  chatForm: document.getElementById("chatForm"),
  queryInput: document.getElementById("queryInput"),
  sendQueryBtn: document.getElementById("sendQueryBtn"),
  modeAskBtn: document.getElementById("modeAskBtn"),
  modeImagesBtn: document.getElementById("modeImagesBtn"),
  statDocs: document.getElementById("statDocs"),
  statChunks: document.getElementById("statChunks"),
  statImages: document.getElementById("statImages"),
};

function formatBytes(bytes) {
  if (bytes == null || Number.isNaN(bytes)) return "N/A";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

async function refreshHealth() {
  try {
    const res = await fetch("/health");
    if (!res.ok) return;
    const data = await res.json();
    els.statDocs.textContent = `Docs: ${data.indexed_documents}`;
    els.statChunks.textContent = `Chunks: ${data.indexed_chunks}`;
    els.statImages.textContent = `Images: ${data.indexed_images}`;
  } catch {
    // ignore transient health poll failures
  }
}

async function initConfig() {
  const res = await fetch("/api/config");
  state.config = await res.json();

  if (!state.config.picker_configured) {
    els.pickerConfigHint.hidden = false;
    els.connectBtn.disabled = true;
  }
}

function ensureScriptLoaded(src, isReady, timeoutMs = 8000) {
  if (isReady()) return Promise.resolve();
  return new Promise((resolve, reject) => {
    const start = Date.now();
    const poll = () => {
      if (isReady()) {
        resolve();
        return;
      }
      if (Date.now() - start >= timeoutMs) {
        reject(new Error(`Timed out loading ${src}. Check your network or disable ad/tracker blockers for accounts.google.com.`));
        return;
      }
      setTimeout(poll, 100);
    };

    const existing = Array.from(document.scripts).find((s) => s.src.startsWith(src));
    if (!existing) {
      const script = document.createElement("script");
      script.src = src;
      script.async = true;
      script.onerror = () => reject(new Error(`Failed to load ${src}. Check your network or browser blocker.`));
      document.head.appendChild(script);
    }
    poll();
  });
}

function loadGooglePickerApi() {
  if (state.pickerReady) return Promise.resolve();
  return ensureScriptLoaded(
    "https://apis.google.com/js/api.js",
    () => Boolean(window.gapi)
  ).then(
    () =>
      new Promise((resolve, reject) => {
        window.gapi.load("picker", {
          callback: () => {
            state.pickerReady = true;
            resolve();
          },
          onerror: () => reject(new Error("Failed to load Google Picker API.")),
        });
      })
  );
}

async function connectGoogleDrive() {
  if (!state.config?.picker_configured) return;
  els.connectBtn.disabled = true;
  try {
    await ensureScriptLoaded(
      "https://accounts.google.com/gsi/client",
      () => Boolean(window.google?.accounts?.oauth2)
    );
  } catch (err) {
    els.connectBtn.disabled = false;
    alert(err.message);
    return;
  }
  els.connectBtn.disabled = false;

  state.tokenClient = window.google.accounts.oauth2.initTokenClient({
    client_id: state.config.google_oauth_client_id,
    scope: "https://www.googleapis.com/auth/drive.readonly",
    callback: async (tokenResponse) => {
      if (tokenResponse.error) {
        alert(`Google OAuth error: ${tokenResponse.error}`);
        return;
      }
      state.accessToken = tokenResponse.access_token;
      els.driveStatus.textContent = "Connected";
      els.driveStatus.className = "status-pill connected";
      els.openPickerBtn.disabled = false;
      els.selectMoreBtn.disabled = false;

      await loadGooglePickerApi();
      openGooglePicker();
    },
  });

  state.tokenClient.requestAccessToken({ prompt: "consent" });
}

async function openGooglePicker() {
  if (!state.accessToken) {
    connectGoogleDrive();
    return;
  }
  await loadGooglePickerApi();

  const supportedMimes = [
    ...state.config.supported_mime_types,
    "application/vnd.google-apps.folder",
  ].join(",");

  const myDriveView = new window.google.picker.DocsView()
    .setIncludeFolders(true)
    .setSelectFolderEnabled(true)
    .setMimeTypes(supportedMimes);

  const sharedDrivesView = new window.google.picker.DocsView()
    .setEnableDrives(true)
    .setIncludeFolders(true)
    .setSelectFolderEnabled(true)
    .setMimeTypes(supportedMimes);

  const picker = new window.google.picker.PickerBuilder()
    .addView(myDriveView)
    .addView(sharedDrivesView)
    .enableFeature(window.google.picker.Feature.MULTISELECT_ENABLED)
    .enableFeature(window.google.picker.Feature.SUPPORT_DRIVES)
    .setOAuthToken(state.accessToken)
    .setDeveloperKey(state.config.google_api_key)
    .setCallback(handlePickerCallback)
    .build();

  picker.setVisible(true);
}

async function handlePickerCallback(data) {
  if (data.action !== window.google.picker.Action.PICKED) return;

  const docs = data.docs || [];
  const itemIds = docs.map((d) => d.id);
  if (!itemIds.length) return;

  els.syncStatePill.textContent = "Resolving...";
  try {
    const res = await fetch("/api/drive/resolve-selection", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        item_ids: itemIds,
        access_token: state.accessToken,
      }),
    });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || "Failed to resolve selected Drive items.");
    }
    const payload = await res.json();
    for (const item of payload.items) {
      state.selectedItems.set(item.file_id, { ...item, status: "Pending sync" });
    }
    renderSelectedItems();
  } catch (err) {
    alert(err.message);
  } finally {
    els.syncStatePill.textContent = "Idle";
  }
}

function renderSelectedItems() {
  const items = Array.from(state.selectedItems.values());
  els.selectedCount.textContent = String(items.length);
  els.clearBtn.disabled = items.length === 0;
  els.syncBtn.disabled = items.length === 0;

  els.selectedList.replaceChildren();
  if (items.length === 0) {
    const li = document.createElement("li");
    li.className = "empty-state";
    li.textContent = "No files selected yet. Connect Google Drive and pick files or folders.";
    els.selectedList.appendChild(li);
    return;
  }

  for (const item of items) {
    const li = document.createElement("li");
    li.className = "selected-item";

    if (item.category === "image" && item.thumbnail_link) {
      const img = document.createElement("img");
      img.className = "item-thumb";
      img.src = item.thumbnail_link;
      img.alt = item.file_name;
      li.appendChild(img);
    } else {
      const icon = document.createElement("div");
      icon.className = "item-icon";
      icon.textContent = item.category === "image" ? "IMG" : "DOC";
      li.appendChild(icon);
    }

    const info = document.createElement("div");
    info.className = "item-info";

    const nameEl = document.createElement("div");
    nameEl.className = "item-name";
    nameEl.textContent = item.folder_path ? `${item.folder_path}/${item.file_name}` : item.file_name;

    const metaEl = document.createElement("div");
    metaEl.className = "item-meta";
    metaEl.textContent = `${item.category.toUpperCase()} • ${formatBytes(item.size)} • ${item.status} • ID: ${item.file_id}`;

    info.append(nameEl, metaEl);
    li.appendChild(info);

    const removeBtn = document.createElement("button");
    removeBtn.type = "button";
    removeBtn.className = "btn-link danger";
    removeBtn.textContent = "Remove";
    removeBtn.addEventListener("click", () => {
      state.selectedItems.delete(item.file_id);
      renderSelectedItems();
    });
    li.appendChild(removeBtn);

    els.selectedList.appendChild(li);
  }
}

async function syncSelectedFiles() {
  const itemIds = Array.from(state.selectedItems.keys());
  if (!itemIds.length) return;

  els.syncBtn.disabled = true;
  els.syncStatePill.textContent = "Syncing...";
  els.syncErrors.hidden = true;

  try {
    const res = await fetch("/api/sync-selected", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        item_ids: itemIds,
        access_token: state.accessToken,
        incremental: true,
      }),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Synchronization failed.");
    }

    document.getElementById("mTotalSelected").textContent = data.total_selected;
    document.getElementById("mDocsDownloaded").textContent = data.documents_downloaded;
    document.getElementById("mImagesDownloaded").textContent = data.images_downloaded;
    document.getElementById("mDocsProcessed").textContent = data.documents_processed;
    document.getElementById("mImagesProcessed").textContent = data.images_processed;
    document.getElementById("mChunksCreated").textContent = data.chunks_created;
    document.getElementById("mEmbeddings").textContent = data.embeddings_generated;
    document.getElementById("mFailures").textContent = data.failures;

    for (const [id, item] of state.selectedItems.entries()) {
      state.selectedItems.set(id, { ...item, status: "Synced" });
    }
    renderSelectedItems();

    if (data.failures > 0 && data.failure_details?.length) {
      els.syncErrors.textContent = data.failure_details.join(" | ");
      els.syncErrors.hidden = false;
    }

    els.syncStatePill.textContent = data.failures > 0 ? "Partial" : "Synced";
    await refreshHealth();
  } catch (err) {
    els.syncStatePill.textContent = "Error";
    els.syncErrors.textContent = err.message;
    els.syncErrors.hidden = false;
  } finally {
    els.syncBtn.disabled = state.selectedItems.size === 0;
  }
}

function appendMessage(role, text, sourceDetails = []) {
  const bubble = document.createElement("div");
  bubble.className = `message ${role}`;

  const body = document.createElement("p");
  body.style.margin = "0";
  body.textContent = text;
  bubble.appendChild(body);

  if (sourceDetails.length > 0) {
    const grid = document.createElement("div");
    grid.className = "sources-grid";

    for (const src of sourceDetails) {
      const card = document.createElement("div");
      card.className = "source-card";

      if (src.image_url) {
        const img = document.createElement("img");
        img.className = "source-preview";
        img.src = src.image_url;
        img.alt = src.file_name;
        card.appendChild(img);
      }

      const title = document.createElement("strong");
      title.textContent = src.file_name;
      card.appendChild(title);

      const typeEl = document.createElement("span");
      typeEl.className = "item-meta";
      typeEl.textContent = `Type: ${src.file_type || "document"}${src.score ? ` • Score: ${src.score}` : ""}`;
      card.appendChild(typeEl);

      if (src.ocr_text) {
        const ocr = document.createElement("span");
        ocr.className = "item-meta";
        ocr.textContent = `OCR: ${src.ocr_text.slice(0, 100)}`;
        card.appendChild(ocr);
      }

      if (src.web_view_link) {
        const link = document.createElement("a");
        link.className = "source-link";
        link.href = src.web_view_link;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        link.textContent = "Open in Google Drive";
        card.appendChild(link);
      }

      grid.appendChild(card);
    }

    bubble.appendChild(grid);
  }

  els.chatMessages.appendChild(bubble);
  els.chatMessages.scrollTop = els.chatMessages.scrollHeight;
}

async function handleQuerySubmit(event) {
  event.preventDefault();
  const query = els.queryInput.value.trim();
  if (!query) return;

  appendMessage("user", query);
  els.queryInput.value = "";
  els.sendQueryBtn.disabled = true;

  try {
    if (state.queryMode === "images") {
      const res = await fetch("/api/search-images", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query, top_k: 6 }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Image search failed.");

      const results = data.results || [];
      if (results.length === 0) {
        appendMessage("assistant", "No matching images were found in the index.");
      } else {
        const details = results.map((r) => ({ ...r, file_type: "image" }));
        appendMessage("assistant", `Found ${results.length} matching image(s):`, details);
      }
    } else {
      const res = await fetch("/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed to generate answer.");
      appendMessage("assistant", data.answer, data.source_details || []);
    }
  } catch (err) {
    appendMessage("assistant", `Error: ${err.message}`);
  } finally {
    els.sendQueryBtn.disabled = false;
  }
}

els.connectBtn.addEventListener("click", connectGoogleDrive);
els.openPickerBtn.addEventListener("click", openGooglePicker);
els.selectMoreBtn.addEventListener("click", openGooglePicker);
els.clearBtn.addEventListener("click", () => {
  state.selectedItems.clear();
  renderSelectedItems();
});
els.syncBtn.addEventListener("click", syncSelectedFiles);
els.chatForm.addEventListener("submit", handleQuerySubmit);

els.modeAskBtn.addEventListener("click", () => {
  state.queryMode = "ask";
  els.modeAskBtn.classList.add("active");
  els.modeImagesBtn.classList.remove("active");
});

els.modeImagesBtn.addEventListener("click", () => {
  state.queryMode = "images";
  els.modeImagesBtn.classList.add("active");
  els.modeAskBtn.classList.remove("active");
});

initConfig();
refreshHealth();
