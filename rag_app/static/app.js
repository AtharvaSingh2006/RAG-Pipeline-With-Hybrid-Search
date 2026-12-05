const $ = (selector) => document.querySelector(selector);
const documentList = $("#documentList");
const toastNode = $("#toast");
let toastTimer;

function showToast(message, isError = false) {
  toastNode.textContent = message;
  toastNode.classList.toggle("error", isError);
  toastNode.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toastNode.classList.remove("show"), 3000);
}

function authPrompt() {
  const dialog = $("#settingsDialog");
  if (!dialog.open) dialog.showModal();
}

async function api(path, options = {}) {
  const headers = new Headers(options.headers || {});
  const apiKey = localStorage.getItem("rag-api-key");
  if (apiKey) headers.set("X-API-Key", apiKey);
  const response = await fetch(path, { ...options, headers });
  let payload = {};
  try { payload = await response.json(); } catch { /* empty response */ }
  if (response.status === 401) {
    authPrompt();
    throw new Error(payload.detail || "A workspace API key is required.");
  }
  if (!response.ok) throw new Error(payload.detail || `Request failed (${response.status}).`);
  return payload;
}

function formatBytes(value) {
  if (!value) return "0 B";
  if (value < 1024) return `${value} B`;
  if (value < 1024 * 1024) return `${(value / 1024).toFixed(0)} KB`;
  return `${(value / 1024 / 1024).toFixed(1)} MB`;
}

function escapeHTML(value) {
  return String(value).replace(/[&<>"']/g, (char) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[char]);
}

function renderDocuments(documents) {
  $("#documentCount").textContent = documents.length;
  if (!documents.length) {
    documentList.innerHTML = '<div class="list-empty">No documents indexed yet.</div>';
    return;
  }
  documentList.innerHTML = documents.map((doc) => {
    const extension = escapeHTML((doc.suffix || "file").replace(".", ""));
    const filename = escapeHTML(doc.filename);
    const meta = `${doc.chunk_count} chunks · ${formatBytes(doc.size_bytes)}`;
    return `<div class="doc-row" title="${filename}">
      <div class="file-icon ${extension}">${extension.slice(0, 4)}</div>
      <div class="doc-meta"><strong>${filename}</strong><span>${meta}</span></div>
      <button class="delete-doc" data-delete="${escapeHTML(doc.id)}" title="Remove document" aria-label="Remove ${filename}">×</button>
    </div>`;
  }).join("");
  documentList.querySelectorAll("[data-delete]").forEach((button) => {
    button.addEventListener("click", () => removeDocument(button.dataset.delete, button));
  });
}

async function refreshDocuments() {
  const result = await api("/api/documents");
  renderDocuments(result.documents || []);
  return result.documents || [];
}

async function loadHealth() {
  try {
    const health = await api("/api/health");
    const docs = health.documents || {};
    $("#indexSummary").textContent = `${docs.documents || 0} documents · ${docs.chunks || 0} chunks`;
    const provider = health.answer_provider;
    const providerPill = $("#providerPill");
    if (provider === "none") {
      providerPill.innerHTML = '<span class="provider-dot"></span> Cited passage mode';
    } else if (health.answer_provider_configured) {
      providerPill.innerHTML = `<span class="provider-dot"></span> ${escapeHTML(provider)} answers`;
    } else {
      providerPill.classList.add("offline");
      providerPill.innerHTML = `<span class="provider-dot"></span> ${escapeHTML(provider)} key needed`;
    }
    if (!health.demo_enabled) $("#demoButton").hidden = true;
    await refreshDocuments();
  } catch (error) {
    $("#indexSummary").textContent = "API unavailable";
    $("#providerPill").classList.add("offline");
    $("#providerPill").innerHTML = '<span class="provider-dot"></span> Reconnecting';
    showToast(error.message, true);
  }
}

async function removeDocument(id, button) {
  button.disabled = true;
  try {
    await api(`/api/documents/${encodeURIComponent(id)}`, { method: "DELETE" });
    await loadHealth();
    showToast("Document removed from the index.");
  } catch (error) {
    button.disabled = false;
    showToast(error.message, true);
  }
}

async function uploadFiles(fileList) {
  const files = Array.from(fileList || []);
  if (!files.length) return;
  const body = new FormData();
  files.forEach((file) => body.append("files", file));
  showToast(`Indexing ${files.length} ${files.length === 1 ? "file" : "files"}…`);
  try {
    const result = await api("/api/documents", { method: "POST", body });
    await loadHealth();
    const indexedCount = (result.indexed || []).filter((item) => !item.duplicate).length;
    const duplicateCount = (result.indexed || []).length - indexedCount;
    const errorCount = (result.errors || []).length;
    let message = `${indexedCount} ${indexedCount === 1 ? "document" : "documents"} indexed`;
    if (duplicateCount) message += ` · ${duplicateCount} already present`;
    if (errorCount) message += ` · ${errorCount} could not be indexed`;
    showToast(message, errorCount > 0 && indexedCount === 0);
    if (errorCount) console.warn("Upload errors", result.errors);
  } catch (error) {
    showToast(error.message, true);
  }
}

async function loadDemo() {
  const button = $("#demoButton");
  button.disabled = true;
  const original = button.innerHTML;
  button.innerHTML = "<span>✦</span> Adding sample docs…";
  try {
    const result = await api("/api/demo/load", { method: "POST" });
    await loadHealth();
    showToast(`${result.count} sample documents ready.`);
    $("#demoHint").hidden = true;
  } catch (error) {
    showToast(error.message, true);
  } finally {
    button.disabled = false;
    button.innerHTML = original;
  }
}

function renderAnswerText(text) {
  const paragraphs = String(text).trim().split(/\n+/).filter(Boolean);
  if (!paragraphs.length) return "";
  return paragraphs.map((paragraph) => {
    let safe = escapeHTML(paragraph);
    safe = safe.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
    safe = safe.replace(/`([^`]+)`/g, "<code>$1</code>");
    safe = safe.replace(/\[(S\d+)\]/g, '<button class="citation-inline" data-citation="$1">[$1]</button>');
    if (/^[-•]\s/.test(paragraph)) safe = `• ${safe.replace(/^[-•]\s/, "")}`;
    return `<p>${safe}</p>`;
  }).join("");
}

function renderSources(sources) {
  if (!sources || !sources.length) return "";
  const cards = sources.map((source) => {
    const sourceId = escapeHTML(source.source_id);
    const match = source.rerank_score != null ? "Reranked" : (source.lexical_rank ? "Hybrid match" : "Dense match");
    return `<article class="source-card ${source.cited ? "cited" : ""}" data-source="${sourceId}">
      <div class="source-head"><span class="source-tag">${sourceId}</span>
        <span class="source-name">${escapeHTML(source.filename)}</span>
        <span class="source-locator">${escapeHTML(source.locator)}</span>
        <span class="source-match">${match}</span>
      </div>
      <p class="source-content">${escapeHTML(source.content)}</p>
    </article>`;
  }).join("");
  const usedCount = sources.filter((source) => source.cited).length;
  return `<div class="source-section"><div class="source-title"><span>Retrieved sources</span><small>${usedCount} cited · ${sources.length} retrieved</small></div>${cards}</div>`;
}

function attachCitationLinks() {
  document.querySelectorAll("[data-citation]").forEach((button) => {
    button.addEventListener("click", () => {
      const target = document.querySelector(`[data-source="${button.dataset.citation}"]`);
      target?.scrollIntoView({ behavior: "smooth", block: "center" });
    });
  });
}

async function submitQuestion(question) {
  const trimmed = question.trim();
  if (trimmed.length < 3) {
    showToast("Enter a question with at least 3 characters.", true);
    return;
  }
  $("#welcomeBlock").hidden = true;
  const answerArea = $("#answerArea");
  answerArea.hidden = false;
  answerArea.innerHTML = `<div class="question-bubble">${escapeHTML(trimmed)}</div><div class="loading-card"><span class="spinner"></span> Searching dense vectors and BM25 matches…</div>`;
  $("#sendButton").disabled = true;
  try {
    const result = await api("/api/ask", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question: trimmed, top_k: 5 }) });
    const providerLabel = result.provider === "extractive" ? "Cited source excerpts" : `${result.provider} answer`;
    const status = result.abstained ? "Insufficient indexed evidence" : providerLabel;
    answerArea.innerHTML = `<div class="question-bubble">${escapeHTML(trimmed)}</div>
      <div class="answer-card"><div class="answer-heading"><span class="answer-spark">✦</span> Answer</div>
        <div class="answer-text">${renderAnswerText(result.answer)}</div>
        <div class="answer-meta"><span class="meta-dot"></span>${escapeHTML(status)}<span>·</span>${(result.citations || []).length} verified ${result.citations?.length === 1 ? "citation" : "citations"}</div>
      </div>${renderSources(result.sources || [])}`;
    attachCitationLinks();
    $("#demoHint").hidden = true;
    answerArea.scrollIntoView({ behavior: "smooth", block: "end" });
  } catch (error) {
    answerArea.innerHTML = `<div class="question-bubble">${escapeHTML(trimmed)}</div><div class="error-card">${escapeHTML(error.message)}</div>`;
  } finally {
    $("#sendButton").disabled = false;
    $("#questionInput").focus();
  }
}

$("#askForm").addEventListener("submit", (event) => {
  event.preventDefault();
  const input = $("#questionInput");
  const question = input.value;
  if (question.trim()) {
    input.value = "";
    input.style.height = "auto";
    submitQuestion(question);
  }
});

$("#questionInput").addEventListener("input", (event) => {
  event.currentTarget.style.height = "auto";
  event.currentTarget.style.height = `${Math.min(event.currentTarget.scrollHeight, 150)}px`;
});

$("#questionInput").addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") $("#askForm").requestSubmit();
});

document.querySelectorAll("[data-question]").forEach((button) => {
  button.addEventListener("click", () => {
    const input = $("#questionInput");
    input.value = button.dataset.question;
    input.focus();
    input.style.height = "auto";
    input.style.height = `${input.scrollHeight}px`;
  });
});

$("#browseButton").addEventListener("click", (event) => { event.stopPropagation(); $("#fileInput").click(); });
$("#dropZone").addEventListener("click", (event) => { if (!event.target.closest("button")) $("#fileInput").click(); });
$("#dropZone").addEventListener("keydown", (event) => { if (event.key === "Enter" || event.key === " ") $("#fileInput").click(); });
$("#fileInput").addEventListener("change", (event) => { uploadFiles(event.currentTarget.files); event.currentTarget.value = ""; });
$("#refreshButton").addEventListener("click", () => loadHealth());
$("#demoButton").addEventListener("click", loadDemo);

const dropZone = $("#dropZone");
for (const eventName of ["dragenter", "dragover"]) dropZone.addEventListener(eventName, (event) => { event.preventDefault(); dropZone.classList.add("dragging"); });
for (const eventName of ["dragleave", "drop"]) dropZone.addEventListener(eventName, (event) => { event.preventDefault(); dropZone.classList.remove("dragging"); });
dropZone.addEventListener("drop", (event) => uploadFiles(event.dataTransfer.files));

const settingsDialog = $("#settingsDialog");
$("#settingsButton").addEventListener("click", () => {
  $("#apiKeyInput").value = localStorage.getItem("rag-api-key") || "";
  settingsDialog.showModal();
});
$("#saveKeyButton").addEventListener("click", (event) => {
  event.preventDefault();
  const value = $("#apiKeyInput").value.trim();
  if (value) localStorage.setItem("rag-api-key", value);
  else localStorage.removeItem("rag-api-key");
  settingsDialog.close();
  loadHealth();
});
$("#toggleKey").addEventListener("click", () => {
  const input = $("#apiKeyInput");
  const visible = input.type === "text";
  input.type = visible ? "password" : "text";
  $("#toggleKey").textContent = visible ? "Show" : "Hide";
});

loadHealth();
