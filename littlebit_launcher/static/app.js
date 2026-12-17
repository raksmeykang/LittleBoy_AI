/* LittleBoy AI — zero-build browser UI. */

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

const PAGE_META = {
  chat: ["Chat", "Talk to a locally running model."],
  models: ["LLM Models", "Fetch, manage and select LittleBit, Strata and MLX models."],
  "loaded-models": ["Loaded Models", "Models held in memory across all engines. Unload them here."],
  "general-models": ["LLM Models · General", "General LLM models: GGUF, safetensors and Ollama-compatible entries."],
  "littlebit-models": ["LLM Models · LittleBit", "LittleBit GGUF and sub-1-bit model downloads."],
  "strata-models": ["LLM Models · Strata", "Download and launch Strata packs."],
  "mlx-models": ["LLM Models · MLX", "Apple Silicon MLX model repositories."],
  comfyui: ["Media Models", "Manage ComfyUI models and NPU sidecar models."],
  "comfyui-media": ["Media Models · ComfyUI", "Manage checkpoints, LoRAs, VAEs and ComfyUI outputs."],
  "npu-media": ["Media Models · NPU", "Native sidecar models exposed as android:<name>."],
  train: ["Training", "Run LittleBit distillation and AI-Toolkit LoRA jobs."],
  "littlebit-training": ["Training · LittleBit", "Run the LittleBit sub-1-bit distillation recipes."],
  "lora-training": ["Training · LoRA [using AI-Toolkit]", "Run LoRA jobs with AI-Toolkit via a custom command."],
  api: ["API", "Expose the same LLM and media APIs to clients on your network."],
  "api-llm": ["API · LLM", "OpenAI-compatible chat and model endpoints."],
  "api-media": ["API · Media", "ComfyUI-compatible model, prompt and event endpoints."],
  settings: ["Settings", "Engines, server options and storage paths."],
};

const PAGE_VIEWS = {
  "loaded-models": { base: "loaded", kind: "" },
  "general-models": { base: "models", kind: "general" },
  "littlebit-models": { base: "models", kind: "littlebit" },
  "strata-models": { base: "models", kind: "strata" },
  "mlx-models": { base: "models", kind: "mlx" },
  "comfyui-media": { base: "comfyui", kind: "comfyui" },
  "npu-media": { base: "comfyui", kind: "npu" },
  "littlebit-training": { base: "train", kind: "littlebit-train" },
  "lora-training": { base: "train", kind: "lora-train" },
  "api-llm": { base: "api", kind: "llm" },
  "api-media": { base: "api", kind: "media" },
};

function currentView() {
  return PAGE_VIEWS[state.activePage] || { base: state.activePage, kind: "" };
}

const state = {
  activePage: "chat",
  health: null,
  hardware: null,
  strata: null,
  comfy: null,
  comfyFolders: [],
  comfyOutputs: [],
  settings: {},
  models: [],
  loaded: { models: [], streaming: null },
  streaming: null,
  catalog: [],
  downloads: [],
  engines: {},
  presets: [],
  jobs: [],
  currentPreset: null,
  selectedJob: null,
  chat: [],
  busy: false,
  controller: null,
  logSource: null,
};

let reconnectTimer = null;

/* ---------------------------------------------------------------- utilities */

function hostOS() {
  const params = new URLSearchParams(location.search);
  const forced = params.get("os");
  if (forced) return forced.toLowerCase();
  const ua = navigator.userAgent || "";
  const hint = (navigator.userAgentData?.platform || navigator.platform || "").toLowerCase();
  if (/android/.test(ua) || /android/.test(hint)) return "android";
  if (/iphone|ipad|ipod|ios/.test(ua) || /ios/.test(hint)) return "ios";
  if (/mac|darwin/.test(hint) || /macintosh|mac os x/.test(ua)) return "macos";
  if (/win/.test(hint) || /windows/.test(ua)) return "windows";
  if (/linux/.test(hint) || /linux/.test(ua)) return "linux";
  return "unknown";
}

async function api(path, options = {}) {
  const init = {
    ...options,
    headers: {
      "Content-Type": "application/json",
      "X-LittleBoy-OS": hostOS(),
      ...(options.headers || {}),
    },
  };
  if (init.body && typeof init.body !== "string") init.body = JSON.stringify(init.body);
  const response = await fetch(path, init);
  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`;
    try {
      const payload = await response.json();
      detail = payload.detail || JSON.stringify(payload);
    } catch (_) { /* keep status text */ }
    throw new Error(detail);
  }
  if (response.status === 204) return null;
  return response.json();
}

function nativeHost() {
  return window.webkit?.messageHandlers?.littleboy || null;
}

function hostCall(action, payload = {}) {
  const host = nativeHost();
  if (!host) return Promise.reject(new Error("Native folder picker is unavailable"));
  const token = `h${Date.now()}${Math.random().toString(36).slice(2, 8)}`;
  return new Promise((resolve, reject) => {
    window[`littleboyResolve_${token}`] = (result = {}) => {
      delete window[`littleboyResolve_${token}`];
      if (result.error) reject(new Error(result.error));
      else resolve(result);
    };
    host.postMessage({ action, token, ...payload });
  });
}

async function chooseModelDirectory(kind) {
  if (nativeHost()) {
    const result = await hostCall("pickDirectory", { kind });
    return result.path;
  }
  const hint = kind === "media" ? "/path/to/ComfyUI/models" : "/path/to/llm-models";
  return prompt("Model directory path (must be visible to the backend container):", hint) || "";
}

async function applyModelDirectory(kind, path) {
  if (!path) throw new Error("Choose a directory first");
  if (nativeHost()) {
    const result = await hostCall("mountDirectory", { kind, path });
    return result.containerPath;
  }
  return path;
}

let toastTimer = null;
function toast(message, kind = "") {
  const el = $("#toast");
  el.textContent = message;
  el.className = `toast ${kind}`;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.add("hidden"), 3600);
}

function escapeHtml(text) {
  return String(text).replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[c]);
}

function formatContent(text) {
  let safe = escapeHtml(text);
  if ($("#hide-thinking").checked) {
    safe = safe.replace(
      /&lt;think&gt;([\s\S]*?)&lt;\/think&gt;/g,
      (_, reasoning) => `<details><summary>reasoning</summary><pre>${reasoning.trim()}</pre></details>`
    );
  }
  return safe;
}

function recommendResources(item) {
  const fmt = String(item.fmt || item.format || "").toLowerCase();
  const engine = String(item.engine || "").toLowerCase();
  const tags = Array.isArray(item.tags) ? item.tags.map((t) => String(t).toLowerCase()) : [];
  const name = String(item.name || item.model_ref || "").toLowerCase();
  const ref = String(item.model_ref || item.path || "").toLowerCase();
  const text = `${name} ${ref}`;
  const size = Number(item.size_gb) || 0;
  const isComfy = fmt === "comfyui" || engine === "comfyui" || tags.includes("comfyui") || Boolean(item.comfy_folder);
  const isStrata = fmt === "strata" || engine === "strata" || tags.includes("strata") || text.includes(".strata");
  const isMlx = fmt === "mlx" || engine === "mlx" || tags.includes("mlx") || text.includes("mlx");
  const isLittleBit = tags.includes("littlebit") || tags.includes("sub-1-bit") || text.includes("littlebit");

  let ram = 4;
  let vram = 0;
  let gpu = "Optional";
  let note = "CPU works";

  if (isComfy) {
    const folder = String(item.comfy_folder || "").toLowerCase();
    if (["checkpoints", "diffusion_models", "unet"].includes(folder)) {
      ram = Math.max(12, Math.ceil(size * 2.2) + 4);
      vram = Math.max(8, Math.ceil(size * 1.1));
      gpu = "Recommended";
      note = "Image generation";
    } else if (["loras", "controlnet", "clip", "text_encoders", "vae", "clip_vision"].includes(folder)) {
      ram = Math.max(8, Math.ceil(size * 2) + 4);
      vram = Math.max(4, Math.ceil(size));
      gpu = "Helpful";
      note = "Companion model";
    } else {
      ram = Math.max(8, Math.ceil(size * 2) + 4);
      vram = Math.max(4, Math.ceil(size));
      gpu = "Optional";
      note = "Media model";
    }
  } else if (isStrata) {
    ram = Math.max(8, Math.ceil(size * 1.2) + 2);
    vram = Math.max(0, Math.ceil(size * 0.8));
    gpu = vram >= 8 ? "Recommended" : "Optional";
    note = "Strata engine";
  } else if (isMlx) {
    ram = Math.max(8, Math.ceil(size * 1.25) + 4);
    vram = 0;
    gpu = "Apple GPU/Metal";
    note = "Unified memory";
  } else if (isLittleBit) {
    ram = Math.max(8, Math.ceil(size * 1.15) + 4);
    vram = Math.max(0, Math.ceil(size * 0.7));
    gpu = size >= 8 ? "Recommended" : "Optional";
    note = "Low-bit/experimental";
  } else if (fmt === "gguf" || engine === "llama_cpp" || text.endsWith(".gguf") || text.includes("gguf")) {
    ram = Math.max(4, Math.ceil(size * 1.2) + 2);
    vram = Math.max(0, Math.ceil(size * 0.9));
    gpu = size >= 6 ? "Recommended" : "Optional";
    note = "llama.cpp";
  } else {
    ram = Math.max(8, Math.ceil(size * 1.3) + 4);
    vram = Math.max(0, Math.ceil(size));
    gpu = size >= 4 ? "Recommended" : "Optional";
    note = engine || fmt || "model";
  }

  return { ram, vram, gpu, note, isMlx, isComfy };
}

function formatRecommendation(item) {
  const rec = recommendResources(item);
  const size = Number(item.size_gb) || 0;
  const approx = size > 0 ? "" : "~";
  const ram = rec.isMlx ? `${approx}${rec.ram} GB unified RAM` : `${approx}${rec.ram} GB RAM`;
  const gpu = rec.isMlx
    ? "Apple GPU (Metal)"
    : rec.vram > 0
      ? `${rec.gpu} · ${approx}${rec.vram} GB VRAM`
      : `${rec.gpu} GPU`;
  return { ...rec, ram, gpuLabel: gpu, text: `${ram} · ${gpu}` };
}

function fmtBytes(bytes) {
  if (!bytes) return "0 B";
  const units = ["B", "KB", "MB", "GB", "TB"];
  const i = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
  return `${(bytes / Math.pow(1024, i)).toFixed(i ? 1 : 0)} ${units[i]}`;
}

function statusBadge(status) {
  const colors = {
    done: "var(--accent-2)", running: "var(--accent)", downloading: "var(--accent)",
    failed: "var(--danger)", cancelled: "var(--warn)", stopped: "var(--warn)",
    interrupted: "var(--warn)", queued: "var(--muted)",
    loaded: "var(--accent-2)", loading: "var(--warn)", streaming: "var(--accent)",
  };
  return `<span class="badge" style="color:${colors[status] || "var(--muted)"}">${escapeHtml(status)}</span>`;
}

function makeButton(label, cls, onClick) {
  const btn = document.createElement("button");
  btn.className = `btn small ${cls}`;
  btn.textContent = label;
  btn.addEventListener("click", onClick);
  return btn;
}

/* ------------------------------------------------------------------ startup */

document.addEventListener("DOMContentLoaded", () => {
  bindNavigation();
  bindChat();
  bindModels();
  bindTraining();
  bindApi();
  bindComfy();
  bindStorage();
  bindSettings();
  const initial = pageFromHash();
  if (initial && initial !== "chat") showPage(initial, false);
  refreshAll();
  setInterval(poll, 1600);
});

function pageFromHash() {
  const page = (location.hash || "").replace(/^#\/?/, "");
  return PAGE_META[page] ? page : "chat";
}

function bindNavigation() {
  $$(".nav-item, .nav-subitem").forEach((item) => {
    item.addEventListener("click", () => showPage(item.dataset.page));
  });
  window.addEventListener("hashchange", () => showPage(pageFromHash(), false));
  $("#refresh-btn").addEventListener("click", refreshAll);
}

function showPage(page, updateHash = true) {
  if (!PAGE_META[page]) return;
  state.activePage = page;
  const view = currentView();
  $$(".nav-item, .nav-subitem").forEach((item) => {
    const group = item.closest(".nav-group");
    const own = item.dataset.page === page;
    const parent = group && item.classList.contains("nav-parent") && group.querySelector(`[data-page="${page}"]`);
    item.classList.toggle("active", own || Boolean(parent));
  });
  $$(".page").forEach((section) => section.classList.toggle("active", section.id === `page-${view.base}`));
  const [title, subtitle] = PAGE_META[page];
  $("#page-title").textContent = title;
  $("#page-subtitle").textContent = subtitle;
  if (updateHash) history.replaceState(null, "", `#/${page}`);
  applyPageFilters();
  if (view.base === "loaded") { renderLoadedModels(); renderStreamStatus(); }
  if (view.base === "api") renderApi();
  if (view.base === "comfyui") refreshComfy();
  if (view.base === "settings") { fillSettings(); renderAndroidHardware(); renderStrataStatus(); }
  poll();
}

function modelTags(item) {
  return Array.isArray(item.tags) ? item.tags : [];
}

function isMediaItem(item) {
  return item.fmt === "comfyui"
    || item.engine === "comfyui"
    || modelTags(item).includes("comfyui")
    || Boolean(item.comfy_folder);
}

function isMlxItem(item) {
  return item.fmt === "mlx" || item.engine === "mlx" || modelTags(item).includes("mlx");
}

function isStrataItem(item) {
  return item.fmt === "strata" || item.engine === "strata" || modelTags(item).includes("strata");
}

function isLittleBitItem(item) {
  if (isMediaItem(item) || isMlxItem(item) || isStrataItem(item)) return false;
  const text = `${item.name || ""} ${item.repo_id || ""} ${item.id || ""}`.toLowerCase();
  return modelTags(item).includes("littlebit") || text.includes("littlebit");
}

function visibleCatalog() {
  const { kind } = currentView();
  if (kind === "general") return state.catalog.filter(isGeneralItem);
  if (kind === "littlebit") return state.catalog.filter(isLittleBitItem);
  if (kind === "strata") return state.catalog.filter(isStrataItem);
  if (kind === "mlx") return state.catalog.filter(isMlxItem);
  // The LLM section never shows media entries; those belong to Media Models.
  return state.catalog.filter((item) => !isMediaItem(item));
}

function isGeneralItem(item) {
  return !isMediaItem(item) && !isLittleBitItem(item) && !isStrataItem(item) && !isMlxItem(item);
}

function visibleModels() {
  const { kind } = currentView();
  if (kind === "general") return state.models.filter(isGeneralItem);
  if (kind === "littlebit") return state.models.filter(isLittleBitItem);
  if (kind === "strata") return state.models.filter(isStrataItem);
  if (kind === "mlx") return state.models.filter(isMlxItem);
  // The LLM section never shows media entries; those belong to Media Models.
  return state.models.filter((model) => !isMediaItem(model));
}

function visiblePresets() {
  const { kind } = currentView();
  if (kind === "littlebit-train") {
    return state.presets.filter((preset) => preset.id.startsWith("littlebit"));
  }
  if (kind === "lora-train") {
    return state.presets.filter((preset) => {
      const text = `${preset.id} ${preset.title} ${preset.description}`.toLowerCase();
      return /lora|ai-toolkit|custom/.test(text);
    });
  }
  return state.presets;
}

function applyPageFilters() {
  const { base, kind } = currentView();

  if (base === "loaded") {
    renderLoadedModels();
    renderStreamStatus();
  }

  if (base === "models") {
    const label = $("#catalog-label");
    if (label) {
      label.textContent = {
        general: "General LLM models",
        littlebit: "Verified LittleBit repositories",
        strata: "Verified Strata packs",
        mlx: "Verified MLX repositories",
      }[kind] || "Verified LittleBit, Strata and ComfyUI repositories";
    }
    renderInstalled();
    renderDownloads();
    renderCatalog();
  }

  if (base === "comfyui") {
    const npuOnly = kind === "npu";
    const comfyOnly = kind === "comfyui";
    $("#media-storage-card").hidden = npuOnly;
    $("#comfy-grid").hidden = npuOnly;
    $("#comfy-outputs-card").hidden = npuOnly;
    $("#npu-card").hidden = comfyOnly;
  }

  if (base === "train") {
    const lora = kind === "lora-train";
    $("#train-notice").hidden = lora;
    $("#lora-toolkit-card").hidden = !lora;
    renderPresets();
  }

  if (base === "api") {
    const group = kind === "llm" || kind === "media" ? kind : "";
    $$("#api-table tbody tr").forEach((row) => {
      const rowGroup = row.dataset.group || "common";
      row.hidden = Boolean(group) && rowGroup !== "common" && rowGroup !== group;
    });
  }
}

function markBackendOffline(text = "Backend unreachable — retrying…") {
  $("#status-dot").className = "dot offline";
  $("#status-text").textContent = text;
  if (reconnectTimer) return;
  reconnectTimer = setInterval(async () => {
    try {
      await api("/api/health");
      clearInterval(reconnectTimer);
      reconnectTimer = null;
      await refreshAll();
      toast("Backend connected", "ok");
    } catch (_) { /* keep retrying while the container starts */ }
  }, 2000);
}

function markBackendOnline() {
  $("#status-dot").className = "dot online";
  if (!reconnectTimer) return;
  clearInterval(reconnectTimer);
  reconnectTimer = null;
}

async function fetchLoaded() {
  try {
    return await api("/api/loaded-models");
  } catch (_) {
    // Older backends do not expose the loaded-model registry yet. Keep the
    // rest of the UI online instead of failing the whole poll cycle.
    return { models: [], streaming: null };
  }
}

function optional(path, fallback) {
  return api(path).catch(() => fallback);
}

async function refreshAll() {
  try {
    markBackendOnline();
    const [health, settings, models, catalog, downloads, engines, trainData, hardware, strata, comfy, comfyFolders, comfyOutputs, loadedData] = await Promise.all([
      api("/api/health"), api("/api/settings"), api("/api/models"), api("/api/catalog"),
      api("/api/downloads"), api("/api/engines"), api("/api/train/presets"), api("/api/hardware"), api("/api/strata"),
      optional("/api/comfyui/status", { reachable: false, detail: "ComfyUI status unavailable", folder_counts: {}, total_models: 0 }),
      optional("/api/comfyui/folders", { folders: [] }),
      optional("/api/comfyui/outputs", { images: [] }),
      fetchLoaded(),
    ]);
    state.health = health;
    state.hardware = hardware;
    state.strata = strata;
    state.comfy = comfy;
    state.comfyFolders = comfyFolders.folders || [];
    state.comfyOutputs = comfyOutputs.images || [];
    state.settings = settings;
    state.models = models.models;
    state.loaded = loadedData;
    if (loadedData.streaming) state.streaming = loadedData.streaming;
    state.catalog = catalog.items;
    state.downloads = downloads.jobs;
    state.engines = engines;
    state.presets = trainData.presets;
    const jobs = await api("/api/train/jobs");
    state.jobs = jobs.jobs;

    document.documentElement.dataset.theme = settings.theme || "dark";
    $("#status-dot").className = `dot online`;
    $("#status-text").textContent = `${health.platform} · ${models.models.length} model(s)`;
    $("#version-label").textContent = `v${health.version} · ${health.data_home}`;
    $("#engine-select").value = settings.engine;
    $("#chat-model").value = settings.default_model || "";
    $("#chat-meta").textContent = currentModelName();

    renderEngineStatus();
    renderLoadedModels();
    renderStreamStatus();
    renderInstalled();
    renderDownloads();
    renderCatalog();
    renderChatModelOptions();
    renderPresets();
    renderJobs();
    fillSettings();
    renderStorage();
    renderNpuModels();
    renderAndroidHardware();
    renderStrataStatus();
    renderComfy();
    renderPaths();
    renderApi();
    applyPageFilters();
  } catch (_) {
    markBackendOffline();
  }
}

function renderSystemFooter() {
  const host = $("#app-hardware");
  if (!host) return;
  const sys = state.system;
  if (!sys) { host.textContent = ""; return; }
  const parts = [];
  if (Number.isFinite(sys.cpu_percent)) parts.push(`CPU ${sys.cpu_percent}%`);
  if (sys.memory?.total_gb) parts.push(`RAM ${sys.memory.used_gb}/${sys.memory.total_gb} GB`);
  if (sys.gpu) {
    // Show what the model itself holds (allocated); the driver's "used" also
    // counts the CUDA context and other desktop apps.
    const held = Number.isFinite(sys.gpu.allocated_gb) ? sys.gpu.allocated_gb : sys.gpu.used_gb;
    parts.push(`GPU ${held}/${sys.gpu.total_gb} GB`);
  }
  host.innerHTML = parts.map((part) => `<span>${escapeHtml(part)}</span>`).join("");
  if (sys.gpu) host.title = `${sys.gpu.name} · driver reports ${sys.gpu.used_gb} GB used (includes CUDA context and other apps)`;
}

async function refreshSystem() {
  const now = Date.now();
  if (now - (state.systemAt || 0) < 5000) return;
  state.systemAt = now;
  try {
    state.system = await api("/api/system");
  } catch (_) {
    return;
  }
  renderSystemFooter();
}

async function poll() {
  try {
    await refreshSystem();
    if (reconnectTimer) {
      await refreshAll();
      return;
    }
    const health = await api("/api/health");
    markBackendOnline();
    $("#status-text").textContent = `${health.platform} · ${health.model_count ?? state.models.length} model(s)`;
    await refreshLoaded();
    const { base } = currentView();
    if (base === "models") {
      const [models, downloads] = await Promise.all([api("/api/models"), api("/api/downloads")]);
      state.models = models.models;
      state.downloads = downloads.jobs;
      renderInstalled();
      renderDownloads();
      renderCatalog();
      renderChatModelOptions();
      applyPageFilters();
    } else if ((state.loaded?.models || []).some((m) => m.state === "loading")) {
      renderInstalled();
    } else if (base === "comfyui") {
      await refreshComfy();
    } else if (base === "train") {
      const jobs = await api("/api/train/jobs");
      state.jobs = jobs.jobs;
      renderJobs();
    }
  } catch (_) {
    markBackendOffline();
  }
}

/* --------------------------------------------------------------------- chat */

function currentModelName() {
  const ref = state.settings.default_model;
  if (ref && ref.startsWith("android:")) return `Android native · ${ref.slice(8)} · Recommended: 4+ GB RAM`;
  if (ref && ref.startsWith("strata:")) return `Strata · ${ref.slice(7)} · Recommended: see model card`;
  const model = state.models.find((m) => m.id === ref);
  if (!model) return "No model selected (setup helper)";
  const rec = formatRecommendation(model);
  return `${model.name} · ${model.fmt}${model.size_gb ? ` · ${model.size_gb} GB` : ""} · ${rec.ram}`;
}

function loadedChatChoices() {
  const choices = [];
  const seen = new Set();
  (state.loaded?.models || []).filter((entry) => !isMediaItem(entry)).forEach((entry) => {
    let value = "";
    let label = entry.name || entry.model_ref || "Loaded model";
    if (entry.engine === "strata") {
      value = `strata:${entry.model_ref}`;
      label = `Strata · ${entry.model_ref}`;
    } else if (entry.engine === "android") {
      value = `android:${entry.model_ref}`;
      label = `Android · ${entry.model_ref}`;
    } else if (entry.engine === "ollama") {
      value = entry.model_ref;
      label = `Ollama · ${entry.model_ref}`;
    } else {
      const model = state.models.find((m) => (entry.model_path && m.path === entry.model_path) || m.id === entry.model_ref || m.ollama_name === entry.model_ref);
      if (model) {
        const rec = formatRecommendation(model);
        value = model.id;
        label = `${model.name} · ${model.fmt}${model.size_gb ? ` · ${model.size_gb} GB` : ""} · ${rec.ram}`;
      } else if (entry.model_path) {
        value = entry.model_path;
      }
    }
    if (value && !seen.has(value)) {
      seen.add(value);
      choices.push({ value, label });
    }
  });
  return choices;
}

function renderChatModelOptions() {
  const select = $("#chat-model");
  if (!select) return;
  const previous = select.value;
  const filter = (state.chatModelFilter || "").trim().toLowerCase();
  const all = loadedChatChoices();
  const choices = filter ? all.filter((c) => c.label.toLowerCase().includes(filter)) : all;
  select.innerHTML = `<option value="">${all.length ? "Select a loaded model" : "No models loaded"}</option>`;
  choices.forEach((choice) => {
    const option = document.createElement("option");
    option.value = choice.value;
    option.textContent = choice.label;
    select.appendChild(option);
  });
  const values = choices.map((c) => c.value);
  const preferred = values.includes(state.settings.default_model) ? state.settings.default_model : (values.includes(previous) ? previous : "");
  select.value = preferred;
  $("#chat-meta").textContent = currentModelName();
}

function renderEngineStatus() {
  const engines = state.engines.engines || {};
  const names = ["auto", ...Object.keys(engines)];
  if (!names.includes(state.settings.engine)) state.settings.engine = "auto";

  for (const id of ["#engine-select", "#set-engine"]) {
    const select = $(id);
    if (!select) continue;
    select.innerHTML = "";
    names.forEach((name) => {
      const option = document.createElement("option");
      option.value = name;
      option.textContent = name === "auto" ? "Auto (recommended)" : (engines[name]?.label || name);
      select.appendChild(option);
    });
    select.value = state.settings.engine;
  }

  $("#engine-status-card").innerHTML = `
    <h3>Engine status</h3>
    <ul>${names.filter((n) => n !== "auto").map((name) => {
      const info = engines[name] || {};
      return `<li><span>${escapeHtml(info.label || name)}</span>
        <span class="${info.available ? "ok" : "no"}">${info.available ? "ready" : "missing"}</span></li>`;
    }).join("")}</ul>
    <p class="muted small">${escapeHtml(state.engines.note || "")}</p>`;
}

function bindChat() {
  $("#max-tokens").addEventListener("input", (e) => ($("#max-tokens-value").textContent = e.target.value));
  $("#temperature").addEventListener("input", (e) => ($("#temperature-value").textContent = e.target.value));
  $("#top-p").addEventListener("input", (e) => ($("#top-p-value").textContent = e.target.value));
  $("#hide-thinking").addEventListener("change", rerenderChat);
  $("#clear-chat").addEventListener("click", () => {
    state.chat = [];
    $("#chat-log").innerHTML = "";
  });
  $("#chat-model-search").addEventListener("input", (e) => {
    state.chatModelFilter = e.target.value;
    renderChatModelOptions();
  });
  $("#chat-model").addEventListener("change", async (e) => {
    const value = e.target.value;
    try {
      if (value.startsWith("android:") || value.startsWith("strata:")) {
        const engine = value.split(":", 1)[0];
        await api("/api/settings", { method: "PATCH", body: { default_model: value, engine } });
        state.settings.default_model = value;
        state.settings.engine = engine;
        $("#engine-select").value = engine;
      } else if (state.models.some((m) => m.id === value)) {
        await api(`/api/models/${value}/select`, { method: "POST" });
        state.settings.default_model = value;
      }
      $("#chat-meta").textContent = currentModelName();
      toast("Default model updated", "ok");
    } catch (err) { toast(err.message, "error"); }
  });
  $("#engine-select").addEventListener("change", async (e) => {
    try {
      await api("/api/settings", { method: "PATCH", body: { engine: e.target.value } });
      state.settings.engine = e.target.value;
      await refreshEngines();
      toast("Engine preference saved", "ok");
    } catch (err) { toast(err.message, "error"); }
  });
  $("#chat-form").addEventListener("submit", (e) => { e.preventDefault(); sendChat(); });
  $("#stop-btn").addEventListener("click", () => state.controller?.abort());
  $("#chat-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendChat(); }
  });
}

async function refreshEngines() {
  state.engines = await api("/api/engines");
  renderEngineStatus();
}

function addMessage(role, text = "") {
  const log = $("#chat-log");
  const empty = log.querySelector(".empty-state");
  if (empty) empty.remove();
  const div = document.createElement("div");
  div.className = `message ${role}`;
  const label = document.createElement("span");
  label.className = "role";
  label.textContent = role === "user" ? "You" : role === "error" ? "Error" : "Assistant";
  const body = document.createElement("span");
  body.className = "body";
  body.textContent = text;
  div.append(label, body);
  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
  return { div, body };
}

function rerenderChat() {
  const bodies = $$("#chat-log .message.assistant .body");
  state.chat.filter((m) => m.role === "assistant").forEach((msg, i) => {
    if (bodies[i]) bodies[i].innerHTML = formatContent(msg.content);
  });
}

async function parseSSE(response, onData) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let split;
    while ((split = buffer.indexOf("\n\n")) >= 0) {
      const block = buffer.slice(0, split);
      buffer = buffer.slice(split + 2);
      const data = block.split("\n").filter((line) => line.startsWith("data:")).map((line) => line.slice(5).trim()).join("\n");
      if (data) onData(data);
    }
  }
}

async function sendChat() {
  if (state.busy) return;
  const input = $("#chat-input");
  const text = input.value.trim();
  if (!text) return;

  const system = $("#system-prompt").value.trim();
  const messages = [];
  if (system) messages.push({ role: "system", content: system });
  messages.push(...state.chat, { role: "user", content: text });
  state.chat.push({ role: "user", content: text });
  addMessage("user", text);
  input.value = "";
  state.busy = true;
  state.chatPhase = "processing";
  state.chatStarted = Date.now();
  state.chatFirstTokenAt = null;
  state.chatTokens = 0;
  $("#send-btn").disabled = true;
  $("#stop-btn").classList.remove("hidden");
  renderStreamStatus();
  const assistant = addMessage("assistant", "processing prompt…");

  state.controller = new AbortController();
  let full = "";
  try {
    const response = await fetch("/v1/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-LittleBoy-OS": hostOS() },
      signal: state.controller.signal,
      body: JSON.stringify({
        model: state.settings.default_model || undefined,
        messages,
        stream: true,
        max_tokens: Number($("#max-tokens").value),
        temperature: Number($("#temperature").value),
        top_p: Number($("#top-p").value),
      }),
    });
    if (!response.ok) {
      const payload = await response.json().catch(() => ({}));
      throw new Error(payload.detail || `HTTP ${response.status}`);
    }
    const streamModel = response.headers.get("X-LittleBoy-Model");
    const streamEngine = response.headers.get("X-LittleBoy-Engine");
    if (streamModel) {
      state.streaming = { name: streamModel, engine: streamEngine || "", engine_label: streamEngine || "", state: "loading" };
      renderStreamStatus();
    }
    let started = false;
    await parseSSE(response, (raw) => {
      if (raw === "[DONE]") return;
      const data = JSON.parse(raw);
      if (data.error) throw new Error(data.error);
      if (data.model && !state.streaming) {
        state.streaming = { name: data.model, engine: "", engine_label: "", state: "streaming" };
        renderStreamStatus();
      }
      const delta = data.choices?.[0]?.delta?.content || "";
      if (!delta) return;
      if (state.streaming?.state === "loading") {
        state.streaming = { ...state.streaming, state: "streaming" };
        renderStreamStatus();
      }
      if (!started) { assistant.body.textContent = ""; started = true; state.chatPhase = "streaming"; state.chatFirstTokenAt = Date.now(); }
      state.chatTokens = (state.chatTokens || 0) + 1;
      full += delta;
      assistant.body.textContent = full;
      renderStreamStatus();
      $("#chat-log").scrollTop = $("#chat-log").scrollHeight;
    });
    assistant.body.innerHTML = formatContent(full);
    state.chat.push({ role: "assistant", content: full });
  } catch (err) {
    if (err.name === "AbortError") {
      assistant.body.textContent = (full || "") + "\n[stopped]";
      state.chat.push({ role: "assistant", content: full });
    } else {
      assistant.div.className = "message error";
      assistant.body.textContent = err.message;
    }
    toast(err.message, "error");
  } finally {
    state.busy = false;
    state.chatPhase = "idle";
    state.chatStarted = null;
    state.chatFirstTokenAt = null;
    state.chatTokens = 0;
    state.controller = null;
    state.streaming = null;
    if (state.loaded) state.loaded.streaming = null;
    renderStreamStatus();
    $("#send-btn").disabled = false;
    $("#stop-btn").classList.add("hidden");
  }
}

/* ------------------------------------------------------------------- models */

function bindModels() {
  $("#hf-search-btn").addEventListener("click", searchHuggingFace);
  $("#hf-files-btn").addEventListener("click", listHuggingFaceFiles);
  $("#hf-download-btn").addEventListener("click", downloadCustom);
  $("#import-btn").addEventListener("click", importLocal);
}

function formatSpeed(value) {
  return Number.isFinite(value) ? value.toFixed(1) : "--";
}

function sparkline(values, width = 30) {
  const glyphs = "▁▂▃▄▅▆▇█";
  const vals = values.slice(-width);
  if (!vals.length) return "";
  const max = Math.max(...vals, 0.001);
  return vals.map((v) => glyphs[Math.min(7, Math.max(0, Math.round((v / max) * 7)))]).join("");
}

function elapsedSeconds(entry) {
  const started = Date.parse(entry?.started_at || "");
  return Number.isFinite(started) ? Math.max(0, (Date.now() - started) / 1000) : null;
}

function renderMonitor() {
  const table = $("#monitor-table");
  if (!table) return;
  const entries = (state.loaded?.models || []).filter((m) => !isMediaItem(m));
  const live = entries.find((m) => m.state === "streaming");
  const badge = $("#monitor-state");
  const hero = $("#monitor-hero");
  const rates = $("#monitor-rates");
  const spark = $("#monitor-spark");

  const elapsed = live ? elapsedSeconds(live) : null;
  const answerRate = live && elapsed && elapsed > 1 ? Number(live.chunks) / elapsed : null;
  const reading = live?.phase === "reading";
  const prefillRate = live && Number(live.prompt_tokens) > 0 && Number(live.prefill_s) > 0
    ? Number(live.prompt_tokens) / Number(live.prefill_s)
    : null;
  const phase = live ? (live.phase || "streaming") : entries.some((m) => m.state === "loading") ? "loading" : entries.length ? "loaded" : "idle";
  badge.textContent = phase;
  hero.innerHTML = `${formatSpeed(reading ? null : answerRate)} <span class="monitor-unit">tok/s</span>`;
  rates.textContent = reading
    ? `Reading prompt… ${Math.round(elapsed || 0)}s`
    : `Prompt ${formatSpeed(prefillRate)} tok/s · Answer ${formatSpeed(answerRate)} tok/s`;
  spark.textContent = sparkline(state.speedHistory || []);
  spark.title = (state.speedHistory || []).map((v) => v.toFixed(1)).join(", ");

  if (!entries.length) {
    table.innerHTML = `<p class="muted small">No model activity yet. Load a model or send a chat message.</p>`;
    return;
  }
  table.innerHTML = entries.map((m) => {
    const active = ["loading", "streaming"].includes(m.state);
    const secs = active ? elapsedSeconds(m) : null;
    const tps = m.state === "streaming" && secs && secs > 1 ? Number(m.chunks) / secs : null;
    return `<div class="row${active ? " selected" : ""}">
      <div class="row-main">
        <div class="row-title">${escapeHtml(m.name)}</div>
        <div class="row-sub">${escapeHtml(m.engine_label || m.engine)} · ${statusBadge(m.state)} ${escapeHtml(m.message || "")}</div>
      </div>
      <div class="row-actions muted small">
        <span>${Number(m.chunks) || 0} tok</span>
        <span>${formatSpeed(tps)} tok/s</span>
        <span>${secs === null ? "--" : Math.round(secs) + "s"}</span>
      </div>
    </div>`;
  }).join("");
}

async function refreshLoaded() {
  const data = await fetchLoaded();
  state.loaded = data;
  state.streaming = data.streaming || null;
  const sig = (data.models || []).map((m) => `${m.id}:${m.state}`).join("|");
  if (sig !== state.loadedSignature) {
    state.loadedSignature = sig;
    renderChatModelOptions();
  }
  const live = (data.models || []).find((m) => m.state === "streaming");
  if (live) {
    const secs = elapsedSeconds(live);
    if (secs && secs > 1) {
      state.speedHistory = state.speedHistory || [];
      state.speedHistory.push(Number(live.chunks) / secs);
      if (state.speedHistory.length > 40) state.speedHistory.shift();
    }
  } else {
    state.speedHistory = [];
  }
  renderLoadedModels();
  renderMonitor();
  renderStreamStatus();
  return data;
}

function renderStreamStatus() {
  const raw = state.streaming || state.loaded?.streaming;
  const stream = raw && !isMediaItem(raw) ? raw : null;
  const paint = (line, badge, empty) => {
    if (!line || !badge) return;
    if (!stream) {
      badge.textContent = "idle";
      line.className = "stream-line";
      line.innerHTML = `<span class="muted small">${escapeHtml(empty)}</span>`;
      return;
    }
    const localPhase = state.chatPhase && state.chatPhase !== "idle" ? state.chatPhase : "";
    const loading = !localPhase && stream.state === "loading";
    const processing = localPhase === "processing" || (!localPhase && (stream.phase === "reading" || (stream.state === "loaded" && state.busy)));
    const streaming = !loading && !processing;
    badge.textContent = loading ? "loading" : processing ? "processing" : streaming ? "streaming" : "active";
    line.className = `stream-line ${loading || processing ? "loading" : "live"}`;
    const name = stream.name || stream.model_ref || "Unknown model";
    const engineLabels = { llama_cpp: "llama.cpp", littlebit: "LittleBit", mlx: "MLX", ollama: "Ollama", strata: "Strata", android: "Android", comfyui: "ComfyUI", demo: "Setup helper" };
    const engine = engineLabels[String(stream.engine || "").toLowerCase()] || stream.engine_label || stream.engine || "";
    const tokens = state.chatTokens || Number(stream.chunks) || 0;
    const startMs = state.chatStarted || Date.parse(stream.started_at || "");
    const elapsed = Number.isFinite(startMs) ? Math.max(0, (Date.now() - startMs) / 1000) : null;
    const speedStart = state.chatFirstTokenAt || startMs;
    const speedSeconds = Number.isFinite(speedStart) ? Math.max(0, (Date.now() - speedStart) / 1000) : null;
    const speed = streaming && speedSeconds && speedSeconds > 1 && tokens ? ` · ${(tokens / speedSeconds).toFixed(1)} tok/s` : "";
    const label = loading ? "Loading" : processing ? "Processing prompt…" : "Streaming from";
    line.innerHTML = `${loading || processing ? '<span class="spinner" aria-hidden="true"></span>' : "<span aria-hidden=\"true\">●</span>"}
      <span class="stream-name">${label} ${escapeHtml(name)}</span>
      ${engine ? `<span class="stream-engine">· ${escapeHtml(engine)}</span>` : ""}
      ${streaming && tokens ? `<span class="stream-engine">· ${tokens} token${tokens === 1 ? "" : "s"}</span>` : ""}
      ${speed}
      ${elapsed !== null && (loading || processing || streaming) ? `<span class="stream-engine">· ${Math.round(elapsed)}s</span>` : ""}`;
  };
  paint($("#app-streaming"), $("#app-stream-state"), "No active stream.");
}

function renderLoadedModels() {
  const list = $("#loaded-list");
  if (!list) return;
  const models = (state.loaded?.models || []).filter((model) => !isMediaItem(model));
  $("#loaded-count").textContent = models.length;
  if (!models.length) {
    list.innerHTML = `<p class="muted small">No models loaded yet. Use <strong>Load</strong> on an installed model, or send a chat message.</p>`;
    return;
  }
  list.innerHTML = "";
  models.forEach((model) => {
    const active = ["loading", "streaming"].includes(model.state);
    const row = document.createElement("div");
    row.className = `row${active ? " selected" : ""}`;
    const main = document.createElement("div");
    main.className = "row-main";
    const rec = formatRecommendation(model);
    const rawPct = Number(model.progress);
    const indeterminate = model.state === "loading" && (!Number.isFinite(rawPct) || rawPct < 0);
    const pct = indeterminate ? 100 : Math.max(0, Math.min(100, Number.isFinite(rawPct) ? rawPct : (model.state === "loaded" ? 100 : 0)));
    const progress = (model.state === "loading" || model.state === "streaming" || model.progress || model.message)
      ? `<div class="row-sub muted small">${escapeHtml(model.message || (model.state === "loading" ? "Loading…" : ""))}${model.state === "loading" && !indeterminate ? ` · ${Math.round(pct)}%` : ""}</div>
         <div class="progress${indeterminate ? " indeterminate" : ""}"><span style="width:${pct}%"></span></div>`
      : "";
    main.innerHTML = `<div class="row-title">${model.state === "loading" ? '<span class="spinner" aria-hidden="true"></span>' : ""}${statusBadge(model.state)} ${escapeHtml(model.name)}</div>
      <div class="row-sub">${escapeHtml(model.engine_label || model.engine)} · ${escapeHtml(model.model_ref || "")} · ${model.chunks || 0} chunk(s)${model.error ? ` · ${escapeHtml(model.error)}` : ""}</div>
      ${progress}
      <div class="muted small">Recommended: ${escapeHtml(rec.text)}</div>`;
    const actions = document.createElement("div");
    actions.className = "row-actions";
    const unload = makeButton("Unload", "danger", async () => {
      try {
        await api("/api/loaded-models/unload", { method: "POST", body: { id: model.id } });
        if (state.streaming?.id === model.id) state.streaming = null;
        toast(`${model.name} unloaded`, "ok");
        await refreshLoaded();
      } catch (err) { toast(err.message, "error"); }
    });
    unload.disabled = active;
    unload.title = active ? "Wait until loading/streaming finishes" : "Release this model from memory";
    actions.appendChild(unload);
    row.append(main, actions);
    list.appendChild(row);
  });
}

function loadedEntryForModel(model) {
  const loaded = state.loaded?.models || [];
  return loaded.find((entry) => {
    if (!entry || isMediaItem(entry)) return false;
    if (model.path && entry.model_path && entry.model_path === model.path) return true;
    const ref = entry.model_ref || "";
    return ref === model.id || ref === model.name || ref === model.ollama_name;
  }) || null;
}

function renderInstalled() {
  const list = $("#installed-list");
  const models = visibleModels();
  $("#installed-count").textContent = models.length;
  if (!models.length) {
    list.innerHTML = `<p class="muted small">No models in this view. Download one from the catalog below or import a local file.</p>`;
    return;
  }
  list.innerHTML = "";
  const activeDownloads = state.downloads.filter((j) => ["queued", "downloading"].includes(j.status));
  if (activeDownloads.length) {
    const note = document.createElement("p");
    note.className = "muted small";
    note.style.marginBottom = "10px";
    note.textContent = `Download in progress: ${activeDownloads.map((j) => j.name || j.filename).join(", ")}. Size may increase until all files finish.`;
    list.appendChild(note);
  }
  models.forEach((model) => {
    const row = document.createElement("div");
    row.className = `row${model.id === state.settings.default_model ? " selected" : ""}`;
    const main = document.createElement("div");
    main.className = "row-main";
    const fileCount = Array.isArray(model.files) ? model.files.length : 0;
    const fileNote = fileCount > 1 ? ` · ${fileCount} files` : "";
    const rec = formatRecommendation(model);
    const loaded = loadedEntryForModel(model);
    const rawPct = Number(loaded?.progress);
    const indeterminate = loaded?.state === "loading" && (!Number.isFinite(rawPct) || rawPct < 0);
    const pct = indeterminate ? 100 : Math.max(0, Math.min(100, Number.isFinite(rawPct) ? rawPct : (loaded?.state === "loaded" ? 100 : 0)));
    const startedMs = Date.parse(loaded?.started_at || "");
    const elapsed = loaded?.state === "loading" && Number.isFinite(startedMs) ? ` · ${Math.max(0, Math.round((Date.now() - startedMs) / 1000))}s` : "";
    const loadInfo = loaded
      ? `<div class="row-sub">${statusBadge(loaded.state)} ${escapeHtml(loaded.message || (loaded.state === "loading" ? "Loading…" : loaded.state === "failed" ? "Load failed" : "Ready"))}${loaded.state === "loading" && !indeterminate ? ` · ${Math.round(pct)}%` : ""}${elapsed}</div>
         ${(loaded.state === "loading" || loaded.state === "loaded") ? `<div class="progress${indeterminate ? " indeterminate" : ""}"><span style="width:${pct}%"></span></div>` : ""}`
      : "";
    main.innerHTML = `<div class="row-title">${escapeHtml(model.name)}</div>
      <div class="row-sub">${escapeHtml(model.fmt)} · ${model.size_gb || 0} GB${fileNote} · ${escapeHtml(model.repo_id || model.source)} ${model.exists ? "" : "· FILE MISSING"}</div>
      <div class="muted small">Recommended: ${escapeHtml(rec.text)}</div>
      ${loadInfo}`;
    const actions = document.createElement("div");
    actions.className = "row-actions";
    actions.appendChild(makeButton(model.id === state.settings.default_model ? "Active" : "Select", "ghost", async () => {
      try {
        await api(`/api/models/${model.id}/select`, { method: "POST" });
        if (model.fmt === "strata") {
          await api("/api/settings", { method: "PATCH", body: { engine: "strata" } });
          state.settings.engine = "strata";
        }
        state.settings.default_model = model.id;
        renderInstalled(); renderChatModelOptions(); toast("Default model updated", "ok");
      } catch (err) { toast(err.message, "error"); }
    }));
    const loadBtn = makeButton(loaded?.state === "loading" ? "Loading…" : loaded?.state === "loaded" ? "Loaded" : loaded?.state === "failed" ? "Retry Load" : "Load", loaded?.state === "loaded" ? "ghost" : "primary", async () => {
      try {
        loadBtn.disabled = true;
        loadBtn.textContent = "Loading…";
        await api("/api/loaded-models/load", { method: "POST", body: { model: model.id } });
        toast(`Loading ${model.name}…`, "ok");
        await refreshLoaded();
      } catch (err) {
        toast(err.message, "error");
        loadBtn.disabled = false;
        loadBtn.textContent = "Load";
      }
    });
    const media = isMediaItem(model);
    const looksLittleBit = /littlebit|sub-1-bit/i.test(String(model.name || "") + " " + String((model.tags||[]).join(" ")));
    const unsupported = ((model.engine || "").toLowerCase() === "demo" && !(looksLittleBit && (model.fmt||"").toLowerCase()==="safetensors"))
      || ((model.fmt || "").toLowerCase() === "safetensors" && !looksLittleBit && !["llama_cpp","mlx","ollama","strata","android","littlebit"].includes((model.engine||"").toLowerCase()));
    loadBtn.disabled = media || !model.exists || loaded?.state === "loading" || loaded?.state === "streaming" || (loaded?.state === "loaded" && !loaded?.error);
    loadBtn.title = media ? "Load is for LLM models" : !model.exists ? "Model file missing" : unsupported && !loaded?.error ? "This model has no real loader engine configured (demo/setup-only)" : loaded?.state === "loaded" ? "Model is already loaded" : loaded?.state === "loading" ? "Model is loading" : "Load this model into memory now";
    actions.appendChild(loadBtn);
    if (["strata", "gguf"].includes(model.fmt)) {
      actions.appendChild(makeButton("Launch in Strata", "ghost", async () => {
        try {
          const result = await api("/api/strata/launch", {
            method: "POST",
            body: { model_path: model.path, label: model.id },
          });
          toast(`Strata launch started (PID ${result.pid}). Refresh the Strata panel when ready.`, "ok");
          refreshAll();
        } catch (err) { toast(err.message, "error"); }
      }));
    }
    actions.appendChild(makeButton("Edit", "ghost", async () => {
      const name = prompt("Display name", model.name);
      if (name === null) return;
      const ollamaName = prompt("Ollama / Strata / API model name", model.ollama_name || "");
      if (ollamaName === null) return;
      try {
        await api(`/api/models/${model.id}`, { method: "PATCH", body: { name, ollama_name: ollamaName } });
        refreshAll();
      } catch (err) { toast(err.message, "error"); }
    }));
    actions.appendChild(makeButton("Delete", "danger", async () => {
      if (!confirm(`Remove ${model.name} from the library?`)) return;
      try {
        await api(`/api/models/${model.id}${model.managed ? "?remove_file=true" : "?remove_file=false"}`, { method: "DELETE" });
        if (state.settings.default_model === model.id) state.settings.default_model = "";
        refreshAll();
      } catch (err) { toast(err.message, "error"); }
    }));
    row.append(main, actions);
    list.appendChild(row);
  });
}

function renderDownloads() {
  const list = $("#download-list");
  const active = state.downloads.filter((j) => ["queued", "downloading"].includes(j.status));
  $("#download-count").textContent = active.length;
  if (!state.downloads.length) {
    list.innerHTML = `<p class="muted small">No downloads yet.</p>`;
    return;
  }
  list.innerHTML = "";
  state.downloads.slice(0, 12).forEach((job) => {
    const row = document.createElement("div");
    row.className = "row";
    const main = document.createElement("div");
    main.className = "row-main";
    const detail = job.error || job.message || "";
    const rec = formatRecommendation({ name: job.name || job.filename, fmt: job.filename || "", engine: "", model_ref: job.filename || "" });
    main.innerHTML = `<div class="row-title">${escapeHtml(job.name || job.filename)} ${statusBadge(job.status)}</div>
      <div class="row-sub">${escapeHtml(detail)} · ${fmtBytes(job.bytes)} / ${fmtBytes(job.total)}${job.speed ? ` · ${job.speed} MB/s` : ""}</div>
      <div class="row-sub muted small">Recommended: ${escapeHtml(rec.text)}</div>
      <div class="progress"><span style="width:${job.percent || 0}%"></span></div>`;
    const actions = document.createElement("div");
    if (["queued", "downloading"].includes(job.status)) {
      actions.appendChild(makeButton("Cancel", "danger", async () => {
        try { await api(`/api/downloads/${job.id}/cancel`, { method: "POST" }); poll(); }
        catch (err) { toast(err.message, "error"); }
      }));
    }
    row.append(main, actions);
    list.appendChild(row);
  });
}

function renderCatalog() {
  const grid = $("#catalog-grid");
  const items = visibleCatalog();
  grid.innerHTML = "";
  if (!items.length) {
    grid.innerHTML = `<p class="muted small">No curated models in this view. Use Freedom download below to import one.</p>`;
    return;
  }
  items.forEach((item) => {
    const card = document.createElement("div");
    card.className = "model-card";
    card.innerHTML = `
      <h3>${escapeHtml(item.name)}</h3>
      <p>${escapeHtml(item.description)}</p>
      <div class="tag-row">
        <span class="tag hi">${escapeHtml(item.bits)} bpw</span>
        <span class="tag">${escapeHtml(item.fmt)}</span>
        <span class="tag">~${item.size_gb} GB</span>
        ${item.tags.slice(0, 2).map((t) => `<span class="tag">${escapeHtml(t)}</span>`).join("")}
      </div>
      <div class="muted small" style="margin-top:8px">Recommended: ${escapeHtml(formatRecommendation(item).text)}</div>`;
    const button = makeButton(item.installed ? "Installed" : "Download", item.installed ? "ghost" : "primary", async () => {
      if (item.installed) { toast("Already installed", "ok"); return; }
      try {
        const body = {
          repo_id: item.repo_id,
          filename: item.filename,
          name: item.name,
          format: item.fmt,
          engine: item.engine,
        };
        if (item.files && item.files.length) body.files = item.files;
        if (item.fmt === "comfyui" && item.comfy_folder) body.comfy_folder = item.comfy_folder;
        await api("/api/models/download", { method: "POST", body });
        toast(
          item.files && item.files.length > 1
            ? `Downloading ${item.files.length} files (~${item.size_gb} GB). This can take a while.`
            : item.fmt === "strata"
              ? "Strata pack download started. Launch it with Strata, then pick the server model in Chat."
              : item.fmt === "comfyui"
                ? `Downloading into ComfyUI/models/${item.comfy_folder || "?"} — refresh the ComfyUI tab when done.`
                : "Download started",
          "ok",
        );
        poll();
      } catch (err) { toast(err.message, "error"); }
    });
    if (item.installed) button.disabled = true;
    grid.appendChild(card);
    card.appendChild(button);
  });
}

async function searchHuggingFace() {
  const query = $("#hf-query").value.trim();
  if (!query) { toast("Enter a search term", "error"); return; }
  try {
    const data = await api(`/api/hf/search?q=${encodeURIComponent(query)}`);
    const results = $("#hf-results");
    results.innerHTML = "";
    data.models.forEach((item) => {
      const row = document.createElement("div");
      row.className = "hf-result";
      row.innerHTML = `<span class="grow">${escapeHtml(item.id)}</span>
        <span class="muted">↓ ${item.downloads}</span>`;
      row.appendChild(makeButton("Use", "small ghost", () => {
        $("#hf-repo").value = item.id;
        listHuggingFaceFiles();
      }));
      results.appendChild(row);
    });
    if (!data.models.length) results.innerHTML = `<p class="muted small">No results.</p>`;
  } catch (err) { toast(err.message, "error"); }
}

async function listHuggingFaceFiles() {
  const repo = $("#hf-repo").value.trim();
  if (!repo) { toast("Enter a repository id", "error"); return; }
  try {
    const data = await api(`/api/hf/files?repo_id=${encodeURIComponent(repo)}`);
    const select = $("#hf-filename");
    select.innerHTML = `<option value="">Choose a file…</option>`;
    const box = $("#hf-files");
    box.innerHTML = "";
    data.files.forEach((file) => {
      const option = document.createElement("option");
      option.value = file.name; option.textContent = file.name;
      select.appendChild(option);
      const row = document.createElement("div");
      row.className = "hf-result";
      row.innerHTML = `<span class="grow">${escapeHtml(file.name)}</span>`;
      row.appendChild(makeButton("Choose", "small ghost", () => { select.value = file.name; }));
      box.appendChild(row);
    });
    if (!data.files.length) box.innerHTML = `<p class="muted small">No downloadable files found.</p>`;
  } catch (err) { toast(err.message, "error"); }
}

async function downloadCustom() {
  const repo = $("#hf-repo").value.trim();
  const filename = $("#hf-filename").value.trim();
  if (!repo || !filename) { toast("Pick a repository and a file", "error"); return; }
  const format = $("#hf-format").value || undefined;
  const comfyFolder = $("#hf-comfy-folder").value || undefined;
  try {
    await api("/api/models/download", {
      method: "POST",
      body: {
        repo_id: repo,
        filename,
        name: $("#hf-name").value.trim() || filename.replace(/\.(gguf|safetensors|bin|ckpt|pt|pth|strata)$/i, ""),
        format,
        engine: format === "comfyui" ? "comfyui" : undefined,
        comfy_folder: comfyFolder,
      },
    });
    toast(comfyFolder
      ? `Downloading into ComfyUI/models/${comfyFolder}`
      : "Download started — see Active downloads", "ok");
    poll();
  } catch (err) { toast(err.message, "error"); }
}

async function importLocal() {
  const path = $("#import-path").value.trim();
  if (!path) { toast("Enter a local file path", "error"); return; }
  const comfyFolder = $("#import-comfy-folder").value || undefined;
  try {
    await api("/api/models/import", {
      method: "POST",
      body: {
        path,
        name: $("#import-name").value.trim() || undefined,
        comfy_folder: comfyFolder,
        format: comfyFolder ? "comfyui" : undefined,
        engine: comfyFolder ? "comfyui" : undefined,
      },
    });
    toast(comfyFolder ? `Copied into ComfyUI/models/${comfyFolder}` : "Model imported", "ok");
    $("#import-path").value = "";
    refreshAll();
  } catch (err) { toast(err.message, "error"); }
}

/* ------------------------------------------------------------------ training */

function bindTraining() {
  $("#train-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!state.currentPreset) { toast("Choose a recipe", "error"); return; }
    const config = {};
    $$("#train-fields [data-key]").forEach((input) => { config[input.dataset.key] = input.value; });
    try {
      const data = await api("/api/train/jobs", {
        method: "POST",
        body: { preset: state.currentPreset.id, config, name: `${state.currentPreset.id} · ${new Date().toLocaleTimeString()}` },
      });
      state.jobs = (await api("/api/train/jobs")).jobs;
      renderJobs();
      selectJob(data.job.id);
      toast("Training job started", "ok");
    } catch (err) { toast(err.message, "error"); }
  });
}

function renderPresets() {
  const box = $("#train-presets");
  const presets = visiblePresets();
  if (!presets.some((preset) => preset.id === state.currentPreset?.id)) {
    state.currentPreset = presets[0] || null;
  }
  box.innerHTML = "";
  presets.forEach((preset) => {
    const row = document.createElement("div");
    row.className = `row${state.currentPreset?.id === preset.id ? " selected" : ""}`;
    row.style.cursor = "pointer";
    row.innerHTML = `<div class="row-main"><div class="row-title">${escapeHtml(preset.title)}</div>
      <div class="row-sub">${escapeHtml(preset.description)}</div></div>`;
    row.addEventListener("click", () => {
      state.currentPreset = preset;
      renderPresets();
    });
    box.appendChild(row);
  });
  renderTrainFields();
}

function renderTrainFields() {
  const box = $("#train-fields");
  box.innerHTML = "";
  (state.currentPreset?.fields || []).forEach((field) => {
    const label = document.createElement("label");
    label.className = "field-label";
    label.textContent = field.label;
    const input = document.createElement("input");
    input.className = "input";
    input.dataset.key = field.key;
    input.value = field.default || "";
    if (["command", "cwd"].includes(field.key)) input.placeholder = field.key === "cwd" ? "Leave empty for default" : "python -V";
    box.append(label, input);
  });
}

function renderJobs() {
  const list = $("#train-jobs");
  $("#job-count").textContent = state.jobs.length;
  if (!state.jobs.length) {
    list.innerHTML = `<p class="muted small">No jobs yet. Choose a recipe and start one.</p>`;
    return;
  }
  list.innerHTML = "";
  state.jobs.forEach((job) => {
    const row = document.createElement("div");
    row.className = `row${state.selectedJob === job.id ? " selected" : ""}`;
    const main = document.createElement("div");
    main.className = "row-main";
    const exit = job.exit_code === null ? "" : ` · exit ${job.exit_code}`;
    main.innerHTML = `<div class="row-title">${escapeHtml(job.name)} ${statusBadge(job.status)}</div>
      <div class="row-sub">${escapeHtml(job.preset)} · ${escapeHtml(job.command)}${exit}</div>`;
    const actions = document.createElement("div");
    actions.className = "row-actions";
    actions.appendChild(makeButton("Log", "ghost", () => selectJob(job.id)));
    if (["queued", "running"].includes(job.status)) {
      actions.appendChild(makeButton("Stop", "danger", async () => {
        try { await api(`/api/train/jobs/${job.id}/stop`, { method: "POST" }); poll(); }
        catch (err) { toast(err.message, "error"); }
      }));
    }
    actions.appendChild(makeButton("✕", "ghost", async () => {
      if (!confirm("Delete this job and its log?")) return;
      try { await api(`/api/train/jobs/${job.id}`, { method: "DELETE" }); refreshAll(); }
      catch (err) { toast(err.message, "error"); }
    }));
    row.append(main, actions);
    list.appendChild(row);
  });
}

function selectJob(jobId) {
  state.selectedJob = jobId;
  if (state.logSource) state.logSource.close();
  const log = $("#train-log");
  log.textContent = "Connecting to log stream…\n";
  $("#log-status").textContent = "streaming";
  renderJobs();
  state.logSource = new EventSource(`/api/train/jobs/${jobId}/stream`);
  state.logSource.onmessage = (event) => {
    let data;
    try { data = JSON.parse(event.data); } catch (_) { return; }
    if (data.line !== undefined) {
      const atBottom = log.scrollTop + log.clientHeight >= log.scrollHeight - 30;
      log.textContent += data.line + "\n";
      if (atBottom) log.scrollTop = log.scrollHeight;
    }
    if (data.event === "finished") {
      $("#log-status").textContent = data.status;
      state.logSource.close();
      state.logSource = null;
      poll();
    }
    if (data.error) { log.textContent += `Error: ${data.error}\n`; state.logSource.close(); }
  };
  state.logSource.onerror = () => {
    $("#log-status").textContent = "disconnected";
  };
}

/* ----------------------------------------------------------------------- API */

function renderApi() {
  const base = `${window.location.origin}/v1`;
  $("#api-base").value = base;
  $$(".port-label").forEach((el) => { el.textContent = window.location.port || "80"; });
  const ref = state.settings.default_model || "";
  const model = state.models.find((m) => m.id === ref);
  const modelName = ref.startsWith("strata:") || ref.startsWith("android:")
    ? ref
    : (model ? model.ollama_name || model.id : "default");
  $("#curl-example").textContent =
`curl ${base}/chat/completions \\
  -H "Content-Type: application/json" \\
  -d '{
    "model": "${modelName}",
    "messages": [{"role": "user", "content": "Hello from LittleBoy AI"}],
    "stream": false
  }'

# Python (openai package)
from openai import OpenAI
client = OpenAI(base_url="${base}", api_key="not-needed")
response = client.chat.completions.create(
    model="${modelName}",
    messages=[{"role": "user", "content": "Hello"}],
)`;
}

function bindApi() {
  $("#copy-base").addEventListener("click", async () => {
    await navigator.clipboard.writeText($("#api-base").value);
    toast("Base URL copied", "ok");
  });
  $("#copy-curl").addEventListener("click", async () => {
    await navigator.clipboard.writeText($("#curl-example").textContent);
    toast("Example copied", "ok");
  });
}

/* ------------------------------------------------------------------ storage */

const STORAGE = {
  llm: {
    input: "#llm-dir", status: "#llm-dir-status", setting: "llm_models_dir",
    patch: "/api/settings", scan: "/api/models/scan",
    hostKey: "llm_models_host_dir", pathKey: "llm_models_dir",
  },
  media: {
    input: "#media-dir", status: "#media-dir-status", setting: "comfyui_models_dir",
    patch: "/api/comfyui/settings", scan: "/api/comfyui/scan",
    hostKey: "comfyui_models_host_dir", pathKey: "comfyui_models_dir",
  },
};

function renderStorage() {
  const storage = state.health?.storage || {};
  for (const [kind, config] of Object.entries(STORAGE)) {
    const input = $(config.input);
    const status = $(config.status);
    if (!input || !status) continue;
    const displayed = storage[config.hostKey] || storage[config.pathKey] || state.settings[config.setting] || "";
    if (document.activeElement !== input) input.value = displayed;
    const active = storage[config.pathKey] || "default library";
    status.textContent = `${displayed ? `Host: ${displayed} · ` : ""}Backend: ${active}`;
  }
}

async function applyStorage(kind, path) {
  const config = STORAGE[kind];
  const containerPath = await applyModelDirectory(kind, path.trim());
  await api(config.patch, { method: "PATCH", body: { [config.setting]: containerPath } });
  state.settings = await api("/api/settings");
  return scanStorage(kind);
}

async function scanStorage(kind) {
  const config = STORAGE[kind];
  const result = await api(config.scan, { method: "POST", body: {} });
  await refreshAll();
  const merged = Number(result.removed || 0);
  const suffix = merged ? ` · ${merged} split file(s) merged` : "";
  toast(`Library scanned · ${result.found} model(s) added${suffix}`, "ok");
}

function bindStorage() {
  for (const [kind, config] of Object.entries(STORAGE)) {
    const choose = $(config.input.replace("-dir", "-choose-btn"));
    const use = $(config.input.replace("-dir", "-use-btn"));
    const scan = $(config.input.replace("-dir", "-scan-btn"));
    if (choose) choose.addEventListener("click", async () => {
      try {
        const picked = await chooseModelDirectory(kind);
        if (!picked) return;
        $(config.input).value = picked;
        await applyStorage(kind, picked);
      } catch (err) { toast(err.message, "error"); }
    });
    if (use) use.addEventListener("click", async () => {
      try { await applyStorage(kind, $(config.input).value); }
      catch (err) { toast(err.message, "error"); }
    });
    if (scan) scan.addEventListener("click", async () => {
      try { await scanStorage(kind); }
      catch (err) { toast(err.message, "error"); }
    });
  }
}

/* ------------------------------------------------------------------ settings */

function bindSettings() {
  $("#save-settings").addEventListener("click", async () => {
    const payload = {
      engine: $("#set-engine").value,
      ollama_host: $("#set-ollama").value.trim(),
      context_size: Number($("#set-context").value),
      gpu_layers: Number($("#set-gpu").value),
      batch_size: Number($("#set-batch").value),
      ubatch_size: Number($("#set-ubatch").value),
      littlebit_repo_dir: $("#set-repo").value.trim(),
      llm_models_dir: $("#set-llm-models").value.trim(),
      host: $("#set-host").value.trim(),
      port: Number($("#set-port").value),
      theme: $("#set-theme").value,
      max_tokens: Number($("#set-maxtokens").value),
      temperature: Number($("#set-temperature").value),
      android_sidecar_enabled: $("#set-android-enabled").checked,
      android_runtime: $("#set-android-runtime").value,
      android_sidecar_url: $("#set-android-url").value.trim(),
      strata_enabled: $("#set-strata-enabled").checked,
      strata_url: $("#set-strata-url").value.trim(),
      strata_cli: $("#set-strata-cli").value.trim(),
      comfyui_enabled: $("#set-comfy-enabled").checked,
      comfyui_url: $("#set-comfy-url").value.trim(),
      comfyui_home: $("#set-comfy-home").value.trim(),
      comfyui_models_dir: $("#set-comfy-models").value.trim(),
    };
    const strataKey = $("#set-strata-key").value.trim();
    if (strataKey) payload.strata_api_key = strataKey;
    const comfyKey = $("#set-comfy-key").value.trim();
    if (comfyKey) payload.comfyui_api_key = comfyKey;
    try {
      await api("/api/settings", { method: "PATCH", body: payload });
      state.settings = await api("/api/settings");
      document.documentElement.dataset.theme = state.settings.theme;
      $("#engine-select").value = state.settings.engine;
      toast("Settings saved (host/port changes need a restart)", "ok");
    } catch (err) { toast(err.message, "error"); }
  });
  $("#strata-status-btn").addEventListener("click", async () => {
    try {
      state.strata = await api("/api/strata");
      renderStrataStatus();
      toast("Strata status refreshed", "ok");
    } catch (err) { toast(err.message, "error"); }
  });
  $("#strata-stop-btn").addEventListener("click", async () => {
    try {
      const result = await api("/api/strata/stop", { method: "POST" });
      toast(result.ok ? "Strata stop command sent" : (result.error || "Stop command failed"), result.ok ? "ok" : "error");
      state.strata = await api("/api/strata");
      renderStrataStatus();
    } catch (err) { toast(err.message, "error"); }
  });
}

function fillSettings() {
  const s = state.settings;
  if (!s || !Object.keys(s).length) return;
  const engineSelect = $("#set-engine");
  if (engineSelect && !Array.from(engineSelect.options).some((o) => o.value === (s.engine || "auto"))) {
    s.engine = "auto";
  }
  engineSelect.value = s.engine || "auto";
  $("#set-ollama").value = s.ollama_host || "";
  $("#set-context").value = s.context_size ?? 4096;
  $("#set-gpu").value = s.gpu_layers ?? -1;
  $("#set-batch").value = s.batch_size ?? 512;
  $("#set-ubatch").value = s.ubatch_size ?? 512;
  $("#set-repo").value = s.littlebit_repo_dir || "";
  $("#set-llm-models").value = s.llm_models_dir || "";
  $("#set-host").value = s.host || "127.0.0.1";
  $("#set-port").value = s.port || 8765;
  $("#set-theme").value = s.theme || "dark";
  $("#set-maxtokens").value = s.max_tokens || 1024;
  $("#set-android-enabled").checked = s.android_sidecar_enabled !== false;
  $("#set-android-runtime").value = s.android_runtime || "auto";
  $("#set-android-url").value = s.android_sidecar_url || "http://127.0.0.1:8080/v1";
  $("#set-strata-enabled").checked = s.strata_enabled !== false;
  $("#set-strata-url").value = s.strata_url || "http://127.0.0.1:8080/v1";
  $("#set-strata-key").value = "";
  $("#set-strata-key").placeholder = s.strata_api_key ? "API key set (leave blank to keep)" : "Optional Strata API key";
  $("#set-strata-cli").value = s.strata_cli || "strata";
  $("#set-comfy-enabled").checked = s.comfyui_enabled !== false;
  $("#set-comfy-url").value = s.comfyui_url || "http://127.0.0.1:8188";
  $("#set-comfy-home").value = s.comfyui_home || "";
  $("#set-comfy-models").value = s.comfyui_models_dir || "";
  $("#set-comfy-key").value = "";
  $("#set-comfy-key").placeholder = s.comfyui_api_key ? "API key set (leave blank to keep)" : "Optional ComfyUI API key";
  $("#set-temperature").value = s.temperature ?? 0.7;
  $("#max-tokens").value = s.max_tokens || 1024;
  $("#max-tokens-value").textContent = $("#max-tokens").value;
  $("#temperature").value = s.temperature ?? 0.7;
  $("#temperature-value").textContent = $("#temperature").value;
}

function renderAndroidHardware() {
  const h = state.hardware;
  if (!h) return;
  const sidecar = h.sidecar || {};
  const rows = [
    ["Device", `${h.brand || ""} ${h.model || ""}`.trim() || "unknown"],
    ["Board", h.board || h.hardware || "unknown"],
    ["Android", h.android_version ? `${h.android_version} (SDK ${h.sdk || "?"})` : "not detected"],
    ["CPU", h.cpu_hardware || h.cpu_abi || "unknown"],
    ["GPU", `${h.gpu.name}${h.gpu.vulkan ? " · Vulkan" : ""}`],
    ["NPU", h.npu.name],
    ["Sidecar", `${(sidecar.models || []).length} model(s) · ${sidecar.url || ""}`],
    ["Binary", sidecar.binary || "not set"],
  ];
  const runtimeRows = Object.entries(h.runtimes || {}).map(([name, info]) => [
    name,
    `${info.available ? "available" : "not detected"} · ${info.detail || ""}`,
  ]);
  const all = rows.concat(runtimeRows);
  $("#android-hardware").innerHTML = all.map(([k, v]) =>
    `<div class="k">${escapeHtml(k)}</div><div class="v">${escapeHtml(v)}</div>`).join("")
    + `<div class="k muted">Note</div><div class="v muted small">${(h.notes || []).map(escapeHtml).join("<br>")}</div>`;
}

function renderStrataStatus() {
  const s = state.strata;
  if (!s) return;
  const status = s.status || {};
  const detail = status.error || status.output || (status.data ? JSON.stringify(status.data) : "");
  const rows = [
    ["CLI", status.installed ? (status.cli || "strata") : "not installed"],
    ["Server", `${s.url} · port ${s.port}`],
    ["API key", s.api_key_set ? "configured" : "none (local access)"],
    ["Models", (s.models || []).join(", ") || "none"],
    ["Launch", status.ok ? "running" : "not running"],
  ];
  if (detail) rows.push(["Detail", detail]);
  $("#strata-status").innerHTML = rows.map(([k, v]) =>
    `<div class="k">${escapeHtml(k)}</div><div class="v">${escapeHtml(v)}</div>`).join("")
    + `<div class="k muted">Notes</div><div class="v muted small">${(s.notes || []).map(escapeHtml).join("<br>")}</div>`;
}

async function refreshComfy() {
  try {
    const [status, folders, outputs] = await Promise.all([
      api("/api/comfyui/status"), api("/api/comfyui/folders"), api("/api/comfyui/outputs"),
    ]);
    state.comfy = status;
    state.comfyFolders = folders.folders || [];
    state.comfyOutputs = outputs.images || [];
    renderComfy();
  } catch (err) { toast(`ComfyUI bridge unreachable: ${err.message}`, "error"); }
}

function renderNpuModels() {
  const models = state.hardware?.sidecar?.models || [];
  $("#npu-model-count").textContent = models.length;
  $("#npu-models").innerHTML = models.length
    ? models.map((name) => `<div class="row"><div class="row-main"><div class="row-title">${escapeHtml(name)}</div><div class="muted small">Recommended: 4+ GB RAM · NPU/GPU runtime when available</div></div></div>`).join("")
    : `<p class="muted small">No native sidecar models detected on this device. Recommended: 4+ GB RAM · NPU/GPU runtime when available.</p>`;
}

function renderComfy() {
  if (!state.comfy) return;
  const s = state.comfy;
  $("#comfy-badge").textContent = s.reachable ? "running" : "fallback";
  const rec = formatRecommendation({ fmt: "comfyui", engine: "comfyui", comfy_folder: "checkpoints", size_gb: 6, tags: ["comfyui"] });
  $("#comfy-status").innerHTML = [
    ["Server", s.url || ""],
    ["Reachable", s.reachable ? "yes" : "no — model endpoints still work"],
    ["ComfyUI home", s.home || ""],
    ["Models dir", s.models_dir || ""],
    ["Managed models", s.total_models ?? 0],
    ["API key", s.api_key_set ? "configured" : "none"],
    ["Recommended (SD/ComfyUI)", rec.text],
    ["Detail", s.detail || ""],
  ].map(([k, v]) => `<div class="k">${escapeHtml(k)}</div><div class="v">${escapeHtml(v)}</div>`).join("");

  $("#comfy-model-count").textContent = s.total_models ?? 0;
  const folders = state.comfyFolders.filter((f) => !["configs", "custom_nodes"].includes(f.name));
  const folderList = $("#comfy-folders");
  if (!folders.length) {
    folderList.innerHTML = `<p class="muted small">No ComfyUI folders found yet.</p>`;
  } else {
    folderList.innerHTML = folders.map((f) => {
      const files = (f.files || []).slice(0, 6).map((name) => escapeHtml(name)).join("<br>");
      const more = (f.files || []).length > 6 ? `<br><span class="muted">+${f.files.length - 6} more</span>` : "";
      const rec = formatRecommendation({ fmt: "comfyui", engine: "comfyui", comfy_folder: f.name, size_gb: 0, tags: ["comfyui"] });
      return `<div class="row"><div class="row-main">
        <div class="row-title">${escapeHtml(f.name)}</div>
        <div class="row-sub">${escapeHtml(f.path)}</div>
        <div class="muted small">Recommended: ${escapeHtml(rec.text)}</div>
        <div class="muted small">${files || "empty"}${more}</div>
      </div><span class="badge">${f.count || 0}</span></div>`;
    }).join("");
  }

  const images = state.comfyOutputs;
  $("#comfy-output-count").textContent = images.length;
  $("#comfy-outputs").innerHTML = images.length
    ? images.map((img) => {
        const params = new URLSearchParams({ filename: img.name, subfolder: img.subfolder || "", type: img.type || "output" });
        return `<div class="model-card"><a href="/comfy/view?${params}" target="_blank" rel="noreferrer">
          <img src="/comfy/view?${params}" alt="${escapeHtml(img.name)}" style="width:100%;border-radius:8px" />
          <div class="small muted">${escapeHtml(img.name)}</div></a></div>`;
      }).join("")
    : `<p class="muted small">No output images found.</p>`;
}

function bindComfy() {
  $("#comfy-refresh").addEventListener("click", refreshComfy);
  $("#comfy-probe-btn").addEventListener("click", async () => {
    try {
      const result = await api("/api/comfyui/probe", { method: "POST" });
      toast(result.detail, result.reachable ? "ok" : "error");
      await refreshComfy();
    } catch (err) { toast(err.message, "error"); }
  });
}

function renderPaths() {
  if (!state.health) return;
  const paths = {
    "Data home": state.health.data_home,
    "Models": state.health.models_dir,
    "LLM library": state.health.storage?.llm_models_dir || "",
    "ComfyUI models": state.health.storage?.comfyui_models_dir || "",
    "Training": state.health.training_dir,
    "Platform": `${state.health.platform} ${state.health.machine} · Python ${state.health.python}`,
  };
  $("#paths").innerHTML = Object.entries(paths).map(([k, v]) =>
    `<div class="k">${escapeHtml(k)}</div><div class="v">${escapeHtml(v)}</div>`).join("");
}
