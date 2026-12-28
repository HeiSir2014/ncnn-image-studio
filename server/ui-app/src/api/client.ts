import type {
  BoardRecord,
  ClusterWorkersResponse,
  CutoutResponse,
  DashboardResponse,
  FaceIdentityRecord,
  FaceListResponse,
  FaceVerifyResponse,
  GenerateRequestPayload,
  HealthResponse,
  HistoryListResponse,
  LineageResponse,
  LoraOverrideRecord,
  OptimizePromptResult,
  OptimizeVideoPromptResult,
  ParsedPngInfo,
  ProjectRecord,
  RecipeRecord,
  SettingsResponse,
  StoryboardShot,
  StreamCompletedEvent,
  StreamProgressEvent,
  StudioAssetKind,
  StudioAssetRecord,
  TtsVoicesResponse,
} from "./types";

export class ApiError extends Error {
  readonly status: number;
  readonly code?: string;

  constructor(message: string, status: number, code?: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
  }
}

let onUnauthorizedCallback: (() => void) | null = null;
let desktopApiBase = "";
let desktopToken = "";
let desktopInitPromise: Promise<void> | null = null;

export function setUnauthorizedHandler(cb: () => void): void {
  onUnauthorizedCallback = cb;
}

/**
 * Initializes Tauri v2 embedded sidecar runtime config when running inside the desktop app.
 * Safe no-op in standard browser / Gateway WebUI mode.
 */
export function initDesktopRuntime(): Promise<void> {
  if (desktopInitPromise) return desktopInitPromise;
  desktopInitPromise = (async () => {
    const win = window as unknown as {
      __TAURI_INTERNALS__?: { invoke?: (cmd: string) => Promise<{ api_base?: string; desktop_token?: string }> };
    };
    const invoke = win.__TAURI_INTERNALS__?.invoke;
    if (!invoke) return;
    try {
      const cfg = await invoke("get_runtime_config");
      if (cfg?.api_base) desktopApiBase = cfg.api_base.replace(/\/+$/, "");
      if (cfg?.desktop_token) desktopToken = cfg.desktop_token;
    } catch {
      // Browser or standalone web mode without desktop runtime command
    }
  })();
  return desktopInitPromise;
}

export function resolveApiUrl(pathOrUrl: string): string {
  if (/^https?:\/\//i.test(pathOrUrl)) return pathOrUrl;
  return desktopApiBase ? `${desktopApiBase}${pathOrUrl}` : pathOrUrl;
}

export function resolveMediaUrl(pathOrUrl: string): string {
  const base = resolveApiUrl(pathOrUrl);
  if (!desktopToken || !pathOrUrl.startsWith("/")) return base;
  const sep = base.includes("?") ? "&" : "?";
  return `${base}${sep}dt=${encodeURIComponent(desktopToken)}`;
}

/**
 * Resolves a static media path (`/files/...`) to a clean, permanent absolute URL
 * (`https://<host>/files/...`) suitable for copying into AI Agents or API payloads.
 */
export function resolvePublicMediaUrl(pathOrUrl: string): string {
  if (!pathOrUrl) return "";
  if (/^https?:\/\//i.test(pathOrUrl)) return pathOrUrl;
  const resolved = resolveApiUrl(pathOrUrl);
  if (/^https?:\/\//i.test(resolved)) return resolved;
  if (typeof window !== "undefined" && window.location?.origin) {
    return `${window.location.origin}${resolved.startsWith("/") ? "" : "/"}${resolved}`;
  }
  return resolved;
}

const THUMB_STATIC_MEDIA_RE = /\.(png|jpe?g|webp|bmp|mp4|webm)$/i;
const THUMB_REF_IMAGE_RE = /\.(png|jpe?g|webp|bmp)$/i;

/**
 * Maps `/files/<media>` and `/files/refs/<image>` to the disk-cached low-bandwidth
 * thumbnail endpoint `/files/thumb/...` so grids and queue cards never download
 * dozens of multi-megabyte full-resolution PNGs simultaneously.
 */
export function resolveThumbUrl(pathOrUrl: string): string {
  if (!pathOrUrl) return "";
  if (pathOrUrl.startsWith("/files/thumb/")) return resolveMediaUrl(pathOrUrl);
  if (pathOrUrl.startsWith("/files/refs/")) {
    const rest = pathOrUrl.slice("/files/refs/".length);
    if (rest && !rest.includes("/") && THUMB_REF_IMAGE_RE.test(rest)) {
      return resolveMediaUrl(`/files/thumb/refs/${rest}`);
    }
  } else if (pathOrUrl.startsWith("/files/")) {
    const rest = pathOrUrl.slice("/files/".length);
    if (rest && !rest.includes("/") && THUMB_STATIC_MEDIA_RE.test(rest)) {
      return resolveMediaUrl(`/files/thumb/${rest}`);
    }
  }
  return resolveMediaUrl(pathOrUrl);
}

function buildHeaders(extra?: HeadersInit): Headers {
  const headers = new Headers(extra);
  headers.set("X-Client-Source", "studio");
  if (desktopToken && !headers.has("Authorization")) {
    headers.set("Authorization", `Bearer ${desktopToken}`);
  }
  return headers;
}

async function requestJson<T>(input: string, init?: RequestInit): Promise<T> {
  await initDesktopRuntime();
  const res = await fetch(resolveApiUrl(input), {
    credentials: "include",
    ...init,
    headers: buildHeaders(init?.headers),
  });
  if (res.status === 401) {
    onUnauthorizedCallback?.();
  }
  const text = await res.text();
  let parsed: unknown = null;
  try {
    parsed = text ? JSON.parse(text) : null;
  } catch {
    // non-json error response
  }
  if (!res.ok) {
    const errObj = (parsed && typeof parsed === "object" ? parsed : {}) as {
      error?: { message?: string; type?: string };
      message?: string;
    };
    const msg = errObj.error?.message || errObj.message || `HTTP ${res.status}`;
    throw new ApiError(msg, res.status, errObj.error?.type);
  }
  return parsed as T;
}

function readUsageField(raw: unknown): OptimizePromptResult["usage"] | undefined {
  if (!raw || typeof raw !== "object") return undefined;
  const u = raw as Record<string, unknown>;
  return {
    model: typeof u.model === "string" ? u.model : "",
    totalTokens: typeof u.totalTokens === "number" ? u.totalTokens : 0,
    durationMs: typeof u.durationMs === "number" ? u.durationMs : 0,
    costCny: typeof u.costCny === "number" ? u.costCny : 0,
  };
}

/**
 * Normalizes /api/optimize-prompt responses so UI callers consistently read
 * canonical backend fields (`prompt`, `notes`, `web_search_used`, `aspect`)
 * while tolerating legacy alias names (`optimized_prompt`, `reasoning`, `search_used`).
 */
export function normalizeOptimizePromptResult(raw: Record<string, unknown>): OptimizePromptResult {
  const prompt =
    typeof raw.prompt === "string" && raw.prompt.trim()
      ? raw.prompt
      : typeof raw.optimized_prompt === "string"
        ? raw.optimized_prompt
        : "";
  const notes =
    typeof raw.notes === "string" && raw.notes.trim()
      ? raw.notes
      : typeof raw.reasoning === "string"
        ? raw.reasoning
        : undefined;
  const webSearchUsed =
    typeof raw.web_search_used === "boolean"
      ? raw.web_search_used
      : typeof raw.search_used === "boolean"
        ? raw.search_used
        : undefined;
  return {
    prompt,
    negative_prompt: typeof raw.negative_prompt === "string" ? raw.negative_prompt : undefined,
    aspect: typeof raw.aspect === "string" ? raw.aspect : undefined,
    notes,
    model_family: typeof raw.model_family === "string" ? raw.model_family : undefined,
    web_search_enabled: typeof raw.web_search_enabled === "boolean" ? raw.web_search_enabled : undefined,
    web_search_used: webSearchUsed,
    usage: readUsageField(raw.usage),
  };
}

/**
 * Normalizes /api/optimize-video-prompt responses so UI callers consistently read
 * `prompt`, `camera_move`, `audio_summary`, and `notes`.
 */
export function normalizeOptimizeVideoPromptResult(raw: Record<string, unknown>): OptimizeVideoPromptResult {
  const prompt =
    typeof raw.prompt === "string" && raw.prompt.trim()
      ? raw.prompt
      : typeof raw.optimized_prompt === "string"
        ? raw.optimized_prompt
        : "";
  const notes =
    typeof raw.notes === "string" && raw.notes.trim()
      ? raw.notes
      : typeof raw.reasoning === "string"
        ? raw.reasoning
        : undefined;
  return {
    prompt,
    camera_move: typeof raw.camera_move === "string" ? raw.camera_move : undefined,
    audio_summary: typeof raw.audio_summary === "string" ? raw.audio_summary : undefined,
    notes,
    critic_issues: Array.isArray(raw.critic_issues) ? raw.critic_issues.map(String) : undefined,
    warnings: Array.isArray(raw.warnings) ? raw.warnings.map(String) : undefined,
    usage: readUsageField(raw.usage),
  };
}

export const api = {
  authMe(): Promise<{ authenticated: boolean; authRequired: boolean; username?: string }> {
    return requestJson("/api/auth/me");
  },

  login(apiKey: string): Promise<{ ok: boolean; authenticated: boolean }> {
    return requestJson("/api/auth/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ api_key: apiKey }),
    });
  },

  logout(): Promise<{ ok: boolean }> {
    return requestJson("/api/auth/logout", { method: "POST" });
  },

  health(): Promise<HealthResponse> {
    return requestJson("/health");
  },

  listHistory(params?: {
    limit?: number;
    offset?: number;
    q?: string;
    boardId?: string;
    favorite?: boolean;
    model?: string;
    source?: string;
    lora?: string;
  }): Promise<HistoryListResponse> {
    const sp = new URLSearchParams();
    if (params?.limit) sp.set("limit", String(params.limit));
    if (params?.offset) sp.set("offset", String(params.offset));
    if (params?.q?.trim()) sp.set("q", params.q.trim());
    if (params?.boardId) sp.set("boardId", params.boardId);
    if (params?.favorite) sp.set("favorite", "1");
    if (params?.model) sp.set("model", params.model);
    if (params?.source) sp.set("source", params.source);
    if (params?.lora) sp.set("lora", params.lora);
    const qs = sp.toString();
    return requestJson(`/api/history${qs ? `?${qs}` : ""}`);
  },

  toggleFavorite(id: string): Promise<{ ok: boolean; id: string; favorite: boolean }> {
    return requestJson(`/api/history/${encodeURIComponent(id)}/favorite`, { method: "POST" });
  },

  deleteHistory(id: string): Promise<{ ok: boolean; id: string }> {
    return requestJson(`/api/history/${encodeURIComponent(id)}`, { method: "DELETE" });
  },

  getLineage(id: string): Promise<LineageResponse> {
    return requestJson(`/api/history/${encodeURIComponent(id)}/lineage`);
  },

  listRecipes(): Promise<{ items: RecipeRecord[] }> {
    return requestJson("/api/recipes");
  },

  saveRecipe(payload: {
    id?: string;
    name: string;
    description?: string;
    model: string;
    prompt: string;
    negativePrompt?: string;
    size: string;
    steps?: number | null;
    cfg?: number | null;
    loraPath?: string | null;
    loraScale?: number | null;
    srScale?: number;
    srCreativity?: number;
    transparent?: boolean;
  }): Promise<{ ok: boolean; item: RecipeRecord }> {
    return requestJson("/api/recipes", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  },

  deleteRecipe(id: string): Promise<{ ok: boolean; id: string }> {
    return requestJson(`/api/recipes/${encodeURIComponent(id)}`, { method: "DELETE" });
  },

  listBoards(): Promise<{ items: BoardRecord[] }> {
    return requestJson("/api/boards");
  },

  createBoard(name: string, color?: string): Promise<{ ok: boolean; item: BoardRecord }> {
    return requestJson("/api/boards", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, color }),
    });
  },

  deleteBoard(id: string): Promise<{ ok: boolean; id: string }> {
    return requestJson(`/api/boards/${encodeURIComponent(id)}`, { method: "DELETE" });
  },

  addToBoard(boardId: string, generationId: string): Promise<{ ok: boolean }> {
    return requestJson(`/api/boards/${encodeURIComponent(boardId)}/items`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ generationId }),
    });
  },

  removeFromBoard(boardId: string, generationId: string): Promise<{ ok: boolean }> {
    return requestJson(
      `/api/boards/${encodeURIComponent(boardId)}/items/${encodeURIComponent(generationId)}`,
      { method: "DELETE" }
    );
  },

  async uploadRefFile(file: File): Promise<{ filename: string; url: string }> {
    const form = new FormData();
    form.append("file", file);
    return requestJson("/v1/files", { method: "POST", body: form });
  },

  async parsePngInfoFile(file: File): Promise<ParsedPngInfo> {
    const form = new FormData();
    form.append("file", file);
    return requestJson("/api/png-info", { method: "POST", body: form });
  },

  parsePngInfoUrl(imageUrl: string): Promise<ParsedPngInfo> {
    return requestJson("/api/png-info", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image_url: imageUrl }),
    });
  },

  optimizePrompt(payload: {
    prompt: string;
    negative_prompt?: string;
    aspect?: string;
    model_id?: string;
    model_family?: string;
    model?: string;
    language?: "zh" | "en";
    transparent?: boolean;
    has_control_image?: boolean;
    web_search?: boolean;
    images?: string[];
  }): Promise<OptimizePromptResult> {
    return requestJson<Record<string, unknown>>("/api/optimize-prompt", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }).then(normalizeOptimizePromptResult);
  },

  upscaleImage(payload: {
    image_url: string;
    scale: 1 | 2 | 4;
    creativity: number;
    parent_id?: string;
    prompt?: string;
    output_format?: "png" | "jpeg" | "webp";
  }): Promise<{
    data: Array<{ url?: string; width?: number; height?: number }>;
    history_id?: string;
    width?: number;
    height?: number;
    timings?: { totalMs?: number };
  }> {
    return requestJson("/v1/images/upscale", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...payload, response_format: "url" }),
    });
  },

  cutoutImage(payload: {
    image_url: string;
    bg?: "transparent" | "white";
    output_format?: "png" | "jpeg" | "webp";
    return_mask?: boolean;
  }): Promise<CutoutResponse> {
    return requestJson("/v1/images/cutout", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        bg: payload.bg ?? "transparent",
        output_format: payload.output_format ?? (payload.bg === "white" ? "jpeg" : "png"),
        return_mask: payload.return_mask ? "1" : "0",
        response_format: "url",
        image_url: payload.image_url,
      }),
    });
  },

  listStudioAssets(kind?: string): Promise<{ items: StudioAssetRecord[] }> {
    const qs = kind ? `?kind=${encodeURIComponent(kind)}` : "";
    return requestJson(`/api/studio-assets${qs}`);
  },

  listFaces(params?: { prefix?: string; asset_id?: string }): Promise<FaceListResponse> {
    const sp = new URLSearchParams();
    if (params?.prefix) sp.set("prefix", params.prefix);
    if (params?.asset_id) sp.set("asset_id", params.asset_id);
    const qs = sp.toString();
    return requestJson(`/v1/faces${qs ? `?${qs}` : ""}`);
  },

  registerFace(payload: {
    id?: string;
    name: string;
    description?: string;
    asset_id?: string;
    overwrite?: boolean;
    images: string[];
  }): Promise<FaceIdentityRecord> {
    return requestJson("/v1/faces", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  },

  deleteFace(id: string): Promise<{ ok: boolean; id: string }> {
    return requestJson(`/v1/faces/${encodeURIComponent(id)}`, { method: "DELETE" });
  },

  verifyFace(payload: {
    face_id: string;
    image_url: string;
    threshold?: number;
    vit_floor?: number;
    cnn_floor?: number;
    expected_faces?: number;
    min_face_ratio?: number;
    max_face_ratio?: number;
    match_mode?: "best" | "centroid" | "max_anchor";
  }): Promise<FaceVerifyResponse> {
    return requestJson("/v1/faces/verify", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  },

  saveStudioAsset(payload: {
    id?: string;
    name: string;
    kind: StudioAssetKind;
    description?: string;
    imageUrl: string;
    extraImages?: string[];
    voiceId?: string | null;
    promptSnippet?: string;
    tags?: string[];
  }): Promise<{ ok: boolean; item: StudioAssetRecord }> {
    return requestJson("/api/studio-assets", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  },

  deleteStudioAsset(id: string): Promise<{ ok: boolean; id: string }> {
    return requestJson(`/api/studio-assets/${encodeURIComponent(id)}`, { method: "DELETE" });
  },

  listProjects(): Promise<{ items: ProjectRecord[] }> {
    return requestJson("/api/projects");
  },

  saveProject(payload: {
    id?: string;
    name: string;
    series?: string;
    description?: string;
    aspectRatio?: string;
    defaultModel?: string;
    shots?: StoryboardShot[];
  }): Promise<{ ok: boolean; item: ProjectRecord }> {
    return requestJson("/api/projects", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  },

  deleteProject(id: string): Promise<{ ok: boolean; id: string }> {
    return requestJson(`/api/projects/${encodeURIComponent(id)}`, { method: "DELETE" });
  },

  generateVideo(payload: Record<string, unknown>): Promise<{
    url?: string;
    filename?: string;
    history_id?: string;
    duration_ms?: number;
    data?: Array<{ url?: string }>;
  }> {
    return requestJson("/v1/videos/generations", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...payload, stream: false }),
    });
  },

  optimizeVideoPrompt(payload: {
    prompt: string;
    model?: string;
    mode?: "t2va" | "fl2va" | "ref2va";
    frames?: number;
    resolution?: string;
    language?: "zh" | "en";
    first_frame_url?: string;
    last_frame_url?: string;
    ref_image_urls?: string[];
  }): Promise<OptimizeVideoPromptResult> {
    return requestJson<Record<string, unknown>>("/api/optimize-video-prompt", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }).then(normalizeOptimizeVideoPromptResult);
  },

  extractVideoLastFrame(videoUrl: string): Promise<{ url: string; filename?: string }> {
    return requestJson("/v1/videos/last-frame", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url: videoUrl }),
    });
  },

  concatVideos(videoUrls: string[]): Promise<{ url: string; filename?: string }> {
    return requestJson("/v1/videos/concat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ clips: videoUrls }),
    });
  },

  listTtsVoices(): Promise<TtsVoicesResponse> {
    return requestJson("/v1/audio/voices");
  },

  deleteTtsVoice(voiceId: string): Promise<{ deleted: boolean; id: string }> {
    return requestJson(`/v1/audio/voices/${encodeURIComponent(voiceId)}`, { method: "DELETE" });
  },

  synthesizeSpeech(payload: {
    input: string;
    voice?: string;
    model?: string;
    model_size?: "0.6b" | "1.7b";
    instruct?: string;
    language?: string;
    response_format?: "opus" | "wav" | "mp3";
    ref_audio_url?: string;
    ref_text?: string;
  }): Promise<{
    url: string;
    duration_ms: number;
    inference_ms: number;
    sample_rate: number;
    backend: string;
  }> {
    return requestJson("/v1/audio/speech", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...payload, return_url: true }),
    });
  },

  extractVoiceEmbedding(payload: {
    voice_id: string;
    name: string;
    ref_audio_url: string;
    ref_text?: string;
    language?: string;
    model_size?: "0.6b" | "1.7b";
    description?: string;
  }): Promise<{ ok?: boolean; id?: string; embedding_url?: string }> {
    return requestJson("/v1/audio/extract-embedding", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  },

  getClusterWorkers(): Promise<ClusterWorkersResponse> {
    return requestJson("/api/cluster/workers");
  },

  workerAction(
    workerId: string,
    action: "unload" | "drain" | "reconnect",
    body?: Record<string, unknown>
  ): Promise<{ ok: boolean }> {
    return requestJson(`/api/cluster/workers/${encodeURIComponent(workerId)}/${action}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body ?? {}),
    });
  },

  getDashboard(params?: { granularity?: "day" | "week" | "month"; range?: "7d" | "30d" | "90d" | "all" }): Promise<DashboardResponse> {
    const sp = new URLSearchParams();
    if (params?.granularity) sp.set("granularity", params.granularity);
    if (params?.range) sp.set("range", params.range);
    const qs = sp.toString();
    return requestJson(`/api/dashboard${qs ? `?${qs}` : ""}`);
  },

  getRecentLogs(
    limit = 120,
    level?: "debug" | "info" | "warn" | "error"
  ): Promise<{
    file?: string;
    items: Array<{
      ts?: string;
      tsMs?: number;
      level?: string;
      source?: string;
      tag?: string;
      scope?: string;
      msg?: string;
    }>;
  }> {
    const qs = new URLSearchParams({ limit: String(limit) });
    if (level) qs.set("level", level);
    return requestJson(`/api/logs/recent?${qs.toString()}`).then((raw) => {
      if (Array.isArray(raw)) {
        return { items: raw };
      }
      if (raw && typeof raw === "object" && Array.isArray((raw as { items?: unknown }).items)) {
        return raw as {
          file?: string;
          items: Array<{
            ts?: string;
            tsMs?: number;
            level?: string;
            source?: string;
            tag?: string;
            scope?: string;
            msg?: string;
          }>;
        };
      }
      return { items: [] };
    });
  },

  getSettings(): Promise<SettingsResponse> {
    return requestJson("/api/settings");
  },

  saveSettings(payload: {
    apiKey?: string;
    clearApiKey?: boolean;
    baseUrl?: string;
    model?: string;
  }): Promise<{ ok: boolean; llm: SettingsResponse["llm"] }> {
    return requestJson("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  },

  getOpenApiSpec(): Promise<Record<string, unknown>> {
    return requestJson("/openapi.json");
  },

  getLorasGuide(): Promise<{ selection_guide: string; data: unknown[] }> {
    return requestJson("/v1/loras");
  },

  listLoraOverrides(): Promise<{ items: LoraOverrideRecord[] }> {
    return requestJson("/api/lora-overrides");
  },

  saveLoraOverride(payload: {
    loraId: string;
    coverUrl?: string | null;
    customScale?: number | null;
    notes?: string;
    triggerWords?: string[];
  }): Promise<{ ok: boolean; item: LoraOverrideRecord }> {
    return requestJson("/api/lora-overrides", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  },

  cancelJob(jobId: string): Promise<{ ok: boolean; cancelled: boolean }> {
    return requestJson(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, { method: "POST" });
  },

  unloadVram(): Promise<{ ok: boolean }> {
    return requestJson("/api/unload", { method: "POST" });
  },

  /**
   * Streams SSE image generation from POST /v1/images/generations.
   * Returns historyId & completed events as they arrive.
   */
  async streamGenerate(
    payload: GenerateRequestPayload,
    callbacks: {
      signal?: AbortSignal;
      onJobId?: (jobId: string) => void;
      onProgress?: (ev: StreamProgressEvent) => void;
      onCompleted?: (ev: StreamCompletedEvent) => void;
    }
  ): Promise<{ historyId: string | null; items: StreamCompletedEvent[] }> {
    await initDesktopRuntime();
    const res = await fetch(resolveApiUrl("/v1/images/generations"), {
      method: "POST",
      credentials: "include",
      headers: buildHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({ ...payload, stream: true, response_format: "url" }),
      signal: callbacks.signal,
    });
    if (res.status === 401) {
      onUnauthorizedCallback?.();
    }
    if (!res.ok) {
      const txt = await res.text();
      let msg = `HTTP ${res.status}`;
      try {
        const j = JSON.parse(txt) as { error?: { message?: string } };
        if (j.error?.message) msg = j.error.message;
      } catch {
        if (txt) msg = txt.slice(0, 240);
      }
      throw new ApiError(msg, res.status);
    }

    const headerHistoryId = res.headers.get("X-History-Id");
    if (headerHistoryId) callbacks.onJobId?.(headerHistoryId);

    const reader = res.body?.getReader();
    if (!reader) {
      return { historyId: headerHistoryId, items: [] };
    }

    const decoder = new TextDecoder();
    let buffer = "";
    let historyId = headerHistoryId;
    const completedItems: StreamCompletedEvent[] = [];

    const processBlock = (block: string) => {
      const lines = block.split("\n");
      let eventName = "";
      const dataLines: string[] = [];
      for (const line of lines) {
        if (line.startsWith("event:")) eventName = line.slice(6).trim();
        else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
      }
      if (dataLines.length === 0) return;
      const rawData = dataLines.join("\n");
      let parsed: Record<string, unknown>;
      try {
        parsed = JSON.parse(rawData) as Record<string, unknown>;
      } catch {
        return;
      }
      if (typeof parsed.history_id === "string" && parsed.history_id) {
        historyId = parsed.history_id;
        callbacks.onJobId?.(historyId);
      }
      if (eventName === "error" || parsed.type === "error") {
        const err = parsed.error as { message?: string; type?: string } | undefined;
        throw new ApiError(err?.message || "Generation failed", 500, err?.type || "generation_error");
      }
      if (eventName.endsWith(".progress") || String(parsed.type ?? "").endsWith(".progress")) {
        callbacks.onProgress?.(parsed as unknown as StreamProgressEvent);
      } else if (eventName.endsWith(".completed") || String(parsed.type ?? "").endsWith(".completed")) {
        const item = parsed as unknown as StreamCompletedEvent;
        completedItems.push(item);
        callbacks.onCompleted?.(item);
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const blocks = buffer.split("\n\n");
      buffer = blocks.pop() ?? "";
      for (const blk of blocks) {
        if (blk.trim()) processBlock(blk);
      }
    }
    if (buffer.trim()) processBlock(buffer);
    return { historyId, items: completedItems };
  },
};
