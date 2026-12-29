import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import type { ServerConfig } from "../config";
import type { HistoryStore } from "../history";
import type {
  TtsAudioFormat,
  TtsCapabilities,
  TtsModelSize,
  TtsRequestOptions,
  TtsResult,
} from "../engines/tts_driver";
import type { RotatingLogger } from "../logger";
import { errorResponse, jsonResponse, resolveAudioInputToBuffer } from "../utils";

export type TtsExecutor = (options: TtsRequestOptions) => Promise<TtsResult>;

export interface SavedVoiceRecord {
  id: string;
  name: string;
  description?: string;
  refText?: string;
  language?: string;
  modelSize?: TtsModelSize;
  embeddingFile: string;
  refAudioUrl?: string;
  createdAt: string;
}

const SAFE_VOICE_ID_RE = /^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$/;

function tenantSafeVoiceKey(ownerId: string): string {
  return crypto.createHash("sha256").update(ownerId, "utf8").digest("hex").slice(0, 16);
}

function voicesDir(cfg: ServerConfig): string {
  const ownerId = cfg.requestScope?.ownerId;
  const dir =
    ownerId && ownerId !== "admin"
      ? path.join(path.dirname(cfg.staticDir), "voices", "tenants", tenantSafeVoiceKey(ownerId))
      : path.join(path.dirname(cfg.staticDir), "voices");
  fs.mkdirSync(dir, { recursive: true });
  return dir;
}

export function purgeVoicesForOwner(cfg: ServerConfig, ownerId: string): void {
  if (!ownerId || ownerId === "admin") return;
  const dir = path.join(path.dirname(cfg.staticDir), "voices", "tenants", tenantSafeVoiceKey(ownerId));
  try {
    fs.rmSync(dir, { recursive: true, force: true });
  } catch {
    // ignore cleanup error
  }
}

function voicesIndexPath(cfg: ServerConfig): string {
  return path.join(voicesDir(cfg), "voices.json");
}

function loadSavedVoices(cfg: ServerConfig): SavedVoiceRecord[] {
  const idxPath = voicesIndexPath(cfg);
  if (!fs.existsSync(idxPath)) return [];
  try {
    const parsed = JSON.parse(fs.readFileSync(idxPath, "utf8"));
    return Array.isArray(parsed) ? (parsed as SavedVoiceRecord[]) : [];
  } catch {
    return [];
  }
}

function saveSavedVoices(cfg: ServerConfig, list: SavedVoiceRecord[]): void {
  const idxPath = voicesIndexPath(cfg);
  const tmp = `${idxPath}.tmp`;
  fs.writeFileSync(tmp, `${JSON.stringify(list, null, 2)}\n`, "utf8");
  fs.renameSync(tmp, idxPath);
}

function findSavedVoice(cfg: ServerConfig, id: string): SavedVoiceRecord | undefined {
  const needle = id.trim().toLowerCase();
  return loadSavedVoices(cfg).find((v) => v.id.toLowerCase() === needle);
}

function readSavedVoiceEmbedding(cfg: ServerConfig, voice: SavedVoiceRecord): Buffer | null {
  const embPath = path.join(voicesDir(cfg), path.basename(voice.embeddingFile));
  if (!fs.existsSync(embPath)) return null;
  return fs.readFileSync(embPath);
}

function persistAudioFile(cfg: ServerConfig, data: Buffer, format: TtsAudioFormat, prefix: string): { fileName: string; url: string } {
  const ext = format === "opus" ? "opus" : format === "mp3" ? "mp3" : format === "pcm" ? "pcm" : "wav";
  const hash = crypto.createHash("sha256").update(data).digest("hex").slice(0, 12);
  const fileName = `${prefix}_${Date.now()}_${hash}.${ext}`;
  fs.mkdirSync(cfg.staticDir, { recursive: true });
  fs.writeFileSync(path.join(cfg.staticDir, fileName), data);
  cfg.requestScope?.registerMedia?.("static", fileName);
  return {
    fileName,
    url: `/files/${fileName}`,
  };
}

async function runTtsTracked(
  runTts: TtsExecutor,
  options: TtsRequestOptions,
  cfg: ServerConfig,
  history: HistoryStore | undefined,
  meta: { label: string; modelLabel: string; persistPrefix?: string; format?: TtsAudioFormat }
): Promise<TtsResult> {
  const jobId = crypto.randomUUID();
  history?.startJob({
    id: jobId,
    ownerId: cfg.requestScope?.ownerId ?? "admin",
    source: "tts",
    model: meta.modelLabel,
    backend: "qwen3-tts",
    prompt: meta.label,
    width: 0,
    height: 0,
    steps: 1,
    batch: 1,
    refCount: 0,
  });
  try {
    const result = await runTts(options);
    if (history) {
      try {
        const files: string[] = [];
        if (meta.persistPrefix && meta.format && result.data.length > 0 && meta.format !== "pcm") {
          const saved = persistAudioFile(cfg, result.data, meta.format, meta.persistPrefix);
          files.push(saved.fileName);
        }
        const totalMs = Math.round(result.inferMs || 0);
        const timings = {
          visionMs: 0,
          textEncoderMs: 0,
          vaeEncoderMs: 0,
          transformerMs: totalMs,
          vaeDecoderMs: 0,
          totalMs,
        };
        const backendTag = result.workerId ? `${result.backend || "qwen3-tts"}@${result.workerId}` : (result.backend || "qwen3-tts");
        history.completeJob(
          jobId,
          files,
          timings,
          result.workerId,
          files.map((f) => ({ file: f, seed: 0, timings, workerId: result.workerId, backend: backendTag })),
          { width: Math.round(result.durationMs || 0), height: result.sampleRate || 24000, backend: backendTag }
        );
        if (cfg.maxStorageMb > 0) history.enforceStorageQuota(cfg.maxStorageMb);
      } catch {
        // ignore history error
      }
    }
    return result;
  } catch (err) {
    history?.failJob(jobId, err instanceof Error ? err.message : String(err));
    throw err;
  }
}

function parsePronunciations(raw: unknown): Record<string, string> | undefined {
  if (!raw) return undefined;
  if (typeof raw === "string") {
    const trimmed = raw.trim();
    if (!trimmed) return undefined;
    try {
      const parsed = JSON.parse(trimmed);
      if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
        return Object.fromEntries(
          Object.entries(parsed as Record<string, unknown>)
            .filter(([k, v]) => k.trim() && typeof v === "string" && v.trim())
            .map(([k, v]) => [k, String(v)])
        );
      }
    } catch {
      return undefined;
    }
  }
  if (typeof raw === "object" && !Array.isArray(raw)) {
    const out: Record<string, string> = {};
    for (const [k, v] of Object.entries(raw as Record<string, unknown>)) {
      if (k.trim() && typeof v === "string" && v.trim()) {
        out[k] = v;
      }
    }
    return Object.keys(out).length > 0 ? out : undefined;
  }
  return undefined;
}

function normalizeModelSize(raw: unknown): TtsModelSize | undefined {
  const s = String(raw ?? "").trim().toLowerCase();
  if (s === "0.6b" || s === "0.6" || s === "small" || s === "fast") return "0.6b";
  if (s === "1.7b" || s === "1.7" || s === "large" || s === "hq") return "1.7b";
  return undefined;
}

function normalizeAudioFormat(raw: unknown): TtsAudioFormat {
  const s = String(raw ?? "opus").trim().toLowerCase();
  if (s === "opus" || s === "ogg") return "opus";
  if (s === "mp3" || s === "mpeg") return "mp3";
  if (s === "pcm") return "pcm";
  if (s === "wav") return "wav";
  return "opus";
}

function wantsJsonEnvelope(req: Request, explicitReturnUrl: unknown): boolean {
  if (explicitReturnUrl === true || explicitReturnUrl === "true" || explicitReturnUrl === "1") {
    return true;
  }
  const accept = (req.headers.get("accept") || "").toLowerCase();
  return accept.includes("application/json") && !accept.includes("audio/*") && !accept.includes("*/*");
}

function guessAudioExt(nameOrUrl?: string): string {
  if (!nameOrUrl) return "wav";
  const m = nameOrUrl.toLowerCase().match(/\.([a-z0-9]{2,5})(?:[?#]|$)/);
  if (m && ["wav", "mp3", "m4a", "flac", "ogg", "aac", "opus", "webm"].includes(m[1])) {
    return m[1];
  }
  return "wav";
}

async function resolveBinaryOrRefInput(
  cfg: ServerConfig,
  rawRef: string
): Promise<Buffer> {
  const trimmed = rawRef.trim();
  if (trimmed.startsWith("/files/refs/")) {
    const safeName = path.basename(trimmed.slice("/files/refs/".length));
    if (cfg.requestScope?.canAccessMedia && !cfg.requestScope.canAccessMedia("refs", safeName)) {
      throw new Error(`Server audio file not found: ${safeName}`);
    }
    const full = path.join(cfg.staticDir, "refs", safeName);
    if (fs.existsSync(full)) return fs.readFileSync(full);
  }
  if (trimmed.startsWith("/files/")) {
    const safeName = path.basename(trimmed.slice("/files/".length));
    if (cfg.requestScope?.canAccessMedia && !cfg.requestScope.canAccessMedia("static", safeName)) {
      throw new Error(`Server audio file not found: ${safeName}`);
    }
    const full = path.join(cfg.staticDir, safeName);
    if (fs.existsSync(full)) return fs.readFileSync(full);
  }
  if (trimmed.startsWith("data:")) {
    const comma = trimmed.indexOf(",");
    if (comma > 0) return Buffer.from(trimmed.slice(comma + 1), "base64");
  }
  return await resolveAudioInputToBuffer(trimmed, {
    staticDir: cfg.staticDir,
    publicBaseUrl: cfg.publicBaseUrl,
    canAccessStaticFile: cfg.requestScope?.canAccessMedia,
  });
}

function buildAudioHttpResponse(
  req: Request,
  cfg: ServerConfig,
  result: TtsResult,
  format: TtsAudioFormat,
  returnUrlFlag: unknown,
  prefix: string,
  extraMeta?: Record<string, unknown>
): Response {
  const isAdmin = cfg.requestScope ? cfg.requestScope.isAdmin : true;
  const exposedBackend = isAdmin ? result.backend : "studio-tts";
  const headers: Record<string, string> = {
    "X-Inference-Ms": String(result.inferMs),
    "X-Duration-Ms": String(result.durationMs),
    "X-Sample-Rate": String(result.sampleRate),
    "X-Tts-Backend": exposedBackend,
    "Access-Control-Allow-Origin": cfg.corsOrigin,
    "Access-Control-Expose-Headers": isAdmin
      ? "X-Inference-Ms, X-Duration-Ms, X-Sample-Rate, X-Tts-Backend, X-Tts-Worker"
      : "X-Inference-Ms, X-Duration-Ms, X-Sample-Rate, X-Tts-Backend",
  };
  if (isAdmin && result.workerId) {
    headers["X-Tts-Worker"] = result.workerId;
  }

  if (wantsJsonEnvelope(req, returnUrlFlag)) {
    const saved = persistAudioFile(cfg, result.data, format, prefix);
    return jsonResponse(
      {
        url: saved.url,
        file: saved.fileName,
        content_type: result.contentType,
        sample_rate: result.sampleRate,
        duration_ms: result.durationMs,
        inference_ms: result.inferMs,
        bytes: result.data.length,
        backend: exposedBackend,
        ...(isAdmin ? { worker_id: result.workerId ?? "local" } : {}),
        ...extraMeta,
      },
      200,
      headers
    );
  }

  return new Response(new Uint8Array(result.data), {
    status: 200,
    headers: {
      "Content-Type": result.contentType,
      "Cache-Control": "no-store",
      ...headers,
    },
  });
}

export async function handleTtsVoices(
  _req: Request,
  cfg: ServerConfig,
  getCapabilities: () => TtsCapabilities | null
): Promise<Response> {
  const cap = getCapabilities();
  const saved = loadSavedVoices(cfg);
  return jsonResponse({
    available: Boolean(cap),
    capabilities: cap ?? {
      customVoice: false,
      customVoiceInstruct: false,
      voiceDesign: false,
      voiceClone: false,
      speakers: [],
    },
    preset_speakers: (cap?.speakers ?? []).map((name) => ({
      id: name,
      type: "preset",
      instruct_supported: Boolean(cap?.customVoiceInstruct),
    })),
    custom_voices: saved.map((v) => ({
      id: v.id,
      type: "cloned",
      name: v.name,
      description: v.description ?? null,
      ref_text: v.refText ?? null,
      language: v.language ?? "zh",
      model_size: v.modelSize ?? "0.6b",
      embedding_url: `/files/${v.embeddingFile}`,
      created_at: v.createdAt,
    })),
  });
}

export async function handleDeleteTtsVoice(
  voiceId: string,
  cfg: ServerConfig
): Promise<Response> {
  const id = decodeURIComponent(voiceId).trim();
  const list = loadSavedVoices(cfg);
  const idx = list.findIndex((v) => v.id.toLowerCase() === id.toLowerCase());
  if (idx < 0) {
    return errorResponse(`Voice '${id}' not found`, 404, "not_found");
  }
  const [removed] = list.splice(idx, 1);
  saveSavedVoices(cfg, list);
  try {
    fs.rmSync(path.join(voicesDir(cfg), path.basename(removed.embeddingFile)), { force: true });
  } catch {
    // ignore
  }
  return jsonResponse({ deleted: true, id: removed.id });
}

/**
 * OpenAI-compatible `POST /v1/audio/speech` with full Qwen3-TTS extensions:
 * - Preset CustomVoice speakers (`serena`, `vivian`, `uncle_fu`, `ryan`, `aiden`, `ono_anna`, `sohee`, `eric`, `dylan`)
 * - Saved custom `voice_id` (auto-routes to `voice_clone` using persisted `.bin` embedding)
 * - `model: "qwen3-tts-design"` or `voice: "design"` (auto-routes to `voice_design` with `instruct`)
 * - Inline `{display|spoken}` ruby overrides & `pronunciations` dictionary
 * - `return_url: true` to persist under `/files/` and return JSON URL for Agent pipelines
 */
export async function handleAudioSpeech(
  req: Request,
  runTts: TtsExecutor | null,
  cfg: ServerConfig,
  logger?: RotatingLogger,
  history?: HistoryStore
): Promise<Response> {
  if (!runTts) {
    return errorResponse("Qwen3-TTS service unavailable: no local TTS engine or TTS-capable GPU worker is online", 503, "service_unavailable");
  }

  let body: Record<string, unknown>;
  try {
    body = (await req.json()) as Record<string, unknown>;
  } catch {
    return errorResponse("Invalid JSON body for /v1/audio/speech", 400);
  }

  const text = String(body.input ?? body.text ?? "").trim();
  if (!text) {
    return errorResponse("Missing required field: input (or text)", 400);
  }

  const model = String(body.model ?? "qwen3-tts").trim().toLowerCase();
  const modelSize = normalizeModelSize(body.model_size);
  const voice = String(body.voice ?? "serena").trim();
  const instruct = typeof body.instruct === "string" ? body.instruct.trim() : undefined;
  const language = String(body.language ?? "zh").trim() || "zh";
  const format = normalizeAudioFormat(body.response_format);
  const pronunciations = parsePronunciations(body.pronunciations);
  const seed = body.seed !== undefined && Number.isFinite(Number(body.seed)) ? Math.floor(Number(body.seed)) : undefined;

  // 1. Check if caller requested VoiceDesign via /v1/audio/speech
  if (model.includes("design") || voice.toLowerCase() === "design") {
    if (!instruct) {
      return errorResponse("VoiceDesign requires 'instruct' describing the target voice/emotion", 400);
    }
    const result = await runTtsTracked(
      runTts,
      {
        action: "voice_design",
        text,
        instruct,
        language,
        seed,
        pronunciations,
        responseFormat: format,
        signal: req.signal,
      },
      cfg,
      history,
      {
        label: `[音色设计] ${text}`,
        modelLabel: "qwen3-tts-1.7b-design",
        persistPrefix: "tts_design",
        format,
      }
    );
    logger?.info("http", "tts speech (voice_design) completed", { durationMs: result.durationMs, inferMs: result.inferMs, workerId: result.workerId ?? "local" });
    return buildAudioHttpResponse(req, cfg, result, format, body.return_url, "tts_design", { mode: "voice_design" });
  }

  // 2. Check if caller passed a saved custom voice_id or ref_audio/embedding_url
  const savedVoice = voice ? findSavedVoice(cfg, voice) : undefined;
  const rawRefAudio = typeof body.ref_audio === "string" ? body.ref_audio.trim() : typeof body.ref_audio_url === "string" ? body.ref_audio_url.trim() : "";
  const rawEmbUrl = typeof body.embedding_url === "string" ? body.embedding_url.trim() : "";

  if (savedVoice || rawRefAudio || rawEmbUrl || model.includes("clone")) {
    let embeddingBuffer: Buffer | undefined;
    let refAudioBuffer: Buffer | undefined;
    let refAudioExt: string | undefined;
    let refText = typeof body.ref_text === "string" ? body.ref_text.trim() : undefined;

    if (savedVoice) {
      embeddingBuffer = readSavedVoiceEmbedding(cfg, savedVoice) ?? undefined;
      if (!embeddingBuffer) {
        return errorResponse(`Saved voice '${savedVoice.id}' embedding file is missing on server`, 404);
      }
      if (!refText && savedVoice.refText) refText = savedVoice.refText;
    } else if (rawEmbUrl) {
      try {
        embeddingBuffer = await resolveBinaryOrRefInput(cfg, rawEmbUrl);
      } catch (err) {
        return errorResponse(err instanceof Error ? err.message : String(err), 400);
      }
    } else if (rawRefAudio) {
      try {
        refAudioBuffer = await resolveBinaryOrRefInput(cfg, rawRefAudio);
        refAudioExt = guessAudioExt(rawRefAudio);
      } catch (err) {
        return errorResponse(err instanceof Error ? err.message : String(err), 400);
      }
    } else {
      return errorResponse("Voice cloning requires a saved voice_id, embedding_url, or ref_audio", 400);
    }

    const cloneSize = savedVoice?.modelSize ?? modelSize;
    const result = await runTtsTracked(
      runTts,
      {
        action: "voice_clone",
        modelSize: cloneSize,
        text,
        language,
        pronunciations,
        refAudioBuffer,
        refAudioExt,
        refText,
        embeddingBuffer,
        responseFormat: format,
        signal: req.signal,
      },
      cfg,
      history,
      {
        label: `[音色克隆 · ${savedVoice?.id ?? (voice || "inline")}] ${text}`,
        modelLabel: `qwen3-tts-${cloneSize ?? "0.6b"}`,
        persistPrefix: "tts_clone",
        format,
      }
    );
    logger?.info("http", "tts speech (voice_clone) completed", { voice: savedVoice?.id ?? "inline", durationMs: result.durationMs, inferMs: result.inferMs, workerId: result.workerId ?? "local" });
    return buildAudioHttpResponse(req, cfg, result, format, body.return_url, "tts_clone", {
      mode: "voice_clone",
      voice: savedVoice?.id ?? voice,
    });
  }

  // 3. Standard CustomVoice synthesis
  const result = await runTtsTracked(
    runTts,
    {
      action: "speech",
      modelSize,
      text,
      voice: voice || "serena",
      instruct,
      language,
      pronunciations,
      responseFormat: format,
      signal: req.signal,
    },
    cfg,
    history,
    {
      label: `[语音合成 · ${voice || "serena"}] ${text}`,
      modelLabel: `qwen3-tts-${modelSize ?? "0.6b"}`,
      persistPrefix: "tts_speech",
      format,
    }
  );
  logger?.info("http", "tts speech (custom_voice) completed", { voice, durationMs: result.durationMs, inferMs: result.inferMs, workerId: result.workerId ?? "local" });
  return buildAudioHttpResponse(req, cfg, result, format, body.return_url, "tts_speech", {
    mode: "custom_voice",
    voice,
  });
}

export async function handleVoiceDesign(
  req: Request,
  runTts: TtsExecutor | null,
  cfg: ServerConfig,
  logger?: RotatingLogger,
  history?: HistoryStore
): Promise<Response> {
  if (!runTts) {
    return errorResponse("Qwen3-TTS service unavailable: no local TTS engine or TTS-capable GPU worker is online", 503, "service_unavailable");
  }

  let body: Record<string, unknown>;
  try {
    body = (await req.json()) as Record<string, unknown>;
  } catch {
    return errorResponse("Invalid JSON body for /v1/audio/voice-design", 400);
  }

  const text = String(body.text ?? body.input ?? "").trim();
  const instruct = String(body.instruct ?? "").trim();
  if (!text) return errorResponse("Missing required field: text", 400);
  if (!instruct) return errorResponse("Missing required field: instruct", 400);

  const language = String(body.language ?? "zh").trim() || "zh";
  const format = normalizeAudioFormat(body.response_format);
  const seed = body.seed !== undefined && Number.isFinite(Number(body.seed)) ? Math.floor(Number(body.seed)) : undefined;
  const pronunciations = parsePronunciations(body.pronunciations);

  const result = await runTtsTracked(
    runTts,
    {
      action: "voice_design",
      text,
      instruct,
      language,
      seed,
      pronunciations,
      responseFormat: format,
      signal: req.signal,
    },
    cfg,
    history,
    {
      label: `[音色设计] ${text}`,
      modelLabel: "qwen3-tts-1.7b-design",
      persistPrefix: "tts_design",
      format,
    }
  );
  logger?.info("http", "tts voice-design completed", { durationMs: result.durationMs, inferMs: result.inferMs, workerId: result.workerId ?? "local" });
  return buildAudioHttpResponse(req, cfg, result, format, body.return_url, "tts_design", { mode: "voice_design" });
}

export async function handleVoiceClone(
  req: Request,
  runTts: TtsExecutor | null,
  cfg: ServerConfig,
  logger?: RotatingLogger,
  history?: HistoryStore
): Promise<Response> {
  if (!runTts) {
    return errorResponse("Qwen3-TTS service unavailable: no local TTS engine or TTS-capable GPU worker is online", 503, "service_unavailable");
  }

  const ct = (req.headers.get("content-type") || "").toLowerCase();
  let text = "";
  let language = "zh";
  let refText: string | undefined;
  let voiceId = "";
  let modelSize: TtsModelSize | undefined;
  let format: TtsAudioFormat = "opus";
  let pronunciations: Record<string, string> | undefined;
  let returnUrlFlag: unknown = false;
  let refAudioBuffer: Buffer | undefined;
  let refAudioExt: string | undefined;
  let embeddingBuffer: Buffer | undefined;

  if (ct.includes("multipart/form-data")) {
    const form = await req.formData();
    text = String(form.get("text") ?? form.get("input") ?? "").trim();
    language = String(form.get("language") ?? "zh").trim() || "zh";
    refText = String(form.get("ref_text") ?? "").trim() || undefined;
    voiceId = String(form.get("voice_id") ?? form.get("voice") ?? "").trim();
    modelSize = normalizeModelSize(form.get("model_size"));
    format = normalizeAudioFormat(form.get("response_format"));
    pronunciations = parsePronunciations(form.get("pronunciations"));
    returnUrlFlag = form.get("return_url");

    const audioField = form.get("ref_audio");
    const audioUrlField = form.get("ref_audio_url");
    const embField = form.get("embedding");
    const embUrlField = form.get("embedding_url");

    if (audioField instanceof Blob && audioField.size > 0) {
      refAudioBuffer = Buffer.from(await audioField.arrayBuffer());
      refAudioExt = guessAudioExt((audioField as File).name);
    } else if (typeof audioField === "string" && audioField.trim()) {
      refAudioBuffer = await resolveBinaryOrRefInput(cfg, audioField);
      refAudioExt = guessAudioExt(audioField);
    } else if (typeof audioUrlField === "string" && audioUrlField.trim()) {
      refAudioBuffer = await resolveBinaryOrRefInput(cfg, audioUrlField);
      refAudioExt = guessAudioExt(audioUrlField);
    }

    if (embField instanceof Blob && embField.size > 0) {
      embeddingBuffer = Buffer.from(await embField.arrayBuffer());
    } else if (typeof embUrlField === "string" && embUrlField.trim()) {
      embeddingBuffer = await resolveBinaryOrRefInput(cfg, embUrlField);
    }
  } else {
    let body: Record<string, unknown>;
    try {
      body = (await req.json()) as Record<string, unknown>;
    } catch {
      return errorResponse("Expected application/json or multipart/form-data for /v1/audio/voice-clone", 400);
    }
    text = String(body.text ?? body.input ?? "").trim();
    language = String(body.language ?? "zh").trim() || "zh";
    refText = typeof body.ref_text === "string" && body.ref_text.trim() ? body.ref_text.trim() : undefined;
    voiceId = String(body.voice_id ?? body.voice ?? "").trim();
    modelSize = normalizeModelSize(body.model_size);
    format = normalizeAudioFormat(body.response_format);
    pronunciations = parsePronunciations(body.pronunciations);
    returnUrlFlag = body.return_url;

    const rawRefAudio =
      typeof body.ref_audio === "string" && body.ref_audio.trim()
        ? body.ref_audio.trim()
        : typeof body.ref_audio_url === "string" && body.ref_audio_url.trim()
          ? body.ref_audio_url.trim()
          : "";
    const rawEmb =
      typeof body.embedding_url === "string" && body.embedding_url.trim() ? body.embedding_url.trim() : "";

    try {
      if (rawRefAudio) {
        refAudioBuffer = await resolveBinaryOrRefInput(cfg, rawRefAudio);
        refAudioExt = guessAudioExt(rawRefAudio);
      }
      if (rawEmb) {
        embeddingBuffer = await resolveBinaryOrRefInput(cfg, rawEmb);
      }
    } catch (err) {
      return errorResponse(err instanceof Error ? err.message : String(err), 400);
    }
  }

  if (!text) return errorResponse("Missing required field: text", 400);

  if (!embeddingBuffer && voiceId) {
    const saved = findSavedVoice(cfg, voiceId);
    if (!saved) {
      return errorResponse(`Saved voice '${voiceId}' not found`, 404, "not_found");
    }
    embeddingBuffer = readSavedVoiceEmbedding(cfg, saved) ?? undefined;
    if (!embeddingBuffer) {
      return errorResponse(`Saved voice '${voiceId}' embedding file is missing`, 404);
    }
    if (!refText && saved.refText) refText = saved.refText;
    if (saved.modelSize) modelSize = saved.modelSize;
  }

  if (!embeddingBuffer && !refAudioBuffer) {
    return errorResponse("Voice clone requires 'voice_id', 'embedding_url', or 'ref_audio'", 400);
  }

  const result = await runTtsTracked(
    runTts,
    {
      action: "voice_clone",
      modelSize,
      text,
      language,
      refText,
      refAudioBuffer,
      refAudioExt,
      embeddingBuffer,
      pronunciations,
      responseFormat: format,
      signal: req.signal,
    },
    cfg,
    history,
    {
      label: `[音色克隆 · ${voiceId || "inline"}] ${text}`,
      modelLabel: `qwen3-tts-${modelSize ?? "0.6b"}`,
      persistPrefix: "tts_clone",
      format,
    }
  );
  logger?.info("http", "tts voice-clone completed", { voiceId: voiceId || "inline", durationMs: result.durationMs, inferMs: result.inferMs, workerId: result.workerId ?? "local" });
  return buildAudioHttpResponse(req, cfg, result, format, returnUrlFlag, "tts_clone", {
    mode: "voice_clone",
    voice_id: voiceId || null,
  });
}

export async function handleExtractEmbedding(
  req: Request,
  runTts: TtsExecutor | null,
  cfg: ServerConfig,
  logger?: RotatingLogger,
  history?: HistoryStore
): Promise<Response> {
  if (!runTts) {
    return errorResponse("Qwen3-TTS service unavailable: no local TTS engine or TTS-capable GPU worker is online", 503, "service_unavailable");
  }

  const ct = (req.headers.get("content-type") || "").toLowerCase();
  let refAudioBuffer: Buffer | undefined;
  let refAudioExt = "wav";
  let refText: string | undefined;
  let voiceId = "";
  let name = "";
  let description: string | undefined;
  let language = "zh";
  let modelSize: TtsModelSize | undefined;

  if (ct.includes("multipart/form-data")) {
    const form = await req.formData();
    refText = String(form.get("ref_text") ?? "").trim() || undefined;
    voiceId = String(form.get("voice_id") ?? "").trim();
    name = String(form.get("name") ?? voiceId).trim();
    description = String(form.get("description") ?? "").trim() || undefined;
    language = String(form.get("language") ?? "zh").trim() || "zh";
    modelSize = normalizeModelSize(form.get("model_size"));

    const audioField = form.get("ref_audio");
    const audioUrlField = form.get("ref_audio_url");
    if (audioField instanceof Blob && audioField.size > 0) {
      refAudioBuffer = Buffer.from(await audioField.arrayBuffer());
      refAudioExt = guessAudioExt((audioField as File).name);
    } else if (typeof audioField === "string" && audioField.trim()) {
      refAudioBuffer = await resolveBinaryOrRefInput(cfg, audioField);
      refAudioExt = guessAudioExt(audioField);
    } else if (typeof audioUrlField === "string" && audioUrlField.trim()) {
      refAudioBuffer = await resolveBinaryOrRefInput(cfg, audioUrlField);
      refAudioExt = guessAudioExt(audioUrlField);
    }
  } else {
    let body: Record<string, unknown>;
    try {
      body = (await req.json()) as Record<string, unknown>;
    } catch {
      return errorResponse("Expected application/json or multipart/form-data for /v1/audio/extract-embedding", 400);
    }
    refText = typeof body.ref_text === "string" && body.ref_text.trim() ? body.ref_text.trim() : undefined;
    voiceId = String(body.voice_id ?? "").trim();
    name = String(body.name ?? voiceId).trim();
    description = typeof body.description === "string" && body.description.trim() ? body.description.trim() : undefined;
    language = String(body.language ?? "zh").trim() || "zh";
    modelSize = normalizeModelSize(body.model_size);

    const rawRefAudio =
      typeof body.ref_audio === "string" && body.ref_audio.trim()
        ? body.ref_audio.trim()
        : typeof body.ref_audio_url === "string" && body.ref_audio_url.trim()
          ? body.ref_audio_url.trim()
          : "";
    if (rawRefAudio) {
      try {
        refAudioBuffer = await resolveBinaryOrRefInput(cfg, rawRefAudio);
        refAudioExt = guessAudioExt(rawRefAudio);
      } catch (err) {
        return errorResponse(err instanceof Error ? err.message : String(err), 400);
      }
    }
  }

  if (!refAudioBuffer || refAudioBuffer.length === 0) {
    return errorResponse("Missing required field: ref_audio (or ref_audio_url)", 400);
  }

  if (voiceId && !SAFE_VOICE_ID_RE.test(voiceId)) {
    return errorResponse("Invalid 'voice_id': use 1-64 alphanumeric, dot, underscore, or dash characters", 400);
  }

  const result = await runTtsTracked(
    runTts,
    {
      action: "extract_embedding",
      modelSize,
      refAudioBuffer,
      refAudioExt,
      refText,
      signal: req.signal,
    },
    cfg,
    history,
    {
      label: `[声纹提取${voiceId ? ` · ${voiceId}` : ""}] ${name || refText || "音频声纹特征"}`,
      modelLabel: `qwen3-tts-${modelSize ?? "0.6b"}`,
    }
  );

  // Always persist .bin embedding under /files/ for zero-reupload reuse (tenant-prefixed to prevent collisions)
  const isAdmin = cfg.requestScope ? cfg.requestScope.isAdmin : true;
  const ownerId = cfg.requestScope?.ownerId;
  const ownerTag = ownerId && ownerId !== "admin" ? `${tenantSafeVoiceKey(ownerId).slice(0, 8)}_` : "";
  const hash = crypto.createHash("sha256").update(result.data).digest("hex").slice(0, 12);
  const embFileName = voiceId ? `${ownerTag}${voiceId}.bin` : `${ownerTag}emb_${Date.now()}_${hash}.bin`;
  fs.mkdirSync(cfg.staticDir, { recursive: true });
  fs.writeFileSync(path.join(cfg.staticDir, embFileName), result.data);
  cfg.requestScope?.registerMedia?.("static", embFileName);

  let registered: SavedVoiceRecord | null = null;
  if (voiceId) {
    const vDir = voicesDir(cfg);
    fs.writeFileSync(path.join(vDir, embFileName), result.data);
    const list = loadSavedVoices(cfg).filter((v) => v.id.toLowerCase() !== voiceId.toLowerCase());
    registered = {
      id: voiceId,
      name: name || voiceId,
      description,
      refText,
      language,
      modelSize: modelSize ?? "0.6b",
      embeddingFile: embFileName,
      createdAt: new Date().toISOString(),
    };
    list.push(registered);
    saveSavedVoices(cfg, list);
  }

  logger?.info("http", "tts extract-embedding completed", {
    voiceId: voiceId || null,
    bytes: result.data.length,
    inferMs: result.inferMs,
    workerId: result.workerId ?? "local",
  });

  return jsonResponse({
    status: "ok",
    voice_id: registered?.id ?? null,
    name: registered?.name ?? null,
    embedding_url: `/files/${embFileName}`,
    bytes: result.data.length,
    inference_ms: result.inferMs,
    backend: isAdmin ? result.backend : "studio-tts",
    ...(isAdmin ? { worker_id: result.workerId ?? "local" } : {}),
  });
}
