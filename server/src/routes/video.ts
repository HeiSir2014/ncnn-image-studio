import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import type { ServerConfig } from "../config";
import type {
  H3VideoMdBlend,
  H3VideoMode,
  H3VideoSampler,
  VideoGenerateOptions,
  VideoProgressEvent,
  VideoRunner,
} from "../engines/h3video_driver";
import type { HistoryStore } from "../history";
import { sanitizeBackendTag } from "../history";
import { sanitizePublicError } from "../trial";
import { generateImageThumbBuffer, sharedThumbnailEngine } from "../thumb";
import {
  errorResponse,
  jsonResponse,
  mapVideoDurationToFrames,
  resolveAudioInputToBuffer,
  resolveImageInputToBuffer,
  resolveVideoPreset,
} from "../utils";

const SAFE_STATIC_VIDEO_RE = /^[a-zA-Z0-9._-]+\.(mp4|webm)$/i;

const activeVideoJobs = new Map<string, AbortController>();

/**
 * Runs ffmpeg strictly for video container operations (concat / last-frame decode)
 * with single-threaded memory bounds (`-threads 1`) and a hard timeout so small-RAM
 * gateway hosts are never OOM-killed or wedged.
 */
async function runVideoFfmpeg(
  args: string[],
  timeoutMs: number
): Promise<{ code: number; stderr: string; missingBinary: boolean }> {
  let proc: ReturnType<typeof Bun.spawn> | null = null;
  let timer: ReturnType<typeof setTimeout> | null = null;
  try {
    proc = Bun.spawn(["ffmpeg", "-hide_banner", "-loglevel", "error", "-threads", "1", ...args], {
      stdout: "ignore",
      stderr: "pipe",
    });
    const exited = proc.exited.catch(() => 1);
    const timedOut = new Promise<number>((resolve) => {
      timer = setTimeout(() => {
        try {
          proc?.kill();
        } catch {
          // ignore kill failure if already exited
        }
        resolve(124);
      }, timeoutMs);
    });
    const code = await Promise.race([exited, timedOut]);
    const stderr = proc.stderr ? await new Response(proc.stderr as ReadableStream).text() : "";
    return { code, stderr, missingBinary: false };
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    const missing = /ENOENT|Executable not found|not found/i.test(msg);
    return { code: 127, stderr: msg, missingBinary: missing };
  } finally {
    if (timer) clearTimeout(timer);
  }
}

export function cancelActiveVideoJob(jobId: string): boolean {
  const ac = activeVideoJobs.get(jobId);
  if (!ac) return false;
  ac.abort();
  return true;
}

function normalizeVideoModelId(raw?: string): string | undefined {
  const trimmed = (raw ?? "").trim();
  if (!trimmed) return undefined;
  if (trimmed.toLowerCase() === "minimax-h3-pika6") return "minimax-h3-video-pika6";
  return trimmed;
}

async function resolveVideoImageRef(cfg: ServerConfig, urlOrFile?: string | null): Promise<Buffer | undefined> {
  if (!urlOrFile || typeof urlOrFile !== "string") return undefined;
  const trimmed = urlOrFile.trim();
  if (!trimmed) return undefined;
  return await resolveImageInputToBuffer(trimmed, {
    allowLocalFiles: cfg.allowLocalRefFiles,
    localRefRoot: cfg.localRefRoot,
    allowRemoteUrls: cfg.allowRemoteRefUrls,
    staticDir: cfg.staticDir,
    dataDir: cfg.dataDir,
    publicBaseUrl: cfg.publicBaseUrl,
    canAccessStaticFile: cfg.requestScope?.canAccessMedia,
  });
}

async function parseVideoRequest(
  req: Request,
  cfg: ServerConfig
): Promise<{
  options: Omit<VideoGenerateOptions, "onProgress" | "signal">;
  stream: boolean;
}> {
  const ct = (req.headers.get("content-type") || "").toLowerCase();
  const acceptSse = (req.headers.get("accept") || "").toLowerCase().includes("text/event-stream");

  let model: string | undefined;
  let mode: H3VideoMode = "t2va";
  let prompt = "";
  let width = 832;
  let height = 480;
  let frames = 56;
  let steps: number | undefined;
  let seed: number | undefined;
  let sampler: H3VideoSampler | undefined;
  let sigmas: string | undefined;
  let roughMode = 0;
  let draftScale: number | undefined;
  let draftSteps: number | undefined;
  let useLatentUpscaler: boolean | undefined;
  let useRelayVsr2x: boolean | undefined;
  let vsrDetail: number | undefined;
  let mdWindow: number | undefined;
  let mdOverlap: number | undefined;
  let mdBlend: H3VideoMdBlend | undefined;
  let dpbRefreshBeat: boolean | undefined;
  let dpbIdImageBuffer: Buffer | undefined;
  let codecSkip: number | undefined;
  let codecGop: number | undefined;
  let codecRefPrune: number | undefined;
  let vlmDrop: boolean | undefined;
  let spark: number | undefined;
  let spectral: "off" | "on" | "speed" | undefined;
  let firstFrameBuffer: Buffer | undefined;
  let lastFrameBuffer: Buffer | undefined;
  const refImageBuffers: Buffer[] = [];
  let refAudioBuffer: Buffer | undefined;
  let stream = acceptSse;

  if (ct.includes("multipart/form-data")) {
    const form = await req.formData();
    prompt = String(form.get("prompt") ?? "").trim();
    const rawModel = normalizeVideoModelId(String(form.get("model") ?? ""));
    if (rawModel) model = rawModel;
    const rawMode = String(form.get("mode") ?? "t2va").toLowerCase();
    if (rawMode === "fl2va" || rawMode === "ref2va" || rawMode === "t2va") mode = rawMode;
    const size = String(form.get("size") ?? "").trim();
    const hasExplicitSize = Boolean(size.includes("x") || form.get("width") || form.get("height"));
    if (!hasExplicitSize) {
      const rawResolution = form.get("resolution") ? String(form.get("resolution")).trim() : undefined;
      const rawAspectRatio = form.get("aspect_ratio") ? String(form.get("aspect_ratio")).trim() : undefined;
      const videoPreset = resolveVideoPreset({ resolution: rawResolution, aspectRatio: rawAspectRatio });
      if (videoPreset) {
        width = videoPreset.width;
        height = videoPreset.height;
        useRelayVsr2x = videoPreset.vsr2x;
      }
    }
    if (size.includes("x")) {
      const [w, h] = size.split("x").map(Number);
      if (Number.isFinite(w) && Number.isFinite(h)) {
        width = w;
        height = h;
      }
    }
    if (form.get("width")) width = Number(form.get("width"));
    if (form.get("height")) height = Number(form.get("height"));
    if (form.get("duration") !== null && String(form.get("duration")).trim() !== "") {
      frames = mapVideoDurationToFrames(Number(form.get("duration")));
    }
    if (form.get("frames")) frames = Number(form.get("frames"));
    if (form.get("steps")) steps = Number(form.get("steps"));
    if (form.get("seed") !== null && String(form.get("seed")).trim() !== "") {
      seed = Number(form.get("seed"));
    }
    if (form.get("rough_mode")) roughMode = Number(form.get("rough_mode"));
    if (form.get("draft_scale") !== null && String(form.get("draft_scale")).trim() !== "") {
      draftScale = Number(form.get("draft_scale"));
    }
    if (form.get("draft_steps") !== null && String(form.get("draft_steps")).trim() !== "") {
      draftSteps = Number(form.get("draft_steps"));
    }
    if (form.get("latent_upscaler") !== null) {
      const raw = String(form.get("latent_upscaler")).toLowerCase();
      useLatentUpscaler = raw !== "false" && raw !== "0";
    }
    const rawSampler = String(form.get("sampler") ?? "").trim().toLowerCase();
    if (rawSampler === "res_multistep" || rawSampler === "euler" || rawSampler === "lcm") {
      sampler = rawSampler;
    }
    if (form.get("sigmas") !== null && String(form.get("sigmas")).trim() !== "") {
      sigmas = String(form.get("sigmas")).trim();
    }
    if (form.get("vsr_2x") !== null) {
      const raw = String(form.get("vsr_2x")).toLowerCase();
      useRelayVsr2x = raw === "true" || raw === "1";
    }
    if (form.get("vsr_detail") !== null && String(form.get("vsr_detail")).trim() !== "") {
      vsrDetail = Number(form.get("vsr_detail"));
    }
    if (form.get("md_window") !== null && String(form.get("md_window")).trim() !== "") {
      mdWindow = Number(form.get("md_window"));
    }
    if (form.get("md_overlap") !== null && String(form.get("md_overlap")).trim() !== "") {
      mdOverlap = Number(form.get("md_overlap"));
    }
    const rawMdBlend = String(form.get("md_blend") ?? "").trim().toLowerCase();
    if (rawMdBlend === "pin" || rawMdBlend === "dpb" || rawMdBlend === "warmup" || rawMdBlend === "average") {
      mdBlend = rawMdBlend;
    }
    const rawDpbId = form.get("dpb_id_image") ?? form.get("dpb_id_image_url");
    if (rawDpbId instanceof Blob) {
      dpbIdImageBuffer = Buffer.from(await rawDpbId.arrayBuffer());
    } else if (typeof rawDpbId === "string" && rawDpbId.trim()) {
      dpbIdImageBuffer = await resolveVideoImageRef(cfg, rawDpbId.trim());
    }
    if (form.get("dpb_refresh_beat") !== null) {
      const raw = String(form.get("dpb_refresh_beat")).toLowerCase();
      dpbRefreshBeat = raw === "true" || raw === "1";
    }
    if (form.get("codec_skip") !== null && String(form.get("codec_skip")).trim() !== "") {
      codecSkip = Number(form.get("codec_skip"));
    }
    if (form.get("codec_gop") !== null && String(form.get("codec_gop")).trim() !== "") {
      codecGop = Number(form.get("codec_gop"));
    }
    if (form.get("spark") !== null && String(form.get("spark")).trim() !== "") {
      const s = Number(form.get("spark"));
      if (Number.isFinite(s) && s >= 0 && s < 1) spark = s;
    }
    const rawSpectral = String(form.get("spectral") ?? "").trim().toLowerCase();
    if (rawSpectral === "off" || rawSpectral === "on" || rawSpectral === "speed") {
      spectral = rawSpectral;
    }
    const fAudio = form.get("ref_audio");
    if (fAudio instanceof File && fAudio.size > 0) {
      refAudioBuffer = Buffer.from(await fAudio.arrayBuffer());
    } else if (form.get("ref_audio_url")) {
      refAudioBuffer = resolveAudioInputToBuffer(String(form.get("ref_audio_url")), {
        staticDir: cfg.staticDir,
        publicBaseUrl: cfg.publicBaseUrl,
        canAccessStaticFile: cfg.requestScope?.canAccessMedia,
      });
    } else if (typeof fAudio === "string" && fAudio.trim()) {
      refAudioBuffer = resolveAudioInputToBuffer(fAudio, {
        staticDir: cfg.staticDir,
        publicBaseUrl: cfg.publicBaseUrl,
        canAccessStaticFile: cfg.requestScope?.canAccessMedia,
      });
    }
    if (form.get("stream") === "true" || form.get("stream") === "1") stream = true;

    const fFirst = form.get("first_frame");
    if (fFirst instanceof File && fFirst.size > 0) {
      firstFrameBuffer = Buffer.from(await fFirst.arrayBuffer());
    } else if (form.get("first_frame_url")) {
      firstFrameBuffer = await resolveVideoImageRef(cfg, String(form.get("first_frame_url")));
    } else if (typeof fFirst === "string" && fFirst.trim()) {
      firstFrameBuffer = await resolveVideoImageRef(cfg, fFirst);
    }

    const fLast = form.get("last_frame");
    if (fLast instanceof File && fLast.size > 0) {
      lastFrameBuffer = Buffer.from(await fLast.arrayBuffer());
    } else if (form.get("last_frame_url")) {
      lastFrameBuffer = await resolveVideoImageRef(cfg, String(form.get("last_frame_url")));
    } else if (typeof fLast === "string" && fLast.trim()) {
      lastFrameBuffer = await resolveVideoImageRef(cfg, fLast);
    }

    for (const entry of form.getAll("ref_images")) {
      if (entry instanceof File && entry.size > 0) {
        refImageBuffers.push(Buffer.from(await entry.arrayBuffer()));
      } else if (typeof entry === "string" && entry.trim()) {
        const buf = await resolveVideoImageRef(cfg, entry);
        if (buf) refImageBuffers.push(buf);
      }
    }
    for (const entry of form.getAll("ref_image_urls")) {
      const buf = await resolveVideoImageRef(cfg, String(entry));
      if (buf) refImageBuffers.push(buf);
    }
  } else {
    const body = (await req.json()) as Record<string, unknown>;
    prompt = String(body.prompt ?? "").trim();
    if (typeof body.model === "string") {
      const normalized = normalizeVideoModelId(body.model);
      if (normalized) model = normalized;
    }
    const rawMode = String(body.mode ?? "t2va").toLowerCase();
    if (rawMode === "fl2va" || rawMode === "ref2va" || rawMode === "t2va") mode = rawMode;
    const hasExplicitSize = Boolean(
      (typeof body.size === "string" && body.size.includes("x")) ||
      typeof body.width === "number" ||
      typeof body.height === "number"
    );
    if (!hasExplicitSize) {
      const rawResolution = typeof body.resolution === "string" ? body.resolution.trim() : undefined;
      const rawAspectRatio = typeof body.aspect_ratio === "string" ? body.aspect_ratio.trim() : undefined;
      const videoPreset = resolveVideoPreset({ resolution: rawResolution, aspectRatio: rawAspectRatio });
      if (videoPreset) {
        width = videoPreset.width;
        height = videoPreset.height;
        useRelayVsr2x = videoPreset.vsr2x;
      }
    }
    if (typeof body.size === "string" && body.size.includes("x")) {
      const [w, h] = body.size.split("x").map(Number);
      if (Number.isFinite(w) && Number.isFinite(h)) {
        width = w;
        height = h;
      }
    }
    if (typeof body.width === "number") width = body.width;
    if (typeof body.height === "number") height = body.height;
    if (body.duration !== undefined && body.duration !== null && String(body.duration).trim() !== "") {
      frames = mapVideoDurationToFrames(Number(body.duration));
    }
    if (typeof body.frames === "number") frames = body.frames;
    if (typeof body.steps === "number") steps = body.steps;
    if (typeof body.seed === "number") seed = body.seed;
    if (typeof body.rough_mode === "number") roughMode = body.rough_mode;
    if (typeof body.draft_scale === "number") draftScale = body.draft_scale;
    if (typeof body.draft_steps === "number") draftSteps = body.draft_steps;
    if (typeof body.latent_upscaler === "boolean") useLatentUpscaler = body.latent_upscaler;
    if (body.sampler === "res_multistep" || body.sampler === "euler" || body.sampler === "lcm") {
      sampler = body.sampler;
    }
    if (typeof body.sigmas === "string" && body.sigmas.trim()) sigmas = body.sigmas.trim();
    if (typeof body.vsr_2x === "boolean") useRelayVsr2x = body.vsr_2x;
    if (typeof body.vsr_detail === "number") vsrDetail = body.vsr_detail;
    if (typeof body.md_window === "number") mdWindow = body.md_window;
    if (typeof body.md_overlap === "number") mdOverlap = body.md_overlap;
    if (body.md_blend === "pin" || body.md_blend === "dpb" || body.md_blend === "warmup" || body.md_blend === "average") {
      mdBlend = body.md_blend;
    }
    if (typeof body.dpb_refresh_beat === "boolean") dpbRefreshBeat = body.dpb_refresh_beat;
    const dpbIdUrl = typeof body.dpb_id_image_url === "string"
      ? body.dpb_id_image_url
      : typeof body.dpb_id_image === "string"
        ? body.dpb_id_image
        : undefined;
    if (dpbIdUrl) {
      dpbIdImageBuffer = await resolveVideoImageRef(cfg, dpbIdUrl);
    }
    if (typeof body.codec_skip === "number") codecSkip = body.codec_skip;
    if (typeof body.codec_gop === "number") codecGop = body.codec_gop;
    if (typeof body.codec_ref_prune === "number") codecRefPrune = body.codec_ref_prune;
    if (typeof body.vlm_drop === "boolean") vlmDrop = body.vlm_drop;
    if (typeof body.spark === "number" && Number.isFinite(body.spark) && body.spark >= 0 && body.spark < 1) {
      spark = body.spark;
    }
    if (body.spectral === "off" || body.spectral === "on" || body.spectral === "speed") {
      spectral = body.spectral;
    }
    if (body.stream === true) stream = true;

    const firstUrl = typeof body.first_frame_url === "string"
      ? body.first_frame_url
      : typeof body.first_frame === "string"
        ? body.first_frame
        : undefined;
    if (firstUrl) {
      firstFrameBuffer = await resolveVideoImageRef(cfg, firstUrl);
    }
    const lastUrl = typeof body.last_frame_url === "string"
      ? body.last_frame_url
      : typeof body.last_frame === "string"
        ? body.last_frame
        : undefined;
    if (lastUrl) {
      lastFrameBuffer = await resolveVideoImageRef(cfg, lastUrl);
    }
    const rawRefs = Array.isArray(body.ref_image_urls)
      ? body.ref_image_urls
      : Array.isArray(body.ref_images)
        ? body.ref_images
        : [];
    for (const u of rawRefs) {
      if (typeof u === "string") {
        const buf = await resolveVideoImageRef(cfg, u);
        if (buf) refImageBuffers.push(buf);
      }
    }
    const audioUrl = typeof body.ref_audio_url === "string"
      ? body.ref_audio_url
      : typeof body.ref_audio === "string"
        ? body.ref_audio
        : undefined;
    if (audioUrl && audioUrl.trim()) {
      refAudioBuffer = resolveAudioInputToBuffer(audioUrl, {
        staticDir: cfg.staticDir,
        publicBaseUrl: cfg.publicBaseUrl,
        canAccessStaticFile: cfg.requestScope?.canAccessMedia,
      });
    }
  }

  if (!prompt) {
    throw new Error("prompt is required");
  }
  if (mode === "fl2va" && !firstFrameBuffer && !lastFrameBuffer) {
    mode = "t2va";
  }
  if (mode === "ref2va" && refImageBuffers.length === 0) {
    mode = "t2va";
  }

  return {
    stream,
    options: {
      model,
      mode,
      prompt,
      width,
      height,
      frames,
      steps,
      seed,
      sampler,
      sigmas,
      roughMode,
      draftScale,
      draftSteps,
      useLatentUpscaler,
      useRelayVsr2x,
      vsrDetail,
      mdWindow,
      mdOverlap,
      mdBlend,
      dpbRefreshBeat,
      dpbIdImageBuffer,
      codecSkip,
      codecGop,
      codecRefPrune,
      vlmDrop,
      spark,
      spectral,
      firstFrameBuffer,
      lastFrameBuffer,
      refImageBuffers: refImageBuffers.length > 0 ? refImageBuffers : undefined,
      refAudioBuffer,
    },
  };
}

export async function handleVideoGeneration(
  req: Request,
  cfg: ServerConfig,
  runner: VideoRunner | null,
  history?: HistoryStore
): Promise<Response> {
  if (!runner || !runner.available) {
    return errorResponse(
      "MiniMax H3-Video engine is not available on any online worker",
      503,
      "service_unavailable"
    );
  }

  let parsed;
  try {
    parsed = await parseVideoRequest(req, cfg);
  } catch (err) {
    return errorResponse(err instanceof Error ? err.message : String(err), 400, "invalid_request_error");
  }

  const ownerId = cfg.requestScope?.ownerId ?? "admin";
  const isAdmin = cfg.requestScope ? cfg.requestScope.isAdmin : true;
  if (cfg.requestScope?.role === "trial") {
    const reqModel = parsed.options.model ?? "minimax-h3-video";
    if (
      cfg.trialAllowedModels.length > 0 &&
      !cfg.trialAllowedModels.some((m) => m.trim().toLowerCase() === reqModel.trim().toLowerCase())
    ) {
      return errorResponse(
        `Video model '${reqModel}' is not enabled for public trial.`,
        403,
        "trial_policy_error"
      );
    }
    if (parsed.options.useRelayVsr2x) {
      return errorResponse(
        "Public trial disables 2x video super-resolution (RelayVSR 2x). Please generate at 480P or lower.",
        403,
        "trial_policy_error"
      );
    }
    const maxPixelsByTier: Record<"360P" | "480P" | "720P", number> = {
      "360P": 640 * 384,
      "480P": 896 * 512,
      "720P": 1280 * 736,
    };
    const maxVideoPixels = maxPixelsByTier[cfg.trialMaxVideoRes] ?? 896 * 512;
    if (parsed.options.width * parsed.options.height > maxVideoPixels) {
      return errorResponse(
        `Video resolution ${parsed.options.width}x${parsed.options.height} exceeds public trial limit (${cfg.trialMaxVideoRes}).`,
        403,
        "trial_policy_error"
      );
    }
    if (parsed.options.frames > cfg.trialMaxVideoFrames) {
      return errorResponse(
        `Video frames (${parsed.options.frames}) exceed public trial limit (max ${cfg.trialMaxVideoFrames} frames).`,
        403,
        "trial_policy_error"
      );
    }
  }

  fs.mkdirSync(cfg.staticDir, { recursive: true });
  const saveVideo = (videoData: Buffer): { filename: string; url: string } => {
    const isWebm = videoData.length >= 4 && videoData[0] === 0x1a && videoData[1] === 0x45 && videoData[2] === 0xdf && videoData[3] === 0xa3;
    const ext = isWebm ? "webm" : "mp4";
    const filename = `vid_${Date.now()}_${crypto.randomBytes(4).toString("hex")}.${ext}`;
    fs.writeFileSync(path.join(cfg.staticDir, filename), videoData);
    cfg.requestScope?.registerMedia?.("static", filename);
    return { filename, url: `/files/${filename}` };
  };

  const jobId = crypto.randomUUID();
  const jobAbort = new AbortController();
  activeVideoJobs.set(jobId, jobAbort);

  const videoRefBuffers: Buffer[] = [];
  if (parsed.options.firstFrameBuffer) videoRefBuffers.push(parsed.options.firstFrameBuffer);
  if (parsed.options.lastFrameBuffer) videoRefBuffers.push(parsed.options.lastFrameBuffer);
  if (parsed.options.refImageBuffers?.length) videoRefBuffers.push(...parsed.options.refImageBuffers);
  const refFiles = videoRefBuffers.length > 0 && history ? history.saveRefBuffers(videoRefBuffers, ownerId) : [];
  const startWidth = parsed.options.useRelayVsr2x ? parsed.options.width * 2 : parsed.options.width;
  const startHeight = parsed.options.useRelayVsr2x ? parsed.options.height * 2 : parsed.options.height;
  history?.startJob({
    id: jobId,
    ownerId,
    source: "video",
    model: parsed.options.model ?? "minimax-h3-video",
    backend: parsed.options.useRelayVsr2x ? "h3-ncnn-vulkan+RelayVSR2x" : "h3-ncnn-vulkan",
    prompt: parsed.options.prompt,
    width: startWidth,
    height: startHeight,
    steps: parsed.options.steps,
    seed: parsed.options.seed,
    batch: 1,
    refCount: videoRefBuffers.length,
    refFiles,
  });

  // Decoupled background execution: client refresh / network blip will NOT cancel a multi-minute video render.
  // Only explicit POST /api/jobs/:id/cancel aborts `jobAbort`.
  let onProgressSink: ((ev: VideoProgressEvent) => void) | null = null;
  const runPromise = (async () => {
    try {
      const res = await runner.generate({
        ...parsed.options,
        jobId,
        signal: jobAbort.signal,
        onProgress: (ev) => onProgressSink?.(ev),
      });
      const saved = saveVideo(res.mp4Data);
      // Persist worker-precomputed poster OR Rust-native FL2VA first-frame poster (0 ffmpeg on gateway!)
      if (res.thumbData && res.thumbData.byteLength > 0) {
        sharedThumbnailEngine.savePrecomputedThumb(
          cfg.staticDir,
          saved.filename,
          res.thumbData,
          res.thumbMime ?? "image/webp",
          "static"
        );
      } else if (parsed.options.firstFrameBuffer && parsed.options.firstFrameBuffer.byteLength > 0) {
        const poster = await generateImageThumbBuffer(parsed.options.firstFrameBuffer);
        if (poster) {
          sharedThumbnailEngine.savePrecomputedThumb(
            cfg.staticDir,
            saved.filename,
            poster.data,
            poster.mime,
            "static"
          );
        }
      }
      const videoTimings = {
        visionMs: 0,
        textEncoderMs: 0,
        vaeEncoderMs: 0,
        transformerMs: res.durationMs,
        vaeDecoderMs: 0,
        totalMs: res.durationMs,
      };
      const finalBackend =
        parsed.options.useRelayVsr2x && res.width > parsed.options.width && !/relayvsr|vsr2x/i.test(res.backend)
          ? `${res.backend}+RelayVSR2x`
          : res.backend;
      history?.completeJob(
        jobId,
        [saved.filename],
        videoTimings,
        res.workerId,
        [
          {
            file: saved.filename,
            seed: res.seed,
            timings: videoTimings,
            workerId: res.workerId,
            backend: finalBackend,
          },
        ],
        {
          width: res.width,
          height: res.height,
          backend: finalBackend,
        }
      );
      if (cfg.maxStorageMb > 0) {
        history?.enforceStorageQuota(cfg.maxStorageMb);
      }
      cfg.requestScope?.trialPermit?.commit();
      return { res, saved };
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      history?.failJob(jobId, msg);
      cfg.requestScope?.trialPermit?.refund();
      throw err;
    } finally {
      activeVideoJobs.delete(jobId);
    }
  })();

  if (!parsed.stream) {
    try {
      const { res, saved } = await runPromise;
      return jsonResponse({
        id: jobId,
        created: Math.floor(Date.now() / 1000),
        model: parsed.options.model ?? "minimax-h3-video",
        mode: parsed.options.mode,
        url: saved.url,
        filename: saved.filename,
        width: res.width,
        height: res.height,
        frames: res.frames,
        seed: res.seed,
        duration_ms: res.durationMs,
        backend: isAdmin ? res.backend : sanitizeBackendTag(res.backend),
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      return errorResponse(isAdmin ? msg : sanitizePublicError(msg), msg === "cancelled" ? 499 : 500);
    }
  }

  // SSE streaming mode for real-time step/VAE progress in Video Studio (detached from GPU job lifetime)
  const encoder = new TextEncoder();
  let streamClosed = false;
  let pingTimer: ReturnType<typeof setInterval> | null = null;
  const stream = new ReadableStream<Uint8Array>({
    async start(controller) {
      const send = (event: string, data: unknown) => {
        if (streamClosed) return;
        try {
          controller.enqueue(encoder.encode(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`));
        } catch {
          streamClosed = true;
        }
      };
      onProgressSink = (ev) => send("progress", ev);
      pingTimer = setInterval(() => {
        if (streamClosed) return;
        try {
          controller.enqueue(encoder.encode(`: keepalive\n\n`));
        } catch {
          streamClosed = true;
        }
      }, 15_000);

      send("job", { jobId });
      send("progress", {
        stage: "prepare",
        pct: 1,
        message: "已提交至 H3-Video GPU 节点（刷新页面不会中断后台生成）...",
      } as VideoProgressEvent);
      try {
        const { res, saved } = await runPromise;
        send("done", {
          jobId,
          url: saved.url,
          filename: saved.filename,
          width: res.width,
          height: res.height,
          frames: res.frames,
          seed: res.seed,
          duration_ms: res.durationMs,
          backend: isAdmin ? res.backend : sanitizeBackendTag(res.backend),
        });
      } catch (err) {
        const rawErr = err instanceof Error ? err.message : String(err);
        send("error", { message: isAdmin ? rawErr : sanitizePublicError(rawErr) });
      } finally {
        onProgressSink = null;
        if (pingTimer) clearInterval(pingTimer);
        if (!streamClosed) {
          streamClosed = true;
          try {
            controller.close();
          } catch {
            // ignore
          }
        }
      }
    },
    cancel() {
      // Browser refreshed / disconnected: detach SSE observer only, DO NOT cancel GPU render!
      streamClosed = true;
      onProgressSink = null;
      if (pingTimer) clearInterval(pingTimer);
    },
  });

  return new Response(stream, {
    headers: {
      "Content-Type": "text/event-stream; charset=utf-8",
      "Cache-Control": "no-cache",
      Connection: "keep-alive",
      "X-Accel-Buffering": "no",
      "Access-Control-Allow-Origin": cfg.corsOrigin,
    },
  });
}

export async function handleVideoConcat(req: Request, cfg: ServerConfig): Promise<Response> {
  let body: { clips?: unknown; videos?: unknown };
  try {
    body = (await req.json()) as { clips?: unknown; videos?: unknown };
  } catch {
    return errorResponse("Invalid JSON body", 400);
  }
  const rawClips = Array.isArray(body.clips) ? body.clips : Array.isArray(body.videos) ? body.videos : null;
  if (!rawClips || rawClips.length < 1) {
    return errorResponse("clips must be a non-empty array of /files/*.mp4 URLs", 400);
  }

  const clipPaths: string[] = [];
  for (const raw of rawClips) {
    if (typeof raw !== "string") return errorResponse("Invalid clip entry", 400);
    const tail = raw.includes("/files/")
      ? (raw.split("/files/").pop() ?? "")
      : raw.includes("/static/")
        ? (raw.split("/static/").pop() ?? "")
        : raw;
    const fname = path.basename(tail.split("?")[0]);
    if (!SAFE_STATIC_VIDEO_RE.test(fname) || fname.includes("..")) {
      return errorResponse(`Invalid video filename: ${fname}`, 400);
    }
    if (cfg.requestScope?.canAccessMedia && !cfg.requestScope.canAccessMedia("static", fname)) {
      return errorResponse(`Clip not found: ${fname}`, 404, "not_found_error");
    }
    const full = path.join(cfg.staticDir, fname);
    if (!fs.existsSync(full)) {
      return errorResponse(`Clip not found: ${fname}`, 404, "not_found_error");
    }
    clipPaths.push(full);
  }

  const tmpDir = path.join(os.tmpdir(), `h3concat-${crypto.randomUUID().slice(0, 8)}`);
  fs.mkdirSync(tmpDir, { recursive: true });
  const listPath = path.join(tmpDir, "list.txt");
  const outName = `movie_${Date.now()}_${crypto.randomBytes(4).toString("hex")}.mp4`;
  const outPath = path.join(cfg.staticDir, outName);

  try {
    const lines = clipPaths.map((p) => `file '${p.replace(/\\/g, "/").replace(/'/g, "'\\''")}'`);
    fs.writeFileSync(listPath, lines.join("\n"), "utf8");

    const allMp4 = clipPaths.every((p) => p.toLowerCase().endsWith(".mp4"));
    const allWebm = clipPaths.every((p) => p.toLowerCase().endsWith(".webm"));
    let finalName = outName;
    let finalPath = outPath;
    let lastRun = { code: 1, stderr: "", missingBinary: false };

    if (allMp4 || allWebm) {
      // Fast lossless stream-copy concat when all clips share the same container (near-zero CPU/RAM)
      if (allWebm) {
        finalName = outName.replace(/\.mp4$/, ".webm");
        finalPath = path.join(cfg.staticDir, finalName);
      }
      lastRun = await runVideoFfmpeg(
        ["-y", "-f", "concat", "-safe", "0", "-i", listPath, "-c", "copy", finalPath],
        45_000
      );
    }

    if (lastRun.code !== 0 && !lastRun.missingBinary) {
      finalName = outName;
      finalPath = outPath;
      lastRun = await runVideoFfmpeg(
        [
          "-y",
          "-f",
          "concat",
          "-safe",
          "0",
          "-i",
          listPath,
          "-c:v",
          "libx264",
          "-preset",
          "veryfast",
          "-crf",
          "18",
          "-pix_fmt",
          "yuv420p",
          "-c:a",
          "aac",
          "-b:a",
          "192k",
          "-movflags",
          "+faststart",
          finalPath,
        ],
        120_000
      );
    }

    if (lastRun.missingBinary) {
      return errorResponse("Server ffmpeg is not installed; video container concatenation requires ffmpeg.", 501);
    }
    if (lastRun.code !== 0 || !fs.existsSync(finalPath)) {
      return errorResponse(
        `Video concat failed (exit=${lastRun.code}): ${lastRun.stderr.slice(-300)}`,
        500
      );
    }
    cfg.requestScope?.registerMedia?.("static", finalName);
    return jsonResponse({
      url: `/files/${finalName}`,
      filename: finalName,
      clip_count: clipPaths.length,
    });
  } finally {
    try {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    } catch {
      // ignore
    }
  }
}

/**
 * Extract the last frame of a generated video clip (/files/*.webm or /files/*.mp4) as PNG
 * so Studio / API callers can chain 5-10s shots seamlessly into 30s+ continuous movies.
 */
export async function handleVideoLastFrame(req: Request, cfg: ServerConfig): Promise<Response> {
  let body: { url?: unknown; video_url?: unknown; filename?: unknown };
  try {
    body = (await req.json()) as { url?: unknown; video_url?: unknown; filename?: unknown };
  } catch {
    return errorResponse("Invalid JSON body", 400);
  }
  const raw =
    typeof body.url === "string"
      ? body.url
      : typeof body.video_url === "string"
        ? body.video_url
        : typeof body.filename === "string"
          ? body.filename
          : "";
  if (!raw.trim()) {
    return errorResponse("url or filename is required", 400);
  }
  const tail = raw.includes("/files/")
    ? (raw.split("/files/").pop() ?? "")
    : raw.includes("/static/")
      ? (raw.split("/static/").pop() ?? "")
      : raw;
  const fname = path.basename(tail.split("?")[0]);
  if (!SAFE_STATIC_VIDEO_RE.test(fname) || fname.includes("..")) {
    return errorResponse(`Invalid video filename: ${fname}`, 400);
  }
  if (cfg.requestScope?.canAccessMedia && !cfg.requestScope.canAccessMedia("static", fname)) {
    return errorResponse(`Video not found: ${fname}`, 404, "not_found_error");
  }
  const full = path.join(cfg.staticDir, fname);
  if (!fs.existsSync(full)) {
    return errorResponse(`Video not found: ${fname}`, 404, "not_found_error");
  }

  fs.mkdirSync(cfg.staticDir, { recursive: true });
  const outName = `frame_${Date.now()}_${crypto.randomBytes(4).toString("hex")}.png`;
  const outPath = path.join(cfg.staticDir, outName);

  const run = await runVideoFfmpeg(
    ["-y", "-sseof", "-0.12", "-i", full, "-update", "1", "-frames:v", "1", outPath],
    15_000
  );
  if (run.missingBinary) {
    return errorResponse("Server ffmpeg is not installed; client-side frame capture can be used instead.", 501);
  }
  if (run.code !== 0 || !fs.existsSync(outPath)) {
    return errorResponse(`Video last-frame extract failed (exit=${run.code}): ${run.stderr.slice(-300)}`, 500);
  }
  cfg.requestScope?.registerMedia?.("static", outName);
  return jsonResponse({
    url: `/files/${outName}`,
    filename: outName,
  });
}
