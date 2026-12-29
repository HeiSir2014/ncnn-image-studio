import crypto from "node:crypto";
import path from "node:path";
import { resolveModelPreset, type ModelPreset, type ServerConfig } from "../config";
import type { HistoryItemMeta, HistoryStore } from "../history";
import { sanitizeBackendTag } from "../history";
import { sanitizePublicError } from "../trial";
import type { RotatingLogger } from "../logger";
import { getKnownLoraMeta, isInternalLora, supportsRuntimeStyleLora } from "../lora_catalog";
import { autoFormatIdeogramPromptIfNeeded } from "../optimizer";
import { sharedThumbnailEngine } from "../thumb";
import type { GenerateOptions, GeneratedImage, NativeQwenEngine, StageTimings, UpscaleRunner, UpscaleScale } from "../types";
import { parseUpscaleCreativity, parseUpscaleScale } from "./upscale";
import {
  errorResponse,
  jsonResponse,
  parseOptionalFiniteNumber,
  parseSize,
  resolveImageInputToBuffer,
  resolveSafeLoraPath,
  saveGeneratedImage,
  validateOutputFormat,
  validateResponseFormat,
  validateSteps,
} from "../utils";

type EngineResolver = (preset: ModelPreset) => NativeQwenEngine;

let inFlightJobs = 0;
const activeStudioCancelers = new Map<string, () => void>();

const SAFE_LORA_FILENAME_RE = /^[a-zA-Z0-9._-]+\.safetensors$/;

export function resolveRequestLora(
  rawLoraPath: string | undefined,
  rawLoraScale: unknown,
  preset: Pick<ModelPreset, "id" | "family" | "defaultLoraPath" | "defaultLoraScale">,
  cfg: Pick<ServerConfig, "role" | "loraDir">,
  availableLoras?: string[]
): { loraPath?: string; loraScale?: number } {
  const trimmed = typeof rawLoraPath === "string" ? rawLoraPath.trim() : "";
  const lower = trimmed.toLowerCase();
  const explicit = trimmed && lower !== "none" && lower !== "off" && lower !== "null" ? trimmed : "";
  const parsedScale = parseOptionalFiniteNumber(rawLoraScale, "lora_scale");
  if (parsedScale !== undefined && (parsedScale <= 0 || parsedScale > 2.0)) {
    throw new Error("lora_scale must be within (0, 2.0]");
  }

  if (!explicit) {
    return {
      loraPath: preset.defaultLoraPath,
      loraScale: parsedScale ?? preset.defaultLoraScale,
    };
  }

  if (!SAFE_LORA_FILENAME_RE.test(explicit) || explicit.includes("..")) {
    throw new Error("lora_path must be a .safetensors filename inside models/loras/ (no directory separators)");
  }

  const isSameAsPresetDefault =
    Boolean(preset.defaultLoraPath) && path.basename(preset.defaultLoraPath!) === explicit;
  if (!isSameAsPresetDefault && !supportsRuntimeStyleLora(preset)) {
    throw new Error(
      `Model '${preset.id}' does not support runtime style LoRAs` +
        (preset.id.includes("4step")
          ? " (4-step reserves its single LoRA slot for the 4-step accelerator). Switch model to 'qwen-image-2.1-turbo' to use style/task LoRAs."
          : " (only Qwen-Image-2.1 Turbo/Base supports runtime LoRAs).")
    );
  }

  let resolvedPath: string | undefined;
  if (cfg.role === "gateway") {
    if (Array.isArray(availableLoras) && !availableLoras.includes(explicit)) {
      const publicLoras = availableLoras.filter((f) => !isInternalLora(f));
      throw new Error(
        `LoRA '${explicit}' is not installed on online workers. Available: ${
          publicLoras.length > 0 ? publicLoras.join(", ") : "(none)"
        }`
      );
    }
    resolvedPath = explicit;
  } else {
    resolvedPath = resolveSafeLoraPath(explicit, cfg.loraDir);
  }

  const knownMeta = getKnownLoraMeta(explicit);
  return {
    loraPath: resolvedPath,
    loraScale: parsedScale ?? knownMeta?.recommended_scale ?? preset.defaultLoraScale ?? 1.0,
  };
}

function resolveBaseSeed(seedVal?: number): number {
  if (typeof seedVal === "number" && Number.isFinite(seedVal) && seedVal > 0) {
    return Math.trunc(seedVal);
  }
  // 31-bit positive integer: exact match for C++ mt19937 (uint32) and lossless in JS Number / SQLite / HTML inputs.
  return crypto.randomInt(1, 0x7fffffff);
}

function extractWorkerIdFromBackend(backend?: string): string | undefined {
  if (!backend) return undefined;
  const splitIdx = backend.indexOf("split(");
  if (splitIdx >= 0) {
    const colon = backend.indexOf(":", splitIdx);
    if (colon >= 0) {
      return backend.slice(colon + 1).replace("->", "+").trim() || undefined;
    }
  }
  const atIdx = backend.indexOf("@");
  if (atIdx >= 0 && atIdx < backend.length - 1) {
    return backend.slice(atIdx + 1).trim() || undefined;
  }
  return undefined;
}

interface SingleItemRunResult {
  image: GeneratedImage;
  seed: number;
  timings: StageTimings;
  backend: string;
}

async function generateBatchPerItem(params: {
  engine: NativeQwenEngine;
  cfg: ServerConfig;
  baseOptions: Omit<GenerateOptions, "batch" | "seed" | "jobId" | "signal">;
  n: number;
  baseSeed: number;
  jobId: string;
  signal: AbortSignal;
}): Promise<{ items: SingleItemRunResult[]; accTimings: StageTimings; backend: string }> {
  const { engine, cfg, baseOptions, n, baseSeed, jobId, signal } = params;
  const runOne = async (i: number): Promise<SingleItemRunResult> => {
    const itemSeed = baseSeed + i;
    const res = await engine.generate({
      ...baseOptions,
      batch: 1,
      seed: itemSeed,
      jobId: n > 1 ? `${jobId}:${i}` : jobId,
      signal,
    });
    const img = res.images[0];
    if (!img) {
      throw new Error(`Engine returned no image for item ${i}`);
    }
    const resolvedSeed =
      typeof img.seed === "number" && Number.isSafeInteger(img.seed) && img.seed > 0 ? img.seed : itemSeed;
    return {
      image: { ...img, seed: resolvedSeed },
      seed: resolvedSeed,
      timings: res.timings,
      backend: res.backend,
    };
  };

  let items: SingleItemRunResult[];
  if (cfg.role === "gateway" && n > 1) {
    items = await Promise.all(Array.from({ length: n }, (_, i) => runOne(i)));
  } else {
    items = [];
    for (let i = 0; i < n; i++) {
      if (signal.aborted) throw new Error("cancelled");
      items.push(await runOne(i));
    }
  }

  const accTimings: StageTimings = {
    visionMs: 0,
    textEncoderMs: 0,
    vaeEncoderMs: 0,
    transformerMs: 0,
    vaeDecoderMs: 0,
    totalMs: 0,
  };
  for (const it of items) {
    accTimings.visionMs += it.timings.visionMs;
    accTimings.textEncoderMs += it.timings.textEncoderMs;
    accTimings.vaeEncoderMs += it.timings.vaeEncoderMs;
    accTimings.transformerMs += it.timings.transformerMs;
    accTimings.vaeDecoderMs += it.timings.vaeDecoderMs;
    accTimings.totalMs += it.timings.totalMs;
  }

  return {
    items,
    accTimings,
    backend: items[items.length - 1]?.backend ?? cfg.backend,
  };
}

export function cancelActiveJob(jobId: string): boolean {
  const fn = activeStudioCancelers.get(jobId);
  if (!fn) return false;
  fn();
  return true;
}

interface StreamJobParams {
  engine: NativeQwenEngine;
  cfg: ServerConfig;
  history: HistoryStore;
  logger?: RotatingLogger;
  signal: AbortSignal;
  releaseSlot: () => void;
  jobId: string;
  isStudioClient?: boolean;
  eventPrefix: "image_generation" | "image_edit";
  baseOptions: Omit<GenerateOptions, "batch" | "seed">;
  baseSeed?: number;
  n: number;
  responseFormat: "b64_json" | "url";
  outputFormat: "png" | "jpeg" | "webp";
  width: number;
  height: number;
  prompt: string;
  srScale?: UpscaleScale;
  srCreativity?: number;
  runUpscale?: UpscaleRunner | null;
}

function validateTrialImageRequest(
  cfg: ServerConfig,
  preset: ModelPreset,
  opts: {
    width: number;
    height: number;
    steps: number | undefined;
    batch: number;
    refCount: number;
    srScale?: UpscaleScale;
  }
): string | null {
  if (cfg.requestScope?.role !== "trial") return null;
  if (cfg.trialAllowedModels.length > 0) {
    const allowed = cfg.trialAllowedModels.some(
      (m) => m.trim().toLowerCase() === preset.id.trim().toLowerCase()
    );
    if (!allowed) {
      return `Model '${preset.id}' is not enabled for public trial. Allowed models: ${cfg.trialAllowedModels.join(", ")}`;
    }
  }
  if (opts.batch > 1) {
    return "Public trial supports batch size n=1 only.";
  }
  if (opts.width * opts.height > cfg.trialMaxImagePixels) {
    return `Requested resolution ${opts.width}x${opts.height} exceeds public trial limit (${cfg.trialMaxImagePixels} pixels, up to 1K).`;
  }
  if (opts.steps !== undefined && opts.steps > preset.defaultSteps) {
    return `Requested steps=${opts.steps} exceeds public trial limit for '${preset.id}' (max ${preset.defaultSteps}).`;
  }
  if (opts.refCount > cfg.trialMaxRefImages) {
    return `Public trial supports up to ${cfg.trialMaxRefImages} reference images per request.`;
  }
  if (opts.srScale && opts.srScale > 2) {
    return "Public trial supports super-resolution up to 2x (sr_scale <= 2).";
  }
  return null;
}

function exposeBackend(cfg: ServerConfig, rawBackend: string): string {
  const isAdmin = cfg.requestScope ? cfg.requestScope.isAdmin : true;
  return isAdmin ? rawBackend : sanitizeBackendTag(rawBackend);
}

function exposeError(cfg: ServerConfig, rawMessage: string): string {
  const isAdmin = cfg.requestScope ? cfg.requestScope.isAdmin : true;
  return isAdmin ? rawMessage : sanitizePublicError(rawMessage);
}

function createStreamingImageResponse(params: StreamJobParams): Response {
  const {
    engine,
    cfg,
    history,
    logger,
    signal,
    releaseSlot,
    jobId,
    eventPrefix,
    baseOptions,
    baseSeed,
    n,
    responseFormat,
    outputFormat,
    width,
    height,
    prompt,
    srScale,
    srCreativity,
    runUpscale,
  } = params;

  const encoder = new TextEncoder();
  const formatEvent = (event: string, data: unknown) =>
    encoder.encode(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
  const keepaliveChunk = encoder.encode(`: keepalive\n\n`);

  const streamAbort = new AbortController();
  let cancelled = signal.aborted && !params.isStudioClient;
  let clientDisconnected = signal.aborted;
  if (cancelled) streamAbort.abort();
  let slotReleased = false;
  const releaseOnce = () => {
    if (!slotReleased) {
      slotReleased = true;
      releaseSlot();
    }
  };
  const triggerExplicitCancel = () => {
    if (cancelled) return;
    cancelled = true;
    streamAbort.abort();
    engine.cancelCurrent?.();
  };
  const onClientDisconnect = () => {
    clientDisconnected = true;
    // For API clients (curl/SDK), socket abort immediately cancels GPU work.
    // For Studio WebUI (e.g. mobile screen lock / 4G hiccup), let the in-flight image finish
    // so cold-start work isn't wasted; explicit Stop button calls POST /api/jobs/:jobId/cancel.
    if (!params.isStudioClient) {
      triggerExplicitCancel();
    }
  };
  activeStudioCancelers.set(jobId, triggerExplicitCancel);
  signal.addEventListener("abort", onClientDisconnect, { once: true });

  const stream = new ReadableStream<Uint8Array>({
    cancel() {
      onClientDisconnect();
    },
    async start(controller) {
      const safeEnqueue = (chunk: Uint8Array): boolean => {
        if (cancelled || clientDisconnected) return false;
        try {
          controller.enqueue(chunk);
          return true;
        } catch {
          onClientDisconnect();
          return false;
        }
      };
      const safeClose = () => {
        try {
          controller.close();
        } catch {
          // already closed
        }
      };
      // Flush headers & X-History-Id immediately so reverse proxies and browsers receive jobId
      // without waiting for the first inference progress tick or keepalive interval.
      safeEnqueue(
        formatEvent("image_generation.started", {
          type: "image_generation.started",
          history_id: jobId,
          stage: "queued",
          message: "任务已入队，正在调度集群节点…",
        })
      );
      const keepaliveTimer = setInterval(() => {
        safeEnqueue(keepaliveChunk);
      }, 10_000);

      const savedFileNames: string[] = [];
      const accTimings: StageTimings = {
        visionMs: 0,
        textEncoderMs: 0,
        vaeEncoderMs: 0,
        transformerMs: 0,
        vaeDecoderMs: 0,
        totalMs: 0,
      };
      const jobStart = performance.now();
      let backendName: string = cfg.backend;
      let finalWidth = width;
      let finalHeight = height;
      const savedItems: HistoryItemMeta[] = [];
      const resolvedBaseSeed = resolveBaseSeed(baseSeed);

      const runOneItem = async (i: number): Promise<void> => {
        if (cancelled) return;
        const itemSeed = resolvedBaseSeed + i;
        const result = await engine.generate({
          ...baseOptions,
          batch: 1,
          seed: itemSeed,
          jobId: n > 1 ? `${jobId}:${i}` : jobId,
          signal: streamAbort.signal,
        });
        let itemBackend = result.backend;
        let itemTimings = { ...result.timings };
        let img = result.images[0];
        let outW = width;
        let outH = height;

        if (srScale && runUpscale && !cancelled) {
          safeEnqueue(
            formatEvent(`${eventPrefix}.progress`, {
              type: `${eventPrefix}.progress`,
              index: i,
              stage: "upscale",
              message: `Kandinsky-SR ×${srScale} 细节超分精修中…`,
            })
          );
          const srRes = await runUpscale({
            imageBuffer: img.data,
            scale: srScale,
            creativity: srCreativity ?? 4,
            outputFormat,
            jobId: `${jobId}:sr:${i}`,
            signal: streamAbort.signal,
            onProgress: (ev) => {
              safeEnqueue(
                formatEvent(`${eventPrefix}.progress`, {
                  type: `${eventPrefix}.progress`,
                  index: i,
                  stage: "upscale",
                  pct: ev.pct,
                  message: `Kandinsky-SR ×${srScale} · ${ev.message}`,
                })
              );
            },
          });
          img = {
            ...img,
            data: srRes.data,
            width: srRes.width || outW * srScale,
            height: srRes.height || outH * srScale,
            thumbData: srRes.thumbData,
            thumbMime: srRes.thumbMime,
          };
          outW = img.width;
          outH = img.height;
          finalWidth = outW;
          finalHeight = outH;
          itemTimings = {
            ...itemTimings,
            totalMs: itemTimings.totalMs + srRes.timings.totalMs,
          };
          itemBackend = `${itemBackend}+ksr_x${srScale}`;
        }

        backendName = itemBackend;

        accTimings.visionMs += itemTimings.visionMs;
        accTimings.textEncoderMs += itemTimings.textEncoderMs;
        accTimings.vaeEncoderMs += itemTimings.vaeEncoderMs;
        accTimings.transformerMs += itemTimings.transformerMs;
        accTimings.vaeDecoderMs += itemTimings.vaeDecoderMs;
        accTimings.totalMs += itemTimings.totalMs;

        const effectiveSeed =
          typeof img.seed === "number" && Number.isSafeInteger(img.seed) && img.seed > 0 ? img.seed : itemSeed;
        const cleanLora =
          baseOptions.loraPath && !isInternalLora(path.basename(baseOptions.loraPath))
            ? path.basename(baseOptions.loraPath)
            : undefined;
        const url = saveGeneratedImage(cfg.staticDir, cfg.publicBaseUrl, img.data, outputFormat, {
          prompt,
          negativePrompt: baseOptions.negativePrompt,
          model: baseOptions.modelId,
          width: outW,
          height: outH,
          steps: baseOptions.steps,
          seed: effectiveSeed,
          cfg: baseOptions.guidanceScale,
          loraPath: cleanLora,
          loraScale: cleanLora ? baseOptions.loraScale : undefined,
          srScale,
          srCreativity: srScale ? srCreativity : undefined,
          backend: exposeBackend(cfg, itemBackend),
        });
        const fileName = url.slice(url.lastIndexOf("/") + 1);
        cfg.requestScope?.registerMedia?.("static", fileName);
        if (img.thumbData && img.thumbData.byteLength > 0) {
          sharedThumbnailEngine.savePrecomputedThumb(
            cfg.staticDir,
            fileName,
            img.thumbData,
            img.thumbMime ?? "image/webp",
            "static"
          );
        }
        savedFileNames.push(fileName);
        savedItems.push({
          file: fileName,
          seed: effectiveSeed,
          timings: itemTimings,
          workerId: extractWorkerIdFromBackend(itemBackend),
          backend: itemBackend,
        });
        history.updateJobProgress(jobId, savedFileNames, accTimings, savedItems);
        if (cfg.maxStorageMb > 0) {
          history.enforceStorageQuota(cfg.maxStorageMb);
        }

        const payload: Record<string, unknown> = {
          type: `${eventPrefix}.completed`,
          index: i,
          total: n,
          created_at: Math.floor(Date.now() / 1000),
          seed: effectiveSeed,
          elapsed_ms: Math.round(itemTimings.totalMs),
          size: `${outW}x${outH}`,
          output_format: outputFormat,
          revised_prompt: prompt,
          history_id: jobId,
          usage: {
            timings_ms: itemTimings,
            backend: exposeBackend(cfg, itemBackend),
          },
        };
        if (responseFormat === "url") {
          payload.url = url;
        } else {
          payload.b64_json = img.data.toString("base64");
        }

        logger?.info("http", `stream image ${savedFileNames.length}/${n} ready`, {
          jobId,
          itemIndex: i,
          seed: effectiveSeed,
          backend: itemBackend,
          size: `${outW}x${outH}`,
          totalMs: Math.round(itemTimings.totalMs),
          transformerMs: Math.round(itemTimings.transformerMs),
        });

        safeEnqueue(formatEvent(`${eventPrefix}.completed`, payload));
      };

      try {
        if (cfg.role === "gateway" && n > 1) {
          // Heterogeneous ETA Fan-Out: dispatch all n items so WorkerHub's ETA scheduler
          // keeps small batches on fast GPUs and automatically spills excess items to secondary GPUs in parallel.
          const tasks: Promise<void>[] = [];
          for (let i = 0; i < n; i++) {
            if (cancelled) break;
            tasks.push(runOneItem(i));
          }
          const settled = await Promise.allSettled(tasks);
          const firstErr = settled.find((r): r is PromiseRejectedResult => r.status === "rejected");
          if (firstErr && !cancelled && savedFileNames.length === 0) {
            throw firstErr.reason;
          }
        } else {
          for (let i = 0; i < n; i++) {
            if (cancelled) break;
            await runOneItem(i);
            if (clientDisconnected && !params.isStudioClient) break;
          }
        }

        if (cancelled) {
          const workerIdFromBackend = extractWorkerIdFromBackend(backendName);
          if (savedFileNames.length > 0) {
            history.completeJob(jobId, savedFileNames, accTimings, workerIdFromBackend, savedItems);
            cfg.requestScope?.trialPermit?.commit();
          } else {
            history.failJob(jobId, "Cancelled by client");
            cfg.requestScope?.trialPermit?.refund();
          }
          logger?.info("http", "stream job cancelled by client", {
            jobId,
            completed: savedFileNames.length,
            requested: n,
          });
        } else {
          const workerIdFromBackend = extractWorkerIdFromBackend(backendName);
          history.completeJob(
            jobId,
            savedFileNames,
            accTimings,
            workerIdFromBackend,
            savedItems,
            srScale ? { width: finalWidth, height: finalHeight, backend: backendName } : undefined
          );
          cfg.requestScope?.trialPermit?.commit();
          const totalWallMs = Math.round(performance.now() - jobStart);
          safeEnqueue(
            formatEvent("done", {
              type: "done",
              history_id: jobId,
              count: savedFileNames.length,
              total_wall_ms: totalWallMs,
              usage: {
                timings_ms: accTimings,
                backend: exposeBackend(cfg, backendName),
              },
            })
          );
          logger?.info("http", "stream job completed", {
            jobId,
            count: savedFileNames.length,
            totalWallMs,
            totalMs: Math.round(accTimings.totalMs),
          });
        }
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        if (cancelled || msg.toLowerCase().includes("cancel")) {
          const workerIdFromBackend = extractWorkerIdFromBackend(backendName);
          if (savedFileNames.length > 0) {
            history.completeJob(jobId, savedFileNames, accTimings, workerIdFromBackend, savedItems);
            cfg.requestScope?.trialPermit?.commit();
          } else {
            history.failJob(jobId, "Cancelled by client");
            cfg.requestScope?.trialPermit?.refund();
          }
          logger?.info("http", "stream job aborted mid-inference", {
            jobId,
            completed: savedFileNames.length,
            requested: n,
          });
        } else {
          history.failJob(jobId, msg);
          cfg.requestScope?.trialPermit?.refund();
          logger?.error("http", "stream job failed", { jobId, error: msg });
          safeEnqueue(
            formatEvent("error", {
              type: "error",
              history_id: jobId,
              error: { message: exposeError(cfg, msg), type: "internal_error" },
            })
          );
        }
      } finally {
        clearInterval(keepaliveTimer);
        activeStudioCancelers.delete(jobId);
        signal.removeEventListener("abort", onClientDisconnect);
        releaseOnce();
        safeClose();
      }
    },
  });

  return new Response(stream, {
    status: 200,
    headers: {
      "Content-Type": "text/event-stream; charset=utf-8",
      "Cache-Control": "no-cache, no-transform",
      Connection: "keep-alive",
      "X-Accel-Buffering": "no",
      "X-History-Id": jobId,
      "Access-Control-Allow-Origin": cfg.corsOrigin,
    },
  });
}

interface OpenAIGenerateBody {
  model?: string;
  prompt?: string;
  negative_prompt?: string;
  n?: number;
  size?: string;
  aspect_ratio?: string;
  resolution?: string;
  response_format?: "b64_json" | "url";
  output_format?: "png" | "jpeg" | "webp";
  seed?: number;
  steps?: number;
  guidance_scale?: number;
  lora_path?: string;
  lora_scale?: number;
  /** Optional ControlNet condition image (clay render / depth / canny / pose) as data URL or base64 */
  control_image?: string;
  control_scale?: number;
  /** OpenAI gpt-image-1 compatible background mode ("transparent" uses native RGBA PNG/WebP) */
  background?: "transparent" | "opaque" | "auto";
  stream?: boolean;
  /** Optional 1..10 reference images (data URL, base64, or http(s) URL) for multi-image editing */
  images?: string[];
  /** Optional single reference image alias */
  image?: string;
  /** Optional Studio Asset IDs from GET /api/studio-assets; auto-injects each asset's imageUrl and expands @Name mentions */
  asset_ids?: string[];
  /** Optional Kandinsky-SR post-refinement scale (1 = native detail refine, 2 = 2x upscale) */
  sr_scale?: number;
  /** Optional Kandinsky-SR creativity (0..8, default 4) */
  sr_creativity?: number;
  /** Optional lineage parent generation id */
  parent_id?: string;
}

export async function handleOpenAIGenerations(
  req: Request,
  getEngine: EngineResolver,
  cfg: ServerConfig,
  history: HistoryStore,
  logger?: RotatingLogger,
  availableLoras?: string[],
  runUpscale?: UpscaleRunner | null
): Promise<Response> {
  let body: OpenAIGenerateBody;
  try {
    body = (await req.json()) as OpenAIGenerateBody;
  } catch {
    return errorResponse("Invalid JSON request body", 400);
  }

  if (!body.prompt || typeof body.prompt !== "string" || !body.prompt.trim()) {
    return errorResponse("Missing required field: prompt", 400);
  }

  const preset = resolveModelPreset(cfg, body.model);
  const engine = getEngine(preset);

  if (inFlightJobs >= cfg.maxQueueDepth || engine.status().queuedJobs >= cfg.maxQueueDepth) {
    return errorResponse("Server busy: GPU inference queue is full, please retry shortly", 429, "rate_limit_error");
  }

  const rawRefInputs: string[] = [];
  let promptWithAssets = body.prompt;
  if (Array.isArray(body.asset_ids) && body.asset_ids.length > 0) {
    const tagFor = (oneBasedIndex: number): string => {
      if (preset.family === "flux3") return `<ref_image_${oneBasedIndex - 1}>`;
      if (preset.family === "h3image") return `<Picture ${oneBasedIndex}>`;
      if (preset.family === "ideogram") return `image ${oneBasedIndex}`;
      return `<image${oneBasedIndex}>`;
    };
    for (const rawId of body.asset_ids) {
      const id = typeof rawId === "string" ? rawId.trim() : "";
      if (!id) continue;
      const assetOwner = cfg.requestScope && !cfg.requestScope.isAdmin ? cfg.requestScope.ownerId : undefined;
      const asset = history.getStudioAsset(id, assetOwner);
      if (!asset) {
        return errorResponse(`Studio asset not found: '${id}'`, 400, "invalid_request_error");
      }
      rawRefInputs.push(asset.imageUrl);
      const tag = tagFor(rawRefInputs.length);
      const mention = `@${asset.name}`;
      const replacement = asset.promptSnippet ? `${tag}（${asset.promptSnippet}）` : tag;
      if (promptWithAssets.includes(mention)) {
        promptWithAssets = promptWithAssets.split(mention).join(replacement);
      } else if (!promptWithAssets.includes(tag)) {
        promptWithAssets = `${replacement}，${promptWithAssets}`;
      }
    }
  }
  if (Array.isArray(body.images)) {
    for (const item of body.images) {
      if (typeof item === "string" && item.trim()) rawRefInputs.push(item);
    }
  }
  if (typeof body.image === "string" && body.image.trim()) {
    rawRefInputs.push(body.image);
  }
  if (rawRefInputs.length > 10) {
    return errorResponse("Maximum 10 reference images supported", 400);
  }

  inFlightJobs++;
  let slotHandedToStream = false;
  const releaseSlot = () => {
    inFlightJobs = Math.max(0, inFlightJobs - 1);
  };

  try {
    const refBuffers: Buffer[] = [];
    let controlBuffer: Buffer | undefined;
    try {
      for (const item of rawRefInputs) {
        refBuffers.push(
          await resolveImageInputToBuffer(item, {
            allowLocalFiles: cfg.allowLocalRefFiles,
            localRefRoot: cfg.localRefRoot,
            allowRemoteUrls: cfg.allowRemoteRefUrls,
            staticDir: cfg.staticDir,
            dataDir: cfg.dataDir,
            publicBaseUrl: cfg.publicBaseUrl,
            canAccessStaticFile: cfg.requestScope?.canAccessMedia,
          })
        );
      }
      if (typeof body.control_image === "string" && body.control_image.trim()) {
        controlBuffer = await resolveImageInputToBuffer(body.control_image, {
          allowLocalFiles: cfg.allowLocalRefFiles,
          localRefRoot: cfg.localRefRoot,
          allowRemoteUrls: cfg.allowRemoteRefUrls,
          staticDir: cfg.staticDir,
          dataDir: cfg.dataDir,
          publicBaseUrl: cfg.publicBaseUrl,
          canAccessStaticFile: cfg.requestScope?.canAccessMedia,
        });
      }
    } catch (e) {
      return errorResponse(e instanceof Error ? e.message : String(e), 400);
    }

    const isEdit = refBuffers.length > 0;
    if (isEdit && preset.family === "zimage") {
      return errorResponse(
        `Model '${preset.id}' is text-to-image only and does not support reference image editing; please select a qwen-image-2.1 model.`,
        400
      );
    }
    let width: number;
    let height: number;
    let steps: number | undefined;
    let loraPath: string | undefined;
    let loraScale: number | undefined;
    let controlScale: number | undefined;
    let n: number;
    let responseFormat: "b64_json" | "url";
    let outputFormat: "png" | "jpeg" | "webp";
    let seedVal: number | undefined;
    let guidanceVal: number | undefined;
    try {
      ({ width, height } = parseSize(body.size, isEdit, body.aspect_ratio, body.resolution));
      steps = validateSteps(body.steps ?? preset.defaultSteps, preset.isTurboModel, preset.family, preset.defaultSteps);
      ({ loraPath, loraScale } = resolveRequestLora(
        body.lora_path,
        body.lora_scale,
        preset,
        cfg,
        availableLoras
      ));
      controlScale = controlBuffer
        ? Math.max(0, Math.min(2.0, parseOptionalFiniteNumber(body.control_scale, "control_scale") ?? 1.0))
        : undefined;
      const rawN = parseOptionalFiniteNumber(body.n, "n") ?? 1;
      n = Math.max(1, Math.min(8, Math.trunc(rawN)));
      responseFormat = validateResponseFormat(body.response_format);
      outputFormat = validateOutputFormat(body.output_format);
      if (body.background === "transparent" && outputFormat === "jpeg") {
        throw new Error("background='transparent' requires output_format 'png' or 'webp'");
      }
      seedVal = parseOptionalFiniteNumber(body.seed, "seed");
      guidanceVal = parseOptionalFiniteNumber(body.guidance_scale, "guidance_scale");
    } catch (e) {
      return errorResponse(e instanceof Error ? e.message : String(e), 400);
    }

    let effectivePrompt =
      body.background === "transparent"
        ? /transparent|透明/i.test(promptWithAssets)
          ? `${promptWithAssets.trim()}, no backdrop, no floor reflection, no checkerboard pattern`
          : `${promptWithAssets.trim()}, on a transparent background, no backdrop, no floor reflection, no checkerboard pattern`
        : promptWithAssets;
    if (preset.family === "ideogram") {
      const formatted = await autoFormatIdeogramPromptIfNeeded({
        prompt: effectivePrompt,
        modelId: preset.id,
        modelLabel: preset.label,
        refBuffers: isEdit ? refBuffers : undefined,
        width,
        height,
        onUsage: (usage, refCount, errorMessage) => {
          history.recordOptimizerUsage({
            ...usage,
            refCount,
            status: errorMessage ? "error" : "done",
            errorMessage,
          });
        },
        onWarn: (msg) => logger?.warn("http", msg, { model: preset.id }),
      });
      if (formatted.autoFormatted) {
        effectivePrompt = formatted.prompt;
        logger?.info("http", "auto-formatted Ideogram 4.6 native JSON caption", {
          model: preset.id,
          isEdit,
          refs: refBuffers.length,
          durationMs: formatted.durationMs,
        });
      }
    }
    const effectiveNegPrompt = preset.family === "ideogram" ? undefined : body.negative_prompt;

    const ownerId = cfg.requestScope?.ownerId ?? "admin";
    const source = req.headers.get("x-client-source") === "studio" ? "studio" : isEdit ? "openai_edit" : "openai_gen";
    let srScale: UpscaleScale | undefined;
    let srCreativity: number | undefined;
    if (body.sr_scale !== undefined && body.sr_scale !== null && Number(body.sr_scale) !== 0) {
      try {
        srScale = parseUpscaleScale(body.sr_scale, 2);
        srCreativity = parseUpscaleCreativity(body.sr_creativity, 4);
      } catch (e) {
        return errorResponse(e instanceof Error ? e.message : String(e), 400);
      }
      if (!runUpscale) {
        return errorResponse("Kandinsky-SR upscale requested (sr_scale), but no SR worker is online", 503, "service_unavailable");
      }
    }
    const trialErr = validateTrialImageRequest(cfg, preset, {
      width,
      height,
      steps,
      batch: n,
      refCount: refBuffers.length,
      srScale,
    });
    if (trialErr) {
      return errorResponse(trialErr, 403, "trial_policy_error");
    }
    const refFiles = isEdit ? history.saveRefBuffers(refBuffers, ownerId) : [];
    let localControlImagePath: string | undefined;
    if (controlBuffer) {
      const savedCtrl = history.saveRefBuffers([controlBuffer], ownerId);
      if (savedCtrl[0]) {
        refFiles.push(savedCtrl[0]);
        if (cfg.role !== "gateway") {
          localControlImagePath = `${cfg.staticDir}/refs/${savedCtrl[0]}`;
        }
      }
    }
    const resolvedSeed = resolveBaseSeed(seedVal);
    let inferredParentId = typeof body.parent_id === "string" && body.parent_id.trim() ? body.parent_id.trim() : undefined;
    if (!inferredParentId && rawRefInputs.length > 0) {
      for (const refInput of rawRefInputs) {
        const m = refInput.match(/\/files\/([^/?#]+)$/);
        if (m) {
          const found = history.findByOutputFile(m[1]);
          if (found && (cfg.requestScope?.isAdmin !== false || found.ownerId === ownerId)) {
            inferredParentId = found.id;
            break;
          }
        }
      }
    }
    const jobId = history.startJob({
      ownerId,
      parentId: inferredParentId,
      source,
      model: preset.id,
      backend: cfg.backend,
      prompt: preset.family === "ideogram" ? effectivePrompt : body.prompt,
      negativePrompt: effectiveNegPrompt,
      width,
      height,
      steps,
      seed: resolvedSeed,
      batch: n,
      loraPath: loraPath && !isInternalLora(path.basename(loraPath)) ? path.basename(loraPath) : undefined,
      loraScale: loraPath && !isInternalLora(path.basename(loraPath)) ? loraScale : undefined,
      refCount: refBuffers.length,
      refFiles,
    });

    if (body.stream) {
      logger?.info("http", "start stream generation", {
        jobId,
        model: preset.id,
        size: `${width}x${height}`,
        steps,
        n,
        refs: refBuffers.length,
        cfg: guidanceVal ?? 1.0,
      });
      slotHandedToStream = true;
      return createStreamingImageResponse({
        engine,
        cfg,
        history,
        logger,
        signal: req.signal,
        releaseSlot,
        jobId,
        isStudioClient: req.headers.get("x-client-source") === "studio",
        eventPrefix: isEdit ? "image_edit" : "image_generation",
        baseOptions: {
          prompt: effectivePrompt,
          negativePrompt: effectiveNegPrompt,
          guidanceScale: guidanceVal,
          width,
          height,
          steps,
          outputFormat,
          loraPath,
          loraScale,
          controlImagePath: localControlImagePath,
          controlImageBuffer: controlBuffer,
          controlScale,
          refImageBuffers: isEdit ? refBuffers : undefined,
          source,
          modelId: preset.id,
        },
        baseSeed: resolvedSeed,
        n,
        responseFormat,
        outputFormat,
        width,
        height,
        prompt: preset.family === "ideogram" ? effectivePrompt : body.prompt,
        srScale,
        srCreativity,
        runUpscale,
      });
    }

    logger?.info("http", isEdit ? "start edit" : "start generation", {
      jobId,
      model: preset.id,
      size: `${width}x${height}`,
      steps,
      n,
      refs: refBuffers.length,
      cfg: guidanceVal ?? 1.0,
    });
    const reqStart = performance.now();
    const onReqAbort = () => engine.cancelCurrent?.();
    req.signal.addEventListener("abort", onReqAbort, { once: true });
    let batchRun;
    try {
      batchRun = await generateBatchPerItem({
        engine,
        cfg,
        baseOptions: {
          prompt: effectivePrompt,
          negativePrompt: effectiveNegPrompt,
          guidanceScale: guidanceVal,
          width,
          height,
          steps,
          outputFormat,
          loraPath,
          loraScale,
          controlImagePath: localControlImagePath,
          controlImageBuffer: controlBuffer,
          controlScale,
          refImageBuffers: isEdit ? refBuffers : undefined,
          source,
          modelId: preset.id,
        },
        n,
        baseSeed: resolvedSeed,
        jobId,
        signal: req.signal,
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      history.failJob(jobId, msg);
      logger?.error("http", isEdit ? "edit failed" : "generation failed", { jobId, error: msg });
      throw err;
    } finally {
      req.signal.removeEventListener("abort", onReqAbort);
    }

    let finalWidth = width;
    let finalHeight = height;
    if (srScale && runUpscale) {
      for (const it of batchRun.items) {
        const srRes = await runUpscale({
          imageBuffer: it.image.data,
          scale: srScale,
          creativity: srCreativity ?? 4,
          outputFormat,
          jobId: `${jobId}:sr`,
          signal: req.signal,
        });
        it.image = {
          ...it.image,
          data: srRes.data,
          width: srRes.width || width * srScale,
          height: srRes.height || height * srScale,
          thumbData: srRes.thumbData,
          thumbMime: srRes.thumbMime,
        };
        finalWidth = it.image.width;
        finalHeight = it.image.height;
        it.timings = { ...it.timings, totalMs: it.timings.totalMs + srRes.timings.totalMs };
        batchRun.accTimings.totalMs += srRes.timings.totalMs;
        it.backend = `${it.backend}+ksr_x${srScale}`;
      }
      batchRun.backend = `${batchRun.backend}+ksr_x${srScale}`;
    }

    const cleanGenLora = loraPath && !isInternalLora(path.basename(loraPath)) ? path.basename(loraPath) : undefined;
    const savedUrls = batchRun.items.map((it) =>
      saveGeneratedImage(cfg.staticDir, cfg.publicBaseUrl, it.image.data, outputFormat, {
        prompt: preset.family === "ideogram" ? effectivePrompt : body.prompt!,
        negativePrompt: effectiveNegPrompt,
        model: preset.id,
        width: finalWidth,
        height: finalHeight,
        steps,
        seed: it.seed,
        cfg: guidanceVal,
        loraPath: cleanGenLora,
        loraScale: cleanGenLora ? loraScale : undefined,
        srScale,
        srCreativity: srScale ? srCreativity : undefined,
        backend: exposeBackend(cfg, it.backend),
      })
    );
    const savedFileNames = savedUrls.map((u) => u.slice(u.lastIndexOf("/") + 1));
    for (const f of savedFileNames) cfg.requestScope?.registerMedia?.("static", f);
    batchRun.items.forEach((it, idx) => {
      const fname = savedFileNames[idx];
      if (fname && it.image.thumbData && it.image.thumbData.byteLength > 0) {
        sharedThumbnailEngine.savePrecomputedThumb(
          cfg.staticDir,
          fname,
          it.image.thumbData,
          it.image.thumbMime ?? "image/webp",
          "static"
        );
      }
    });
    const savedItems: HistoryItemMeta[] = batchRun.items.map((it, idx) => ({
      file: savedFileNames[idx],
      seed: it.seed,
      timings: it.timings,
      workerId: extractWorkerIdFromBackend(it.backend),
      backend: it.backend,
    }));
    const workerIdFromBackend = extractWorkerIdFromBackend(batchRun.backend);
    history.completeJob(
      jobId,
      savedFileNames,
      batchRun.accTimings,
      workerIdFromBackend,
      savedItems,
      srScale ? { width: finalWidth, height: finalHeight, backend: batchRun.backend } : undefined
    );
    if (cfg.maxStorageMb > 0) {
      history.enforceStorageQuota(cfg.maxStorageMb);
    }
    const wallMs = Math.round(performance.now() - reqStart);
    logger?.info("http", isEdit ? "edit completed" : "generation completed", {
      jobId,
      count: savedUrls.length,
      wallMs,
      totalMs: Math.round(batchRun.accTimings.totalMs),
      transformerMs: Math.round(batchRun.accTimings.transformerMs),
    });

    const data = batchRun.items.map((it, idx) => {
      const common = {
        seed: it.seed,
        elapsed_ms: Math.round(it.timings.totalMs),
        timings_ms: it.timings,
        backend: exposeBackend(cfg, it.backend),
        revised_prompt: body.prompt,
      };
      if (responseFormat === "url") {
        return { url: savedUrls[idx], ...common };
      }
      return { b64_json: it.image.data.toString("base64"), ...common };
    });

    cfg.requestScope?.trialPermit?.commit();
    const exposedBatchBackend = exposeBackend(cfg, batchRun.backend);
    return jsonResponse(
      {
        created: Math.floor(Date.now() / 1000),
        data,
        usage: {
          timings_ms: batchRun.accTimings,
          total_wall_ms: wallMs,
          backend: exposedBatchBackend,
        },
      },
      200,
      {
        "X-Inference-Total-Ms": String(Math.round(batchRun.accTimings.totalMs)),
        "X-Inference-Backend": exposedBatchBackend,
        "X-History-Id": jobId,
      }
    );
  } finally {
    if (!slotHandedToStream) releaseSlot();
  }
}

export async function handleOpenAIEdits(
  req: Request,
  getEngine: EngineResolver,
  cfg: ServerConfig,
  history: HistoryStore,
  logger?: RotatingLogger,
  availableLoras?: string[],
  runUpscale?: UpscaleRunner | null
): Promise<Response> {
  let form: FormData;
  try {
    form = await req.formData();
  } catch {
    return errorResponse("Expected multipart/form-data for /v1/images/edits", 400);
  }

  const prompt = String(form.get("prompt") ?? "").trim();
  if (!prompt) {
    return errorResponse("Missing required form field: prompt", 400);
  }

  const requestedModel = form.get("model") ? String(form.get("model")) : undefined;
  const preset = resolveModelPreset(cfg, requestedModel);
  const engine = getEngine(preset);

  const imageEntries = [
    ...form.getAll("image"),
    ...form.getAll("image[]"),
    ...form.getAll("image_url"),
    ...form.getAll("image_urls"),
  ];
  const refBuffers: Buffer[] = [];
  for (const entry of imageEntries) {
    if (entry instanceof Blob && entry.size > 0) {
      refBuffers.push(Buffer.from(await entry.arrayBuffer()));
    } else if (typeof entry === "string" && entry.trim()) {
      try {
        refBuffers.push(
          await resolveImageInputToBuffer(entry, {
            allowLocalFiles: cfg.allowLocalRefFiles,
            localRefRoot: cfg.localRefRoot,
            allowRemoteUrls: cfg.allowRemoteRefUrls,
            staticDir: cfg.staticDir,
            dataDir: cfg.dataDir,
            publicBaseUrl: cfg.publicBaseUrl,
            canAccessStaticFile: cfg.requestScope?.canAccessMedia,
          })
        );
      } catch (e) {
        return errorResponse(e instanceof Error ? e.message : String(e), 400);
      }
    }
  }
  const controlEntry = form.get("control_image");
  let controlBuffer: Buffer | undefined;
  if (controlEntry instanceof Blob && controlEntry.size > 0) {
    controlBuffer = Buffer.from(await controlEntry.arrayBuffer());
  } else if (typeof controlEntry === "string" && controlEntry.trim()) {
    try {
      controlBuffer = await resolveImageInputToBuffer(controlEntry, {
        allowLocalFiles: cfg.allowLocalRefFiles,
        localRefRoot: cfg.localRefRoot,
        allowRemoteUrls: cfg.allowRemoteRefUrls,
        staticDir: cfg.staticDir,
        dataDir: cfg.dataDir,
        publicBaseUrl: cfg.publicBaseUrl,
        canAccessStaticFile: cfg.requestScope?.canAccessMedia,
      });
    } catch (e) {
      return errorResponse(e instanceof Error ? e.message : String(e), 400);
    }
  }
  if (refBuffers.length === 0 && !controlBuffer) {
    return errorResponse("At least one 'image' or 'control_image' file is required", 400);
  }
  if (refBuffers.length > 10) {
    return errorResponse("Maximum 10 reference images supported", 400);
  }
  if (refBuffers.length > 0 && preset.family === "zimage") {
    return errorResponse(
      `Model '${preset.id}' is text-to-image only and does not support reference image editing; please select a qwen-image-2.1 model.`,
      400
    );
  }

  if (inFlightJobs >= cfg.maxQueueDepth || engine.status().queuedJobs >= cfg.maxQueueDepth) {
    return errorResponse("Server busy: GPU inference queue is full, please retry shortly", 429, "rate_limit_error");
  }

  inFlightJobs++;
  let slotHandedToStream = false;
  const releaseSlot = () => {
    inFlightJobs = Math.max(0, inFlightJobs - 1);
  };

  try {
    const sizeStr = form.get("size") ? String(form.get("size")) : undefined;
    const aspectRatioStr = form.get("aspect_ratio") ? String(form.get("aspect_ratio")) : undefined;
    const resolutionStr = form.get("resolution") ? String(form.get("resolution")) : undefined;
    let width: number;
    let height: number;
    let steps: number | undefined;
    let n: number;
    let responseFormat: "b64_json" | "url";
    let outputFormat: "png" | "jpeg" | "webp";
    let seedVal: number | undefined;
    let guidanceVal: number | undefined;
    let loraPath: string | undefined;
    let loraScale: number | undefined;
    let controlScale: number | undefined;
    try {
      ({ width, height } = parseSize(sizeStr, refBuffers.length > 0, aspectRatioStr, resolutionStr));
      const reqSteps = parseOptionalFiniteNumber(form.get("steps"), "steps");
      steps = validateSteps(reqSteps ?? preset.defaultSteps, preset.isTurboModel, preset.family, preset.defaultSteps);
      const rawN = parseOptionalFiniteNumber(form.get("n"), "n") ?? 1;
      n = Math.max(1, Math.min(8, Math.trunc(rawN)));
      responseFormat = validateResponseFormat(form.get("response_format"));
      outputFormat = validateOutputFormat(form.get("output_format"));
      const bgVal = form.get("background") ? String(form.get("background")).trim().toLowerCase() : "auto";
      if (bgVal === "transparent" && outputFormat === "jpeg") {
        throw new Error("background='transparent' requires output_format 'png' or 'webp'");
      }
      seedVal = parseOptionalFiniteNumber(form.get("seed"), "seed");
      guidanceVal = parseOptionalFiniteNumber(form.get("guidance_scale"), "guidance_scale");
      ({ loraPath, loraScale } = resolveRequestLora(
        form.get("lora_path") ? String(form.get("lora_path")) : undefined,
        form.get("lora_scale"),
        preset,
        cfg,
        availableLoras
      ));
      controlScale = controlBuffer
        ? Math.max(0, Math.min(2.0, parseOptionalFiniteNumber(form.get("control_scale"), "control_scale") ?? 1.0))
        : undefined;
    } catch (e) {
      return errorResponse(e instanceof Error ? e.message : String(e), 400);
    }
    const negVal = preset.family === "ideogram" ? undefined : form.get("negative_prompt") ? String(form.get("negative_prompt")) : undefined;
    const streamVal = form.get("stream") === "true" || form.get("stream") === "1";
    const bgForm = form.get("background") ? String(form.get("background")).trim().toLowerCase() : "auto";
    let effectiveEditPrompt =
      bgForm === "transparent"
        ? /transparent|透明/i.test(prompt)
          ? `${prompt}, no backdrop, no floor reflection, no checkerboard pattern`
          : `${prompt}, on a transparent background, no backdrop, no floor reflection, no checkerboard pattern`
        : prompt;
    if (preset.family === "ideogram") {
      const formatted = await autoFormatIdeogramPromptIfNeeded({
        prompt: effectiveEditPrompt,
        modelId: preset.id,
        modelLabel: preset.label,
        refBuffers,
        width,
        height,
        onUsage: (usage, refCount, errorMessage) => {
          history.recordOptimizerUsage({
            ...usage,
            refCount,
            status: errorMessage ? "error" : "done",
            errorMessage,
          });
        },
        onWarn: (msg) => logger?.warn("http", msg, { model: preset.id }),
      });
      if (formatted.autoFormatted) {
        effectiveEditPrompt = formatted.prompt;
        logger?.info("http", "auto-formatted Ideogram 4.6 native JSON edit caption", {
          model: preset.id,
          refs: refBuffers.length,
          durationMs: formatted.durationMs,
        });
      }
    }

    const ownerId = cfg.requestScope?.ownerId ?? "admin";
    let srScale: UpscaleScale | undefined;
    let srCreativity: number | undefined;
    const rawSrScale = form.get("sr_scale");
    if (rawSrScale !== null && String(rawSrScale).trim() !== "" && Number(rawSrScale) !== 0) {
      try {
        srScale = parseUpscaleScale(rawSrScale, 2);
        srCreativity = parseUpscaleCreativity(form.get("sr_creativity"), 4);
      } catch (e) {
        return errorResponse(e instanceof Error ? e.message : String(e), 400);
      }
      if (!runUpscale) {
        return errorResponse("Kandinsky-SR upscale requested (sr_scale), but no SR worker is online", 503, "service_unavailable");
      }
    }
    const trialEditErr = validateTrialImageRequest(cfg, preset, {
      width,
      height,
      steps,
      batch: n,
      refCount: refBuffers.length,
      srScale,
    });
    if (trialEditErr) {
      return errorResponse(trialEditErr, 403, "trial_policy_error");
    }

    const refFiles = refBuffers.length > 0 ? history.saveRefBuffers(refBuffers, ownerId) : [];
    let localControlImagePath: string | undefined;
    if (controlBuffer) {
      const savedCtrl = history.saveRefBuffers([controlBuffer], ownerId);
      if (savedCtrl[0]) {
        refFiles.push(savedCtrl[0]);
        if (cfg.role !== "gateway") {
          localControlImagePath = `${cfg.staticDir}/refs/${savedCtrl[0]}`;
        }
      }
    }
    const resolvedEditSeed = resolveBaseSeed(seedVal);
    let inferredEditParentId =
      form.get("parent_id") && String(form.get("parent_id")).trim() ? String(form.get("parent_id")).trim() : undefined;
    if (!inferredEditParentId) {
      for (const entry of imageEntries) {
        if (typeof entry === "string") {
          const m = entry.match(/\/files\/([^/?#]+)$/);
          if (m) {
            const found = history.findByOutputFile(m[1]);
            if (found && (cfg.requestScope?.isAdmin !== false || found.ownerId === ownerId)) {
              inferredEditParentId = found.id;
              break;
            }
          }
        }
      }
    }
    const jobId = history.startJob({
      ownerId,
      parentId: inferredEditParentId,
      source: req.headers.get("x-client-source") === "studio" ? "studio" : "openai_edit",
      model: preset.id,
      backend: cfg.backend,
      prompt: preset.family === "ideogram" ? effectiveEditPrompt : prompt,
      negativePrompt: negVal,
      width,
      height,
      steps,
      seed: resolvedEditSeed,
      batch: n,
      loraPath: loraPath && !isInternalLora(path.basename(loraPath)) ? path.basename(loraPath) : undefined,
      loraScale: loraPath && !isInternalLora(path.basename(loraPath)) ? loraScale : undefined,
      refCount: refBuffers.length,
      refFiles,
    });

    if (streamVal) {
      logger?.info("http", "start stream edit", {
        jobId,
        model: preset.id,
        size: `${width}x${height}`,
        steps,
        n,
        refs: refBuffers.length,
        cfg: guidanceVal ?? 1.0,
      });
      slotHandedToStream = true;
      return createStreamingImageResponse({
        engine,
        cfg,
        history,
        logger,
        signal: req.signal,
        releaseSlot,
        jobId,
        isStudioClient: req.headers.get("x-client-source") === "studio",
        eventPrefix: "image_edit",
        baseOptions: {
          prompt: effectiveEditPrompt,
          negativePrompt: negVal,
          guidanceScale: guidanceVal,
          width,
          height,
          steps,
          outputFormat,
          loraPath,
          loraScale,
          controlImagePath: localControlImagePath,
          controlImageBuffer: controlBuffer,
          controlScale,
          refImageBuffers: refBuffers.length > 0 ? refBuffers : undefined,
          source: req.headers.get("x-client-source") === "studio" ? "studio" : "openai_edit",
          modelId: preset.id,
        },
        baseSeed: resolvedEditSeed,
        n,
        responseFormat,
        outputFormat,
        width,
        height,
        prompt: preset.family === "ideogram" ? effectiveEditPrompt : prompt,
        srScale,
        srCreativity,
        runUpscale,
      });
    }

    logger?.info("http", "start edit", {
      jobId,
      model: preset.id,
      size: `${width}x${height}`,
      steps,
      n,
      refs: refBuffers.length,
      cfg: guidanceVal ?? 1.0,
    });
    const reqStart = performance.now();
    const onReqAbort = () => engine.cancelCurrent?.();
    req.signal.addEventListener("abort", onReqAbort, { once: true });
    let batchRun;
    try {
      batchRun = await generateBatchPerItem({
        engine,
        cfg,
        baseOptions: {
          prompt: effectiveEditPrompt,
          negativePrompt: negVal,
          guidanceScale: guidanceVal,
          width,
          height,
          steps,
          outputFormat,
          loraPath,
          loraScale,
          controlImagePath: localControlImagePath,
          controlImageBuffer: controlBuffer,
          controlScale,
          refImageBuffers: refBuffers.length > 0 ? refBuffers : undefined,
          source: req.headers.get("x-client-source") === "studio" ? "studio" : "openai_edit",
          modelId: preset.id,
        },
        n,
        baseSeed: resolvedEditSeed,
        jobId,
        signal: req.signal,
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      history.failJob(jobId, msg);
      logger?.error("http", "edit failed", { jobId, error: msg });
      throw err;
    } finally {
      req.signal.removeEventListener("abort", onReqAbort);
    }

    let finalWidth = width;
    let finalHeight = height;
    if (srScale && runUpscale) {
      for (const it of batchRun.items) {
        const srRes = await runUpscale({
          imageBuffer: it.image.data,
          scale: srScale,
          creativity: srCreativity ?? 4,
          outputFormat,
          jobId: `${jobId}:sr`,
          signal: req.signal,
        });
        it.image = {
          ...it.image,
          data: srRes.data,
          width: srRes.width || width * srScale,
          height: srRes.height || height * srScale,
          thumbData: srRes.thumbData,
          thumbMime: srRes.thumbMime,
        };
        finalWidth = it.image.width;
        finalHeight = it.image.height;
        it.timings = { ...it.timings, totalMs: it.timings.totalMs + srRes.timings.totalMs };
        batchRun.accTimings.totalMs += srRes.timings.totalMs;
        it.backend = `${it.backend}+ksr_x${srScale}`;
      }
      batchRun.backend = `${batchRun.backend}+ksr_x${srScale}`;
    }

    const cleanEditLora = loraPath && !isInternalLora(path.basename(loraPath)) ? path.basename(loraPath) : undefined;
    const savedUrls = batchRun.items.map((it) =>
      saveGeneratedImage(cfg.staticDir, cfg.publicBaseUrl, it.image.data, outputFormat, {
        prompt: preset.family === "ideogram" ? effectiveEditPrompt : prompt,
        negativePrompt: negVal,
        model: preset.id,
        width: finalWidth,
        height: finalHeight,
        steps,
        seed: it.seed,
        cfg: guidanceVal,
        loraPath: cleanEditLora,
        loraScale: cleanEditLora ? loraScale : undefined,
        srScale,
        srCreativity: srScale ? srCreativity : undefined,
        backend: exposeBackend(cfg, it.backend),
      })
    );
    const savedFileNames = savedUrls.map((u) => u.slice(u.lastIndexOf("/") + 1));
    for (const f of savedFileNames) cfg.requestScope?.registerMedia?.("static", f);
    batchRun.items.forEach((it, idx) => {
      const fname = savedFileNames[idx];
      if (fname && it.image.thumbData && it.image.thumbData.byteLength > 0) {
        sharedThumbnailEngine.savePrecomputedThumb(
          cfg.staticDir,
          fname,
          it.image.thumbData,
          it.image.thumbMime ?? "image/webp",
          "static"
        );
      }
    });
    const savedItems: HistoryItemMeta[] = batchRun.items.map((it, idx) => ({
      file: savedFileNames[idx],
      seed: it.seed,
      timings: it.timings,
      workerId: extractWorkerIdFromBackend(it.backend),
      backend: it.backend,
    }));
    const workerIdFromBackend = extractWorkerIdFromBackend(batchRun.backend);
    history.completeJob(
      jobId,
      savedFileNames,
      batchRun.accTimings,
      workerIdFromBackend,
      savedItems,
      srScale ? { width: finalWidth, height: finalHeight, backend: batchRun.backend } : undefined
    );
    if (cfg.maxStorageMb > 0) {
      history.enforceStorageQuota(cfg.maxStorageMb);
    }
    const wallMs = Math.round(performance.now() - reqStart);
    logger?.info("http", "edit completed", {
      jobId,
      count: savedUrls.length,
      wallMs,
      totalMs: Math.round(batchRun.accTimings.totalMs),
      transformerMs: Math.round(batchRun.accTimings.transformerMs),
    });

    const data = batchRun.items.map((it, idx) => {
      const common = {
        seed: it.seed,
        elapsed_ms: Math.round(it.timings.totalMs),
        timings_ms: it.timings,
        backend: exposeBackend(cfg, it.backend),
      };
      if (responseFormat === "url") {
        return { url: savedUrls[idx], ...common };
      }
      return { b64_json: it.image.data.toString("base64"), ...common };
    });

    cfg.requestScope?.trialPermit?.commit();
    const exposedEditBackend = exposeBackend(cfg, batchRun.backend);
    return jsonResponse(
      {
        created: Math.floor(Date.now() / 1000),
        data,
        usage: {
          timings_ms: batchRun.accTimings,
          total_wall_ms: wallMs,
          backend: exposedEditBackend,
        },
      },
      200,
      {
        "X-Inference-Total-Ms": String(Math.round(batchRun.accTimings.totalMs)),
        "X-Inference-Backend": exposedEditBackend,
        "X-History-Id": jobId,
      }
    );
  } finally {
    if (!slotHandedToStream) releaseSlot();
  }
}
