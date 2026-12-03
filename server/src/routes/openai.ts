import { resolveModelPreset, type ModelPreset, type ServerConfig } from "../config";
import type { HistoryStore } from "../history";
import type { RotatingLogger } from "../logger";
import type { GenerateOptions, NativeQwenEngine, StageTimings } from "../types";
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
      const keepaliveTimer = setInterval(() => {
        safeEnqueue(keepaliveChunk);
      }, 15_000);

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

      const runOneItem = async (i: number): Promise<void> => {
        if (cancelled) return;
        const itemSeed = baseSeed !== undefined ? baseSeed + i : undefined;
        const result = await engine.generate({
          ...baseOptions,
          batch: 1,
          seed: itemSeed,
          jobId: n > 1 ? `${jobId}:${i}` : jobId,
          signal: streamAbort.signal,
        });
        backendName = result.backend;

        accTimings.visionMs += result.timings.visionMs;
        accTimings.textEncoderMs += result.timings.textEncoderMs;
        accTimings.vaeEncoderMs += result.timings.vaeEncoderMs;
        accTimings.transformerMs += result.timings.transformerMs;
        accTimings.vaeDecoderMs += result.timings.vaeDecoderMs;
        accTimings.totalMs += result.timings.totalMs;

        const img = result.images[0];
        const url = saveGeneratedImage(cfg.staticDir, cfg.publicBaseUrl, img.data, outputFormat);
        const fileName = url.slice(url.lastIndexOf("/") + 1);
        savedFileNames.push(fileName);
        history.updateJobProgress(jobId, savedFileNames, accTimings);
        if (cfg.maxStorageMb > 0) {
          history.enforceStorageQuota(cfg.maxStorageMb);
        }

        const payload: Record<string, unknown> = {
          type: `${eventPrefix}.completed`,
          index: i,
          total: n,
          created_at: Math.floor(Date.now() / 1000),
          seed: img.seed,
          size: `${width}x${height}`,
          output_format: outputFormat,
          revised_prompt: prompt,
          history_id: jobId,
          usage: {
            timings_ms: result.timings,
            backend: result.backend,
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
          backend: result.backend,
          size: `${width}x${height}`,
          totalMs: Math.round(result.timings.totalMs),
          transformerMs: Math.round(result.timings.transformerMs),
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
          const workerIdFromBackend = backendName.includes("@") ? backendName.split("@").pop() : undefined;
          if (savedFileNames.length > 0) {
            history.completeJob(jobId, savedFileNames, accTimings, workerIdFromBackend);
          } else {
            history.failJob(jobId, "Cancelled by client");
          }
          logger?.info("http", "stream job cancelled by client", {
            jobId,
            completed: savedFileNames.length,
            requested: n,
          });
        } else {
          const workerIdFromBackend = backendName.includes("@") ? backendName.split("@").pop() : undefined;
          history.completeJob(jobId, savedFileNames, accTimings, workerIdFromBackend);
          const totalWallMs = Math.round(performance.now() - jobStart);
          safeEnqueue(
            formatEvent("done", {
              type: "done",
              history_id: jobId,
              count: savedFileNames.length,
              total_wall_ms: totalWallMs,
              usage: {
                timings_ms: accTimings,
                backend: backendName,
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
          const workerIdFromBackend = backendName.includes("@") ? backendName.split("@").pop() : undefined;
          if (savedFileNames.length > 0) {
            history.completeJob(jobId, savedFileNames, accTimings, workerIdFromBackend);
          } else {
            history.failJob(jobId, "Cancelled by client");
          }
          logger?.info("http", "stream job aborted mid-inference", {
            jobId,
            completed: savedFileNames.length,
            requested: n,
          });
        } else {
          history.failJob(jobId, msg);
          logger?.error("http", "stream job failed", { jobId, error: msg });
          safeEnqueue(
            formatEvent("error", {
              type: "error",
              history_id: jobId,
              error: { message: msg, type: "internal_error" },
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
}

export async function handleOpenAIGenerations(
  req: Request,
  getEngine: EngineResolver,
  cfg: ServerConfig,
  history: HistoryStore,
  logger?: RotatingLogger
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
          })
        );
      }
      if (typeof body.control_image === "string" && body.control_image.trim()) {
        controlBuffer = await resolveImageInputToBuffer(body.control_image, {
          allowLocalFiles: cfg.allowLocalRefFiles,
          localRefRoot: cfg.localRefRoot,
          allowRemoteUrls: cfg.allowRemoteRefUrls,
        });
      }
    } catch (e) {
      return errorResponse(e instanceof Error ? e.message : String(e), 400);
    }

    const isEdit = refBuffers.length > 0;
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
      ({ width, height } = parseSize(body.size, isEdit));
      steps = validateSteps(body.steps ?? preset.defaultSteps, preset.isTurboModel);
      loraPath = body.lora_path
        ? (cfg.role === "gateway" ? body.lora_path.trim() : resolveSafeLoraPath(body.lora_path, cfg.loraDir))
        : preset.defaultLoraPath;
      loraScale = parseOptionalFiniteNumber(body.lora_scale, "lora_scale") ?? preset.defaultLoraScale;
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

    const effectivePrompt =
      body.background === "transparent"
        ? /transparent|透明/i.test(body.prompt)
          ? `${body.prompt.trim()}, no backdrop, no floor reflection, no checkerboard pattern`
          : `${body.prompt.trim()}, on a transparent background, no backdrop, no floor reflection, no checkerboard pattern`
        : body.prompt;

    const source = req.headers.get("x-client-source") === "studio" ? "studio" : isEdit ? "openai_edit" : "openai_gen";
    const refFiles = isEdit ? history.saveRefBuffers(refBuffers) : [];
    let localControlImagePath: string | undefined;
    if (controlBuffer) {
      const savedCtrl = history.saveRefBuffers([controlBuffer]);
      if (savedCtrl[0]) {
        refFiles.push(savedCtrl[0]);
        if (cfg.role !== "gateway") {
          localControlImagePath = `${cfg.staticDir}/refs/${savedCtrl[0]}`;
        }
      }
    }
    const jobId = history.startJob({
      source,
      model: preset.id,
      backend: cfg.backend,
      prompt: body.prompt,
      negativePrompt: body.negative_prompt,
      width,
      height,
      steps,
      seed: seedVal,
      batch: n,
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
          negativePrompt: body.negative_prompt,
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
        baseSeed: seedVal,
        n,
        responseFormat,
        outputFormat,
        width,
        height,
        prompt: body.prompt,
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
    let result;
    try {
      result = await engine.generate({
        prompt: effectivePrompt,
        negativePrompt: body.negative_prompt,
        guidanceScale: guidanceVal,
        width,
        height,
        steps,
        batch: n,
        seed: seedVal,
        outputFormat,
        loraPath,
        loraScale,
        controlImagePath: localControlImagePath,
        controlImageBuffer: controlBuffer,
        controlScale,
        refImageBuffers: isEdit ? refBuffers : undefined,
        jobId,
        signal: req.signal,
        source,
        modelId: preset.id,
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      history.failJob(jobId, msg);
      logger?.error("http", isEdit ? "edit failed" : "generation failed", { jobId, error: msg });
      throw err;
    } finally {
      req.signal.removeEventListener("abort", onReqAbort);
    }

    const savedUrls = result.images.map((img) =>
      saveGeneratedImage(cfg.staticDir, cfg.publicBaseUrl, img.data, outputFormat)
    );
    const workerIdFromBackend = result.backend.includes("@") ? result.backend.split("@").pop() : undefined;
    history.completeJob(
      jobId,
      savedUrls.map((u) => u.slice(u.lastIndexOf("/") + 1)),
      result.timings,
      workerIdFromBackend
    );
    if (cfg.maxStorageMb > 0) {
      history.enforceStorageQuota(cfg.maxStorageMb);
    }
    logger?.info("http", isEdit ? "edit completed" : "generation completed", {
      jobId,
      count: savedUrls.length,
      wallMs: Math.round(performance.now() - reqStart),
      totalMs: Math.round(result.timings.totalMs),
      transformerMs: Math.round(result.timings.transformerMs),
    });

    const data = result.images.map((img, idx) => {
      if (responseFormat === "url") {
        return {
          url: savedUrls[idx],
          revised_prompt: body.prompt,
        };
      }
      return {
        b64_json: img.data.toString("base64"),
        revised_prompt: body.prompt,
      };
    });

    return jsonResponse(
      {
        created: Math.floor(Date.now() / 1000),
        data,
        usage: {
          timings_ms: result.timings,
          backend: result.backend,
        },
      },
      200,
      {
        "X-Inference-Total-Ms": String(Math.round(result.timings.totalMs)),
        "X-Inference-Backend": result.backend,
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
  logger?: RotatingLogger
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

  const imageEntries = [...form.getAll("image"), ...form.getAll("image[]")];
  const refBuffers: Buffer[] = [];
  for (const entry of imageEntries) {
    if (entry instanceof Blob) {
      refBuffers.push(Buffer.from(await entry.arrayBuffer()));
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
      ({ width, height } = parseSize(sizeStr, refBuffers.length > 0));
      const reqSteps = parseOptionalFiniteNumber(form.get("steps"), "steps");
      steps = validateSteps(reqSteps ?? preset.defaultSteps, preset.isTurboModel);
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
      loraPath = form.get("lora_path")
        ? (cfg.role === "gateway" ? String(form.get("lora_path")).trim() : resolveSafeLoraPath(String(form.get("lora_path")), cfg.loraDir))
        : preset.defaultLoraPath;
      loraScale = parseOptionalFiniteNumber(form.get("lora_scale"), "lora_scale") ?? preset.defaultLoraScale;
      controlScale = controlBuffer
        ? Math.max(0, Math.min(2.0, parseOptionalFiniteNumber(form.get("control_scale"), "control_scale") ?? 1.0))
        : undefined;
    } catch (e) {
      return errorResponse(e instanceof Error ? e.message : String(e), 400);
    }
    const negVal = form.get("negative_prompt") ? String(form.get("negative_prompt")) : undefined;
    const streamVal = form.get("stream") === "true" || form.get("stream") === "1";
    const bgForm = form.get("background") ? String(form.get("background")).trim().toLowerCase() : "auto";
    const effectiveEditPrompt =
      bgForm === "transparent"
        ? /transparent|透明/i.test(prompt)
          ? `${prompt}, no backdrop, no floor reflection, no checkerboard pattern`
          : `${prompt}, on a transparent background, no backdrop, no floor reflection, no checkerboard pattern`
        : prompt;

    const refFiles = refBuffers.length > 0 ? history.saveRefBuffers(refBuffers) : [];
    let localControlImagePath: string | undefined;
    if (controlBuffer) {
      const savedCtrl = history.saveRefBuffers([controlBuffer]);
      if (savedCtrl[0]) {
        refFiles.push(savedCtrl[0]);
        if (cfg.role !== "gateway") {
          localControlImagePath = `${cfg.staticDir}/refs/${savedCtrl[0]}`;
        }
      }
    }
    const jobId = history.startJob({
      source: req.headers.get("x-client-source") === "studio" ? "studio" : "openai_edit",
      model: preset.id,
      backend: cfg.backend,
      prompt,
      negativePrompt: negVal,
      width,
      height,
      steps,
      seed: seedVal,
      batch: n,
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
        baseSeed: seedVal,
        n,
        responseFormat,
        outputFormat,
        width,
        height,
        prompt,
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
    let result;
    try {
      result = await engine.generate({
        prompt: effectiveEditPrompt,
        negativePrompt: negVal,
        guidanceScale: guidanceVal,
        width,
        height,
        steps,
        batch: n,
        seed: seedVal,
        outputFormat,
        loraPath,
        loraScale,
        controlImagePath: localControlImagePath,
        controlImageBuffer: controlBuffer,
        controlScale,
        refImageBuffers: refBuffers.length > 0 ? refBuffers : undefined,
        jobId,
        signal: req.signal,
        source: req.headers.get("x-client-source") === "studio" ? "studio" : "openai_edit",
        modelId: preset.id,
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      history.failJob(jobId, msg);
      logger?.error("http", "edit failed", { jobId, error: msg });
      throw err;
    } finally {
      req.signal.removeEventListener("abort", onReqAbort);
    }

    const savedUrls = result.images.map((img) =>
      saveGeneratedImage(cfg.staticDir, cfg.publicBaseUrl, img.data, outputFormat)
    );
    const workerIdFromBackend = result.backend.includes("@") ? result.backend.split("@").pop() : undefined;
    history.completeJob(
      jobId,
      savedUrls.map((u) => u.slice(u.lastIndexOf("/") + 1)),
      result.timings,
      workerIdFromBackend
    );
    if (cfg.maxStorageMb > 0) {
      history.enforceStorageQuota(cfg.maxStorageMb);
    }
    logger?.info("http", "edit completed", {
      jobId,
      count: savedUrls.length,
      wallMs: Math.round(performance.now() - reqStart),
      totalMs: Math.round(result.timings.totalMs),
      transformerMs: Math.round(result.timings.transformerMs),
    });

    const data = result.images.map((img, idx) => {
      if (responseFormat === "url") {
        return {
          url: savedUrls[idx],
        };
      }
      return {
        b64_json: img.data.toString("base64"),
      };
    });

    return jsonResponse(
      {
        created: Math.floor(Date.now() / 1000),
        data,
        usage: {
          timings_ms: result.timings,
          backend: result.backend,
        },
      },
      200,
      {
        "X-Inference-Total-Ms": String(Math.round(result.timings.totalMs)),
        "X-Inference-Backend": result.backend,
        "X-History-Id": jobId,
      }
    );
  } finally {
    if (!slotHandedToStream) releaseSlot();
  }
}
