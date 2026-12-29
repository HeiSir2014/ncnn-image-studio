import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import type { ServerConfig } from "../config";
import type { HistoryStore } from "../history";
import { sanitizePublicError } from "../trial";
import type { RotatingLogger } from "../logger";
import type { UpscaleProgressEvent, UpscaleResult, UpscaleRunner, UpscaleScale } from "../types";
import { embedPngMetadata } from "../png_info";
import { sharedThumbnailEngine } from "../thumb";
import { errorResponse, jsonResponse, resolveImageInputToBuffer } from "../utils";

const activeUpscaleCancelers = new Map<string, () => void>();

export function cancelActiveUpscaleJob(jobId: string): boolean {
  const cancel = activeUpscaleCancelers.get(jobId);
  if (!cancel) return false;
  cancel();
  return true;
}

export function parseUpscaleScale(raw: unknown, fallback: UpscaleScale = 2): UpscaleScale {
  if (raw === undefined || raw === null || raw === "") return fallback;
  const n = Number(raw);
  if (n === 1 || n === 2 || n === 4) return n;
  throw new Error("Invalid 'scale': expected 1, 2, or 4");
}

export function parseUpscaleCreativity(raw: unknown, fallback = 4): number {
  if (raw === undefined || raw === null || raw === "") return fallback;
  const n = Number(raw);
  if (!Number.isFinite(n) || n < 0 || n > 8) {
    throw new Error("Invalid 'creativity': expected integer in 0..8");
  }
  return Math.round(n);
}

export async function handleImageUpscale(
  req: Request,
  runUpscale: UpscaleRunner | null,
  cfg: ServerConfig,
  logger?: RotatingLogger,
  history?: HistoryStore
): Promise<Response> {
  if (!runUpscale) {
    return errorResponse(
      "Upscale service unavailable: no local Kandinsky-SR model or upscale-capable GPU worker is online",
      503,
      "service_unavailable"
    );
  }

  const ct = (req.headers.get("content-type") || "").toLowerCase();
  let imageBuffer: Buffer;
  let rawScale: unknown;
  let rawCreativity: unknown;
  let rawFmt = "";
  let rawRespFmt = "";
  let parentPrompt = "";
  let parentId: string | undefined;
  let sourceImageRef = "";

  const ownerId = cfg.requestScope?.ownerId ?? "admin";
  const isAdmin = cfg.requestScope ? cfg.requestScope.isAdmin : true;
  const resolveOpts = {
    allowLocalFiles: cfg.allowLocalRefFiles,
    localRefRoot: cfg.localRefRoot,
    allowRemoteUrls: cfg.allowRemoteRefUrls,
    staticDir: cfg.staticDir,
    dataDir: cfg.dataDir,
    publicBaseUrl: cfg.publicBaseUrl,
    canAccessStaticFile: cfg.requestScope?.canAccessMedia,
  };

  if (ct.includes("application/json")) {
    let body: Record<string, unknown>;
    try {
      body = (await req.json()) as Record<string, unknown>;
    } catch {
      return errorResponse("Invalid JSON request body for /v1/images/upscale", 400);
    }
    const imgRef =
      typeof body.image_url === "string" && body.image_url.trim()
        ? body.image_url
        : typeof body.image === "string" && body.image.trim()
          ? body.image
          : "";
    if (!imgRef) {
      return errorResponse("Missing required field: image_url (or image)", 400);
    }
    sourceImageRef = imgRef;
    try {
      imageBuffer = await resolveImageInputToBuffer(imgRef, resolveOpts);
    } catch (e) {
      return errorResponse(e instanceof Error ? e.message : String(e), 400);
    }
    rawScale = body.scale;
    rawCreativity = body.creativity;
    rawFmt = String(body.output_format ?? "").trim().toLowerCase();
    rawRespFmt = String(body.response_format ?? "").trim().toLowerCase();
    if (typeof body.parent_id === "string" && body.parent_id.trim()) {
      parentId = body.parent_id.trim();
    }
    if (typeof body.prompt === "string" && body.prompt.trim()) {
      parentPrompt = body.prompt.trim();
    } else if (parentId && history) {
      const parent = history.getById(parentId, isAdmin ? undefined : ownerId);
      if (parent?.prompt) parentPrompt = parent.prompt;
    }
  } else {
    let form: FormData;
    try {
      form = await req.formData();
    } catch {
      return errorResponse("Expected multipart/form-data or application/json for /v1/images/upscale", 400);
    }
    const imageEntry = form.get("image");
    const imageUrlEntry = form.get("image_url");
    if (imageEntry instanceof Blob && imageEntry.size > 0) {
      imageBuffer = Buffer.from(await imageEntry.arrayBuffer());
    } else if (typeof imageUrlEntry === "string" && imageUrlEntry.trim()) {
      sourceImageRef = imageUrlEntry.trim();
      try {
        imageBuffer = await resolveImageInputToBuffer(imageUrlEntry, resolveOpts);
      } catch (e) {
        return errorResponse(e instanceof Error ? e.message : String(e), 400);
      }
    } else if (typeof imageEntry === "string" && imageEntry.trim()) {
      sourceImageRef = imageEntry.trim();
      try {
        imageBuffer = await resolveImageInputToBuffer(imageEntry, resolveOpts);
      } catch (e) {
        return errorResponse(e instanceof Error ? e.message : String(e), 400);
      }
    } else {
      return errorResponse("Missing required file field: image (or image_url)", 400);
    }
    rawScale = form.get("scale");
    rawCreativity = form.get("creativity");
    rawFmt = String(form.get("output_format") ?? "").trim().toLowerCase();
    rawRespFmt = String(form.get("response_format") ?? "").trim().toLowerCase();
    const rawPrompt = form.get("prompt");
    const rawParentId = form.get("parent_id");
    if (typeof rawParentId === "string" && rawParentId.trim()) {
      parentId = rawParentId.trim();
    }
    if (typeof rawPrompt === "string" && rawPrompt.trim()) {
      parentPrompt = rawPrompt.trim();
    } else if (parentId && history) {
      const parent = history.getById(parentId, isAdmin ? undefined : ownerId);
      if (parent?.prompt) parentPrompt = parent.prompt;
    }
  }

  let scale: UpscaleScale;
  let creativity: number;
  try {
    scale = parseUpscaleScale(rawScale, 2);
    creativity = parseUpscaleCreativity(rawCreativity, 4);
  } catch (e) {
    return errorResponse(e instanceof Error ? e.message : String(e), 400);
  }

  let outputFormat: "png" | "jpeg" | "webp" = "png";
  if (rawFmt) {
    if (rawFmt === "jpg" || rawFmt === "jpeg") outputFormat = "jpeg";
    else if (rawFmt === "png") outputFormat = "png";
    else if (rawFmt === "webp") outputFormat = "webp";
    else return errorResponse("Invalid 'output_format': expected 'png', 'jpeg', or 'webp'", 400);
  }

  const responseFormat: "url" | "b64_json" | "binary" =
    rawRespFmt === "binary"
      ? "binary"
      : rawRespFmt === "b64_json"
        ? "b64_json"
        : "url";

  const jobId = crypto.randomUUID();
  const abortController = new AbortController();
  const onReqAbort = () => abortController.abort();
  req.signal.addEventListener("abort", onReqAbort, { once: true });
  activeUpscaleCancelers.set(jobId, () => abortController.abort());

  const modeLabel = scale === 1 ? "细节精修 ×1" : `超清放大 ×${scale}`;
  const cleanSnippet = parentPrompt
    .replace(/^\[超分[^\]]*\]\s*/g, "")
    .trim();
  const displayPrompt = cleanSnippet
    ? `[超分 ${modeLabel} · 强度${creativity}] ${cleanSnippet}`
    : `[超分 ${modeLabel} · 强度${creativity}] Kandinsky-ImageSR-2.0-Flash 2B`;

  if (cfg.requestScope?.role === "trial" && scale > 2) {
    return errorResponse("Public trial supports super-resolution up to 2x (scale <= 2).", 403, "trial_policy_error");
  }

  if (!parentId && sourceImageRef && history) {
    const fileMatch = sourceImageRef.match(/\/files\/([^/?#]+)$/);
    if (fileMatch) {
      const inferred = history.findByOutputFile(fileMatch[1]);
      if (inferred && (isAdmin || inferred.ownerId === ownerId)) {
        parentId = inferred.id;
        if (!parentPrompt && inferred.prompt) parentPrompt = inferred.prompt;
      }
    }
  }

  const refFiles = history ? history.saveRefBuffers([imageBuffer], ownerId) : [];
  history?.startJob({
    id: jobId,
    ownerId,
    parentId,
    source: "upscale",
    model: "kandinsky-sr-2b",
    backend: "kandinsky-sr",
    prompt: displayPrompt,
    width: 0,
    height: 0,
    steps: 1,
    batch: 1,
    refCount: 1,
    refFiles,
  });

  const t0 = performance.now();
  let lastProgress: UpscaleProgressEvent | null = null;
  let result: UpscaleResult;
  try {
    result = await runUpscale({
      imageBuffer,
      scale,
      creativity,
      outputFormat,
      jobId,
      signal: abortController.signal,
      onProgress: (ev) => {
        lastProgress = ev;
      },
    });
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    history?.failJob(jobId, msg);
    if (msg === "cancelled" || abortController.signal.aborted) {
      return errorResponse("Upscale cancelled", 499, "cancelled");
    }
    logger?.error("upscale", "upscale failed", { jobId, error: msg, lastProgress });
    return errorResponse(isAdmin ? msg : sanitizePublicError(msg), 500, "upscale_error");
  } finally {
    activeUpscaleCancelers.delete(jobId);
    req.signal.removeEventListener("abort", onReqAbort);
  }

  const wallMs = Math.round(performance.now() - t0);
  fs.mkdirSync(cfg.staticDir, { recursive: true });
  const ext = outputFormat === "jpeg" ? "jpg" : outputFormat;
  const finalBuf =
    outputFormat === "png"
      ? embedPngMetadata(result.data, {
          prompt: cleanSnippet || displayPrompt,
          model: "kandinsky-sr-2b",
          width: result.width,
          height: result.height,
          srScale: scale,
          srCreativity: creativity,
          backend: isAdmin && result.workerId ? `kandinsky-sr@${result.workerId}` : "kandinsky-sr",
        })
      : result.data;
  const hash = crypto.createHash("sha256").update(finalBuf).digest("hex").slice(0, 10);
  const outFile = `upscale_x${scale}_${Date.now()}_${hash}.${ext}`;
  fs.writeFileSync(path.join(cfg.staticDir, outFile), finalBuf);
  cfg.requestScope?.registerMedia?.("static", outFile);
  if (result.thumbData && result.thumbData.byteLength > 0) {
    sharedThumbnailEngine.savePrecomputedThumb(
      cfg.staticDir,
      outFile,
      result.thumbData,
      result.thumbMime ?? "image/webp",
      "static"
    );
  }

  const stageTimings = {
    visionMs: 0,
    textEncoderMs: Math.round(result.timings.ditLoadMs),
    vaeEncoderMs: Math.round(result.timings.vaeEncodeMs),
    transformerMs: Math.round(result.timings.ditMs),
    vaeDecoderMs: Math.round(result.timings.vaeDecodeMs),
    totalMs: Math.round(result.timings.totalMs || wallMs),
  };
  const backendTag = result.workerId ? `kandinsky-sr@${result.workerId}` : "kandinsky-sr";

  history?.completeJob(
    jobId,
    [outFile],
    stageTimings,
    result.workerId,
    [
      {
        file: outFile,
        seed: 0,
        timings: stageTimings,
        workerId: result.workerId,
        backend: backendTag,
      },
    ],
    {
      width: result.width,
      height: result.height,
      backend: backendTag,
    }
  );

  if (cfg.maxStorageMb > 0) {
    history?.enforceStorageQuota(cfg.maxStorageMb);
  }

  logger?.info("upscale", "upscale completed", {
    jobId,
    scale,
    creativity,
    size: `${result.sourceWidth}x${result.sourceHeight}->${result.width}x${result.height}`,
    workerId: result.workerId ?? "local",
    ditMs: Math.round(result.timings.ditMs),
    totalMs: Math.round(result.timings.totalMs),
    wallMs,
  });

  if (responseFormat === "binary") {
    return new Response(new Uint8Array(result.data), {
      status: 200,
      headers: {
        "Content-Type": result.contentType,
        "X-History-Id": jobId,
        "X-Upscale-File": outFile,
        "X-Upscale-Size": `${result.width}x${result.height}`,
        "Access-Control-Allow-Origin": cfg.corsOrigin,
      },
    });
  }

  const publicUrl = `${cfg.publicBaseUrl.replace(/\/+$/, "")}/files/${encodeURIComponent(outFile)}`;
  const itemPayload: Record<string, unknown> = {
    url: publicUrl,
    file: outFile,
    ref_file: refFiles[0] ?? null,
    width: result.width,
    height: result.height,
    source_width: result.sourceWidth,
    source_height: result.sourceHeight,
    scale: result.scale,
    creativity: result.creativity,
    model: result.model,
    ...(isAdmin ? { worker_id: result.workerId ?? null } : {}),
    timings: result.timings,
  };
  if (responseFormat === "b64_json") {
    itemPayload.b64_json = result.data.toString("base64");
  }

  return jsonResponse(
    {
      created: Math.floor(Date.now() / 1000),
      history_id: jobId,
      data: [itemPayload],
    },
    200,
    { "X-History-Id": jobId }
  );
}
