import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import type { ServerConfig } from "../config";
import type { HistoryStore } from "../history";
import type { RotatingLogger } from "../logger";
import type { CutoutOptions, CutoutResult } from "../types";
import { sharedThumbnailEngine } from "../thumb";
import { errorResponse, jsonResponse, resolveImageInputToBuffer } from "../utils";

export type CutoutRunner = (options: CutoutOptions) => Promise<CutoutResult>;

type CutoutResponseFormat = "binary" | "b64_json" | "url";

/**
 * Resolve response format via RFC 9110 Accept header negotiation when explicit
 * `response_format` is omitted:
 *   - Explicit `application/json` (q > 0 and higher than any explicit `image/*`) => "b64_json"
 *   - Default (`*\/*`, `image/*`, empty) => "binary"
 */
function negotiateAcceptFormat(acceptHeader: string | null): CutoutResponseFormat {
  if (!acceptHeader) return "binary";
  let jsonQ = -1;
  let imageQ = -1;

  for (const part of acceptHeader.split(",")) {
    const trimmed = part.trim();
    if (!trimmed) continue;
    const [rawType, ...params] = trimmed.split(";").map((s) => s.trim().toLowerCase());
    if (!rawType) continue;
    let q = 1;
    for (const p of params) {
      if (p.startsWith("q=")) {
        const parsed = Number(p.slice(2));
        if (Number.isFinite(parsed)) q = Math.max(0, Math.min(1, parsed));
      }
    }
    if (rawType === "application/json" || rawType.endsWith("+json")) {
      if (q > jsonQ) jsonQ = q;
    } else if (rawType.startsWith("image/")) {
      if (q > imageQ) imageQ = q;
    }
  }

  return jsonQ > 0 && jsonQ > imageQ ? "b64_json" : "binary";
}

export type CutoutUsageRecorder = (entry: {
  workerId?: string;
  model: string;
  width: number;
  height: number;
  inferMs: number;
  wallMs: number;
  status: "done" | "error";
}) => void;

export async function handleImageCutout(
  req: Request,
  runCutout: CutoutRunner | null,
  cfg: ServerConfig,
  logger?: RotatingLogger,
  recordUsage?: CutoutUsageRecorder,
  history?: HistoryStore
): Promise<Response> {
  if (!runCutout) {
    return errorResponse(
      "Cutout service unavailable: no local BiRefNet model or cutout-capable GPU worker is online",
      503,
      "service_unavailable"
    );
  }

  const ct = (req.headers.get("content-type") || "").toLowerCase();
  let imageBuffer: Buffer;
  let rawBg = "white";
  let rawFmt = "";
  let rawRespFmt = "";
  let rawMask = "";

  if (ct.includes("application/json")) {
    let body: Record<string, unknown>;
    try {
      body = (await req.json()) as Record<string, unknown>;
    } catch {
      return errorResponse("Invalid JSON request body for /v1/images/cutout", 400);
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
    try {
      imageBuffer = await resolveImageInputToBuffer(imgRef, {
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
    rawBg = String(body.bg ?? "white").trim().toLowerCase();
    rawFmt = String(body.output_format ?? "").trim().toLowerCase();
    rawRespFmt = String(body.response_format ?? "").trim().toLowerCase();
    rawMask = String(body.return_mask ?? "").trim().toLowerCase();
  } else {
    let form: FormData;
    try {
      form = await req.formData();
    } catch {
      return errorResponse("Expected multipart/form-data or application/json for /v1/images/cutout", 400);
    }

    const imageEntry = form.get("image");
    const imageUrlEntry = form.get("image_url");
    if (imageEntry instanceof Blob && imageEntry.size > 0) {
      imageBuffer = Buffer.from(await imageEntry.arrayBuffer());
    } else if (typeof imageUrlEntry === "string" && imageUrlEntry.trim()) {
      try {
        imageBuffer = await resolveImageInputToBuffer(imageUrlEntry, {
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
    } else if (typeof imageEntry === "string" && imageEntry.trim()) {
      try {
        imageBuffer = await resolveImageInputToBuffer(imageEntry, {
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
    } else {
      return errorResponse("Missing required file field: image (or image_url)", 400);
    }

    rawBg = String(form.get("bg") ?? "white").trim().toLowerCase();
    rawFmt = String(form.get("output_format") ?? "").trim().toLowerCase();
    rawRespFmt = String(form.get("response_format") ?? "").trim().toLowerCase();
    rawMask = String(form.get("return_mask") ?? "").trim().toLowerCase();
  }

  if (rawBg !== "white" && rawBg !== "transparent") {
    return errorResponse("Invalid 'bg' value: expected 'white' or 'transparent'", 400);
  }
  const bg: "white" | "transparent" = rawBg;

  let outputFormat: "jpeg" | "png" | "webp" | undefined;
  if (rawFmt) {
    if (rawFmt === "jpg" || rawFmt === "jpeg") outputFormat = "jpeg";
    else if (rawFmt === "png") outputFormat = "png";
    else if (rawFmt === "webp") outputFormat = "webp";
    else return errorResponse("Invalid 'output_format': expected 'jpeg', 'png', or 'webp'", 400);
  }

  let responseFormat: CutoutResponseFormat;
  if (!rawRespFmt) {
    responseFormat = negotiateAcceptFormat(req.headers.get("accept"));
  } else if (rawRespFmt === "binary") {
    responseFormat = "binary";
  } else if (rawRespFmt === "b64_json" || rawRespFmt === "json") {
    responseFormat = "b64_json";
  } else if (rawRespFmt === "url") {
    responseFormat = "url";
  } else {
    return errorResponse("Invalid 'response_format': expected 'binary', 'b64_json', or 'url'", 400);
  }

  const returnMask = rawMask === "1" || rawMask === "true";

  if (returnMask && responseFormat === "binary") {
    return errorResponse(
      "Cannot combine return_mask=1 with binary response; pass response_format=b64_json or Accept: application/json",
      400
    );
  }

  const ownerId = cfg.requestScope?.ownerId ?? "admin";
  const isAdmin = cfg.requestScope ? cfg.requestScope.isAdmin : true;
  const t0 = performance.now();
  const jobId = crypto.randomUUID();
  const refFiles = history ? history.saveRefBuffers([imageBuffer], ownerId) : [];
  history?.startJob({
    id: jobId,
    ownerId,
    source: "cutout",
    model: "birefnet-dynamic",
    backend: "birefnet",
    prompt: `智能抠图 (${bg === "transparent" ? "透明底" : bg} · ${(outputFormat ?? (bg === "transparent" ? "png" : "jpeg")).toUpperCase()})`,
    width: 0,
    height: 0,
    steps: 1,
    batch: 1,
    refCount: 1,
    refFiles,
  });

  let result: CutoutResult;
  try {
    result = await runCutout({
      imageBuffer,
      bg,
      outputFormat,
      returnMask,
      signal: req.signal,
    });
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    history?.failJob(jobId, msg);
    recordUsage?.({
      model: "birefnet-dynamic",
      width: 0,
      height: 0,
      inferMs: 0,
      wallMs: Math.round(performance.now() - t0),
      status: "error",
    });
    throw err;
  }

  const wallMs = Math.round(performance.now() - t0);
  const inferMs = Math.round(result.timings.totalMs);
  let savedCutoutFile: string | null = null;
  if (history || responseFormat === "url") {
    try {
      fs.mkdirSync(cfg.staticDir, { recursive: true });
      const ext = result.contentType?.includes("webp") ? "webp" : result.contentType?.includes("jpeg") ? "jpg" : "png";
      const hash = crypto.createHash("sha256").update(result.data).digest("hex").slice(0, 10);
      const outFile = `cutout_${Date.now()}_${hash}.${ext}`;
      fs.writeFileSync(path.join(cfg.staticDir, outFile), result.data);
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
      savedCutoutFile = outFile;
      if (history) {
        const cutoutTimings = {
          visionMs: 0,
          textEncoderMs: 0,
          vaeEncoderMs: 0,
          transformerMs: inferMs,
          vaeDecoderMs: 0,
          totalMs: inferMs,
        };
        const backendTag = result.workerId ? `birefnet@${result.workerId}` : "birefnet";
        history.completeJob(
          jobId,
          [outFile],
          cutoutTimings,
          result.workerId,
          [{ file: outFile, seed: 0, timings: cutoutTimings, workerId: result.workerId, backend: backendTag }],
          { width: result.width, height: result.height, backend: backendTag }
        );
        if (cfg.maxStorageMb > 0) history.enforceStorageQuota(cfg.maxStorageMb);
      }
    } catch {
      // ignore history persistence error so cutout response is never impacted
    }
  }
  recordUsage?.({
    workerId: result.workerId,
    model: result.model || "birefnet-dynamic",
    width: result.width,
    height: result.height,
    inferMs,
    wallMs,
    status: "done",
  });
  logger?.info("http", "cutout completed", {
    size: `${result.width}x${result.height}`,
    bg,
    contentType: result.contentType,
    responseFormat,
    returnMask,
    foregroundRatio: Number(result.foregroundRatio.toFixed(4)),
    inferMs,
    wallMs,
    workerId: result.workerId ?? "local",
  });

  const commonHeaders: Record<string, string> = {
    "X-Inference-Ms": String(inferMs),
    "X-Model": result.model || "birefnet_dynamic_ncnn_fp16",
    "X-Foreground-Ratio": result.foregroundRatio.toFixed(4),
    Vary: "Accept",
    "Access-Control-Allow-Origin": cfg.corsOrigin,
    "Access-Control-Expose-Headers": isAdmin
      ? "X-Inference-Ms, X-Model, X-Foreground-Ratio, X-Cutout-Worker"
      : "X-Inference-Ms, X-Model, X-Foreground-Ratio",
  };
  if (isAdmin && result.workerId) {
    commonHeaders["X-Cutout-Worker"] = result.workerId;
  }

  if (responseFormat === "b64_json" || responseFormat === "url") {
    const fileUrl = savedCutoutFile ? `/files/${savedCutoutFile}` : undefined;
    return jsonResponse(
      {
        model: result.model || "birefnet_dynamic_ncnn_fp16",
        history_id: jobId,
        url: fileUrl,
        data: fileUrl ? [{ url: fileUrl }] : [],
        width: result.width,
        height: result.height,
        content_type: result.contentType,
        foreground_ratio: Number(result.foregroundRatio.toFixed(4)),
        inference_ms: inferMs,
        timings_ms: result.timings,
        b64_json: responseFormat === "b64_json" ? result.data.toString("base64") : undefined,
        mask_b64: result.maskData ? result.maskData.toString("base64") : null,
      },
      200,
      commonHeaders
    );
  }

  return new Response(new Uint8Array(result.data), {
    status: 200,
    headers: {
      "Content-Type": result.contentType || (bg === "transparent" ? "image/png" : "image/jpeg"),
      "Cache-Control": "no-store",
      ...commonHeaders,
    },
  });
}
