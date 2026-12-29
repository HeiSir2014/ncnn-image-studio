import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { AuthManager } from "./auth";
import { fetchCachedExternalAsset, loadAssetManifest } from "./assets_catalog";
import { WorkerAgent } from "./cluster/worker_agent";
import { SystemMetricsSampler } from "./cluster/sys_metrics";
import { capabilitiesForFamily, WorkerHub, type WorkerSocketData } from "./cluster/worker_hub";
import { bootstrapRuntimeCli, hasCutoutModelFiles, loadConfig, saveDesktopUserConfig } from "./config";
import type { EngineDescriptor, EngineDriver } from "./engines/driver";
import { H3VideoRunner, type VideoRunner } from "./engines/h3video_driver";
import { KandinskySrRunner } from "./engines/kandinsky_sr_driver";
import { Qwen3TtsRunner } from "./engines/tts_driver";
import { EngineRegistry } from "./engines/registry";
import { GpuScheduler } from "./gpu_scheduler";
import { HistoryStore, sanitizeHistoryRecordForPublic } from "./history";
import { RotatingLogger, type LogLevel } from "./logger";
import { buildLoraAgentGuide, listLocalLoras, resolveLoraCatalog, supportsRuntimeStyleLora } from "./lora_catalog";
import { isDistilledModelPreset } from "./prompt_skills/model_profiles";
import { ModelManager } from "./model_manager";
import { buildOpenApiSpec } from "./openapi";
import { parsePngMetadata } from "./png_info";
import {
  generate3DBoxSceneWithDeepSeek,
  getMaskedDeepSeekSettings,
  loadDeepSeekSettings,
  optimizePromptWithDeepSeek,
  optimizeVideoPromptWithDeepSeek,
  saveDeepSeekSettings,
} from "./optimizer";
import { handleImageCutout, type CutoutRunner } from "./routes/cutout";
import {
  handleDeleteFace,
  handleDetectFaces,
  handleGetFace,
  handleListFaces,
  handleRegisterFace,
  handleSearchFaces,
  handleUpdateFace,
  handleVerifyFace,
  purgeFacesForOwner,
  type FaceRunner,
} from "./routes/faces";
import { handleExtractGarmentContract, handleVerifyCandidateVisual } from "./routes/vision_qa";
import { cancelActiveUpscaleJob, handleImageUpscale } from "./routes/upscale";
import { cancelActiveJob, handleOpenAIEdits, handleOpenAIGenerations } from "./routes/openai";
import {
  handleAudioSpeech,
  handleDeleteTtsVoice,
  handleExtractEmbedding,
  handleTtsVoices,
  handleVoiceClone,
  handleVoiceDesign,
  purgeVoicesForOwner,
  type TtsExecutor,
} from "./routes/tts";
import { cancelActiveVideoJob, handleVideoConcat, handleVideoGeneration, handleVideoLastFrame } from "./routes/video";
import { parseThumbTarget, sharedThumbnailEngine } from "./thumb";
import { RemixCacheService } from "./remix_cache";
import { renderPublicShareHtml, shareMediaContentType, ShareStore } from "./shares";
import {
  buildPublicRuntimeBootstrapSnippet,
  escapeHtmlText,
  TelemetryStore,
  type TelemetryIngestPayload,
} from "./telemetry";
import {
  buildAgentLlmsGuide,
  extractClientIp,
  renderAdminLoginHtml,
  sanitizePublicError,
  TrialManager,
  TrialPolicyError,
  type TrialGpuPermit,
} from "./trial";
import type { NativeCutoutEngine, NativeFaceEngine, UpscaleRunner } from "./types";
import { detectMediaFormat, errorResponse, jsonResponse, resolveImageInputToBuffer, setDefaultCorsOrigin } from "./utils";

const cliBoot = bootstrapRuntimeCli();
if (cliBoot.exitCode !== undefined) {
  process.exit(cliBoot.exitCode);
}

let cfg = loadConfig();
setDefaultCorsOrigin(cfg.corsOrigin);

if (process.platform === "win32") {
  const pathDirs = [
    path.join(cfg.resourceDir, "bin"),
    path.dirname(path.resolve(process.execPath)),
  ].filter((d) => fs.existsSync(d));
  if (pathDirs.length > 0) {
    process.env.PATH = `${pathDirs.join(";")};${process.env.PATH ?? ""}`;
  }
}

const SAFE_STATIC_FILE_RE = /^[a-zA-Z0-9._-]+\.(png|jpg|jpeg|webp|mp4|webm|opus|ogg|wav|mp3|pcm|bin)$/i;
const SAFE_STATIC_REF_FILE_RE = /^[a-zA-Z0-9._-]+\.(png|jpg|jpeg|webp|bmp|wav|mp3|opus|webm|ogg|flac|m4a)$/i;
const MAX_UPLOAD_FILE_BYTES = 20 * 1024 * 1024;
const hasExplicitDataDir = Boolean(process.env.QI_DATA_DIR?.trim());
const logDir =
  process.env.QI_LOG_DIR ??
  (hasExplicitDataDir ? path.join(cfg.dataDir, "logs") : path.resolve(cfg.staticDir, "..", "logs"));
const logPrefix = cfg.role === "worker" ? "worker" : cfg.role === "gateway" ? "gateway" : "studio";
const logger = new RotatingLogger({
  dir: logDir,
  prefix: logPrefix,
  minLevel: (process.env.QI_LOG_LEVEL as LogLevel) ?? "info",
  maxSizeBytes: Math.max(1, Number(process.env.QI_LOG_MAX_SIZE_MB ?? 20)) * 1024 * 1024,
  maxDays: Math.max(1, Number(process.env.QI_LOG_MAX_DAYS ?? 14)),
  maxFiles: Math.max(2, Number(process.env.QI_LOG_MAX_FILES ?? 50)),
});

const dbPath =
  process.env.QI_DB_PATH ??
  (hasExplicitDataDir
    ? path.join(cfg.dataDir, "studio_history.sqlite")
    : path.resolve(cfg.staticDir, "..", "studio_history.sqlite"));
const history = new HistoryStore(dbPath, cfg.staticDir);
const hostMetrics = new SystemMetricsSampler(cfg.staticDir);
const modelManager = new ModelManager();

async function createLocalRegistry(): Promise<EngineRegistry> {
  if (!process.env.NCNN_PREVIEW_DIR) {
    const livePreviewDir = path.resolve(cfg.staticDir, ".live_preview");
    fs.mkdirSync(livePreviewDir, { recursive: true });
    process.env.NCNN_PREVIEW_DIR = livePreviewDir;
  }
  // Dynamically import native addon ONLY in standalone / worker roles so gateway runs cleanly on Linux Docker without native DLLs
  const [{ setNativeLogHandler }, { createQwenDriverFactory }, { createZImageDriverFactory }, { createH3ImageDriverFactory }, { createFlux3DriverFactory }, { createIdeogramDriverFactory }] = await Promise.all([
    import("./native"),
    import("./engines/qwen_driver"),
    import("./engines/zimage_driver"),
    import("./engines/h3image_driver"),
    import("./engines/flux3_driver"),
    import("./engines/ideogram_driver"),
  ]);
  setNativeLogHandler((entry) => logger.ingestNative(entry));

  const sharedBaseConfig = {
    backend: cfg.backend,
    binPath: cfg.binPath,
    dllPath: cfg.dllPath,
    gpuId: cfg.gpuId,
    keepResident: true,
    idleUnloadSec: cfg.idleUnloadSec,
  };

  const imagePresets = cfg.presets.filter((p) => p.family !== "h3video");
  return new EngineRegistry(
    imagePresets.length > 0 ? imagePresets : cfg.presets,
    {
      "qwen-image-2.1": createQwenDriverFactory(sharedBaseConfig),
      zimage: createZImageDriverFactory(sharedBaseConfig),
      h3image: createH3ImageDriverFactory(sharedBaseConfig),
      flux3: createFlux3DriverFactory(sharedBaseConfig),
      ideogram: createIdeogramDriverFactory(sharedBaseConfig),
    },
    cfg.modelsInstalled
  );
}

function hasFaceModelFiles(dir: string): boolean {
  if (!dir || !fs.existsSync(dir)) return false;
  const hasDet =
    fs.existsSync(path.join(dir, "det_10g.ncnn.param")) &&
    fs.existsSync(path.join(dir, "det_10g.ncnn.bin"));
  const hasVit =
    fs.existsSync(path.join(dir, "lvface_b.ncnn.param")) &&
    fs.existsSync(path.join(dir, "lvface_b.ncnn.bin"));
  const hasCnn =
    (fs.existsSync(path.join(dir, "glintr100.ncnn.param")) &&
      fs.existsSync(path.join(dir, "glintr100.ncnn.bin"))) ||
    (fs.existsSync(path.join(dir, "w600k_r50.ncnn.param")) &&
      fs.existsSync(path.join(dir, "w600k_r50.ncnn.bin")));
  return hasDet && (hasVit || hasCnn);
}

async function createLocalFaceEngine(): Promise<NativeFaceEngine | null> {
  if (!hasFaceModelFiles(cfg.faceModelDir)) {
    logger.debug("faces", "Face engine model files not found; /v1/faces engine disabled on this node", {
      faceModelDir: cfg.faceModelDir,
    });
    return null;
  }
  try {
    const { createNativeFaceEngine } = await import("./native");
    const engine = createNativeFaceEngine({
      modelDir: cfg.faceModelDir,
      dllPath: cfg.dllPath,
      gpuId: cfg.faceGpuId,
      keepResident: true,
      idleUnloadSec: Math.max(cfg.idleUnloadSec, 600),
    });
    logger.info("faces", "Dual-core ncnn FaceEngine initialized (zero VRAM CPU default)", {
      faceModelDir: cfg.faceModelDir,
      gpuId: cfg.faceGpuId,
    });
    return engine;
  } catch (err) {
    logger.warn("faces", "failed to initialize FaceEngine; /v1/faces disabled", {
      error: err instanceof Error ? err.message : String(err),
      faceModelDir: cfg.faceModelDir,
    });
    return null;
  }
}

async function createLocalCutoutEngine(): Promise<NativeCutoutEngine | null> {
  if (cfg.backend !== "c_api") return null;
  if (!hasCutoutModelFiles(cfg.cutoutModelDir)) {
    logger.debug("cutout", "BiRefNet model files not found; cutout disabled on this node", {
      cutoutModelDir: cfg.cutoutModelDir,
    });
    return null;
  }
  try {
    const { createNativeCutoutEngine } = await import("./native");
    const engine = createNativeCutoutEngine({
      modelDir: cfg.cutoutModelDir,
      dllPath: cfg.dllPath,
      gpuId: cfg.gpuId,
      keepResident: true,
      idleUnloadSec: cfg.idleUnloadSec,
    });
    logger.info("cutout", "BiRefNet_dynamic cutout engine initialized", {
      cutoutModelDir: cfg.cutoutModelDir,
      gpuId: cfg.gpuId ?? "auto",
      idleUnloadSec: cfg.idleUnloadSec,
    });
    return engine;
  } catch (err) {
    logger.warn("cutout", "failed to initialize BiRefNet cutout engine; continuing without cutout", {
      error: err instanceof Error ? err.message : String(err),
      cutoutModelDir: cfg.cutoutModelDir,
    });
    return null;
  }
}

if (cfg.role === "worker") {
  const registry = await createLocalRegistry();
  const cutoutEngine = await createLocalCutoutEngine();
  const faceEngine = await createLocalFaceEngine();
  const h3VideoRunner = new H3VideoRunner({
    binPath: cfg.h3VideoBinPath,
    modelDir: cfg.h3VideoModelDir,
    pika6ModelDir: cfg.h3VideoPika6ModelDir,
    latentUpscalerDir: cfg.h3LatentUpscalerDir,
    relayVsrWanPath: cfg.h3RelayVsrWanPath,
    relayVsrVaePath: cfg.h3RelayVsrVaePath,
    gpuId: cfg.gpuId,
    beforeRun: () => {
      registry.unloadActive();
      cutoutEngine?.unload();
    },
    onLog: (level, msg) => logger[level]("h3video", msg),
  });
  const ttsRunner = new Qwen3TtsRunner({
    binPath: cfg.ttsBinPath,
    baseModelDir: cfg.ttsBaseModelDir,
    base06bDir: cfg.ttsBase06bDir,
    base17bDir: cfg.ttsBase17bDir,
    customVoiceModelDir: cfg.ttsCustomVoiceModelDir,
    customVoice06bDir: cfg.ttsCustomVoice06bDir,
    customVoice17bDir: cfg.ttsCustomVoice17bDir,
    voiceDesignModelDir: cfg.ttsVoiceDesignModelDir,
    pronunciationsFile: cfg.ttsPronunciationsFile,
    device: cfg.ttsDevice,
    port: cfg.ttsPort,
    idleUnloadSec: cfg.ttsIdleUnloadSec,
    externalUrl: cfg.ttsExternalUrl,
    onLog: (level, msg) => logger[level]("tts", msg),
  });
  const upscaleRunner = new KandinskySrRunner({
    binPath: cfg.upscaleBinPath,
    modelDir: cfg.upscaleModelDir,
    gpuId: cfg.gpuId,
    beforeRun: () => {
      registry.unloadActive();
      cutoutEngine?.unload();
      h3VideoRunner.unload();
      ttsRunner.unload();
      Bun.gc(true);
    },
    onLog: (level, msg) => logger[level]("upscale", msg),
  });
  const agent = new WorkerAgent({
    cfg,
    registry,
    cutoutEngine,
    faceEngine,
    upscaleRunner: upscaleRunner.available ? upscaleRunner : null,
    h3VideoRunner: h3VideoRunner.available ? h3VideoRunner : null,
    ttsRunner: ttsRunner.available ? ttsRunner : null,
    history,
    logger,
  });
  agent.start();

  const shutdown = () => {
    logger.info("worker", "shutting down worker agent");
    agent.stop();
    h3VideoRunner.unload();
    ttsRunner.unload();
    registry.unloadActive();
    cutoutEngine?.unload();
    faceEngine?.unload();
    process.exit(0);
  };
  process.on("SIGINT", shutdown);
  process.on("SIGTERM", shutdown);

  logger.info("worker", "Qwen-Image GPU Worker started", {
    workerId: cfg.workerId,
    gatewayUrl: cfg.gatewayUrl,
    presets: registry.listPresets().map((p) => p.id),
    cutoutAvailable: Boolean(cutoutEngine),
    upscaleAvailable: upscaleRunner.available,
    ttsAvailable: ttsRunner.available,
    dbPath,
    staticDir: cfg.staticDir,
    logDir,
  });
} else {
  const auth = new AuthManager(cfg);
  const trialManager = new TrialManager(history.database, cfg, auth.sessionSecret);
  const telemetryStore = new TelemetryStore(history.database, auth.sessionSecret);
  const remixCache = new RemixCacheService();
  const shareStore = new ShareStore(history.database, cfg.dataDir, cfg.shareTtlDays);

  // In-memory gzip cache for static text bundles (JS/CSS) & dynamic HTML to slash public load size (~72% smaller)
  const gzipAssetCache = new Map<string, { mtimeMs: number; size: number; gzip: Uint8Array<ArrayBuffer> }>();
  const acceptsGzip = (req: Request): boolean => (req.headers.get("accept-encoding") ?? "").toLowerCase().includes("gzip");
  const appendVary = (existing: string | undefined, value: string): string => {
    if (!existing) return value;
    const parts = existing.split(",").map((s) => s.trim().toLowerCase());
    return parts.includes(value.toLowerCase()) ? existing : `${existing}, ${value}`;
  };
  const respondCompressedHtml = (req: Request, html: string, headers: Record<string, string>): Response => {
    const outHeaders: Record<string, string> = {
      "Content-Type": "text/html; charset=utf-8",
      ...headers,
    };
    outHeaders.Vary = appendVary(outHeaders.Vary, "Accept-Encoding");
    if (req.method === "HEAD") {
      return new Response(null, { status: 200, headers: outHeaders });
    }
    if (acceptsGzip(req) && html.length >= 1024) {
      const gz = new Uint8Array(Bun.gzipSync(Buffer.from(html, "utf8")));
      outHeaders["Content-Encoding"] = "gzip";
      return new Response(gz, { headers: outHeaders });
    }
    return new Response(html, { headers: outHeaders });
  };
  const serveCompressedAsset = async (
    req: Request,
    filePath: string,
    contentType: string,
    headers: Record<string, string>
  ): Promise<Response | null> => {
    const f = Bun.file(filePath);
    if (!(await f.exists())) return null;
    const isCompressible =
      contentType.startsWith("application/javascript") ||
      contentType.startsWith("text/") ||
      contentType.startsWith("image/svg+xml") ||
      contentType.startsWith("application/json");
    if (isCompressible && acceptsGzip(req)) {
      try {
        const st = fs.statSync(filePath);
        if (st.size >= 1024 && st.size <= 4 * 1024 * 1024) {
          let entry = gzipAssetCache.get(filePath);
          if (!entry || entry.mtimeMs !== st.mtimeMs || entry.size !== st.size) {
            const raw = new Uint8Array(await f.arrayBuffer());
            entry = { mtimeMs: st.mtimeMs, size: st.size, gzip: new Uint8Array(Bun.gzipSync(raw)) };
            if (gzipAssetCache.size > 128) gzipAssetCache.clear();
            gzipAssetCache.set(filePath, entry);
          }
          return new Response(entry.gzip, {
            headers: {
              "Content-Type": contentType,
              ...headers,
              "Content-Encoding": "gzip",
              Vary: appendVary(headers.Vary, "Accept-Encoding"),
            },
          });
        }
      } catch {
        // fall through to uncompressed file response
      }
    }
    return new Response(f, {
      headers: {
        "Content-Type": contentType,
        ...headers,
        ...(isCompressible ? { Vary: appendVary(headers.Vary, "Accept-Encoding") } : {}),
      },
    });
  };
  const renderBrandedHtml = async (filePath: string): Promise<string | null> => {
    const f = Bun.file(filePath);
    if (!(await f.exists())) return null;
    let html = await f.text();
    const safeBrand = escapeHtmlText(cfg.brandName);
    const safeTagline = escapeHtmlText(cfg.brandTagline);
    const snippet = buildPublicRuntimeBootstrapSnippet(cfg);
    if (html.includes("{{BRAND_NAME}}") || html.includes("<!--__STUDIO_RUNTIME_CONFIG__-->")) {
      html = html
        .replaceAll("{{BRAND_NAME}}", safeBrand)
        .replaceAll("{{BRAND_TAGLINE}}", safeTagline)
        .replace("<!--__STUDIO_RUNTIME_CONFIG__-->", snippet);
    } else {
      html = html.replace(/<title>[^<]*<\/title>/i, `<title>${safeBrand}</title>`);
      if (html.includes("</head>")) {
        html = html.replace("</head>", `  ${snippet}\n  </head>`);
      }
    }
    return html;
  };

  const runTrialPurge = () => {
    try {
      const expiredOwners = trialManager.collectAndDeleteExpired();
      for (const ownerId of expiredOwners) {
        const res = history.purgeOwnerData(ownerId);
        purgeFacesForOwner(cfg, ownerId);
        purgeVoicesForOwner(cfg, ownerId);
        logger.info("trial", "purged expired trial tenant data", { ownerId, ...res });
      }
      telemetryStore.pruneOlderThan(30);
      shareStore.purgeExpired();
    } catch (err) {
      logger.warn("trial", "failed to purge expired trials", {
        error: err instanceof Error ? err.message : String(err),
      });
    }
  };
  if (cfg.publicTrialEnabled) {
    runTrialPurge();
    const purgeTimer = setInterval(runTrialPurge, 15 * 60 * 1000);
    if (typeof purgeTimer.unref === "function") purgeTimer.unref();
  }
  const uiCandidates = [
    path.resolve(import.meta.dir, "..", "ui"),
    path.join(cfg.resourceDir, "server", "ui"),
    path.join(cfg.resourceDir, "ui"),
  ];
  const uiDir = uiCandidates.find((d) => fs.existsSync(path.join(d, "index.html"))) ?? uiCandidates[uiCandidates.length - 1];
  const uiIndexPath = path.join(uiDir, "index.html");
  const uiLandingPath = path.join(uiDir, "landing.html");
  const ui3dboxStandalonePath = path.join(uiDir, "3dbox-standalone.html");
  const uiV2DistDir = path.join(uiDir, "dist");
  const uiV2IndexPath = path.join(uiV2DistDir, "index.html");
  const uiPublicDistDir = path.join(uiDir, "dist-public");
  const uiPublicIndexPath = path.join(uiPublicDistDir, "index.html");
  const showcaseDir = path.join(uiDir, "showcase");

  const localRegistry = cfg.role === "standalone" ? await createLocalRegistry() : null;
  let localCutout = cfg.role === "standalone" ? await createLocalCutoutEngine() : null;
  let localFace = await createLocalFaceEngine();
  let localUpscaleRunner =
    cfg.role === "standalone"
      ? new KandinskySrRunner({
          binPath: cfg.upscaleBinPath,
          modelDir: cfg.upscaleModelDir,
          gpuId: cfg.gpuId,
          beforeRun: () => {
            localRegistry?.unloadActive();
            localCutout?.unload();
            localVideoRunner?.unload();
            Bun.gc(true);
          },
          onLog: (level, msg) => logger[level]("upscale", msg),
        })
      : null;
  let localVideoRunner =
    cfg.role === "standalone"
      ? new H3VideoRunner({
          binPath: cfg.h3VideoBinPath,
          modelDir: cfg.h3VideoModelDir,
          pika6ModelDir: cfg.h3VideoPika6ModelDir,
          latentUpscalerDir: cfg.h3LatentUpscalerDir,
          relayVsrWanPath: cfg.h3RelayVsrWanPath,
          relayVsrVaePath: cfg.h3RelayVsrVaePath,
          gpuId: cfg.gpuId,
          beforeRun: () => {
            localRegistry?.unloadActive();
            localCutout?.unload();
          },
          onLog: (level, msg) => logger[level]("h3video", msg),
        })
      : null;

  const reloadLocalEngines = async (): Promise<void> => {
    cfg = loadConfig();
    if (cfg.role !== "standalone") return;
    localVideoRunner?.unload();
    localCutout?.unload();
    const imagePresets = cfg.presets.filter((p) => p.family !== "h3video");
    localRegistry?.reloadPresets(imagePresets.length > 0 ? imagePresets : cfg.presets, cfg.modelsInstalled);
    localCutout = await createLocalCutoutEngine();
    localUpscaleRunner = new KandinskySrRunner({
      binPath: cfg.upscaleBinPath,
      modelDir: cfg.upscaleModelDir,
      gpuId: cfg.gpuId,
      beforeRun: () => {
        localRegistry?.unloadActive();
        localCutout?.unload();
        localVideoRunner?.unload();
        Bun.gc(true);
      },
      onLog: (level, msg) => logger[level]("upscale", msg),
    });
    localVideoRunner = new H3VideoRunner({
      binPath: cfg.h3VideoBinPath,
      modelDir: cfg.h3VideoModelDir,
      pika6ModelDir: cfg.h3VideoPika6ModelDir,
      latentUpscalerDir: cfg.h3LatentUpscalerDir,
      relayVsrWanPath: cfg.h3RelayVsrWanPath,
      relayVsrVaePath: cfg.h3RelayVsrVaePath,
      gpuId: cfg.gpuId,
      beforeRun: () => {
        localRegistry?.unloadActive();
        localCutout?.unload();
      },
      onLog: (level, msg) => logger[level]("h3video", msg),
    });
    logger.info("models", "Reloaded local engines after model/storage update", {
      modelsDir: cfg.modelsDir,
      modelsInstalled: cfg.modelsInstalled,
      presets: cfg.presets.map((p) => p.id),
      cutoutAvailable: Boolean(localCutout),
      videoAvailable: Boolean(localVideoRunner?.available),
    });
  };

  const resolveAllowedCorsOrigin = (req: Request): string => {
    if (!cfg.desktopMode) return cfg.corsOrigin;
    const origin = req.headers.get("origin")?.trim() ?? "";
    const allowed = new Set([
      "tauri://localhost",
      "http://tauri.localhost",
      "https://tauri.localhost",
      `http://127.0.0.1:${cfg.port}`,
      `http://localhost:${cfg.port}`,
    ]);
    return allowed.has(origin) ? origin : cfg.corsOrigin;
  };

  const applyDesktopCors = (req: Request, res: Response): Response => {
    if (!cfg.desktopMode) return res;
    const origin = resolveAllowedCorsOrigin(req);
    const headers = new Headers(res.headers);
    headers.set("Access-Control-Allow-Origin", origin);
    headers.set("Access-Control-Allow-Credentials", "true");
    headers.append("Vary", "Origin");
    return new Response(res.body, {
      status: res.status,
      statusText: res.statusText,
      headers,
    });
  };

  const isDesktopTokenValid = (req: Request, url: URL): boolean => {
    if (!cfg.desktopMode || !cfg.desktopToken) return true;
    const authHeader = req.headers.get("authorization") ?? "";
    const bearer = authHeader.toLowerCase().startsWith("bearer ")
      ? authHeader.slice(7).trim()
      : "";
    const queryToken = url.searchParams.get("dt")?.trim() ?? "";
    return bearer === cfg.desktopToken || queryToken === cfg.desktopToken;
  };
  const hub =
    cfg.role === "gateway"
      ? new WorkerHub({
          logger,
          graceMs: cfg.workerResumeGraceMs,
          initialNodeSpeeds: history.getRecentWorkerAvgMs(),
          onJobAssigned: (jobId, workerId) => history.assignJobWorker(jobId, workerId),
        })
      : null;

  const localTtsRunner =
    cfg.role === "standalone"
      ? new Qwen3TtsRunner({
          binPath: cfg.ttsBinPath,
          baseModelDir: cfg.ttsBaseModelDir,
          base06bDir: cfg.ttsBase06bDir,
          base17bDir: cfg.ttsBase17bDir,
          customVoiceModelDir: cfg.ttsCustomVoiceModelDir,
          customVoice06bDir: cfg.ttsCustomVoice06bDir,
          customVoice17bDir: cfg.ttsCustomVoice17bDir,
          voiceDesignModelDir: cfg.ttsVoiceDesignModelDir,
          pronunciationsFile: cfg.ttsPronunciationsFile,
          device: cfg.ttsDevice,
          port: cfg.ttsPort,
          idleUnloadSec: cfg.ttsIdleUnloadSec,
          externalUrl: cfg.ttsExternalUrl,
          onLog: (level, msg) => logger[level]("tts", msg),
        })
      : null;

  const localGpuScheduler =
    cfg.role === "standalone"
      ? new GpuScheduler({
          onBeforeWorkloadSwitch: (prevKind, nextKind) => {
            if (nextKind === "video" && prevKind !== "video") {
              logger.info("gpu", "Standalone VRAM handoff: unloading image/cutout/tts engines before H3-Video", {
                prevKind,
                nextKind,
              });
              localRegistry?.unloadActive();
              localCutout?.unload();
              localTtsRunner?.unload();
            } else if (nextKind === "upscale" && prevKind !== "upscale") {
              logger.info("gpu", "Standalone VRAM handoff: unloading resident engines before Kandinsky-SR", {
                prevKind,
                nextKind,
              });
              localRegistry?.unloadActive();
              localCutout?.unload();
              localVideoRunner?.unload();
              localTtsRunner?.unload();
              Bun.gc(true);
            } else if (nextKind === "tts" && prevKind !== "tts") {
              logger.info("gpu", "Standalone VRAM handoff: unloading image/cutout/video engines before Qwen3-TTS", {
                prevKind,
                nextKind,
              });
              localRegistry?.unloadActive();
              localCutout?.unload();
              localVideoRunner?.unload();
            } else if (prevKind === "video" && nextKind !== "video") {
              logger.info("gpu", "Standalone VRAM handoff: unloading H3-Video --serve before image/cutout", {
                prevKind,
                nextKind,
              });
              localVideoRunner?.unload();
            } else if (prevKind === "tts" && nextKind !== "tts") {
              logger.info("gpu", "Standalone VRAM handoff: unloading Qwen3-TTS before image/cutout", {
                prevKind,
                nextKind,
              });
              localTtsRunner?.unload();
            }
          },
          onLog: (level, msg, meta) => logger[level]("gpu", msg, meta),
        })
      : null;

  const listPresets = (): EngineDescriptor[] =>
    hub ? hub.listPresets(cfg.presets) : localRegistry!.listPresets();

  const getActivePreset = (): EngineDescriptor => {
    const presets = listPresets();
    return localRegistry ? localRegistry.getActiveDescriptor() : presets[0];
  };

  const acquireEngine = (preset: EngineDescriptor, isTrial = false): EngineDriver => {
    if (hub) {
      return hub.createRemoteDriver(preset);
    }
    const scheduler = localGpuScheduler!;
    return {
      capabilities: capabilitiesForFamily(preset.family),
      status: () => ({
        ...localRegistry!.getActiveDriver().status(),
        queuedJobs: scheduler.depth,
      }),
      unload: () => {
        localRegistry!.unloadActive();
        scheduler.markUnloaded();
      },
      cancelCurrent: () => localRegistry!.getActiveDriver().cancelCurrent?.(),
      generate: (opts) =>
        scheduler.schedule(
          {
            id: opts.jobId || crypto.randomUUID(),
            kind: "image",
            priority: isTrial ? -10 : 0,
            signal: opts.signal,
          },
          () => localRegistry!.acquire(preset).generate(opts)
        ),
    };
  };

  const server = Bun.serve<WorkerSocketData>({
    hostname: cfg.host,
    port: cfg.port,
    idleTimeout: 255,
    websocket: {
      // Allow up to 256 MB binary frames for multi-ref inline QIC1 condition blobs over WS fallback
      maxPayloadLength: 256 * 1024 * 1024,
      idleTimeout: 120,
      open(ws) {
        hub?.handleOpen(ws);
      },
      message(ws, message) {
        hub?.handleMessage(ws, message);
      },
      close(ws, code, reason) {
        hub?.handleClose(ws, code, reason);
      },
    },
    async fetch(req, srv) {
      const url = new URL(req.url);

      if (req.method === "OPTIONS") {
        return new Response(null, {
          status: 204,
          headers: {
            "Access-Control-Allow-Origin": resolveAllowedCorsOrigin(req),
            "Access-Control-Allow-Methods": "GET, POST, DELETE, OPTIONS",
            "Access-Control-Allow-Headers": "Content-Type, Authorization, X-API-Key, X-Client-Source",
            "Access-Control-Allow-Credentials": "true",
            Vary: "Origin",
          },
        });
      }

      const handleRequest = async (): Promise<Response> => {
      const socketIp = srv.requestIP(req)?.address ?? null;
      const clientIp = extractClientIp(req, socketIp, cfg.trustedProxies);
      let resolvedAuthForError: { isAdmin: boolean } = { isAdmin: !cfg.publicTrialEnabled };
      try {
        // Reverse WebSocket endpoint for GPU Workers (Gateway role)
        if (url.pathname === "/ws/worker") {
          if (!hub) {
            return errorResponse("WebSocket worker endpoint is only enabled in gateway mode", 404);
          }
          const authHeader = req.headers.get("authorization");
          const bearer = authHeader?.toLowerCase().startsWith("bearer ")
            ? authHeader.slice(7).trim()
            : "";
          const queryToken = url.searchParams.get("token")?.trim() ?? "";
          const token = bearer || queryToken;
          if (!auth.verifyWorkerToken(token)) {
            logger.warn("cluster", "rejected unauthorized worker ws upgrade", {
              workerId: url.searchParams.get("workerId") ?? "unknown",
            });
            return errorResponse("Invalid worker token", 401, "authentication_error");
          }
          const upgraded = srv.upgrade(req, {
            data: { authenticated: true },
          });
          if (upgraded) return undefined as unknown as Response;
          return errorResponse("WebSocket upgrade failed", 400);
        }

        // Public brand assets (logo, compact WebP navbar icon & favicon accessible on login gate)
        if (
          (req.method === "GET" || req.method === "HEAD") &&
          (url.pathname === "/assets/logo.png" ||
            url.pathname === "/assets/logo-sm.webp" ||
            url.pathname === "/assets/favicon.png" ||
            url.pathname === "/favicon.ico")
        ) {
          const assetName =
            url.pathname === "/assets/logo.png"
              ? "logo.png"
              : url.pathname === "/assets/logo-sm.webp"
                ? "logo-sm.webp"
                : "favicon.png";
          const overridePath = cfg.brandLogoDir ? path.join(cfg.brandLogoDir, assetName) : "";
          const overrideFile = overridePath ? Bun.file(overridePath) : null;
          const assetFile = overrideFile && (await overrideFile.exists()) ? overrideFile : Bun.file(path.join(uiDir, assetName));
          if (await assetFile.exists()) {
            const isWebp = assetName.endsWith(".webp");
            return new Response(req.method === "HEAD" ? null : assetFile, {
              headers: {
                "Content-Type": isWebp ? "image/webp" : "image/png",
                "Cache-Control": "public, max-age=604800",
                "Cross-Origin-Resource-Policy": "same-origin",
                "X-Content-Type-Options": "nosniff",
              },
            });
          }
        }

        // Public ncnn WASM cutout runtime assets (js/wasm/worker)
        if (req.method === "GET" && url.pathname.startsWith("/wasm/")) {
          const fname = path.basename(url.pathname);
          if (fname && !fname.includes("..") && /\.(js|wasm)$/i.test(fname)) {
            const wasmFile = Bun.file(path.join(uiDir, "wasm", fname));
            if (await wasmFile.exists()) {
              const ct = fname.endsWith(".wasm") ? "application/wasm" : "application/javascript; charset=utf-8";
              const cc = fname.endsWith(".wasm") ? "public, max-age=86400" : "no-cache";
              return new Response(wasmFile, {
                headers: {
                  "Content-Type": ct,
                  "Cache-Control": cc,
                  "Cross-Origin-Resource-Policy": "same-origin",
                  "Cross-Origin-Embedder-Policy": "credentialless",
                  "Cross-Origin-Opener-Policy": "same-origin",
                  "X-Content-Type-Options": "nosniff",
                },
              });
            }
          }
        }

        // Self-hosted MediaPipe FaceLandmarker v2 WASM & .task model (/ui-v2/mediapipe/*)
        if ((req.method === "GET" || req.method === "HEAD") && url.pathname.startsWith("/ui-v2/mediapipe/")) {
          const relAsset = url.pathname.slice("/ui-v2/mediapipe/".length);
          if (relAsset && !relAsset.includes("..") && !relAsset.includes("\\")) {
            const mpPath = path.join(uiV2DistDir, "..", "mediapipe", relAsset);
            const mpFile = Bun.file(mpPath);
            if (await mpFile.exists()) {
              const ext = path.extname(relAsset).toLowerCase();
              const ct =
                ext === ".wasm"
                  ? "application/wasm"
                  : ext === ".js"
                    ? "application/javascript; charset=utf-8"
                    : "application/octet-stream";
              return new Response(mpFile, {
                headers: {
                  "Content-Type": ct,
                  "Cache-Control": "public, max-age=31536000, immutable",
                  "Cross-Origin-Resource-Policy": "same-origin",
                  "X-Content-Type-Options": "nosniff",
                },
              });
            }
          }
        }

        const resolveBundleContentType = (relAsset: string): string => {
          const ext = path.extname(relAsset).toLowerCase();
          return ext === ".js"
            ? "application/javascript; charset=utf-8"
            : ext === ".css"
              ? "text/css; charset=utf-8"
              : ext === ".svg"
                ? "image/svg+xml"
                : ext === ".woff2"
                  ? "font/woff2"
                  : ext === ".wasm"
                    ? "application/wasm"
                    : ext === ".png"
                      ? "image/png"
                      : "application/octet-stream";
        };

        // Public Showcase gallery images (/showcase/*.webp|png|jpg|jpeg) for portal landing page
        if ((req.method === "GET" || req.method === "HEAD") && url.pathname.startsWith("/showcase/")) {
          const rawName = url.pathname.slice("/showcase/".length);
          if (
            rawName &&
            !rawName.includes("/") &&
            !rawName.includes("\\") &&
            !rawName.includes("..") &&
            /^[a-zA-Z0-9._-]+\.(webp|png|jpe?g)$/i.test(rawName)
          ) {
            const imgPath = path.join(showcaseDir, rawName);
            const imgFile = Bun.file(imgPath);
            if (await imgFile.exists()) {
              const ext = path.extname(rawName).toLowerCase();
              const ct =
                ext === ".webp"
                  ? "image/webp"
                  : ext === ".png"
                    ? "image/png"
                    : "image/jpeg";
              return new Response(req.method === "HEAD" ? null : imgFile, {
                headers: {
                  "Content-Type": ct,
                  "Cache-Control": "public, max-age=604800",
                  "Cross-Origin-Resource-Policy": "same-origin",
                  "X-Content-Type-Options": "nosniff",
                },
              });
            }
          }
          return errorResponse("Not found", 404, "not_found_error");
        }

        // Public zero-login Share pages (/s/:token and /s/:token/media) — strictly opt-in output snapshots
        if ((req.method === "GET" || req.method === "HEAD") && url.pathname.startsWith("/s/")) {
          const rest = url.pathname.slice("/s/".length);
          const mediaMatch = rest.match(/^([a-zA-Z0-9_-]{8,32})\/media$/);
          if (mediaMatch) {
            const share = shareStore.getActiveShare(mediaMatch[1], false);
            if (!share) return errorResponse("Not found", 404, "not_found_error");
            const mediaFile = Bun.file(shareStore.getMediaFilePath(share));
            if (!(await mediaFile.exists())) return errorResponse("Not found", 404, "not_found_error");
            return new Response(req.method === "HEAD" ? null : mediaFile, {
              headers: {
                "Content-Type": shareMediaContentType(share.mediaFile),
                "Cache-Control": "public, max-age=86400",
                "Cross-Origin-Resource-Policy": "cross-origin",
                "X-Content-Type-Options": "nosniff",
              },
            });
          }
          if (/^[a-zA-Z0-9_-]{8,32}$/.test(rest)) {
            const share = shareStore.getActiveShare(rest, req.method === "GET");
            if (!share) return errorResponse("Share link not found or expired", 404, "not_found_error");
            const origin = (cfg.publicBaseUrl || url.origin).replace(/\/+$/, "");
            const html = renderPublicShareHtml({ share, origin, cfg });
            return respondCompressedHtml(req, html, {
              "Cache-Control": "no-cache",
            });
          }
          return errorResponse("Not found", 404, "not_found_error");
        }

        // Public Trial UI bundle (/ui-public/*) — contains ONLY public-safe studio modules (zero admin JS)
        if (req.method === "GET" && url.pathname.startsWith("/ui-public/")) {
          const relAsset = url.pathname.slice("/ui-public/".length);
          if (relAsset && !relAsset.includes("..") && !relAsset.includes("\\")) {
            const assetPath = path.join(uiPublicDistDir, "ui-public", relAsset);
            const resp = await serveCompressedAsset(req, assetPath, resolveBundleContentType(relAsset), {
              "Cache-Control": "public, max-age=31536000, immutable",
              "Cross-Origin-Resource-Policy": "same-origin",
              "X-Content-Type-Options": "nosniff",
            });
            if (resp) return resp;
          }
        }

        // Full / Admin Studio UI v2 bundled assets (/ui-v2/*)
        // When publicTrialEnabled is on, strictly gate full bundle behind admin authentication so non-admins cannot even download admin JS chunks.
        if (req.method === "GET" && url.pathname.startsWith("/ui-v2/")) {
          if (cfg.publicTrialEnabled) {
            const preAuth = auth.authenticateRequest(req, trialManager);
            if (!preAuth.authenticated || preAuth.role !== "admin") {
              return errorResponse("Not found", 404, "not_found_error");
            }
          }
          const relAsset = url.pathname.slice("/ui-v2/".length);
          if (relAsset && !relAsset.includes("..") && !relAsset.includes("\\")) {
            const assetPath = path.join(uiV2DistDir, "ui-v2", relAsset);
            const resp = await serveCompressedAsset(req, assetPath, resolveBundleContentType(relAsset), {
              "Cache-Control": cfg.publicTrialEnabled ? "private, max-age=31536000, immutable" : "public, max-age=31536000, immutable",
              "Cross-Origin-Resource-Policy": "same-origin",
              "X-Content-Type-Options": "nosniff",
              ...(cfg.publicTrialEnabled ? { Vary: "Cookie, Authorization" } : {}),
            });
            if (resp) return resp;
          }
        }

        // Hidden minimal Admin Sign-In HTML (zero admin application JS until authenticated)
        if (cfg.publicTrialEnabled && req.method === "GET" && url.pathname === cfg.adminLoginPath) {
          const preAuth = auth.authenticateRequest(req, trialManager);
          if (preAuth.authenticated && preAuth.role === "admin") {
            return Response.redirect(new URL("/", url).toString(), 302);
          }
          return respondCompressedHtml(req, renderAdminLoginHtml(cfg.brandName), {
            "Cache-Control": "no-store",
            "X-Robots-Tag": "noindex, nofollow",
          });
        }

        const publicCreativeSpaPaths = new Set([
          "/",
          "/workbench",
          "/gallery",
          "/matrix",
          "/queue",
          "/assets",
          "/faces",
          "/video",
          "/storyboard",
          "/tts",
          "/cutout",
          "/docs",
        ]);
        const adminOnlySpaPaths = new Set(["/nodes", "/dashboard", "/settings", "/models"]);
        const legacyAdminSpaPaths = new Set(["/legacy", "/studio", "/create", "/works", "/tasks"]);

        if (req.method === "GET" && url.pathname === "/ui/3dbox.js") {
          const jsFile = Bun.file(path.join(uiDir, "3dbox.js"));
          if (await jsFile.exists()) {
            return new Response(jsFile, {
              headers: {
                "Content-Type": "application/javascript; charset=utf-8",
                "Cache-Control": "no-cache",
              },
            });
          }
        }

        // Dedicated 3D Box Stage iframe route (/3dbox):
        // In public trial mode, serve clean 3dbox-standalone.html (zero legacy admin markup/JS) for non-admins.
        if (req.method === "GET" && url.pathname === "/3dbox") {
          const preAuth = cfg.publicTrialEnabled ? auth.authenticateRequest(req, trialManager) : null;
          const useClean3d = cfg.publicTrialEnabled && (!preAuth?.authenticated || preAuth.role !== "admin");
          const target3d = useClean3d ? Bun.file(ui3dboxStandalonePath) : Bun.file(uiIndexPath);
          if (await target3d.exists()) {
            return new Response(target3d, {
              headers: {
                "Content-Type": "text/html; charset=utf-8",
                "Cache-Control": "no-cache",
                "Cross-Origin-Opener-Policy": "same-origin",
                "Cross-Origin-Embedder-Policy": "credentialless",
              },
            });
          }
          return errorResponse("3D stage asset unavailable", 404, "not_found_error");
        }

        // Permanent public portal landing page route (`/home` & `/landing`) reachable by both guests/trial users AND logged-in admins
        if ((req.method === "GET" || req.method === "HEAD") && (url.pathname === "/home" || url.pathname === "/landing")) {
          const landingHtml = await renderBrandedHtml(uiLandingPath);
          if (landingHtml) {
            return respondCompressedHtml(req, landingHtml, {
              "Cache-Control": "no-cache",
              Vary: "Cookie",
            });
          }
        }

        if (
          (req.method === "GET" || req.method === "HEAD") &&
          (publicCreativeSpaPaths.has(url.pathname) || adminOnlySpaPaths.has(url.pathname))
        ) {
          if (cfg.publicTrialEnabled) {
            const preAuth = auth.authenticateRequest(req, trialManager);
            const isAdminSession = preAuth.authenticated && preAuth.role === "admin";
            if (adminOnlySpaPaths.has(url.pathname) && !isAdminSession) {
              return errorResponse("Not found", 404, "not_found_error");
            }
            // Serve zero-cost public portal landing page at `/` for non-admin visitors so bots/guests
            // browse showcase samples without consuming per-IP trial key quotas until entering /workbench.
            if (url.pathname === "/" && !isAdminSession) {
              const landingHtml = await renderBrandedHtml(uiLandingPath);
              if (landingHtml) {
                return respondCompressedHtml(req, landingHtml, {
                  "Cache-Control": "no-cache",
                  Vary: "Cookie",
                });
              }
            }
            const targetHtmlPath = isAdminSession ? uiV2IndexPath : uiPublicIndexPath;
            const renderedHtml = await renderBrandedHtml(targetHtmlPath);
            if (renderedHtml) {
              return respondCompressedHtml(req, renderedHtml, {
                "Cache-Control": "no-store",
                "Cross-Origin-Opener-Policy": "same-origin",
                "Cross-Origin-Embedder-Policy": "credentialless",
                Vary: "Cookie",
              });
            }
            return errorResponse("Public UI bundle not built yet. Run `bun run build:ui`.", 503, "service_unavailable");
          }
          const v2Exists = await Bun.file(uiV2IndexPath).exists();
          const renderedHtml = await renderBrandedHtml(v2Exists ? uiV2IndexPath : uiIndexPath);
          if (renderedHtml) {
            return respondCompressedHtml(req, renderedHtml, {
              "Cache-Control": "no-cache",
              "Cross-Origin-Opener-Policy": "same-origin",
              "Cross-Origin-Embedder-Policy": "credentialless",
            });
          }
        }

        if (
          req.method === "GET" &&
          (legacyAdminSpaPaths.has(url.pathname) || url.pathname.startsWith("/studio/") || url.pathname.startsWith("/legacy/"))
        ) {
          if (cfg.publicTrialEnabled) {
            const preAuth = auth.authenticateRequest(req, trialManager);
            if (!preAuth.authenticated || preAuth.role !== "admin") {
              return errorResponse("Not found", 404, "not_found_error");
            }
          }
          const htmlFile = Bun.file(uiIndexPath);
          if (await htmlFile.exists()) {
            return new Response(htmlFile, {
              headers: {
                "Content-Type": "text/html; charset=utf-8",
                "Cache-Control": "no-cache",
                "Cross-Origin-Opener-Policy": "same-origin",
                "Cross-Origin-Embedder-Policy": "credentialless",
              },
            });
          }
        }

        // Public self-discovery endpoints for AI Agents when public trial mode is enabled
        if (cfg.publicTrialEnabled && req.method === "GET" && (url.pathname === "/llms.txt" || url.pathname === "/.well-known/studio-agent.json")) {
          const allPresets = listPresets();
          const trialPresets = allPresets.filter((p) => trialManager.isModelAllowedForTrial(p.id));
          const allowedIds = trialPresets.map((p) => p.id);
          const origin = (cfg.publicBaseUrl || url.origin).replace(/\/+$/, "");
          if (url.pathname === "/llms.txt") {
            return new Response(buildAgentLlmsGuide(origin, cfg, allowedIds), {
              headers: {
                "Content-Type": "text/plain; charset=utf-8",
                "Cache-Control": "public, max-age=60",
              },
            });
          }
          return jsonResponse({
            name: cfg.brandName,
            tagline: cfg.brandTagline,
            public_trial: true,
            openapi_url: `${origin}/openapi.json`,
            llms_txt_url: `${origin}/llms.txt`,
            registration: {
              challenge_endpoint: `${origin}/v1/trial/challenge`,
              register_endpoint: `${origin}/v1/trial/register`,
              quota_endpoint: `${origin}/v1/trial/me`,
              pow_base_bits: cfg.trialAgentPowBaseBits,
            },
            policy: {
              ttl_hours: cfg.trialTtlHours,
              points_per_key: cfg.trialPointsPerKey,
              video_cost_points: cfg.trialVideoCostPoints,
              llm_quota_per_key: cfg.trialLlmQuotaPerKey,
              max_image_pixels: cfg.trialMaxImagePixels,
              max_ref_images: cfg.trialMaxRefImages,
              max_video_res: cfg.trialMaxVideoRes,
              max_video_frames: cfg.trialMaxVideoFrames,
              max_concurrency: cfg.trialMaxConcurrencyPerKey,
              allowed_models: allowedIds,
            },
          });
        }

        if (cfg.publicTrialEnabled && req.method === "GET" && url.pathname === "/openapi.json") {
          const preAuth = auth.authenticateRequest(req, trialManager);
          const isAdminReq = preAuth.authenticated && preAuth.role === "admin";
          const allPresets = listPresets();
          const visiblePresets = isAdminReq ? allPresets : allPresets.filter((p) => trialManager.isModelAllowedForTrial(p.id));
          const rawAvailableLoras = hub ? hub.getClusterStatus().availableLoras : listLocalLoras(cfg.loraDir);
          const loraCatalog = resolveLoraCatalog(rawAvailableLoras, visiblePresets);
          const origin = (cfg.publicBaseUrl || url.origin).replace(/\/+$/, "");
          return jsonResponse(
            buildOpenApiSpec(origin, visiblePresets, loraCatalog, {
              publicTrial: true,
              trialPointsPerKey: cfg.trialPointsPerKey,
              trialVideoCostPoints: cfg.trialVideoCostPoints,
              trialLlmQuotaPerKey: cfg.trialLlmQuotaPerKey,
              trialTtlHours: cfg.trialTtlHours,
              trialAgentPowBaseBits: cfg.trialAgentPowBaseBits,
            })
          );
        }

        // Public lightweight first-party telemetry beacon (zero PII / zero prompt text; rate-limited; admin-only reads)
        if (cfg.telemetryEnabled && req.method === "POST" && url.pathname === "/api/public/telemetry") {
          try {
            const rawText = await req.text();
            if (rawText.length > 0 && rawText.length <= 2048) {
              const parsed = JSON.parse(rawText) as TelemetryIngestPayload;
              telemetryStore.ingest(parsed, clientIp, req.headers.get("user-agent") ?? "");
            }
          } catch {
            // Silently drop malformed telemetry beacons so client UI is never disrupted
          }
          return new Response(null, { status: 204, headers: { "Cache-Control": "no-store" } });
        }

        // Public zero-login browser trial session (Fingerprint + IP)
        if (cfg.publicTrialEnabled && req.method === "POST" && url.pathname === "/api/public/trial/session") {
          let body: { fingerprint?: string; rotate_key?: boolean };
          try {
            body = (await req.json()) as typeof body;
          } catch {
            return errorResponse("Invalid JSON body", 400, "invalid_request_error");
          }
          const existingTrialId = auth.readTrialCookieId(req);
          const issued = trialManager.issueOrResumeWebTrial({
            clientIp,
            fingerprint: String(body.fingerprint ?? ""),
            existingTrialId,
            rotateKey: Boolean(body.rotate_key),
          });
          const setCookie = auth.buildTrialSetCookie(req, issued.record.id, issued.record.expiresAt);
          return jsonResponse(
            {
              ok: true,
              resumed: issued.resumed,
              ...(issued.apiKey ? { api_key: issued.apiKey } : {}),
              trial: trialManager.toSnapshot(issued.record),
            },
            200,
            { "Set-Cookie": setCookie }
          );
        }

        // Public Agent PoW Challenge & Self-Registration (No API Key required)
        if (cfg.publicTrialEnabled && req.method === "POST" && url.pathname === "/v1/trial/challenge") {
          const ch = trialManager.issueAgentChallenge(clientIp);
          return jsonResponse({
            challenge_token: ch.challengeToken,
            salt: ch.salt,
            difficulty_bits: ch.difficultyBits,
            expires_at: ch.expiresAt,
            algorithm: "sha256",
            instruction: 'Find nonce string such that SHA-256(salt + ":" + nonce) has at least difficulty_bits leading zero bits.',
          });
        }

        if (cfg.publicTrialEnabled && req.method === "POST" && url.pathname === "/v1/trial/register") {
          let body: { challenge_token?: string; nonce?: string; agent_name?: string; client_id?: string };
          try {
            body = (await req.json()) as typeof body;
          } catch {
            return errorResponse("Invalid JSON body", 400, "invalid_request_error");
          }
          const reg = trialManager.registerAgentTrial({
            clientIp,
            agentName: typeof body.agent_name === "string" ? body.agent_name : undefined,
            clientId: typeof body.client_id === "string" ? body.client_id : undefined,
            challengeToken: typeof body.challenge_token === "string" ? body.challenge_token : undefined,
            nonce: body.nonce !== undefined && body.nonce !== null ? String(body.nonce) : undefined,
          });
          const origin = (cfg.publicBaseUrl || url.origin).replace(/\/+$/, "");
          const allowedModels = listPresets()
            .filter((p) => trialManager.isModelAllowedForTrial(p.id))
            .map((p) => p.id);
          return jsonResponse(
            {
              ok: true,
              api_key: reg.apiKey,
              key_prefix: reg.record.keyPrefix,
              trial: trialManager.toSnapshot(reg.record),
              allowed_models: allowedModels,
              endpoints: {
                quota: `${origin}/v1/trial/me`,
                models: `${origin}/v1/models`,
                generations: `${origin}/v1/images/generations`,
                edits: `${origin}/v1/images/edits`,
                upscale: `${origin}/v1/images/upscale`,
                cutout: `${origin}/v1/images/cutout`,
                videos: `${origin}/v1/videos/generations`,
                tts: `${origin}/v1/audio/speech`,
                files: `${origin}/v1/files`,
                tasks: `${origin}/v1/tasks/{id}`,
                optimize_prompt: `${origin}/api/optimize-prompt`,
              },
            },
            201
          );
        }

        // Auth endpoints (always reachable before login)
        if (req.method === "POST" && url.pathname === "/api/auth/login") {
          return await auth.handleLogin(req, socketIp);
        }
        if (req.method === "POST" && url.pathname === "/api/auth/logout") {
          return auth.handleLogout(req);
        }
        if (req.method === "GET" && url.pathname === "/api/auth/me") {
          return auth.handleMe(req, trialManager);
        }

        // Enforce API Key / Session Cookie / Trial Key auth for all data, files, and inference endpoints
        const authCtx = auth.authenticateRequest(req, trialManager);
        if (!authCtx.authenticated) {
          return errorResponse("Unauthorized: valid API key or session required", 401, "authentication_error");
        }
        const isAdmin = authCtx.role === "admin";
        const isTrial = authCtx.role === "trial";
        const ownerId = authCtx.ownerId || "admin";
        const ownerFilter = isAdmin ? undefined : ownerId;
        resolvedAuthForError = { isAdmin };

        if (req.method === "GET" && url.pathname === "/v1/trial/me") {
          if (!isTrial || !authCtx.trialId) {
            return jsonResponse({
              ok: true,
              role: authCtx.role,
              trial: null,
              unlimited: isAdmin,
            });
          }
          const rec = trialManager.getActiveById(authCtx.trialId);
          if (!rec) {
            return errorResponse("Trial session expired or revoked", 401, "authentication_error");
          }
          return jsonResponse({
            ok: true,
            role: "trial",
            trial: trialManager.toSnapshot(rec),
          });
        }

        // Authenticated browser-local ncnn WASM model weights (BiRefNet_lite 512x512 FP16, ~95 MB)
        if (req.method === "GET" && url.pathname.startsWith("/wasm-models/birefnet-lite/")) {
          const fname = path.basename(url.pathname);
          if (fname && !fname.includes("..") && /\.(param|bin)$/i.test(fname)) {
            const searchDirs = [
              path.resolve(import.meta.dir, "..", "data", "wasm-models", "birefnet-lite"),
              path.resolve(cfg.staticDir, "..", "wasm-models", "birefnet-lite"),
              path.resolve(cfg.cutoutModelDir, "..", "birefnet-lite-wasm"),
            ];
            for (const dir of searchDirs) {
              const f = Bun.file(path.join(dir, fname));
              if (await f.exists()) {
                return new Response(f, {
                  headers: {
                    "Content-Type": fname.endsWith(".param") ? "text/plain; charset=utf-8" : "application/octet-stream",
                    "Cache-Control": "public, max-age=31536000, immutable",
                    "Cross-Origin-Resource-Policy": cfg.desktopMode ? "cross-origin" : "same-origin",
                    "X-Content-Type-Options": "nosniff",
                  },
                });
              }
            }
            return errorResponse(`WASM cutout model file not found: ${fname}`, 404, "not_found");
          }
        }

        // Optional debug endpoint for loopback physical-drop resume testing (admin only)
        if (
          process.env.QI_ALLOW_DEBUG_DROP === "1" &&
          req.method === "POST" &&
          url.pathname === "/api/debug/drop-workers" &&
          hub
        ) {
          if (!isAdmin) return errorResponse("Not found", 404, "not_found_error");
          const dropped = hub.forceDropAllPhysicalSockets();
          return jsonResponse({ ok: true, dropped });
        }

        if (req.method === "GET" && url.pathname === "/health") {
          const allPresets = listPresets();
          const visiblePresets = isTrial
            ? allPresets.filter((p) => trialManager.isModelAllowedForTrial(p.id))
            : allPresets;
          const activePreset = visiblePresets[0] ?? getActivePreset();
          const activeDriver = acquireEngine(activePreset, isTrial);
          const clusterStatus = hub ? hub.getClusterStatus() : undefined;
          const rawAvailableLoras = clusterStatus ? clusterStatus.availableLoras : listLocalLoras(cfg.loraDir);
          const loraCatalog = resolveLoraCatalog(rawAvailableLoras, visiblePresets);
          const trialRec =
            isTrial && authCtx.trialId ? trialManager.getActiveById(authCtx.trialId) : null;

          if (!isAdmin) {
            // Strictly redacted health payload for non-admin / public trial clients:
            // ZERO worker IDs, GPU names, VRAM, hostnames, LAN URLs, or local paths.
            const anyOnline = clusterStatus ? clusterStatus.onlineWorkers > 0 : true;
            return jsonResponse({
              ok: true,
              role: authCtx.role,
              publicTrialEnabled: cfg.publicTrialEnabled,
              desktopMode: false,
              modelsInstalled: cfg.role === "gateway" ? true : cfg.modelsInstalled,
              uiFeatures: {
                auth: auth.enabled,
                cluster: false,
                apiDocs: true,
                modelManager: false,
                publicTrial: cfg.publicTrialEnabled,
              },
              authRequired: auth.enabled,
              capabilities: activeDriver.capabilities,
              controlnetAvailable: clusterStatus ? clusterStatus.controlnetAvailable : undefined,
              cutoutAvailable: clusterStatus ? clusterStatus.cutoutAvailable : Boolean(localCutout),
              upscaleAvailable: clusterStatus ? clusterStatus.upscaleAvailable : Boolean(localUpscaleRunner?.available),
              videoAvailable: clusterStatus ? clusterStatus.videoAvailable : Boolean(localVideoRunner?.available),
              serviceOnline: anyOnline,
              availableLoras: loraCatalog.map((l) => l.id),
              loras: loraCatalog,
              modelName: activePreset.id,
              isTurboModel: activePreset.isTurboModel,
              deepseekConfigured: Boolean(loadDeepSeekSettings()),
              trial: trialRec ? trialManager.toSnapshot(trialRec) : null,
              activePreset: {
                id: activePreset.id,
                label: activePreset.label,
                family: activePreset.family,
                defaultSteps: activePreset.defaultSteps,
                supportsRuntimeLora: supportsRuntimeStyleLora(activePreset),
              },
              presets: visiblePresets.map((p) => {
                const baseCap = capabilitiesForFamily(p.family);
                const distilled = isDistilledModelPreset(p.id, p.label);
                const avail = clusterStatus ? (clusterStatus.modelAvailability[p.id] ?? 0) > 0 : true;
                return {
                  id: p.id,
                  label: p.label,
                  family: p.family,
                  defaultSteps: p.defaultSteps,
                  supportsRuntimeLora: supportsRuntimeStyleLora(p),
                  capabilities: {
                    ...baseCap,
                    supportsNegativePrompt: baseCap.supportsNegativePrompt && !distilled,
                  },
                  available: avail,
                };
              }),
            });
          }

          return jsonResponse({
            ok: true,
            role: cfg.role,
            principalRole: authCtx.role,
            publicTrialEnabled: cfg.publicTrialEnabled,
            desktopMode: cfg.desktopMode,
            modelsInstalled: cfg.role === "gateway" ? true : cfg.modelsInstalled,
            modelsDir: cfg.desktopMode ? cfg.modelsDir : undefined,
            outputDir: cfg.desktopMode ? cfg.outputRootDir : undefined,
            dataDir: cfg.desktopMode ? cfg.dataDir : undefined,
            hfEndpoint: cfg.desktopMode ? cfg.hfEndpoint : undefined,
            uiFeatures: {
              auth: auth.enabled && !cfg.desktopMode,
              cluster: !cfg.desktopMode,
              apiDocs: !cfg.desktopMode,
              modelManager: cfg.desktopMode,
              publicTrial: cfg.publicTrialEnabled,
            },
            authRequired: auth.enabled,
            engine: activeDriver.status(),
            capabilities: activeDriver.capabilities,
            cluster: clusterStatus,
            controlnetAvailable: clusterStatus ? clusterStatus.controlnetAvailable : undefined,
            cutoutAvailable: clusterStatus ? clusterStatus.cutoutAvailable : Boolean(localCutout),
            upscaleAvailable: clusterStatus ? clusterStatus.upscaleAvailable : Boolean(localUpscaleRunner?.available),
            videoAvailable: clusterStatus ? clusterStatus.videoAvailable : Boolean(localVideoRunner?.available),
            availableLoras: rawAvailableLoras,
            loras: loraCatalog,
            modelName: activePreset.id,
            isTurboModel: activePreset.isTurboModel,
            deepseekConfigured: Boolean(loadDeepSeekSettings()),
            activePreset: {
              id: activePreset.id,
              label: activePreset.label,
              family: activePreset.family,
              defaultSteps: activePreset.defaultSteps,
              supportsRuntimeLora: supportsRuntimeStyleLora(activePreset),
            },
            presets: visiblePresets.map((p) => {
              const baseCap = capabilitiesForFamily(p.family);
              const distilled = isDistilledModelPreset(p.id, p.label);
              return {
                id: p.id,
                label: p.label,
                family: p.family,
                defaultSteps: p.defaultSteps,
                supportsRuntimeLora: supportsRuntimeStyleLora(p),
                capabilities: {
                  ...baseCap,
                  supportsNegativePrompt: baseCap.supportsNegativePrompt && !distilled,
                },
                onlineWorkers: clusterStatus ? (clusterStatus.modelAvailability[p.id] ?? 0) : 1,
              };
            }),
          });
        }

        // Enforce one-time desktop token for local Sidecar endpoints when running inside Tauri
        if (
          cfg.desktopMode &&
          cfg.desktopToken &&
          (url.pathname.startsWith("/api/") ||
            url.pathname.startsWith("/v1/") ||
            url.pathname.startsWith("/files/") ||
            url.pathname.startsWith("/wasm-models/")) &&
          !isDesktopTokenValid(req, url)
        ) {
          return errorResponse("Unauthorized desktop token", 401, "authentication_error");
        }

        if (req.method === "GET" && url.pathname === "/api/live-preview") {
          // Live preview writes to a single shared latest.png file; disable for non-admin tenants to prevent cross-tenant frame leakage.
          if (!isAdmin) {
            return new Response(null, { status: 204, headers: { "Cache-Control": "no-store" } });
          }
          const runningJob = history.list(8, 0).find((j) => j.status === "running");
          if (!runningJob) {
            return new Response(null, { status: 204, headers: { "Cache-Control": "no-store" } });
          }
          const previewDir = process.env.NCNN_PREVIEW_DIR || path.resolve(cfg.staticDir, ".live_preview");
          const previewPath = path.join(previewDir, "latest.png");
          try {
            const st = fs.statSync(previewPath);
            if (st.mtimeMs >= runningJob.createdAt && st.size > 0) {
              return new Response(Bun.file(previewPath), {
                headers: {
                  "Content-Type": "image/png",
                  "Cache-Control": "no-store, no-cache, must-revalidate",
                  "X-Content-Type-Options": "nosniff",
                },
              });
            }
          } catch {
            // No live preview yet
          }
          return new Response(null, { status: 204, headers: { "Cache-Control": "no-store" } });
        }

        // Zero-FFmpeg Live WebM Cluster stream for running DPB video jobs (native browser MSE)
        if (req.method === "GET" && url.pathname === "/api/live-video") {
          const requestedJobId = (url.searchParams.get("jobId") || "").trim();
          const runningJob = requestedJobId
            ? history.getById(requestedJobId, ownerFilter)
            : history.list(8, 0, undefined, { ownerId: ownerFilter }).find((j) => j.status === "running" && j.source === "video");
          if (!isAdmin && !runningJob) {
            return new Response(null, { status: 204, headers: { "Cache-Control": "no-store" } });
          }
          const targetJobId = (runningJob?.id || (isAdmin ? requestedJobId : "")).replace(/[^a-zA-Z0-9_-]/g, "");
          if (!targetJobId || targetJobId.length < 4) {
            return new Response(null, { status: 204, headers: { "Cache-Control": "no-store" } });
          }
          const previewDir = process.env.NCNN_PREVIEW_DIR || path.resolve(cfg.staticDir, ".live_preview");
          const webmPath = path.join(previewDir, `live_${targetJobId}.webm`);
          const metaPath = `${webmPath}.meta.json`;
          const readMeta = (): { committedBytes: number; completed: boolean } | null => {
            try {
              const raw = fs.readFileSync(metaPath, "utf8");
              const parsed = JSON.parse(raw) as { committedBytes?: unknown; completed?: unknown };
              const committedBytes = typeof parsed.committedBytes === "number" && Number.isFinite(parsed.committedBytes)
                ? parsed.committedBytes
                : 0;
              return { committedBytes, completed: parsed.completed === true };
            } catch {
              return null;
            }
          };

          const initialMeta = readMeta();
          if (!initialMeta || initialMeta.committedBytes <= 0 || !fs.existsSync(webmPath)) {
            return new Response(null, { status: 204, headers: { "Cache-Control": "no-store" } });
          }

          let closed = false;
          let timer: ReturnType<typeof setInterval> | null = null;
          let offset = 0;
          const cleanup = () => {
            closed = true;
            if (timer) {
              clearInterval(timer);
              timer = null;
            }
          };
          req.signal.addEventListener("abort", cleanup, { once: true });

          const stream = new ReadableStream<Uint8Array>({
            start(controller) {
              const pump = () => {
                if (closed) return;
                const meta = readMeta();
                const targetBytes = meta ? meta.committedBytes : offset;
                if (targetBytes > offset) {
                  let fd: number | null = null;
                  try {
                    fd = fs.openSync(webmPath, "r");
                    while (offset < targetBytes && !closed) {
                      const chunkLen = Math.min(65536, targetBytes - offset);
                      const buf = Buffer.allocUnsafe(chunkLen);
                      const n = fs.readSync(fd, buf, 0, chunkLen, offset);
                      if (n <= 0) break;
                      offset += n;
                      controller.enqueue(new Uint8Array(buf.buffer, buf.byteOffset, n));
                    }
                  } catch {
                    // Transient share/read retry on next tick
                  } finally {
                    if (fd !== null) {
                      try {
                        fs.closeSync(fd);
                      } catch {
                        // ignore
                      }
                    }
                  }
                }

                const liveJob = history.list(16, 0).find((j) => j.id === targetJobId);
                const jobDone = !liveJob || liveJob.status !== "running";
                if ((meta?.completed && offset >= meta.committedBytes) || (jobDone && offset >= targetBytes)) {
                  cleanup();
                  try {
                    controller.close();
                  } catch {
                    // ignore
                  }
                }
              };

              pump();
              if (!closed) {
                timer = setInterval(pump, 250);
              }
            },
            cancel() {
              cleanup();
            },
          });

          return new Response(stream, {
            headers: {
              "Content-Type": "video/webm",
              "Cache-Control": "no-store, no-cache, must-revalidate",
              "X-Accel-Buffering": "no",
              "X-Content-Type-Options": "nosniff",
            },
          });
        }

        // Built-in / Standalone Asset Library catalog & safe cached proxy (Polyfork 3D + starter templates)
        if (req.method === "GET" && url.pathname === "/api/assets/manifest") {
          const manifest = await loadAssetManifest(cfg.dataDir);
          return jsonResponse(manifest);
        }

        if (req.method === "GET" && url.pathname === "/api/assets/proxy") {
          const targetUrl = url.searchParams.get("url")?.trim() ?? "";
          if (!targetUrl) {
            return errorResponse("Missing url query parameter", 400, "invalid_request_error");
          }
          try {
            const asset = await fetchCachedExternalAsset(targetUrl, cfg.dataDir);
            return new Response(new Uint8Array(asset.data), {
              headers: {
                "Content-Type": asset.contentType,
                "Cache-Control": "public, max-age=604800, immutable",
                "Cross-Origin-Resource-Policy": cfg.desktopMode ? "cross-origin" : "same-origin",
              },
            });
          } catch (err) {
            return errorResponse(err instanceof Error ? err.message : String(err), 400, "invalid_request_error");
          }
        }

        if (cfg.desktopMode && req.method === "GET" && url.pathname === "/api/desktop/logs") {
          const maxLines = Math.min(500, Math.max(20, Number(url.searchParams.get("lines") ?? 200)));
          const readTail = (filePath: string): string[] => {
            if (!fs.existsSync(filePath)) return [];
            try {
              const raw = fs.readFileSync(filePath, "utf8");
              return raw.split(/\r?\n/).filter(Boolean).slice(-maxLines);
            } catch {
              return [];
            }
          };
          let latestStudioLog = "";
          if (fs.existsSync(logDir)) {
            const logFiles = fs
              .readdirSync(logDir)
              .filter((f) => f.startsWith("studio-") && f.endsWith(".log"))
              .sort();
            if (logFiles.length > 0) {
              latestStudioLog = path.join(logDir, logFiles[logFiles.length - 1]);
            }
          }
          const bootLogPath = path.join(logDir, "sidecar-boot.log");
          return jsonResponse({
            logDir,
            studioLogFile: latestStudioLog ? path.basename(latestStudioLog) : null,
            studioLines: latestStudioLog ? readTail(latestStudioLog) : [],
            bootLines: readTail(bootLogPath),
          });
        }

        // Desktop-only Model Manager & Storage endpoints (disabled in public WebUI/Gateway mode)
        if (cfg.desktopMode && req.method === "GET" && url.pathname === "/api/models/catalog") {
          return jsonResponse(modelManager.getCatalog(cfg.modelsDir, cfg.hfEndpoint));
        }

        if (cfg.desktopMode && req.method === "POST" && url.pathname === "/api/models/download") {
          let body: { packId?: string; hfEndpoint?: string; hfToken?: string };
          try {
            body = (await req.json()) as typeof body;
          } catch {
            return errorResponse("Invalid JSON body", 400, "invalid_request_error");
          }
          const packId = (body.packId ?? "qwen-4step").trim();
          const hfEndpoint = (body.hfEndpoint?.trim() || cfg.hfEndpoint).replace(/\/+$/, "");
          if (body.hfEndpoint?.trim()) {
            saveDesktopUserConfig({ hfEndpoint }, cfg.dataDir);
            cfg.hfEndpoint = hfEndpoint;
          }
          try {
            modelManager.startDownload({
              packId,
              modelsDir: cfg.modelsDir,
              hfEndpoint,
              hfToken: body.hfToken?.trim() || process.env.HF_TOKEN?.trim() || undefined,
              onComplete: async () => {
                await reloadLocalEngines();
              },
            });
            return jsonResponse({ ok: true, state: modelManager.getState() });
          } catch (err) {
            return errorResponse(err instanceof Error ? err.message : String(err), 409, "conflict_error");
          }
        }

        if (cfg.desktopMode && req.method === "POST" && url.pathname === "/api/models/download/cancel") {
          const cancelled = modelManager.cancelDownload();
          return jsonResponse({ ok: true, cancelled, state: modelManager.getState() });
        }

        if (cfg.desktopMode && req.method === "GET" && url.pathname === "/api/models/download/stream") {
          const encoder = new TextEncoder();
          let unsubscribe: (() => void) | null = null;
          let heartbeat: ReturnType<typeof setInterval> | null = null;
          const stream = new ReadableStream<Uint8Array>({
            start(controller) {
              const send = (payload: unknown) => {
                try {
                  controller.enqueue(encoder.encode(`data: ${JSON.stringify(payload)}\n\n`));
                } catch {
                  // Stream already closed
                }
              };
              unsubscribe = modelManager.subscribe((st) => send(st));
              heartbeat = setInterval(() => {
                try {
                  controller.enqueue(encoder.encode(": ping\n\n"));
                } catch {
                  if (heartbeat) clearInterval(heartbeat);
                }
              }, 15_000);
            },
            cancel() {
              if (unsubscribe) unsubscribe();
              if (heartbeat) clearInterval(heartbeat);
            },
          });
          return new Response(stream, {
            headers: {
              "Content-Type": "text/event-stream; charset=utf-8",
              "Cache-Control": "no-cache",
              Connection: "keep-alive",
            },
          });
        }

        if (cfg.desktopMode && req.method === "DELETE" && url.pathname.startsWith("/api/models/")) {
          const packId = decodeURIComponent(url.pathname.slice("/api/models/".length));
          try {
            localVideoRunner?.unload();
            localRegistry?.unloadActive();
            localCutout?.unload();
            const res = modelManager.deletePack(packId, cfg.modelsDir);
            await reloadLocalEngines();
            return jsonResponse({
              ok: true,
              packId,
              deletedPaths: res.deletedPaths,
              modelsInstalled: cfg.modelsInstalled,
            });
          } catch (err) {
            return errorResponse(err instanceof Error ? err.message : String(err), 400, "invalid_request_error");
          }
        }

        if (cfg.desktopMode && req.method === "POST" && url.pathname === "/api/models/storage") {
          let body: { modelsDir?: string; outputDir?: string; hfEndpoint?: string };
          try {
            body = (await req.json()) as typeof body;
          } catch {
            return errorResponse("Invalid JSON body", 400, "invalid_request_error");
          }
          if (modelManager.getState().active) {
            return errorResponse("下载进行中，无法更改模型目录，请先暂停下载", 409, "conflict_error");
          }
          try {
            const patch: { modelsDir?: string; outputDir?: string; hfEndpoint?: string } = {};
            if (typeof body.modelsDir === "string" && body.modelsDir.trim()) {
              const target = path.resolve(body.modelsDir.trim());
              fs.mkdirSync(target, { recursive: true });
              patch.modelsDir = target;
            }
            if (typeof body.outputDir === "string" && body.outputDir.trim()) {
              const target = path.resolve(body.outputDir.trim());
              fs.mkdirSync(target, { recursive: true });
              patch.outputDir = target;
            }
            if (typeof body.hfEndpoint === "string" && body.hfEndpoint.trim()) {
              const ep = body.hfEndpoint.trim().replace(/\/+$/, "");
              if (!/^https?:\/\//i.test(ep)) {
                throw new Error("镜像地址必须以 http:// 或 https:// 开头");
              }
              patch.hfEndpoint = ep;
            }
            saveDesktopUserConfig(patch, cfg.dataDir);
            await reloadLocalEngines();
            return jsonResponse({
              ok: true,
              modelsDir: cfg.modelsDir,
              outputDir: cfg.outputRootDir,
              hfEndpoint: cfg.hfEndpoint,
              modelsInstalled: cfg.modelsInstalled,
              presets: listPresets().map((p) => ({ id: p.id, label: p.label, family: p.family })),
            });
          } catch (err) {
            return errorResponse(err instanceof Error ? err.message : String(err), 400, "invalid_request_error");
          }
        }

        if (req.method === "GET" && url.pathname === "/api/cluster/workers") {
          if (!isAdmin) return errorResponse("Not found", 404, "not_found_error");
          const wsProto = cfg.publicBaseUrl.startsWith("https://") ? "wss://" : "ws://";
          const wsHost = cfg.publicBaseUrl.replace(/^https?:\/\//, "").replace(/\/+$/, "");
          const gatewayWsUrl = `${wsProto}${wsHost}/ws/worker`;
          const baseCluster = hub
            ? hub.getClusterStatus()
            : {
                onlineWorkers: 1,
                activeSchedulableWorkers: 1,
                reconnectingWorkers: 0,
                queuedJobs: localRegistry!.getActiveDriver().status().queuedJobs,
                totalCompletedJobs: 0,
                totalImages: 0,
                avgRttMs: 0,
                graceMs: 0,
                workers: [
                  {
                    workerId: "local-standalone",
                    sessionId: "local",
                    state: "online",
                    draining: false,
                    gpuName: "Local Vulkan GPU",
                    vramTotalMb: null,
                    vramUsedMb: null,
                    platform: process.platform,
                    arch: process.arch,
                    modelsLoaded: localRegistry!.getActiveDriver().status().modelsLoaded,
                    activeModelId: localRegistry!.getActiveDescriptor().id,
                    activeJobId: null,
                    queuedJobs: localRegistry!.getActiveDriver().status().queuedJobs,
                    pendingJobs: 0,
                    rttMs: 0,
                    connectedAt: Date.now(),
                    uptimeSec: Math.floor(process.uptime()),
                    lastSeenAgoMs: 0,
                    completedJobs: 0,
                    failedJobs: 0,
                    totalImages: 0,
                    avgJobMs: null,
                    resumeCount: 0,
                    outboxSize: 0,
                    presets: localRegistry!.listPresets().map((p) => p.id),
                  },
                ],
              };
          const persisted = history.getClusterStats();
          const mergedWorkers = baseCluster.workers.map((w) => {
            const p = persisted.perWorker[w.workerId];
            if (!p) return w;
            return {
              ...w,
              completedJobs: Math.max(w.completedJobs, p.completedJobs),
              failedJobs: Math.max(w.failedJobs, p.failedJobs),
              totalImages: Math.max(w.totalImages, p.totalImages),
              avgJobMs: w.avgJobMs ?? p.avgJobMs,
            };
          });
          return jsonResponse({
            role: cfg.role,
            gatewayWsUrl,
            maxStorageMb: cfg.maxStorageMb,
            gatewayHost: hostMetrics.sample(),
            ...baseCluster,
            totalCompletedJobs: Math.max(baseCluster.totalCompletedJobs, persisted.totalCompletedJobs),
            totalImages: Math.max(baseCluster.totalImages, persisted.totalImages),
            workers: mergedWorkers,
          });
        }

        if (req.method === "POST" && url.pathname.startsWith("/api/cluster/workers/")) {
          if (!isAdmin) return errorResponse("Not found", 404, "not_found_error");
          if (!hub) {
            return errorResponse("Per-node actions require gateway mode", 400);
          }
          const rest = url.pathname.slice("/api/cluster/workers/".length);
          const slashIdx = rest.lastIndexOf("/");
          if (slashIdx <= 0) return errorResponse("Invalid worker action path", 400);
          const workerId = decodeURIComponent(rest.slice(0, slashIdx));
          const action = rest.slice(slashIdx + 1);

          if (action === "unload") {
            const ok = hub.unloadWorker(workerId);
            return ok
              ? jsonResponse({ ok: true, workerId, cluster: hub.getClusterStatus() })
              : errorResponse(`Worker '${workerId}' not found`, 404, "not_found_error");
          }
          if (action === "drain") {
            const body = (await req.json().catch(() => ({}))) as { draining?: boolean };
            const ok = hub.setWorkerDraining(workerId, Boolean(body.draining));
            return ok
              ? jsonResponse({ ok: true, workerId, draining: Boolean(body.draining), cluster: hub.getClusterStatus() })
              : errorResponse(`Worker '${workerId}' not found`, 404, "not_found_error");
          }
          if (action === "reconnect") {
            const ok = hub.dropWorkerConnection(workerId);
            return ok
              ? jsonResponse({ ok: true, workerId, message: "Physical socket dropped; logical session awaiting resume" })
              : errorResponse(`Worker '${workerId}' not online`, 404, "not_found_error");
          }
          return errorResponse(`Unknown worker action: ${action}`, 400);
        }

        if (req.method === "GET" && url.pathname === "/openapi.json") {
          const allPresets = listPresets();
          const presets = isTrial ? allPresets.filter((p) => trialManager.isModelAllowedForTrial(p.id)) : allPresets;
          const rawAvailableLoras = hub ? hub.getClusterStatus().availableLoras : listLocalLoras(cfg.loraDir);
          const loraCatalog = resolveLoraCatalog(rawAvailableLoras, presets);
          return jsonResponse(
            buildOpenApiSpec(cfg.publicBaseUrl, presets, loraCatalog, {
              publicTrial: cfg.publicTrialEnabled,
              trialPointsPerKey: cfg.trialPointsPerKey,
              trialVideoCostPoints: cfg.trialVideoCostPoints,
              trialLlmQuotaPerKey: cfg.trialLlmQuotaPerKey,
              trialTtlHours: cfg.trialTtlHours,
              trialAgentPowBaseBits: cfg.trialAgentPowBaseBits,
            })
          );
        }

        if (req.method === "GET" && url.pathname === "/v1/loras") {
          const allPresets = listPresets();
          const presets = isTrial ? allPresets.filter((p) => trialManager.isModelAllowedForTrial(p.id)) : allPresets;
          const rawAvailableLoras = hub ? hub.getClusterStatus().availableLoras : listLocalLoras(cfg.loraDir);
          const loraCatalog = resolveLoraCatalog(rawAvailableLoras, presets);
          return jsonResponse({
            object: "list",
            selection_guide: buildLoraAgentGuide(loraCatalog),
            data: loraCatalog,
          });
        }

        if (req.method === "GET" && url.pathname === "/v1/models") {
          const allPresets = listPresets();
          const presets = isTrial ? allPresets.filter((p) => trialManager.isModelAllowedForTrial(p.id)) : allPresets;
          const rawAvailableLoras = hub ? hub.getClusterStatus().availableLoras : listLocalLoras(cfg.loraDir);
          const loraCatalog = resolveLoraCatalog(rawAvailableLoras, presets);
          return jsonResponse({
            object: "list",
            data: presets.map((p) => {
              const supportsLora = supportsRuntimeStyleLora(p);
              return {
                id: p.id,
                object: "model",
                owned_by: isAdmin ? (hub ? `cluster-${p.family}` : `local-${p.family}`) : "ncnn-studio",
                label: p.label,
                family: p.family,
                default_steps: p.defaultSteps,
                supports_runtime_lora: supportsLora,
                available_loras: supportsLora
                  ? loraCatalog.filter((l) => l.compatible_models.includes(p.id)).map((l) => l.id)
                  : [],
              };
            }),
          });
        }

        // Studio History & Gallery API
        if (req.method === "GET" && url.pathname === "/api/events") {
          const encoder = new TextEncoder();
          let cleanup: (() => void) | null = null;
          const stream = new ReadableStream<Uint8Array>({
            start(controller) {
              const send = (chunk: string) => {
                try {
                  controller.enqueue(encoder.encode(chunk));
                } catch {
                  cleanup?.();
                }
              };
              send(`: connected\n\n`);
              const unsub = history.subscribe((ev) => {
                if (!isAdmin && ev.ownerId !== ownerId) return;
                const payload = isAdmin
                  ? ev
                  : {
                      ...ev,
                      record: ev.record ? sanitizeHistoryRecordForPublic(ev.record) : ev.record,
                    };
                send(`event: history\ndata: ${JSON.stringify(payload)}\n\n`);
              });
              const heartbeat = setInterval(() => {
                send(`: ping ${Date.now()}\n\n`);
              }, 20_000);
              cleanup = () => {
                if (!cleanup) return;
                cleanup = null;
                clearInterval(heartbeat);
                unsub();
                try {
                  controller.close();
                } catch {
                  // already closed
                }
              };
              req.signal.addEventListener("abort", () => cleanup?.(), { once: true });
            },
            cancel() {
              cleanup?.();
            },
          });
          return new Response(stream, {
            headers: {
              "Content-Type": "text/event-stream; charset=utf-8",
              "Cache-Control": "no-cache, no-transform",
              Connection: "keep-alive",
              "X-Accel-Buffering": "no",
            },
          });
        }

        if (req.method === "GET" && url.pathname === "/api/history") {
          const limit = Math.max(1, Math.min(500, Number(url.searchParams.get("limit") ?? 100) || 100));
          const offset = Math.max(0, Number(url.searchParams.get("offset") ?? 0) || 0);
          const q = url.searchParams.get("q") ?? undefined;
          const filters = {
            ownerId: ownerFilter,
            boardId: url.searchParams.get("boardId")?.trim() || undefined,
            favorite: url.searchParams.get("favorite") === "1" || url.searchParams.get("favorite") === "true" ? true : undefined,
            model: url.searchParams.get("model")?.trim() || undefined,
            source: url.searchParams.get("source")?.trim() || undefined,
            lora: url.searchParams.get("lora")?.trim() || undefined,
          };
          const rawItems = history.list(limit, offset, q, filters);
          const items = isAdmin ? rawItems : rawItems.map(sanitizeHistoryRecordForPublic);
          const stats = history.count(q, filters);
          return jsonResponse({
            items,
            total: stats.total,
            totalImages: stats.totalImages,
            offset,
            limit,
            hasMore: offset + items.length < stats.total,
          });
        }

        if (req.method === "GET" && url.pathname.startsWith("/api/history/") && url.pathname.endsWith("/lineage")) {
          const id = decodeURIComponent(url.pathname.slice("/api/history/".length, -"/lineage".length));
          const lineage = history.getLineage(id, ownerFilter);
          if (!lineage.current) {
            return errorResponse("History record not found", 404, "not_found_error");
          }
          return jsonResponse(
            isAdmin
              ? lineage
              : {
                  targetId: lineage.targetId,
                  ancestors: lineage.ancestors.map(sanitizeHistoryRecordForPublic),
                  current: sanitizeHistoryRecordForPublic(lineage.current),
                  descendants: lineage.descendants.map(sanitizeHistoryRecordForPublic),
                }
          );
        }

        // Single-task lookup by Task ID (for AI Agents & Studio deep linking)
        if (
          req.method === "GET" &&
          (url.pathname.startsWith("/v1/tasks/") ||
            (url.pathname.startsWith("/api/history/") && !url.pathname.slice("/api/history/".length).includes("/")))
        ) {
          const prefix = url.pathname.startsWith("/v1/tasks/") ? "/v1/tasks/" : "/api/history/";
          const id = decodeURIComponent(url.pathname.slice(prefix.length)).trim();
          const rawRec = id ? history.getById(id, ownerFilter) : null;
          if (!rawRec) {
            return errorResponse("Task not found", 404, "not_found_error");
          }
          const rec = isAdmin ? rawRec : sanitizeHistoryRecordForPublic(rawRec);
          const baseOrigin = (cfg.publicBaseUrl || url.origin).replace(/\/+$/, "");
          const imageUrls = rec.files.map((f) => `${baseOrigin}/files/${f}`);
          const refUrls = rec.refFiles.map((f) => `${baseOrigin}/files/refs/${f}`);
          return jsonResponse({
            ...rec,
            task_id: rec.id,
            image_urls: imageUrls,
            ref_urls: refUrls,
            items: rec.items.map((it) => ({
              ...it,
              url: `${baseOrigin}/files/${it.file}`,
            })),
          });
        }

        // Studio v2 Recipes API
        if (req.method === "GET" && url.pathname === "/api/recipes") {
          return jsonResponse({ items: history.listRecipes(ownerFilter) });
        }

        if (req.method === "POST" && url.pathname === "/api/recipes") {
          let body: Record<string, unknown>;
          try {
            body = (await req.json()) as Record<string, unknown>;
          } catch {
            return errorResponse("Invalid JSON body", 400, "invalid_request_error");
          }
          try {
            const saved = history.saveRecipe({
              id: typeof body.id === "string" ? body.id : undefined,
              ownerId,
              name: String(body.name ?? ""),
              description: typeof body.description === "string" ? body.description : undefined,
              model: String(body.model ?? ""),
              prompt: typeof body.prompt === "string" ? body.prompt : undefined,
              negativePrompt: typeof body.negativePrompt === "string" ? body.negativePrompt : undefined,
              size: typeof body.size === "string" ? body.size : undefined,
              steps: typeof body.steps === "number" ? body.steps : null,
              cfg: typeof body.cfg === "number" ? body.cfg : null,
              loraPath: typeof body.loraPath === "string" ? body.loraPath : null,
              loraScale: typeof body.loraScale === "number" ? body.loraScale : null,
              srScale: typeof body.srScale === "number" ? body.srScale : 0,
              srCreativity: typeof body.srCreativity === "number" ? body.srCreativity : 4,
              transparent: Boolean(body.transparent),
            });
            return jsonResponse({ ok: true, item: saved }, 201);
          } catch (err) {
            return errorResponse(err instanceof Error ? err.message : String(err), 400, "invalid_request_error");
          }
        }

        if (req.method === "DELETE" && url.pathname.startsWith("/api/recipes/")) {
          const id = decodeURIComponent(url.pathname.slice("/api/recipes/".length));
          const deleted = history.deleteRecipe(id, ownerFilter);
          return deleted
            ? jsonResponse({ ok: true, id })
            : errorResponse("Recipe not found", 404, "not_found_error");
        }

        // Studio v2 Boards (Collections) API
        if (req.method === "GET" && url.pathname === "/api/boards") {
          return jsonResponse({ items: history.listBoards(ownerFilter) });
        }

        if (req.method === "POST" && url.pathname === "/api/boards") {
          let body: { name?: string; color?: string };
          try {
            body = (await req.json()) as typeof body;
          } catch {
            return errorResponse("Invalid JSON body", 400, "invalid_request_error");
          }
          try {
            const item = history.createBoard(String(body.name ?? ""), body.color, ownerId);
            return jsonResponse({ ok: true, item }, 201);
          } catch (err) {
            return errorResponse(err instanceof Error ? err.message : String(err), 400, "invalid_request_error");
          }
        }

        if (req.method === "POST" && url.pathname.startsWith("/api/boards/") && url.pathname.endsWith("/items")) {
          const boardId = decodeURIComponent(url.pathname.slice("/api/boards/".length, -"/items".length));
          let body: { generationId?: string };
          try {
            body = (await req.json()) as typeof body;
          } catch {
            return errorResponse("Invalid JSON body", 400, "invalid_request_error");
          }
          const genId = String(body.generationId ?? "").trim();
          if (!genId) return errorResponse("generationId is required", 400, "invalid_request_error");
          const ok = history.addToBoard(boardId, genId, ownerFilter);
          return ok
            ? jsonResponse({ ok: true, boardId, generationId: genId })
            : errorResponse("Board or generation not found", 404, "not_found_error");
        }

        if (req.method === "DELETE" && url.pathname.startsWith("/api/boards/")) {
          const rest = url.pathname.slice("/api/boards/".length);
          const itemIdx = rest.indexOf("/items/");
          if (itemIdx > 0) {
            const boardId = decodeURIComponent(rest.slice(0, itemIdx));
            const genId = decodeURIComponent(rest.slice(itemIdx + "/items/".length));
            const removed = history.removeFromBoard(boardId, genId, ownerFilter);
            return jsonResponse({ ok: true, boardId, generationId: genId, removed });
          }
          const boardId = decodeURIComponent(rest);
          const deleted = history.deleteBoard(boardId, ownerFilter);
          return deleted
            ? jsonResponse({ ok: true, id: boardId })
            : errorResponse("Board not found", 404, "not_found_error");
        }

        // Studio v2 PNG Info metadata parser (supports ncnn-image-studio JSON + A1111/Forge text chunks)
        if (req.method === "POST" && url.pathname === "/api/png-info") {
          const ct = (req.headers.get("content-type") || "").toLowerCase();
          let imgBuf: Buffer;
          try {
            if (ct.includes("application/json")) {
              const body = (await req.json()) as { image_url?: string; image?: string };
              const ref = (body.image_url || body.image || "").trim();
              if (!ref) return errorResponse("Missing image_url or image", 400, "invalid_request_error");
              imgBuf = await resolveImageInputToBuffer(ref, {
                allowLocalFiles: isAdmin ? cfg.allowLocalRefFiles : false,
                localRefRoot: cfg.localRefRoot,
                allowRemoteUrls: isAdmin ? cfg.allowRemoteRefUrls : false,
                staticDir: cfg.staticDir,
                dataDir: cfg.dataDir,
                publicBaseUrl: cfg.publicBaseUrl,
                canAccessStaticFile: (b, f) => history.canAccessMediaFile(b, f, ownerId, isAdmin),
              });
            } else {
              const form = await req.formData();
              const entry = form.get("file") ?? form.get("image");
              if (!(entry instanceof Blob) || entry.size === 0) {
                return errorResponse("Missing uploaded PNG file", 400, "invalid_request_error");
              }
              if (entry.size > MAX_UPLOAD_FILE_BYTES) {
                return errorResponse("Uploaded file exceeds 20 MB limit", 413, "invalid_request_error");
              }
              imgBuf = Buffer.from(await entry.arrayBuffer());
            }
          } catch (err) {
            return errorResponse(err instanceof Error ? err.message : String(err), 400, "invalid_request_error");
          }
          return jsonResponse(parsePngMetadata(imgBuf));
        }

        // Studio v2 Unified Asset Hub API (Characters / Scenes / Props / Styles with @mentions & voiceId)
        if (req.method === "GET" && url.pathname === "/api/studio-assets") {
          const kind = url.searchParams.get("kind") ?? undefined;
          const q = url.searchParams.get("q") ?? undefined;
          return jsonResponse({ items: history.listStudioAssets(kind, q, ownerFilter) });
        }

        if (req.method === "GET" && url.pathname.startsWith("/api/studio-assets/")) {
          const id = decodeURIComponent(url.pathname.slice("/api/studio-assets/".length));
          const item = history.getStudioAsset(id, ownerFilter);
          return item
            ? jsonResponse({ item })
            : errorResponse("Asset not found", 404, "not_found_error");
        }

        if (req.method === "POST" && url.pathname === "/api/studio-assets") {
          let body: Record<string, unknown>;
          try {
            body = (await req.json()) as Record<string, unknown>;
          } catch {
            return errorResponse("Invalid JSON body", 400, "invalid_request_error");
          }
          try {
            const item = history.saveStudioAsset({
              id: typeof body.id === "string" ? body.id : undefined,
              ownerId,
              name: typeof body.name === "string" ? body.name : undefined,
              kind: typeof body.kind === "string" ? (body.kind as "character" | "scene" | "prop" | "style") : undefined,
              description: typeof body.description === "string" ? body.description : undefined,
              imageUrl: typeof body.imageUrl === "string" ? body.imageUrl : undefined,
              extraImages: Array.isArray(body.extraImages) ? body.extraImages.map(String) : undefined,
              voiceId:
                body.voiceId === undefined
                  ? undefined
                  : (typeof body.voiceId === "string" ? body.voiceId : null),
              promptSnippet: typeof body.promptSnippet === "string" ? body.promptSnippet : undefined,
              tags: Array.isArray(body.tags) ? body.tags.map(String) : undefined,
            });
            return jsonResponse({ ok: true, item }, 201);
          } catch (err) {
            return errorResponse(err instanceof Error ? err.message : String(err), 400, "invalid_request_error");
          }
        }

        if (req.method === "DELETE" && url.pathname.startsWith("/api/studio-assets/")) {
          const id = decodeURIComponent(url.pathname.slice("/api/studio-assets/".length));
          const deleted = history.deleteStudioAsset(id, ownerFilter);
          return deleted
            ? jsonResponse({ ok: true, id })
            : errorResponse("Asset not found", 404, "not_found_error");
        }

        // Studio v2 Projects & Storyboards API
        if (req.method === "GET" && url.pathname === "/api/projects") {
          const series = url.searchParams.get("series") ?? undefined;
          return jsonResponse({ items: history.listProjects(series, ownerFilter) });
        }

        if (req.method === "GET" && url.pathname.startsWith("/api/projects/")) {
          const id = decodeURIComponent(url.pathname.slice("/api/projects/".length));
          const item = history.getProject(id, ownerFilter);
          return item
            ? jsonResponse({ item })
            : errorResponse("Project not found", 404, "not_found_error");
        }

        if (req.method === "POST" && url.pathname === "/api/projects") {
          let body: Record<string, unknown>;
          try {
            body = (await req.json()) as Record<string, unknown>;
          } catch {
            return errorResponse("Invalid JSON body", 400, "invalid_request_error");
          }
          try {
            const item = history.saveProject({
              id: typeof body.id === "string" ? body.id : undefined,
              ownerId,
              name: String(body.name ?? ""),
              series: typeof body.series === "string" ? body.series : undefined,
              description: typeof body.description === "string" ? body.description : undefined,
              aspectRatio: typeof body.aspectRatio === "string" ? body.aspectRatio : undefined,
              defaultModel: typeof body.defaultModel === "string" ? body.defaultModel : undefined,
              shots: Array.isArray(body.shots) ? (body.shots as import("./history").StoryboardShot[]) : undefined,
            });
            return jsonResponse({ ok: true, item }, 201);
          } catch (err) {
            return errorResponse(err instanceof Error ? err.message : String(err), 400, "invalid_request_error");
          }
        }

        if (req.method === "DELETE" && url.pathname.startsWith("/api/projects/")) {
          const id = decodeURIComponent(url.pathname.slice("/api/projects/".length));
          const deleted = history.deleteProject(id, ownerFilter);
          return deleted
            ? jsonResponse({ ok: true, id })
            : errorResponse("Project not found", 404, "not_found_error");
        }

        // Studio v2 LoRA User Metadata & Custom Cover Overrides (A1111/Forge-Neo pattern)
        if (req.method === "GET" && url.pathname === "/api/lora-overrides") {
          return jsonResponse({ items: history.listLoraOverrides() });
        }

        if (req.method === "POST" && url.pathname === "/api/lora-overrides") {
          if (!isAdmin) return errorResponse("Not found", 404, "not_found_error");
          let body: Record<string, unknown>;
          try {
            body = (await req.json()) as Record<string, unknown>;
          } catch {
            return errorResponse("Invalid JSON body", 400, "invalid_request_error");
          }
          try {
            const item = history.saveLoraOverride({
              loraId: String(body.loraId ?? ""),
              coverUrl: body.coverUrl === undefined ? undefined : (body.coverUrl ? String(body.coverUrl) : null),
              customScale:
                body.customScale === undefined
                  ? undefined
                  : (typeof body.customScale === "number" ? body.customScale : null),
              notes: typeof body.notes === "string" ? body.notes : undefined,
              triggerWords: Array.isArray(body.triggerWords) ? body.triggerWords.map(String) : undefined,
            });
            return jsonResponse({ ok: true, item });
          } catch (err) {
            return errorResponse(err instanceof Error ? err.message : String(err), 400, "invalid_request_error");
          }
        }

        if (req.method === "POST" && url.pathname.startsWith("/api/history/") && url.pathname.endsWith("/favorite")) {
          const id = url.pathname.slice("/api/history/".length, -"/favorite".length);
          const fav = history.toggleFavorite(id, ownerFilter);
          return fav !== null
            ? jsonResponse({ ok: true, id, favorite: fav })
            : errorResponse("History record not found", 404, "not_found_error");
        }

        if (req.method === "GET" && url.pathname === "/api/dashboard") {
          if (!isAdmin) return errorResponse("Not found", 404, "not_found_error");
          const gran = url.searchParams.get("granularity") as "day" | "week" | "month" | null;
          const range = url.searchParams.get("range") as "7d" | "30d" | "90d" | "all" | null;
          const worker = url.searchParams.get("worker") ?? undefined;
          return jsonResponse(
            history.getDashboardAnalytics({
              granularity: gran ?? "day",
              range: range ?? "30d",
              worker,
            })
          );
        }

        if (req.method === "GET" && url.pathname === "/api/admin/telemetry") {
          if (!isAdmin) return errorResponse("Not found", 404, "not_found_error");
          const hours = Number(url.searchParams.get("hours") ?? 24);
          return jsonResponse(telemetryStore.summarize(Number.isFinite(hours) ? hours : 24));
        }

        // Opt-in public share creation & revocation (tenant-isolated, persists 7 days independently of 24h trial purge)
        if (req.method === "POST" && url.pathname === "/api/shares") {
          let body: { history_id?: string; file_index?: number };
          try {
            body = (await req.json()) as typeof body;
          } catch {
            return errorResponse("Invalid JSON body", 400, "invalid_request_error");
          }
          const historyId = typeof body.history_id === "string" ? body.history_id.trim() : "";
          if (!historyId) {
            return errorResponse("history_id is required", 400, "invalid_request_error");
          }
          const share = shareStore.createOrGetShare({
            history,
            staticDir: cfg.staticDir,
            historyId,
            fileIndex: typeof body.file_index === "number" ? body.file_index : 0,
            ownerId: authCtx.ownerId,
            isAdmin,
          });
          if (!share) {
            return errorResponse("Generation output not found or not accessible", 404, "not_found_error");
          }
          const origin = (cfg.publicBaseUrl || url.origin).replace(/\/+$/, "");
          if (cfg.telemetryEnabled) {
            telemetryStore.ingest(
              { event: "share_create", path: "/api/shares", model: share.model },
              clientIp,
              req.headers.get("user-agent") ?? ""
            );
          }
          return jsonResponse(
            {
              ok: true,
              token: share.token,
              share_url: `${origin}/s/${share.token}`,
              media_url: `${origin}/s/${share.token}/media`,
              expires_at: share.expiresAt,
            },
            201
          );
        }

        if (req.method === "DELETE" && url.pathname.startsWith("/api/shares/")) {
          const token = decodeURIComponent(url.pathname.slice("/api/shares/".length));
          const ok = shareStore.revokeShare(token, authCtx.ownerId, isAdmin);
          return ok
            ? jsonResponse({ ok: true, token })
            : errorResponse("Share link not found", 404, "not_found_error");
        }

        if (req.method === "POST" && url.pathname === "/api/3dbox/generate-scene") {
          let body: Record<string, unknown> = {};
          try {
            body = (await req.json()) as Record<string, unknown>;
          } catch {
            return errorResponse("Invalid JSON body", 400, "invalid_request_error");
          }
          const description = typeof body.description === "string" ? body.description : "";
          if (isTrial && authCtx.trialId) {
            trialManager.consumeLlmQuota(authCtx.trialId, "llm_3d", description.length);
          }
          try {
            const scene = await generate3DBoxSceneWithDeepSeek({
              description,
              aspect: typeof body.aspect === "string" ? body.aspect : undefined,
            });
            return jsonResponse(scene);
          } catch (err) {
            const rawErr = err instanceof Error ? err.message : String(err);
            return errorResponse(isAdmin ? rawErr : sanitizePublicError(rawErr), 400, "scene_generation_error");
          }
        }

        if (req.method === "POST" && url.pathname === "/api/optimize-prompt") {
          const body = (await req.json()) as {
            prompt?: string;
            negative_prompt?: string;
            aspect?: string;
            model?: string;
            model_id?: string;
            model_family?: string;
            language?: "zh" | "en";
            transparent?: boolean;
            has_control_image?: boolean;
            web_search?: boolean;
            images?: string[];
          };
          const rawPromptStr = String(body.prompt ?? "");
          if (isTrial && authCtx.trialId) {
            trialManager.consumeLlmQuota(authCtx.trialId, "llm_opt", rawPromptStr.length);
          }
          const resolvedRefDataUrls: string[] = [];
          if (Array.isArray(body.images)) {
            for (const raw of body.images.slice(0, isTrial ? cfg.trialMaxRefImages : 6)) {
              if (typeof raw !== "string") continue;
              const trimmed = raw.trim();
              if (!trimmed) continue;
              if (trimmed.startsWith("data:image/")) {
                resolvedRefDataUrls.push(trimmed);
                continue;
              }
              try {
                const buf = await resolveImageInputToBuffer(trimmed, {
                  allowLocalFiles: isAdmin ? cfg.allowLocalRefFiles : false,
                  localRefRoot: cfg.localRefRoot,
                  allowRemoteUrls: isAdmin ? cfg.allowRemoteRefUrls : false,
                  staticDir: cfg.staticDir,
                  dataDir: cfg.dataDir,
                  publicBaseUrl: cfg.publicBaseUrl,
                  canAccessStaticFile: (b, f) => history.canAccessMediaFile(b, f, ownerId, isAdmin),
                });
                const fmt = detectMediaFormat(buf);
                const mime = fmt?.kind === "image" ? fmt.mime : "image/png";
                resolvedRefDataUrls.push(`data:${mime};base64,${buf.toString("base64")}`);
              } catch {
                // skip unreadable or malformed image reference instead of sending invalid URL to DeepSeek
              }
            }
          }
          const refCount = resolvedRefDataUrls.length;
          const t0 = performance.now();
          const activePreset = getActivePreset();
          try {
            const result = await optimizePromptWithDeepSeek({
              prompt: String(body.prompt ?? ""),
              negativePrompt: body.negative_prompt,
              aspect: body.aspect,
              modelId: body.model_id ?? activePreset.id,
              modelFamily: body.model_family ?? activePreset.family,
              modelLabel: body.model ?? activePreset.label,
              language: body.language === "en" ? "en" : "zh",
              transparent: Boolean(body.transparent),
              hasControlImage: Boolean(body.has_control_image),
              enableWebSearch: body.web_search !== false,
              refImageDataUrls: resolvedRefDataUrls.length > 0 ? resolvedRefDataUrls : undefined,
            });
            if (result.usage) {
              history.recordOptimizerUsage({
                ...result.usage,
                refCount,
                status: "done",
              });
            }
            return jsonResponse(result);
          } catch (err) {
            history.recordOptimizerUsage({
              model: loadDeepSeekSettings()?.model ?? "deepseek-flash",
              promptTokens: 0,
              completionTokens: 0,
              reasoningTokens: 0,
              cacheHitTokens: 0,
              cacheMissTokens: 0,
              totalTokens: 0,
              refCount,
              durationMs: Math.round(performance.now() - t0),
              costCny: 0,
              status: "error",
              errorMessage: err instanceof Error ? err.message : String(err),
            });
            throw err;
          }
        }

        if (req.method === "POST" && url.pathname === "/api/optimize-video-prompt") {
          const body = (await req.json()) as {
            prompt?: string;
            model?: string;
            mode?: "t2va" | "fl2va" | "ref2va";
            frames?: number;
            resolution?: string;
            language?: "zh" | "en";
            first_frame_url?: string;
            last_frame_url?: string;
            ref_image_urls?: string[];
            has_ref_audio?: boolean;
            previous_prompt?: string;
            feedback?: string;
            prev_shot_summary?: string;
            agent_review?: boolean;
          };
          const rawVidPrompt = String(body.prompt ?? "");
          if (isTrial && authCtx.trialId) {
            trialManager.consumeLlmQuota(authCtx.trialId, "llm_video_opt", rawVidPrompt.length);
          }
          const resolveImgToDataUrl = async (raw?: string): Promise<string | undefined> => {
            if (!raw || typeof raw !== "string") return undefined;
            const trimmed = raw.trim();
            if (!trimmed) return undefined;
            if (trimmed.startsWith("data:image/")) return trimmed;
            try {
              const buf = await resolveImageInputToBuffer(trimmed, {
                allowLocalFiles: isAdmin ? cfg.allowLocalRefFiles : false,
                localRefRoot: cfg.localRefRoot,
                allowRemoteUrls: isAdmin ? cfg.allowRemoteRefUrls : false,
                staticDir: cfg.staticDir,
                dataDir: cfg.dataDir,
                publicBaseUrl: cfg.publicBaseUrl,
                canAccessStaticFile: (b, f) => history.canAccessMediaFile(b, f, ownerId, isAdmin),
              });
              const fmt = detectMediaFormat(buf);
              const mime = fmt?.kind === "image" ? fmt.mime : "image/png";
              return `data:${mime};base64,${buf.toString("base64")}`;
            } catch {
              return undefined;
            }
          };
          const firstFrameDataUrl = await resolveImgToDataUrl(body.first_frame_url);
          const lastFrameDataUrl = await resolveImgToDataUrl(body.last_frame_url);
          const refImageDataUrls: string[] = [];
          if (Array.isArray(body.ref_image_urls)) {
            for (const u of body.ref_image_urls.slice(0, 5)) {
              const resolved = await resolveImgToDataUrl(u);
              if (resolved) refImageDataUrls.push(resolved);
            }
          }
          const refCount = (firstFrameDataUrl ? 1 : 0) + (lastFrameDataUrl ? 1 : 0) + refImageDataUrls.length;
          const t0 = performance.now();
          try {
            const rawMode = String(body.mode ?? "t2va").toLowerCase();
            const mode: "t2va" | "fl2va" | "ref2va" =
              rawMode === "fl2va" || rawMode === "ref2va" ? rawMode : "t2va";
            const result = await optimizeVideoPromptWithDeepSeek({
              prompt: String(body.prompt ?? ""),
              model: typeof body.model === "string" ? body.model : undefined,
              mode,
              frames: typeof body.frames === "number" ? body.frames : undefined,
              resolution: typeof body.resolution === "string" ? body.resolution : undefined,
              language: body.language === "zh" ? "zh" : "en",
              firstFrameDataUrl,
              lastFrameDataUrl,
              refImageDataUrls: refImageDataUrls.length > 0 ? refImageDataUrls : undefined,
              hasRefAudio: Boolean(body.has_ref_audio),
              previousPrompt: typeof body.previous_prompt === "string" ? body.previous_prompt : undefined,
              feedback: typeof body.feedback === "string" ? body.feedback : undefined,
              prevShotSummary: typeof body.prev_shot_summary === "string" ? body.prev_shot_summary : undefined,
              agentReview: Boolean(body.agent_review),
            });
            if (result.usage) {
              history.recordOptimizerUsage({
                ...result.usage,
                refCount,
                status: "done",
              });
            }
            return jsonResponse(result);
          } catch (err) {
            history.recordOptimizerUsage({
              model: loadDeepSeekSettings()?.model ?? "deepseek-flash",
              promptTokens: 0,
              completionTokens: 0,
              reasoningTokens: 0,
              cacheHitTokens: 0,
              cacheMissTokens: 0,
              totalTokens: 0,
              refCount,
              durationMs: Math.round(performance.now() - t0),
              costCny: 0,
              status: "error",
              errorMessage: err instanceof Error ? err.message : String(err),
            });
            throw err;
          }
        }

        if (req.method === "GET" && url.pathname === "/api/settings") {
          if (!isAdmin) return errorResponse("Not found", 404, "not_found_error");
          return jsonResponse({
            llm: getMaskedDeepSeekSettings(),
            desktopMode: cfg.desktopMode,
            authRequired: auth.enabled,
            outputDir: cfg.outputRootDir,
            modelsDir: cfg.desktopMode ? cfg.modelsDir : undefined,
            dataDir: cfg.desktopMode ? cfg.dataDir : undefined,
            hfEndpoint: cfg.desktopMode ? cfg.hfEndpoint : undefined,
            role: cfg.role,
          });
        }

        if (req.method === "POST" && url.pathname === "/api/settings") {
          if (!isAdmin) return errorResponse("Not found", 404, "not_found_error");
          let body: {
            apiKey?: string;
            clearApiKey?: boolean;
            baseUrl?: string;
            model?: string;
          };
          try {
            body = (await req.json()) as typeof body;
          } catch {
            return errorResponse("Invalid JSON body", 400, "invalid_request_error");
          }
          try {
            const llm = saveDeepSeekSettings({
              apiKey: body.apiKey,
              clearApiKey: Boolean(body.clearApiKey),
              baseUrl: body.baseUrl,
              model: body.model,
            });
            logger.info("settings", "Updated local LLM settings", {
              configured: llm.configured,
              baseUrl: llm.baseUrl,
              model: llm.model,
            });
            return jsonResponse({ ok: true, llm });
          } catch (err) {
            return errorResponse(err instanceof Error ? err.message : String(err), 400, "invalid_request_error");
          }
        }

        if (req.method === "DELETE" && url.pathname.startsWith("/api/history/")) {
          const id = url.pathname.slice("/api/history/".length);
          const deleted = history.delete(id, ownerFilter);
          return deleted
            ? jsonResponse({ ok: true, id })
            : errorResponse("History record not found", 404, "not_found_error");
        }

        if (req.method === "POST" && url.pathname.startsWith("/api/jobs/") && url.pathname.endsWith("/cancel")) {
          const jobId = decodeURIComponent(url.pathname.slice("/api/jobs/".length, -"/cancel".length));
          if (!isAdmin) {
            const owned = history.getById(jobId, ownerId);
            if (!owned) {
              return errorResponse("Job not found", 404, "not_found_error");
            }
          }
          const cancelled = cancelActiveJob(jobId) || cancelActiveVideoJob(jobId) || cancelActiveUpscaleJob(jobId);
          return jsonResponse({ ok: true, jobId, cancelled });
        }

        if (req.method === "POST" && url.pathname === "/api/unload") {
          if (!isAdmin) return errorResponse("Not found", 404, "not_found_error");
          if (hub) {
            hub.unloadAll();
            return jsonResponse({ ok: true, cluster: hub.getClusterStatus() });
          }
          localVideoRunner?.unload();
          localRegistry!.unloadActive();
          localCutout?.unload();
          localGpuScheduler?.markUnloaded();
          return jsonResponse({ ok: true, engine: localRegistry!.getActiveDriver().status() });
        }

        if (req.method === "GET" && url.pathname.startsWith("/files/thumb/")) {
          const rawSubpath = url.pathname.slice("/files/thumb/".length);
          const target = parseThumbTarget(rawSubpath);
          if (!target) {
            return errorResponse("Invalid thumbnail filename", 400, "invalid_request_error");
          }
          const bucket = target.scope === "refs" ? "refs" : "static";
          if (!history.canAccessMediaFile(bucket, target.filename, ownerId, isAdmin)) {
            return errorResponse("Thumbnail unavailable", 404, "not_found_error");
          }
          const resolved = await sharedThumbnailEngine.resolve(cfg.staticDir, target);
          if (!resolved) {
            return errorResponse("Thumbnail unavailable", 404, "not_found_error");
          }
          return new Response(Bun.file(resolved.filePath), {
            headers: {
              "Content-Type": resolved.contentType,
              "Cache-Control": "private, max-age=604800, immutable",
              "Cross-Origin-Resource-Policy": cfg.desktopMode ? "cross-origin" : "same-origin",
              "X-Content-Type-Options": "nosniff",
              Vary: "Cookie, Authorization",
            },
          });
        }

        if (req.method === "GET" && url.pathname.startsWith("/files/refs/")) {
          const filename = path.basename(url.pathname.slice("/files/refs/".length));
          if (!SAFE_STATIC_REF_FILE_RE.test(filename)) {
            return errorResponse("Invalid reference filename", 400, "invalid_request_error");
          }
          if (!history.canAccessMediaFile("refs", filename, ownerId, isAdmin)) {
            return errorResponse("Reference file not found", 404, "not_found_error");
          }
          const file = Bun.file(path.join(cfg.staticDir, "refs", filename));
          if (!(await file.exists())) {
            return errorResponse("Reference file not found", 404, "not_found_error");
          }
          return new Response(file, {
            headers: {
              "Cache-Control": "private, max-age=604800, immutable",
              "Cross-Origin-Resource-Policy": cfg.desktopMode ? "cross-origin" : "same-origin",
              "X-Content-Type-Options": "nosniff",
              Vary: "Cookie, Authorization",
            },
          });
        }

        if (req.method === "GET" && url.pathname.startsWith("/files/")) {
          const filename = path.basename(url.pathname.slice("/files/".length));
          if (!SAFE_STATIC_FILE_RE.test(filename)) {
            return errorResponse("Invalid filename", 400, "invalid_request_error");
          }
          if (!history.canAccessMediaFile("static", filename, ownerId, isAdmin)) {
            return errorResponse("File not found", 404, "not_found_error");
          }
          const file = Bun.file(path.join(cfg.staticDir, filename));
          if (!(await file.exists())) {
            return errorResponse("File not found", 404, "not_found_error");
          }
          const baseHeaders: Record<string, string> = {
            "Cache-Control": "private, max-age=604800, immutable",
            "Cross-Origin-Resource-Policy": cfg.desktopMode ? "cross-origin" : "same-origin",
            "X-Content-Type-Options": "nosniff",
            Vary: "Cookie, Authorization",
          };
          const rangeHeader = req.headers.get("range");
          if (rangeHeader && /\.(mp4|webm)$/i.test(filename)) {
            const size = file.size;
            const m = rangeHeader.match(/^bytes=(\d*)-(\d*)$/);
            if (m) {
              const start = m[1] ? Number(m[1]) : 0;
              const end = m[2] ? Math.min(size - 1, Number(m[2])) : size - 1;
              if (start >= 0 && start <= end && end < size) {
                return new Response(file.slice(start, end + 1), {
                  status: 206,
                  headers: {
                    ...baseHeaders,
                    "Content-Type": filename.toLowerCase().endsWith(".webm") ? "video/webm" : "video/mp4",
                    "Accept-Ranges": "bytes",
                    "Content-Range": `bytes ${start}-${end}/${size}`,
                    "Content-Length": String(end - start + 1),
                  },
                });
              }
            }
          }
          if (/\.(mp4|webm)$/i.test(filename)) {
            baseHeaders["Accept-Ranges"] = "bytes";
          } else if (filename.toLowerCase().endsWith(".opus")) {
            baseHeaders["Content-Type"] = "audio/ogg; codecs=opus";
          } else if (filename.toLowerCase().endsWith(".ogg")) {
            baseHeaders["Content-Type"] = "audio/ogg";
          } else if (filename.toLowerCase().endsWith(".mp3")) {
            baseHeaders["Content-Type"] = "audio/mpeg";
          } else if (filename.toLowerCase().endsWith(".wav")) {
            baseHeaders["Content-Type"] = "audio/wav";
          } else if (filename.toLowerCase().endsWith(".bin")) {
            baseHeaders["Content-Type"] = "application/octet-stream";
          }
          return new Response(file, { headers: baseHeaders });
        }

        if (req.method === "GET" && url.pathname === "/api/logs/recent") {
          if (!isAdmin) return errorResponse("Not found", 404, "not_found_error");
          const limit = Number(url.searchParams.get("limit") ?? 200);
          const level = (url.searchParams.get("level") ?? undefined) as LogLevel | undefined;
          return jsonResponse(logger.readRecent(limit, level));
        }

        // Build request-scoped config enforcing strict tenant isolation, media ACLs, and public security bounds
        const baseEffectiveCfg = {
          ...(hub ? { ...cfg, presets: listPresets() } : cfg),
          allowLocalRefFiles: isAdmin ? cfg.allowLocalRefFiles : false,
          allowRemoteRefUrls: isAdmin ? cfg.allowRemoteRefUrls : false,
          requestScope: {
            role: authCtx.role,
            ownerId,
            isAdmin,
            trialId: authCtx.trialId,
            canAccessMedia: (bucket: "static" | "refs", filename: string) =>
              history.canAccessMediaFile(bucket, filename, ownerId, isAdmin),
            registerMedia: (bucket: "static" | "refs", filename: string) =>
              history.registerMediaFile(bucket, filename, ownerId),
          },
        };
        const effectiveCfg = baseEffectiveCfg;
        const acquireScopedEngine = (preset: EngineDescriptor) => acquireEngine(preset, isTrial);

        if (req.method === "POST" && url.pathname === "/v1/files") {
          let form: FormData;
          try {
            form = await req.formData();
          } catch {
            return errorResponse("Expected multipart/form-data with a 'file' field for POST /v1/files", 400);
          }
          const entry = form.get("file") ?? form.get("image") ?? form.get("audio");
          if (!(entry instanceof Blob) || entry.size === 0) {
            return errorResponse("Missing required non-empty file field ('file')", 400);
          }
          if (entry.size > MAX_UPLOAD_FILE_BYTES) {
            return errorResponse("Uploaded file exceeds 20 MB limit", 413, "invalid_request_error");
          }
          const buf = Buffer.from(await entry.arrayBuffer());
          const fmt = detectMediaFormat(buf);
          if (!fmt) {
            return errorResponse(
              "Unsupported file format: expected PNG, JPEG, WebP, BMP image or WAV, MP3, WebM, OGG, FLAC, M4A audio",
              400
            );
          }
          const ownerTag = isAdmin
            ? ""
            : `${crypto.createHash("sha256").update(ownerId, "utf8").digest("hex").slice(0, 8)}-`;
          const hash = crypto.createHash("sha256").update(buf).digest("hex").slice(0, 16);
          const filename = `ref-${ownerTag}${hash}.${fmt.ext}`;
          const refsDir = path.join(cfg.staticDir, "refs");
          fs.mkdirSync(refsDir, { recursive: true });
          const fullPath = path.join(refsDir, filename);
          const deduplicated = fs.existsSync(fullPath);
          if (!deduplicated) {
            fs.writeFileSync(fullPath, buf);
          }
          history.registerMediaFile("refs", filename, ownerId);
          return jsonResponse({
            id: filename,
            object: "file",
            filename,
            url: `/files/refs/${filename}`,
            bytes: buf.length,
            mime_type: fmt.mime,
            kind: fmt.kind,
            deduplicated,
            created_at: Math.floor(Date.now() / 1000),
          });
        }

        const buildUpscaleRunner = (): UpscaleRunner | null => {
          const currentUpscale = localUpscaleRunner;
          if (hub) {
            return hub.getClusterStatus().upscaleAvailable ? (opts) => hub.dispatchUpscale(opts) : null;
          }
          if (currentUpscale?.available) {
            return (opts) =>
              localGpuScheduler!.schedule(
                { id: opts.jobId || crypto.randomUUID(), kind: "upscale", priority: isTrial ? -10 : 0, signal: opts.signal },
                () => currentUpscale.upscale(opts)
              );
          }
          return null;
        };

        const runWithTrialGpuPermit = async (
          action: "image_gen" | "image_edit" | "upscale" | "cutout" | "video" | "tts",
          costOverride: number | undefined,
          streamingAware: boolean,
          exec: (scopedCfg: typeof effectiveCfg) => Promise<Response>
        ): Promise<Response> => {
          if (!isTrial || !authCtx.trialId) {
            return await exec(effectiveCfg);
          }
          const permit: TrialGpuPermit = trialManager.acquireGpuPermit(authCtx.trialId, action, costOverride);
          const scopedCfg = {
            ...effectiveCfg,
            requestScope: {
              ...effectiveCfg.requestScope,
              trialPermit: { commit: permit.commit, refund: permit.refund },
            },
          };
          try {
            const res = await exec(scopedCfg);
            if (!res.ok) {
              permit.refund();
            } else if (!streamingAware) {
              permit.commit();
            }
            return res;
          } catch (err) {
            permit.refund();
            throw err;
          }
        };

        if (req.method === "POST" && url.pathname === "/v1/images/generations") {
          let genCost = 1;
          if (isTrial) {
            try {
              const peek = (await req.clone().json()) as Record<string, unknown>;
              if (peek && typeof peek === "object") {
                const remixHit = remixCache.tryHandleTrialRemixCache({
                  body: peek,
                  ownerId: authCtx.ownerId,
                  showcaseDir,
                  cfg,
                  history,
                  isStudioClient: req.headers.get("x-client-source") === "studio",
                });
                if (remixHit) {
                  if (cfg.telemetryEnabled) {
                    telemetryStore.ingest(
                      {
                        event: "remix_cache_hit",
                        path: "/v1/images/generations",
                        model: remixHit.modelId,
                        meta: { item_id: remixHit.entryId },
                      },
                      clientIp,
                      req.headers.get("user-agent") ?? ""
                    );
                  }
                  return remixHit.response;
                }
                if (peek.sr_scale !== undefined && peek.sr_scale !== null && Number(peek.sr_scale) > 0) {
                  genCost = 2;
                }
              }
            } catch {
              // invalid JSON will be handled and refunded by handler
            }
          }
          const clusterStatus = hub ? hub.getClusterStatus() : undefined;
          const liveLoras = clusterStatus
            ? (clusterStatus.activeSchedulableWorkers > 0 ? clusterStatus.availableLoras : undefined)
            : listLocalLoras(cfg.loraDir);
          return await runWithTrialGpuPermit("image_gen", genCost, true, (scopedCfg) =>
            handleOpenAIGenerations(
              req,
              acquireScopedEngine,
              scopedCfg,
              history,
              logger,
              liveLoras,
              buildUpscaleRunner()
            )
          );
        }

        if (req.method === "POST" && url.pathname === "/v1/images/edits") {
          const clusterStatus = hub ? hub.getClusterStatus() : undefined;
          const liveLoras = clusterStatus
            ? (clusterStatus.activeSchedulableWorkers > 0 ? clusterStatus.availableLoras : undefined)
            : listLocalLoras(cfg.loraDir);
          return await runWithTrialGpuPermit("image_edit", 1, true, (scopedCfg) =>
            handleOpenAIEdits(
              req,
              acquireScopedEngine,
              scopedCfg,
              history,
              logger,
              liveLoras,
              buildUpscaleRunner()
            )
          );
        }

        if (req.method === "POST" && url.pathname === "/v1/images/upscale") {
          return await runWithTrialGpuPermit("upscale", 1, false, (scopedCfg) =>
            handleImageUpscale(req, buildUpscaleRunner(), scopedCfg, logger, history)
          );
        }

        if (req.method === "POST" && url.pathname === "/v1/images/cutout") {
          const currentCutout = localCutout;
          const runCutout: CutoutRunner | null = hub
            ? (opts) => hub.dispatchCutout(opts)
            : currentCutout
              ? (opts) =>
                  localGpuScheduler!.schedule(
                    { id: crypto.randomUUID(), kind: "cutout", priority: isTrial ? -5 : 10 },
                    () => currentCutout.cutout(opts)
                  )
              : null;
          return await runWithTrialGpuPermit("cutout", 1, false, (scopedCfg) =>
            handleImageCutout(
              req,
              runCutout,
              scopedCfg,
              logger,
              (entry) => {
                history.recordCutoutUsage(entry);
              },
              history
            )
          );
        }

        if (req.method === "POST" && url.pathname === "/v1/videos/generations") {
          const currentVideoRunner = localVideoRunner;
          const videoRunner: VideoRunner | null = hub
            ? {
                available: hub.getClusterStatus().videoAvailable,
                generate: (opts) => hub.dispatchVideoJob(opts, opts.model ?? "minimax-h3-video"),
              }
            : currentVideoRunner?.available
              ? {
                  available: true,
                  generate: (opts) =>
                    localGpuScheduler!.schedule(
                      { id: crypto.randomUUID(), kind: "video", priority: isTrial ? -15 : 0, signal: opts.signal },
                      () => currentVideoRunner.generate(opts)
                    ),
                }
              : null;
          return await runWithTrialGpuPermit("video", cfg.trialVideoCostPoints, true, (scopedCfg) =>
            handleVideoGeneration(req, scopedCfg, videoRunner, history)
          );
        }

        if (req.method === "POST" && url.pathname === "/v1/videos/concat") {
          return await handleVideoConcat(req, effectiveCfg);
        }

        if (req.method === "POST" && url.pathname === "/v1/videos/last-frame") {
          return await handleVideoLastFrame(req, effectiveCfg);
        }

        const getTtsExecutor = (): TtsExecutor | null => {
          if (hub) {
            return hub.hasTtsWorker() ? (opts) => hub.dispatchTtsJob(opts) : null;
          }
          if (localTtsRunner?.available) {
            return (opts) =>
              localGpuScheduler!.schedule(
                { id: crypto.randomUUID(), kind: "tts", priority: isTrial ? -5 : 10, signal: opts.signal },
                () => localTtsRunner.run(opts)
              );
          }
          return null;
        };

        if (req.method === "GET" && url.pathname === "/v1/audio/voices") {
          return await handleTtsVoices(req, effectiveCfg, () =>
            hub ? hub.getTtsCapabilities() : localTtsRunner?.available ? localTtsRunner.capabilities : null
          );
        }

        if (req.method === "DELETE" && url.pathname.startsWith("/v1/audio/voices/")) {
          const voiceId = url.pathname.slice("/v1/audio/voices/".length);
          return await handleDeleteTtsVoice(voiceId, effectiveCfg);
        }

        if (req.method === "POST" && url.pathname === "/v1/audio/speech") {
          return await runWithTrialGpuPermit("tts", 1, false, (scopedCfg) =>
            handleAudioSpeech(req, getTtsExecutor(), scopedCfg, logger, history)
          );
        }

        if (req.method === "POST" && url.pathname === "/v1/audio/voice-design") {
          return await runWithTrialGpuPermit("tts", 1, false, (scopedCfg) =>
            handleVoiceDesign(req, getTtsExecutor(), scopedCfg, logger, history)
          );
        }

        const runFace: FaceRunner | null = localFace
          ? (opts) => localFace!.detect(opts)
          : hub && hub.hasFaceWorker()
            ? (opts) => hub.dispatchFace(opts)
            : null;

        if (req.method === "GET" && url.pathname === "/v1/faces") {
          return handleListFaces(req, effectiveCfg, Boolean(runFace));
        }

        if (req.method === "POST" && url.pathname === "/v1/faces") {
          return await handleRegisterFace(req, runFace, effectiveCfg, logger);
        }

        if (req.method === "POST" && url.pathname === "/v1/faces/detect") {
          return await handleDetectFaces(req, runFace, effectiveCfg);
        }

        if (req.method === "POST" && url.pathname === "/v1/faces/verify") {
          return await handleVerifyFace(req, runFace, effectiveCfg, logger);
        }

        if (req.method === "POST" && url.pathname === "/v1/faces/search") {
          return await handleSearchFaces(req, runFace, effectiveCfg);
        }

        if (req.method === "GET" && url.pathname.startsWith("/v1/faces/")) {
          let faceId = "";
          try {
            faceId = decodeURIComponent(url.pathname.slice("/v1/faces/".length));
          } catch {
            return errorResponse("Invalid URL encoding in face id", 400);
          }
          return handleGetFace(faceId, effectiveCfg);
        }

        if (req.method === "PATCH" && url.pathname.startsWith("/v1/faces/")) {
          let faceId = "";
          try {
            faceId = decodeURIComponent(url.pathname.slice("/v1/faces/".length));
          } catch {
            return errorResponse("Invalid URL encoding in face id", 400);
          }
          return await handleUpdateFace(faceId, req, runFace, effectiveCfg, logger);
        }

        if (req.method === "DELETE" && url.pathname.startsWith("/v1/faces/")) {
          let faceId = "";
          try {
            faceId = decodeURIComponent(url.pathname.slice("/v1/faces/".length));
          } catch {
            return errorResponse("Invalid URL encoding in face id", 400);
          }
          return await handleDeleteFace(faceId, effectiveCfg);
        }

        if (req.method === "POST" && url.pathname === "/v1/vision/extract-contract") {
          if (isTrial && authCtx.trialId) {
            trialManager.consumeLlmQuota(authCtx.trialId, "llm_vision", 100);
          }
          return await handleExtractGarmentContract(req, effectiveCfg, logger);
        }

        if (req.method === "POST" && url.pathname === "/v1/vision/verify") {
          if (isTrial && authCtx.trialId) {
            trialManager.consumeLlmQuota(authCtx.trialId, "llm_vision", 100);
          }
          return await handleVerifyCandidateVisual(req, effectiveCfg, logger);
        }

        if (req.method === "POST" && url.pathname === "/v1/audio/voice-clone") {
          return await runWithTrialGpuPermit("tts", 1, false, (scopedCfg) =>
            handleVoiceClone(req, getTtsExecutor(), scopedCfg, logger, history)
          );
        }

        if (req.method === "POST" && url.pathname === "/v1/audio/extract-embedding") {
          return await runWithTrialGpuPermit("tts", 1, false, (scopedCfg) =>
            handleExtractEmbedding(req, getTtsExecutor(), scopedCfg, logger, history)
          );
        }

        return errorResponse(`Route not found: ${req.method} ${url.pathname}`, 404, "not_found_error");
      } catch (err) {
        if (err instanceof TrialPolicyError) {
          const extraHeaders = err.retryAfterSec ? { "Retry-After": String(err.retryAfterSec) } : undefined;
          return jsonResponse(
            { error: { message: err.message, type: err.code, code: err.status } },
            err.status,
            extraHeaders
          );
        }
        const message = err instanceof Error ? err.message : String(err);
        logger.error("http", `${req.method} ${url.pathname} failed`, { error: message });
        return errorResponse(
          resolvedAuthForError.isAdmin ? message : sanitizePublicError(message),
          500,
          "internal_error"
        );
      }
      };

      const response = await handleRequest();
      if (!response) return response;
      return applyDesktopCors(req, response);
    },
  });

  const shutdownStandalone = () => {
    localVideoRunner?.unload();
    localTtsRunner?.unload();
    localRegistry?.unloadActive();
    localCutout?.unload();
    process.exit(0);
  };
  process.on("SIGINT", shutdownStandalone);
  process.on("SIGTERM", shutdownStandalone);

  const initial = getActivePreset();
  logger.info(
    "server",
    `${cfg.role.toUpperCase()} listening on http://${server.hostname}:${server.port}`,
    {
      role: cfg.role,
      authRequired: auth.enabled,
      maxStorageMb: cfg.maxStorageMb,
      defaultModel: initial.id,
      presets: listPresets().map((p) => p.id),
      logDir,
    }
  );
}
