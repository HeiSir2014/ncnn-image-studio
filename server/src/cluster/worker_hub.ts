import crypto from "node:crypto";
import path from "node:path";
import type { ServerWebSocket } from "bun";
import type { WorkerPipelineRole } from "../config";
import type { EngineCapabilities, EngineDescriptor, EngineDriver } from "../engines/driver";
import type {
  VideoGenerateOptions,
  VideoGenerateResult,
  VideoProgressEvent,
} from "../engines/h3video_driver";
import type { TtsCapabilities, TtsRequestOptions, TtsResult } from "../engines/tts_driver";
import type { RotatingLogger } from "../logger";
import type {
  CutoutOptions,
  CutoutResult,
  EngineStatus,
  FaceDetectOptions,
  FaceDetectResult,
  GeneratedImage,
  GenerateOptions,
  GenerateResult,
  StageTimings,
  UpscaleOptions,
  UpscaleProgressEvent,
  UpscaleResult,
} from "../types";
import {
  evaluateResourceAdmission,
  WorkerResourceRejectedError,
  type ResourceAdmissionRequest,
  type ResourceAdmissionResult,
} from "./resource_guard";
import {
  decodeEnvelope,
  encodeEnvelope,
  type CutoutDispatchHeader,
  type CutoutErrorHeader,
  type CutoutMaskHeader,
  type CutoutResultHeader,
  type EnvelopeHeader,
  type FaceDispatchHeader,
  type FaceErrorHeader,
  type FaceResultHeader,
  type JobCancelHeader,
  type JobConditionHeader,
  type JobControlHeader,
  type JobDispatchHeader,
  type JobEncodeDispatchHeader,
  type JobEncodeErrorHeader,
  type JobEncodeResultHeader,
  type JobErrorHeader,
  type JobImageHeader,
  type JobRefHeader,
  type UpscaleCancelHeader,
  type UpscaleDispatchHeader,
  type UpscaleErrorHeader,
  type UpscaleProgressHeader,
  type UpscaleResultHeader,
  type VideoCancelHeader,
  type VideoDispatchHeader,
  type VideoErrorHeader,
  type VideoFrameHeader,
  type VideoProgressHeader,
  type VideoResultHeader,
  type TtsDispatchHeader,
  type TtsErrorHeader,
  type TtsRefAudioHeader,
  type TtsRefEmbeddingHeader,
  type TtsResultHeader,
  type WorkerHelloHeader,
  type WorkerPresetInfo,
  type WorkerWelcomeHeader,
} from "./protocol";

export interface WorkerSocketData {
  workerId?: string;
  sessionId?: string;
  authenticated: boolean;
}

interface OutboxItem {
  seq: number;
  header: EnvelopeHeader;
  payload?: Buffer;
}

interface PendingJob {
  jobId: string;
  modelId: string;
  expectedCount: number;
  images: GeneratedImage[];
  lastTimings: StageTimings;
  backend: string;
  resolve: (result: GenerateResult) => void;
  reject: (err: Error) => void;
  signal?: AbortSignal;
  onAbort?: () => void;
  decoupled?: boolean;
  createdAt: number;
}

interface PendingEncode {
  jobId: string;
  modelId: string;
  resolve: (result: {
    conditionKey: string;
    isEdit: boolean;
    conditionBytes: number;
    conditionUrl?: string;
    conditionData?: Buffer;
    timings: StageTimings;
    backend: string;
  }) => void;
  reject: (err: Error) => void;
  signal?: AbortSignal;
  onAbort?: () => void;
  decoupled?: boolean;
  createdAt: number;
}

interface PendingCutout {
  jobId: string;
  maskData?: Buffer;
  resolve: (result: CutoutResult) => void;
  reject: (err: Error) => void;
  signal?: AbortSignal;
  onAbort?: () => void;
  decoupled?: boolean;
  createdAt: number;
}

interface PendingUpscale {
  jobId: string;
  resolve: (result: UpscaleResult) => void;
  reject: (err: Error) => void;
  onProgress?: (ev: UpscaleProgressEvent) => void;
  signal?: AbortSignal;
  onAbort?: () => void;
  createdAt: number;
}

interface PendingVideo {
  jobId: string;
  resolve: (result: VideoGenerateResult) => void;
  reject: (err: Error) => void;
  onProgress?: (ev: VideoProgressEvent) => void;
  signal?: AbortSignal;
  onAbort?: () => void;
  createdAt: number;
}

interface PendingTts {
  jobId: string;
  resolve: (result: TtsResult) => void;
  reject: (err: Error) => void;
  signal?: AbortSignal;
  onAbort?: () => void;
  createdAt: number;
}

interface PendingFace {
  jobId: string;
  resolve: (result: FaceDetectResult) => void;
  reject: (err: Error) => void;
  timer?: ReturnType<typeof setTimeout>;
  createdAt: number;
}

interface WorkerSession {
  workerId: string;
  sessionId: string;
  state: "online" | "reconnecting";
  draining: boolean;
  ws: ServerWebSocket<WorkerSocketData> | null;
  presets: WorkerPresetInfo[];
  capabilities: EngineCapabilities;
  gpuName?: string;
  vramTotalMb?: number;
  vramUsedMb?: number;
  selfVramUsedMb?: number;
  gpuUtilPct?: number;
  gpuTempC?: number;
  gpuPowerW?: number;
  cpuUsagePct?: number;
  cpuCores?: number;
  loadAvg1m?: number;
  ramTotalMb?: number;
  ramUsedMb?: number;
  processRssMb?: number;
  diskTotalGb?: number;
  diskUsedGb?: number;
  diskFreeGb?: number;
  platform?: string;
  arch?: string;
  modelsLoaded: boolean;
  queuedJobs: number;
  activeModelId?: string;
  activeJobId?: string | null;
  controlnetAvailable: boolean;
  cutoutAvailable: boolean;
  faceAvailable: boolean;
  upscaleAvailable: boolean;
  ttsAvailable: boolean;
  ttsCapabilities?: TtsCapabilities;
  availableLoras: string[];
  workerRoles: WorkerPipelineRole[];
  lanGroup: string;
  lanUrl: string;
  connectedAt: number;
  lastSeenAt: number;
  rttMs?: number;
  completedJobs: number;
  failedJobs: number;
  totalImages: number;
  totalJobMs: number;
  ewmaJobMs: number | null;
  ewmaByModel: Map<string, number>;
  ewmaDenoiseMs: number | null;
  ewmaEncodeMs: number | null;
  ewmaCutoutMs: number | null;
  cutoutFailCooldownUntil: number;
  jobFailCooldownUntil: number;
  ewmaUpscaleMs: number | null;
  upscaleFailCooldownUntil: number;
  /** Last dispatch/progress/result timestamp of a Kandinsky-SR job on this worker. */
  lastUpscaleActivityAt: number;
  resumeCount: number;
  nextServerSeq: number;
  lastWorkerSeq: number;
  outbox: Map<number, OutboxItem>;
  pendingJobs: Map<string, PendingJob>;
  pendingEncodes: Map<string, PendingEncode>;
  pendingCutouts: Map<string, PendingCutout>;
  pendingFaces: Map<string, PendingFace>;
  pendingUpscales: Map<string, PendingUpscale>;
  pendingVideos: Map<string, PendingVideo>;
  pendingTts: Map<string, PendingTts>;
  cachedConditionKeys: Set<string>;
  graceTimer: ReturnType<typeof setTimeout> | null;
}

export function capabilitiesForFamily(family: string): EngineCapabilities {
  const f = (family || "").trim().toLowerCase();
  if (f === "zimage") {
    return {
      family: "zimage",
      maxRefImages: 0,
      supportsNegativePrompt: false,
    };
  }
  if (f === "h3image") {
    return {
      family: "h3image",
      maxRefImages: 10,
      supportsNegativePrompt: false,
      refTagFormat: "<Picture {n}>",
    };
  }
  if (f === "flux3") {
    return {
      family: "flux3",
      maxRefImages: 10,
      supportsNegativePrompt: false,
      refTagFormat: "<ref_image_{n0}>",
    };
  }
  if (f === "ideogram") {
    return {
      family: "ideogram",
      maxRefImages: 10,
      supportsNegativePrompt: false,
      refTagFormat: "image {n}",
    };
  }
  if (f === "h3video") {
    return {
      family: "h3video",
      maxRefImages: 5,
      supportsNegativePrompt: false,
    };
  }
  return {
    family: "qwen-image-2.1",
    maxRefImages: 10,
    supportsNegativePrompt: true,
    refTagFormat: "<image{n}>",
  };
}

const DEFAULT_CAPABILITIES: EngineCapabilities = capabilitiesForFamily("qwen-image-2.1");

/**
 * Short-lived or high-VRAM cluster workloads (Kandinsky-SR upscale subprocesses, H3-Video)
 * occupy nearly all of a GPU while running, and periodic ping telemetry can lag behind release
 * on legacy workers that do not push post-job pings. When the gateway knows a worker is busy
 * with our own high-VRAM workload (or within the brief post-upscale telemetry grace window),
 * a low-VRAM reading reflects expected self-occupancy rather than external starvation — let the
 * worker's GpuScheduler queue new requests instead of rejecting them.
 * RAM pressure (`insufficient_ram`) is NEVER bypassed.
 */
const UPSCALE_SELF_OWNED_GRACE_MS = 30_000;

export function shouldBypassSelfBusyVramAdmission(
  admission: ResourceAdmissionResult,
  session: {
    pendingUpscales: { size: number };
    pendingVideos?: { size: number };
    lastUpscaleActivityAt: number;
  },
  kind: ResourceAdmissionRequest["kind"] = "upscale",
  now = Date.now()
): boolean {
  if (admission.allowed || admission.code !== "insufficient_vram") return false;
  if (session.pendingUpscales.size > 0 || (session.pendingVideos?.size ?? 0) > 0) {
    return true;
  }
  // Post-upscale 30s grace window is only for legacy workers that don't push post-job pings
  // and should only bypass subsequent upscale requests, not heavy unrelated models.
  return kind === "upscale" && now - session.lastUpscaleActivityAt < UPSCALE_SELF_OWNED_GRACE_MS;
}

/** @deprecated Use `shouldBypassSelfBusyVramAdmission`. Kept for test/caller compatibility. */
export const shouldBypassUpscaleVramAdmission = shouldBypassSelfBusyVramAdmission;

export class WorkerHub {
  private readonly sessions = new Map<string, WorkerSession>();
  private readonly historicalSpeeds = new Map<string, number>();
  private readonly inflightEncodes = new Map<
    string,
    {
      promise: Promise<{
        conditionKey: string;
        isEdit: boolean;
        conditionBytes: number;
        conditionUrl?: string;
        conditionData?: Buffer;
        timings: StageTimings;
        backend: string;
      }>;
      controller: AbortController;
      waiters: number;
    }
  >();
  private readonly onJobAssigned?: (jobId: string, workerId: string) => void;
  private readonly logger?: RotatingLogger;
  private readonly graceMs: number;
  private readonly pingTimer: ReturnType<typeof setInterval>;

  constructor(opts: {
    logger?: RotatingLogger;
    graceMs?: number;
    initialNodeSpeeds?: Record<string, number>;
    onJobAssigned?: (jobId: string, workerId: string) => void;
  }) {
    this.logger = opts.logger;
    this.graceMs = Math.max(5_000, opts.graceMs ?? 90_000);
    this.onJobAssigned = opts.onJobAssigned;
    if (opts.initialNodeSpeeds) {
      for (const [wid, ms] of Object.entries(opts.initialNodeSpeeds)) {
        if (Number.isFinite(ms) && ms > 0) {
          this.historicalSpeeds.set(wid, Math.round(ms));
        }
      }
    }
    this.pingTimer = setInterval(() => this.heartbeatTick(), 15_000);
  }

  stop(): void {
    clearInterval(this.pingTimer);
    for (const s of this.sessions.values()) {
      if (s.graceTimer) clearTimeout(s.graceTimer);
      this.failAllPendingJobs(s, "Gateway shutting down");
    }
    this.sessions.clear();
  }

  private heartbeatTick(): void {
    const now = Date.now();
    for (const session of this.sessions.values()) {
      if (session.state !== "online" || !session.ws) continue;
      if (now - session.lastSeenAt > 45_000) {
        this.logger?.warn("cluster", "worker heartbeat timeout, entering reconnecting grace period", {
          workerId: session.workerId,
          sessionId: session.sessionId,
        });
        const staleWs = session.ws;
        this.markSessionReconnecting(session);
        try {
          staleWs.close(4001, "heartbeat timeout");
        } catch {
          // ignore
        }
        continue;
      }
      this.sendRaw(session, { type: "ping", ts: now, ack: session.lastWorkerSeq });
    }
  }

  private sendRaw(session: WorkerSession, header: EnvelopeHeader, payload?: Buffer): boolean {
    if (session.state !== "online" || !session.ws) return false;
    try {
      session.ws.sendBinary(encodeEnvelope(header, payload));
      return true;
    } catch {
      return false;
    }
  }

  private sendReliable(session: WorkerSession, header: EnvelopeHeader, payload?: Buffer): number {
    const seq = session.nextServerSeq++;
    const fullHeader: EnvelopeHeader = { ...header, seq, ack: session.lastWorkerSeq };
    session.outbox.set(seq, { seq, header: fullHeader, payload });
    this.sendRaw(session, fullHeader, payload);
    return seq;
  }

  private pruneOutbox(session: WorkerSession, ack?: number): void {
    if (typeof ack !== "number" || ack <= 0) return;
    for (const seq of session.outbox.keys()) {
      if (seq <= ack) {
        session.outbox.delete(seq);
      }
    }
  }

  private markSessionReconnecting(session: WorkerSession): void {
    session.ws = null;
    if (session.state === "reconnecting") return;
    session.state = "reconnecting";
    if (session.graceTimer) clearTimeout(session.graceTimer);
    session.graceTimer = setTimeout(() => {
      session.graceTimer = null;
      if (session.state !== "reconnecting") return;
      this.logger?.warn("cluster", "worker resume grace period expired, evicting session", {
        workerId: session.workerId,
        sessionId: session.sessionId,
        pendingJobs: session.pendingJobs.size,
      });
      this.failAllPendingJobs(session, `Worker '${session.workerId}' disconnected and did not resume within ${Math.round(this.graceMs / 1000)}s`);
      this.sessions.delete(session.workerId);
    }, this.graceMs);
  }

  private failAllPendingJobs(session: WorkerSession, reason: string): void {
    for (const job of session.pendingJobs.values()) {
      if (job.signal && job.onAbort) {
        job.signal.removeEventListener("abort", job.onAbort);
      }
      job.reject(new Error(reason));
    }
    session.pendingJobs.clear();
    for (const pj of session.pendingEncodes.values()) {
      if (pj.signal && pj.onAbort) {
        pj.signal.removeEventListener("abort", pj.onAbort);
      }
      pj.reject(new Error(reason));
    }
    session.pendingEncodes.clear();
    for (const cj of session.pendingCutouts.values()) {
      if (cj.signal && cj.onAbort) {
        cj.signal.removeEventListener("abort", cj.onAbort);
      }
      cj.reject(new Error(reason));
    }
    session.pendingCutouts.clear();
    for (const fj of session.pendingFaces.values()) {
      if (fj.timer) clearTimeout(fj.timer);
      fj.reject(new Error(reason));
    }
    session.pendingFaces.clear();
    for (const uj of session.pendingUpscales.values()) {
      if (uj.signal && uj.onAbort) {
        uj.signal.removeEventListener("abort", uj.onAbort);
      }
      uj.reject(new Error(reason));
    }
    session.pendingUpscales.clear();
    for (const vj of session.pendingVideos.values()) {
      if (vj.signal && vj.onAbort) {
        vj.signal.removeEventListener("abort", vj.onAbort);
      }
      vj.reject(new Error(reason));
    }
    session.pendingVideos.clear();
    for (const tj of session.pendingTts.values()) {
      if (tj.signal && tj.onAbort) {
        tj.signal.removeEventListener("abort", tj.onAbort);
      }
      tj.reject(new Error(reason));
    }
    session.pendingTts.clear();
  }

  handleOpen(_ws: ServerWebSocket<WorkerSocketData>): void {
    // Wait for worker.hello frame to bind logical session
  }

  handleClose(ws: ServerWebSocket<WorkerSocketData>, code: number, reason: string): void {
    const workerId = ws.data.workerId;
    if (!workerId) return;
    const session = this.sessions.get(workerId);
    if (!session) return;
    // Ignore close events from a superseded physical socket
    if (session.ws !== ws) return;

    this.logger?.warn("cluster", "worker physical ws closed; holding logical session for resume", {
      workerId,
      sessionId: session.sessionId,
      code,
      reason,
      pendingJobs: session.pendingJobs.size,
      graceMs: this.graceMs,
    });
    this.markSessionReconnecting(session);
  }

  handleMessage(ws: ServerWebSocket<WorkerSocketData>, raw: string | Buffer | ArrayBuffer | Uint8Array): void {
    let decoded;
    try {
      decoded = decodeEnvelope(raw);
    } catch (err) {
      this.logger?.warn("cluster", "malformed worker frame", {
        error: err instanceof Error ? err.message : String(err),
      });
      return;
    }

    const { header, payload } = decoded;
    if (header.type === "worker.hello") {
      this.onWorkerHello(ws, header as WorkerHelloHeader);
      return;
    }

    const workerId = ws.data.workerId;
    if (!workerId) return;
    const session = this.sessions.get(workerId);
    if (!session || session.ws !== ws) return;

    session.lastSeenAt = Date.now();
    this.pruneOutbox(session, typeof header.ack === "number" ? header.ack : undefined);

    if (header.type === "ping") {
      if (typeof header.modelsLoaded === "boolean") {
        if (!header.modelsLoaded && session.modelsLoaded) {
          session.cachedConditionKeys.clear();
        }
        session.modelsLoaded = header.modelsLoaded;
      }
      if (typeof header.queuedJobs === "number") session.queuedJobs = header.queuedJobs;
      if (typeof header.activeModelId === "string") session.activeModelId = header.activeModelId;
      if (typeof header.gpuName === "string") session.gpuName = header.gpuName;
      if (typeof header.vramTotalMb === "number") session.vramTotalMb = header.vramTotalMb;
      if (typeof header.vramUsedMb === "number") session.vramUsedMb = header.vramUsedMb;
      if (typeof header.selfVramUsedMb === "number") {
        session.selfVramUsedMb = header.selfVramUsedMb;
      } else if (header.modelsLoaded === true) {
        // Legacy worker does not report selfVramUsedMb; never carry over a stale 0
        // while a model is resident in VRAM.
        session.selfVramUsedMb = undefined;
      }
      if (typeof header.gpuUtilPct === "number") session.gpuUtilPct = header.gpuUtilPct;
      if (typeof header.gpuTempC === "number") session.gpuTempC = header.gpuTempC;
      if (typeof header.gpuPowerW === "number") session.gpuPowerW = header.gpuPowerW;
      if (typeof header.cpuUsagePct === "number") session.cpuUsagePct = header.cpuUsagePct;
      if (typeof header.cpuCores === "number") session.cpuCores = header.cpuCores;
      if (typeof header.loadAvg1m === "number") session.loadAvg1m = header.loadAvg1m;
      if (typeof header.ramTotalMb === "number") session.ramTotalMb = header.ramTotalMb;
      if (typeof header.ramUsedMb === "number") session.ramUsedMb = header.ramUsedMb;
      if (typeof header.processRssMb === "number") session.processRssMb = header.processRssMb;
      if (typeof header.diskTotalGb === "number") session.diskTotalGb = header.diskTotalGb;
      if (typeof header.diskUsedGb === "number") session.diskUsedGb = header.diskUsedGb;
      if (typeof header.diskFreeGb === "number") session.diskFreeGb = header.diskFreeGb;
      if (typeof header.platform === "string") session.platform = header.platform;
      if (typeof header.arch === "string") session.arch = header.arch;
      if (header.activeJobId !== undefined) session.activeJobId = header.activeJobId ? String(header.activeJobId) : null;
      if (typeof header.controlnetAvailable === "boolean") session.controlnetAvailable = header.controlnetAvailable;
      if (typeof header.cutoutAvailable === "boolean") session.cutoutAvailable = header.cutoutAvailable;
      if (typeof header.faceAvailable === "boolean") session.faceAvailable = header.faceAvailable;
      if (typeof header.upscaleAvailable === "boolean") session.upscaleAvailable = header.upscaleAvailable;
      if (typeof header.ttsAvailable === "boolean") session.ttsAvailable = header.ttsAvailable;
      if (header.ttsCapabilities && typeof header.ttsCapabilities === "object") {
        session.ttsCapabilities = header.ttsCapabilities as TtsCapabilities;
      }
      if (Array.isArray(header.availableLoras)) session.availableLoras = header.availableLoras.map(String);
      if (Array.isArray(header.workerRoles) && header.workerRoles.length > 0) {
        session.workerRoles = header.workerRoles as WorkerPipelineRole[];
      }
      if (typeof header.lanGroup === "string") session.lanGroup = header.lanGroup;
      if (typeof header.lanUrl === "string") session.lanUrl = header.lanUrl;
      this.sendRaw(session, { type: "pong", ts: header.ts ?? Date.now(), ack: session.lastWorkerSeq });
      return;
    }
    if (header.type === "pong") {
      if (typeof header.ts === "number") {
        session.rttMs = Math.max(0, Date.now() - header.ts);
      }
      return;
    }
    if (header.type === "ack") {
      return;
    }

    // Sequence deduplication for reliable worker -> gateway frames
    if (typeof header.seq === "number") {
      if (header.seq <= session.lastWorkerSeq) {
        // Already processed before reconnect; re-ack so worker can prune outbox
        this.sendRaw(session, { type: "ack", ack: session.lastWorkerSeq });
        return;
      }
      session.lastWorkerSeq = header.seq;
      this.sendRaw(session, { type: "ack", ack: session.lastWorkerSeq });
    }

    if (header.type === "job.image") {
      this.onJobImage(session, header as JobImageHeader, payload);
    } else if (header.type === "job.error") {
      this.onJobError(session, header as JobErrorHeader);
    } else if (header.type === "job.encode.result") {
      this.onJobEncodeResult(session, header as JobEncodeResultHeader, payload);
    } else if (header.type === "job.encode.error") {
      this.onJobEncodeError(session, header as JobEncodeErrorHeader);
    } else if (header.type === "cutout.mask") {
      const hdr = header as CutoutMaskHeader;
      const pending = session.pendingCutouts.get(hdr.jobId);
      if (pending) {
        pending.maskData = Buffer.from(payload);
      }
    } else if (header.type === "cutout.result") {
      this.onCutoutResult(session, header as CutoutResultHeader, payload);
    } else if (header.type === "cutout.error") {
      this.onCutoutError(session, header as CutoutErrorHeader);
    } else if (header.type === "face.result") {
      this.onFaceResult(session, header as FaceResultHeader, payload);
    } else if (header.type === "face.error") {
      this.onFaceError(session, header as FaceErrorHeader);
    } else if (header.type === "upscale.progress") {
      this.onUpscaleProgress(session, header as UpscaleProgressHeader);
    } else if (header.type === "upscale.result") {
      this.onUpscaleResult(session, header as UpscaleResultHeader, payload);
    } else if (header.type === "upscale.error") {
      this.onUpscaleError(session, header as UpscaleErrorHeader);
    } else if (header.type === "video.progress") {
      this.onVideoProgress(session, header as VideoProgressHeader);
    } else if (header.type === "video.result") {
      this.onVideoResult(session, header as VideoResultHeader, payload);
    } else if (header.type === "video.error") {
      this.onVideoError(session, header as VideoErrorHeader);
    } else if (header.type === "tts.result") {
      this.onTtsResult(session, header as TtsResultHeader, payload);
    } else if (header.type === "tts.error") {
      this.onTtsError(session, header as TtsErrorHeader);
    }
  }

  private onWorkerHello(ws: ServerWebSocket<WorkerSocketData>, hello: WorkerHelloHeader): void {
    const workerId = String(hello.workerId || "").trim();
    const sessionId = String(hello.sessionId || "").trim();
    if (!workerId || !sessionId) {
      ws.close(4002, "missing workerId or sessionId");
      return;
    }

    const existing = this.sessions.get(workerId);
    let session: WorkerSession;
    let resumed = false;

    if (existing && existing.sessionId === sessionId) {
      // Logical Session RESUME!
      resumed = true;
      if (existing.graceTimer) {
        clearTimeout(existing.graceTimer);
        existing.graceTimer = null;
      }
      if (existing.ws && existing.ws !== ws) {
        try {
          existing.ws.close(4000, "superseded by resumed connection");
        } catch {
          // ignore
        }
      }
      existing.ws = ws;
      existing.state = "online";
      existing.lastSeenAt = Date.now();
      existing.resumeCount += 1;
      existing.presets = Array.isArray(hello.presets) ? hello.presets : existing.presets;
      existing.capabilities = hello.capabilities ?? existing.capabilities;
      existing.gpuName = hello.gpuName ?? existing.gpuName;
      existing.vramTotalMb = hello.vramTotalMb ?? existing.vramTotalMb;
      existing.vramUsedMb = hello.vramUsedMb ?? existing.vramUsedMb;
      existing.selfVramUsedMb =
        typeof hello.selfVramUsedMb === "number"
          ? hello.selfVramUsedMb
          : undefined;
      existing.gpuUtilPct = hello.gpuUtilPct ?? existing.gpuUtilPct;
      existing.gpuTempC = hello.gpuTempC ?? existing.gpuTempC;
      existing.gpuPowerW = hello.gpuPowerW ?? existing.gpuPowerW;
      existing.cpuUsagePct = hello.cpuUsagePct ?? existing.cpuUsagePct;
      existing.cpuCores = hello.cpuCores ?? existing.cpuCores;
      existing.loadAvg1m = hello.loadAvg1m ?? existing.loadAvg1m;
      existing.ramTotalMb = hello.ramTotalMb ?? existing.ramTotalMb;
      existing.ramUsedMb = hello.ramUsedMb ?? existing.ramUsedMb;
      existing.processRssMb = hello.processRssMb ?? existing.processRssMb;
      existing.diskTotalGb = hello.diskTotalGb ?? existing.diskTotalGb;
      existing.diskUsedGb = hello.diskUsedGb ?? existing.diskUsedGb;
      existing.diskFreeGb = hello.diskFreeGb ?? existing.diskFreeGb;
      existing.platform = hello.platform ?? existing.platform;
      existing.arch = hello.arch ?? existing.arch;
      existing.modelsLoaded = Boolean(hello.modelsLoaded);
      existing.queuedJobs = Number(hello.queuedJobs ?? 0);
      existing.activeModelId = hello.activeModelId ?? existing.activeModelId;
      existing.activeJobId = hello.activeJobId ?? existing.activeJobId;
      existing.controlnetAvailable = Boolean(hello.controlnetAvailable);
      existing.cutoutAvailable = Boolean(hello.cutoutAvailable);
      existing.faceAvailable = Boolean(hello.faceAvailable);
      existing.upscaleAvailable = Boolean(hello.upscaleAvailable);
      existing.ttsAvailable = Boolean(hello.ttsAvailable);
      if (hello.ttsCapabilities) existing.ttsCapabilities = hello.ttsCapabilities;
      existing.availableLoras = Array.isArray(hello.availableLoras) ? hello.availableLoras : existing.availableLoras;
      existing.workerRoles =
        Array.isArray(hello.workerRoles) && hello.workerRoles.length > 0
          ? (hello.workerRoles as WorkerPipelineRole[])
          : existing.workerRoles;
      existing.lanGroup = typeof hello.lanGroup === "string" ? hello.lanGroup : existing.lanGroup;
      existing.lanUrl = typeof hello.lanUrl === "string" ? hello.lanUrl : existing.lanUrl;
      if (!existing.modelsLoaded) {
        existing.cachedConditionKeys.clear();
      }
      this.pruneOutbox(existing, Number(hello.lastServerSeq ?? 0));
      session = existing;
    } else {
      // Fresh session (new worker or restarted worker process)
      if (existing) {
        if (existing.graceTimer) clearTimeout(existing.graceTimer);
        if (existing.ws && existing.ws !== ws) {
          try {
            existing.ws.close(4000, "replaced by new worker session");
          } catch {
            // ignore
          }
        }
        this.failAllPendingJobs(existing, `Worker '${workerId}' restarted with a new session`);
      }
      session = {
        workerId,
        sessionId,
        state: "online",
        draining: false,
        ws,
        presets: Array.isArray(hello.presets) ? hello.presets : [],
        capabilities: hello.capabilities ?? DEFAULT_CAPABILITIES,
        gpuName: hello.gpuName,
        vramTotalMb: hello.vramTotalMb,
        vramUsedMb: hello.vramUsedMb,
        selfVramUsedMb:
          typeof hello.selfVramUsedMb === "number"
            ? hello.selfVramUsedMb
            : undefined,
        gpuUtilPct: hello.gpuUtilPct,
        gpuTempC: hello.gpuTempC,
        gpuPowerW: hello.gpuPowerW,
        cpuUsagePct: hello.cpuUsagePct,
        cpuCores: hello.cpuCores,
        loadAvg1m: hello.loadAvg1m,
        ramTotalMb: hello.ramTotalMb,
        ramUsedMb: hello.ramUsedMb,
        processRssMb: hello.processRssMb,
        diskTotalGb: hello.diskTotalGb,
        diskUsedGb: hello.diskUsedGb,
        diskFreeGb: hello.diskFreeGb,
        platform: hello.platform,
        arch: hello.arch,
        modelsLoaded: Boolean(hello.modelsLoaded),
        queuedJobs: Number(hello.queuedJobs ?? 0),
        activeModelId: hello.activeModelId,
        activeJobId: hello.activeJobId ?? null,
        controlnetAvailable: Boolean(hello.controlnetAvailable),
        cutoutAvailable: Boolean(hello.cutoutAvailable),
        faceAvailable: Boolean(hello.faceAvailable),
        upscaleAvailable: Boolean(hello.upscaleAvailable),
        ttsAvailable: Boolean(hello.ttsAvailable),
        ttsCapabilities: hello.ttsCapabilities,
        availableLoras: Array.isArray(hello.availableLoras) ? hello.availableLoras : [],
        workerRoles:
          Array.isArray(hello.workerRoles) && hello.workerRoles.length > 0
            ? (hello.workerRoles as WorkerPipelineRole[])
            : ["full"],
        lanGroup: typeof hello.lanGroup === "string" ? hello.lanGroup : "",
        lanUrl: typeof hello.lanUrl === "string" ? hello.lanUrl : "",
        connectedAt: Date.now(),
        lastSeenAt: Date.now(),
        completedJobs: 0,
        failedJobs: 0,
        totalImages: 0,
        totalJobMs: 0,
        ewmaJobMs: this.historicalSpeeds.get(workerId) ?? null,
        ewmaByModel: new Map(),
        ewmaDenoiseMs: null,
        ewmaEncodeMs: null,
        ewmaCutoutMs: null,
        cutoutFailCooldownUntil: 0,
        jobFailCooldownUntil: 0,
        ewmaUpscaleMs: null,
        upscaleFailCooldownUntil: 0,
        lastUpscaleActivityAt: 0,
        resumeCount: 0,
        nextServerSeq: 1,
        lastWorkerSeq: 0,
        outbox: new Map(),
        pendingJobs: new Map(),
        pendingEncodes: new Map(),
        pendingCutouts: new Map(),
        pendingFaces: new Map(),
        pendingUpscales: new Map(),
        pendingVideos: new Map(),
        pendingTts: new Map(),
        cachedConditionKeys: new Set(),
        graceTimer: null,
      };
      this.sessions.set(workerId, session);
    }

    ws.data.workerId = workerId;
    ws.data.sessionId = sessionId;

    const welcome: WorkerWelcomeHeader = {
      type: "worker.welcome",
      sessionId,
      resumed,
      lastWorkerSeq: session.lastWorkerSeq,
      graceMs: this.graceMs,
      ack: session.lastWorkerSeq,
    };
    this.sendRaw(session, welcome);

    // Replay any unacknowledged server -> worker frames (e.g. job.cancel sent during disconnect)
    if (resumed && session.outbox.size > 0) {
      const pendingOut = [...session.outbox.values()].sort((a, b) => a.seq - b.seq);
      for (const item of pendingOut) {
        if (item.seq > Number(hello.lastServerSeq ?? 0)) {
          this.sendRaw(session, { ...item.header, ack: session.lastWorkerSeq }, item.payload);
        }
      }
    }

    this.logger?.info("cluster", resumed ? "worker logical session resumed" : "worker connected", {
      workerId,
      sessionId,
      presets: session.presets.map((p) => p.id),
      pendingJobs: session.pendingJobs.size,
      replayedOutbox: resumed ? session.outbox.size : 0,
    });
  }

  private onJobImage(session: WorkerSession, header: JobImageHeader, payload: Buffer): void {
    const job = session.pendingJobs.get(header.jobId);
    if (!job) return;

    const total = Math.max(1, header.total || job.expectedCount);
    const idx = Math.max(0, Math.min(total - 1, Number(header.index ?? job.images.length)));
    // Copy payload out of WebSocket buffer so it stays valid after message handler returns
    const imgCopy = Buffer.from(payload);
    const thumbData =
      typeof header.thumbB64 === "string" && header.thumbB64.length > 0 && header.thumbB64.length <= 360_000
        ? Buffer.from(header.thumbB64, "base64")
        : undefined;
    job.images[idx] = {
      data: imgCopy,
      width: header.width,
      height: header.height,
      seed: header.seed,
      thumbData,
      thumbMime: thumbData ? (header.thumbMime ?? "image/webp") : undefined,
    };
    job.lastTimings = header.timings;
    job.backend = `${header.backend}@${session.workerId}`;
    session.activeModelId = job.modelId;
    session.modelsLoaded = true;

    const receivedCount = job.images.filter(Boolean).length;
    if (receivedCount >= total) {
      session.pendingJobs.delete(header.jobId);
      session.completedJobs += 1;
      session.jobFailCooldownUntil = 0;
      session.totalImages += receivedCount;
      const wallMs = Math.max(0, Date.now() - job.createdAt);
      session.totalJobMs += wallMs;
      // Update EWMA with pure per-image inference time (excludes queue wait)
      const pureMs = job.lastTimings?.totalMs > 0 ? job.lastTimings.totalMs : Math.max(1000, wallMs);
      const perImgMs = pureMs / Math.max(1, receivedCount);
      if (job.decoupled) {
        session.ewmaDenoiseMs =
          session.ewmaDenoiseMs === null ? perImgMs : Math.round(0.35 * perImgMs + 0.65 * session.ewmaDenoiseMs);
      } else {
        session.ewmaJobMs =
          session.ewmaJobMs === null ? perImgMs : Math.round(0.35 * perImgMs + 0.65 * session.ewmaJobMs);
        const mk = job.modelId.toLowerCase();
        const prevM = session.ewmaByModel.get(mk);
        session.ewmaByModel.set(
          mk,
          prevM === undefined ? Math.round(perImgMs) : Math.round(0.35 * perImgMs + 0.65 * prevM)
        );
        this.historicalSpeeds.set(session.workerId, session.ewmaJobMs);
      }
      if (session.activeJobId === header.jobId) session.activeJobId = null;
      if (job.signal && job.onAbort) {
        job.signal.removeEventListener("abort", job.onAbort);
      }
      job.resolve({
        images: job.images.filter(Boolean),
        timings: job.lastTimings,
        backend: job.backend,
      });
    }
  }

  private applyResourceTelemetryFromError(
    session: WorkerSession,
    header: { ramUsedMb?: number; vramUsedMb?: number; selfVramUsedMb?: number }
  ): void {
    if (typeof header.ramUsedMb === "number") session.ramUsedMb = header.ramUsedMb;
    if (typeof header.vramUsedMb === "number") session.vramUsedMb = header.vramUsedMb;
    if (typeof header.selfVramUsedMb === "number") session.selfVramUsedMb = header.selfVramUsedMb;
  }

  private evaluateSessionResources(
    s: WorkerSession,
    req: ResourceAdmissionRequest
  ): ResourceAdmissionResult {
    const admission = evaluateResourceAdmission(
      {
        ramTotalMb: s.ramTotalMb,
        ramUsedMb: s.ramUsedMb,
        processRssMb: s.processRssMb,
        vramTotalMb: s.vramTotalMb,
        vramUsedMb: s.vramUsedMb,
        selfVramUsedMb: s.selfVramUsedMb,
        gpuName: s.gpuName,
        platform: s.platform,
        modelsLoaded: s.modelsLoaded,
        activeModelId: s.activeModelId,
      },
      req
    );
    if (!admission.allowed && shouldBypassSelfBusyVramAdmission(admission, s, req.kind)) {
      return {
        ...admission,
        allowed: true,
        code: undefined,
        reason: undefined,
      };
    }
    return admission;
  }

  private onJobError(session: WorkerSession, header: JobErrorHeader): void {
    const job = session.pendingJobs.get(header.jobId);
    if (!job) return;
    session.pendingJobs.delete(header.jobId);
    if (session.activeJobId === header.jobId) session.activeJobId = null;
    if (job.signal && job.onAbort) {
      job.signal.removeEventListener("abort", job.onAbort);
    }
    if (header.resourceExhausted) {
      this.applyResourceTelemetryFromError(session, header);
      this.logger?.warn("cluster", "worker refused job due to local resource pressure", {
        jobId: header.jobId,
        workerId: session.workerId,
        message: header.message,
      });
      job.reject(new WorkerResourceRejectedError(session.workerId, header.message || "Worker resources exhausted"));
      return;
    }
    session.failedJobs += 1;
    if (!header.cancelled) {
      session.jobFailCooldownUntil = Date.now() + 60_000;
    }
    job.reject(new Error(header.message || (header.cancelled ? "cancelled" : "Worker inference failed")));
  }

  private onJobEncodeResult(session: WorkerSession, header: JobEncodeResultHeader, payload: Buffer): void {
    const pending = session.pendingEncodes.get(header.jobId);
    if (!pending) return;
    session.pendingEncodes.delete(header.jobId);
    session.activeModelId = pending.modelId;
    session.modelsLoaded = true;
    const pureMs = header.timings?.totalMs > 0 ? header.timings.totalMs : Math.max(200, Date.now() - pending.createdAt);
    session.ewmaEncodeMs =
      session.ewmaEncodeMs === null ? pureMs : Math.round(0.4 * pureMs + 0.6 * session.ewmaEncodeMs);
    if (pending.signal && pending.onAbort) {
      pending.signal.removeEventListener("abort", pending.onAbort);
    }
    this.rememberConditionKey(session, header.conditionKey);
    pending.resolve({
      conditionKey: header.conditionKey,
      isEdit: header.isEdit,
      conditionBytes: header.conditionBytes,
      conditionUrl: header.conditionUrl,
      conditionData: payload.byteLength > 0 ? Buffer.from(payload) : undefined,
      timings: header.timings,
      backend: header.backend,
    });
  }

  private onJobEncodeError(session: WorkerSession, header: JobEncodeErrorHeader): void {
    const pending = session.pendingEncodes.get(header.jobId);
    if (!pending) return;
    session.pendingEncodes.delete(header.jobId);
    if (pending.signal && pending.onAbort) {
      pending.signal.removeEventListener("abort", pending.onAbort);
    }
    if (header.resourceExhausted) {
      this.applyResourceTelemetryFromError(session, header);
      pending.reject(
        new WorkerResourceRejectedError(session.workerId, header.message || "Worker encode resources exhausted")
      );
      return;
    }
    pending.reject(new Error(header.message || (header.cancelled ? "cancelled" : "Worker encode_condition failed")));
  }

  private rememberConditionKey(session: WorkerSession, key: string): void {
    if (!key) return;
    session.cachedConditionKeys.delete(key);
    session.cachedConditionKeys.add(key);
    while (session.cachedConditionKeys.size > 16) {
      const oldest = session.cachedConditionKeys.values().next().value;
      if (!oldest) break;
      session.cachedConditionKeys.delete(oldest);
    }
  }

  private computeConditionKey(modelId: string, options: GenerateOptions): string {
    const refs = options.refImageBuffers ?? [];
    const isEdit = refs.length > 0;
    const w = options.width ?? 1024;
    const h = options.height ?? 1024;
    const hasNeg = Boolean(options.negativePrompt && options.negativePrompt.length > 0);
    const doTrueCfg = (options.guidanceScale ?? 1.0) > 1.0 && hasNeg;
    const hash = crypto.createHash("sha256");
    hash.update(modelId.toLowerCase());
    hash.update("\0");
    hash.update(isEdit ? "edit" : "t2i");
    hash.update("\0");
    hash.update(options.prompt ?? "");
    hash.update("\0");
    hash.update(doTrueCfg ? (options.negativePrompt ?? "") : "");
    hash.update("\0");
    hash.update(doTrueCfg ? "1" : "0");
    if (isEdit) {
      const condRes = Math.min(1024, Math.max(32, Math.round(Math.sqrt(w * h))));
      hash.update(`\0res=${condRes}`);
      for (const r of refs) {
        hash.update(`\0len=${r.byteLength}\0`);
        hash.update(r);
      }
    }
    return hash.digest("hex").slice(0, 24);
  }

  private onCutoutResult(session: WorkerSession, header: CutoutResultHeader, payload: Buffer): void {
    const pending = session.pendingCutouts.get(header.jobId);
    if (!pending) return;
    session.pendingCutouts.delete(header.jobId);
    if (pending.signal && pending.onAbort) {
      pending.signal.removeEventListener("abort", pending.onAbort);
    }
    session.cutoutFailCooldownUntil = 0;
    const hotMs = Math.max(
      50,
      (header.timings?.totalMs ?? (Date.now() - pending.createdAt)) - (header.timings?.loadMs ?? 0)
    );
    if (Number.isFinite(hotMs)) {
      session.ewmaCutoutMs =
        session.ewmaCutoutMs === null ? hotMs : session.ewmaCutoutMs * 0.6 + hotMs * 0.4;
    }
    const thumbData =
      typeof header.thumbB64 === "string" && header.thumbB64.length > 0 && header.thumbB64.length <= 360_000
        ? Buffer.from(header.thumbB64, "base64")
        : undefined;
    pending.resolve({
      data: Buffer.from(payload),
      contentType: header.contentType,
      maskData: header.hasMask ? (pending.maskData ?? null) : null,
      width: header.width,
      height: header.height,
      foregroundRatio: header.foregroundRatio,
      timings: header.timings,
      model: header.model,
      workerId: session.workerId,
      thumbData,
      thumbMime: thumbData ? (header.thumbMime ?? "image/webp") : undefined,
    });
  }

  private onCutoutError(session: WorkerSession, header: CutoutErrorHeader): void {
    const pending = session.pendingCutouts.get(header.jobId);
    if (!pending) return;
    session.pendingCutouts.delete(header.jobId);
    if (pending.signal && pending.onAbort) {
      pending.signal.removeEventListener("abort", pending.onAbort);
    }
    session.cutoutFailCooldownUntil = Date.now() + 60_000;
    pending.reject(new Error(header.message || "Worker cutout failed"));
  }

  private estimateCutoutSpeedMs(s: WorkerSession): number {
    if (s.ewmaCutoutMs !== null && Number.isFinite(s.ewmaCutoutMs) && s.ewmaCutoutMs > 0) {
      return s.ewmaCutoutMs;
    }
    const gpu = (s.gpuName || "").toLowerCase();
    if (/apple\s+m[1-9]|moltenvk/.test(gpu)) return 2200;
    if (/4090|4080|4070|5090|5080|5070|a100|h100|l40/.test(gpu)) return 300;
    if (/rtx|geforce|radeon\s+rx/.test(gpu)) return 850;
    return 1500;
  }

  private estimateCutoutEtaMs(s: WorkerSession): number {
    const estCutoutMs = this.estimateCutoutSpeedMs(s);
    const cutoutWaitMs = s.pendingCutouts.size * estCutoutMs;
    const activeGenJobs = s.pendingJobs.size + s.pendingEncodes.size;
    const genContentionMs = activeGenJobs > 0 ? Math.min(20_000, activeGenJobs * 5_000) : 0;
    const videoContentionMs = s.pendingVideos.size * 90_000;
    const failPenaltyMs = Date.now() < s.cutoutFailCooldownUntil ? 60_000 : 0;
    return Math.round(estCutoutMs + cutoutWaitMs + genContentionMs + videoContentionMs + failPenaltyMs + (s.rttMs ?? 20));
  }

  private getModelFamily(s: WorkerSession, modelId?: string): string {
    if (!modelId) return s.capabilities?.family || "qwen-image-2.1";
    const key = modelId.toLowerCase();
    const hit = s.presets.find((p) => p.id.toLowerCase() === key);
    return hit?.family || s.capabilities?.family || "qwen-image-2.1";
  }

  private getOnlineModelCounts(): Map<string, number> {
    const counts = new Map<string, number>();
    for (const s of this.sessions.values()) {
      if (s.state !== "online" || s.draining) continue;
      for (const p of s.presets) {
        const k = p.id.toLowerCase();
        counts.set(k, (counts.get(k) ?? 0) + 1);
      }
    }
    return counts;
  }

  private estimateNodeSpeedMs(s: WorkerSession, modelId?: string): number {
    if (modelId) {
      const mSpeed = s.ewmaByModel.get(modelId.toLowerCase());
      if (mSpeed !== undefined && Number.isFinite(mSpeed) && mSpeed > 0) {
        return mSpeed;
      }
    }
    if (s.ewmaJobMs !== null && Number.isFinite(s.ewmaJobMs) && s.ewmaJobMs > 0) {
      return s.ewmaJobMs;
    }
    const gpu = (s.gpuName || "").toLowerCase();
    // Conservative cold-start defaults when a worker has zero historical DB samples:
    // Apple Silicon unified memory is much slower than discrete desktop GPUs on 4-step DiT edits.
    if (/apple\s+m[1-9]|moltenvk/.test(gpu)) return 240_000;
    if (/rtx|geforce|a100|h100|l40|radeon\s+rx/.test(gpu)) return 35_000;
    return 90_000;
  }

  private estimateWorkerEtaMs(s: WorkerSession, modelId: string): number {
    const estJobMs = this.estimateNodeSpeedMs(s, modelId);
    const inFlight = s.pendingJobs.size + s.pendingEncodes.size;
    let queueWaitMs = 0;
    if (inFlight > 0) {
      let oldestCreatedAt = Date.now();
      for (const pj of s.pendingJobs.values()) {
        if (pj.createdAt < oldestCreatedAt) oldestCreatedAt = pj.createdAt;
      }
      const elapsed = Math.max(0, Date.now() - oldestCreatedAt);
      const runningRemain = Math.max(2_000, estJobMs - elapsed);
      queueWaitMs = runningRemain + Math.max(0, inFlight - 1) * estJobMs;
    }
    const isHot = s.modelsLoaded && s.activeModelId?.toLowerCase() === modelId.toLowerCase();
    const isApple = /apple\s+m[1-9]|moltenvk/i.test(s.gpuName || "");
    let coldPenaltyMs = 0;
    if (!isHot) {
      const targetFamily = this.getModelFamily(s, modelId);
      const activeFamily = s.modelsLoaded && s.activeModelId ? this.getModelFamily(s, s.activeModelId) : null;
      const isCrossFamilySwitch = Boolean(activeFamily && activeFamily !== targetFamily);
      if (isCrossFamilySwitch) {
        // Unloading a 10-15 GB engine family (e.g. H3-Image -> Qwen) and loading another is much heavier
        coldPenaltyMs = isApple ? 45_000 : 25_000;
      } else {
        coldPenaltyMs = isApple ? 25_000 : 8_000;
      }
    }
    // Gentle scarcity bias: if this worker holds exclusive/rarer models (e.g. Z-Image / H3-Image / H3-Video)
    // and multiple online workers can serve the requested model (e.g. Qwen), nudge general traffic toward
    // Qwen-only nodes when speeds are comparable, without starving fast GPUs when Qwen-only nodes are busy.
    let scarcityPenaltyMs = 0;
    const onlineCounts = this.getOnlineModelCounts();
    const reqCount = onlineCounts.get(modelId.toLowerCase()) ?? 1;
    if (reqCount > 1 && s.presets.some((p) => (onlineCounts.get(p.id.toLowerCase()) ?? 0) < reqCount)) {
      scarcityPenaltyMs = 6_000;
    }
    const admission = this.evaluateSessionResources(s, {
      kind: "image",
      modelId,
      modelFamily: this.getModelFamily(s, modelId),
    });
    const vramPenaltyMs = admission.pressurePenaltyMs;
    // Video generation consumes nearly full VRAM for 1-3 minutes; steer concurrent image jobs away
    const videoBusyPenaltyMs = s.pendingVideos.size * 90_000;
    const failPenaltyMs = Date.now() < s.jobFailCooldownUntil ? 60_000 : 0;
    const rttMs = s.rttMs ?? 20;
    return Math.round(
      queueWaitMs + coldPenaltyMs + scarcityPenaltyMs + vramPenaltyMs + videoBusyPenaltyMs + failPenaltyMs + estJobMs + rttMs
    );
  }

  private selectWorker(
    modelId: string,
    requiresControlNet = false,
    excludeWorkerIds?: Set<string>,
    requiredLoraName?: string,
    blockedReasons?: string[]
  ): WorkerSession | null {
    const candidates: WorkerSession[] = [];
    for (const s of this.sessions.values()) {
      if (s.state !== "online" || s.draining) continue;
      if (excludeWorkerIds?.has(s.workerId)) continue;
      if (!s.workerRoles.includes("full")) continue;
      if (requiresControlNet && !s.controlnetAvailable) continue;
      if (requiredLoraName && !s.availableLoras.includes(requiredLoraName)) continue;
      if (s.presets.length === 0 || s.presets.some((p) => p.id.toLowerCase() === modelId.toLowerCase())) {
        const admission = this.evaluateSessionResources(s, {
          kind: "image",
          modelId,
          modelFamily: this.getModelFamily(s, modelId),
          requiresControlNet,
        });
        if (!admission.allowed) {
          const msg = `${s.workerId}: ${admission.reason}`;
          blockedReasons?.push(msg);
          this.logger?.warn("cluster", "skipping worker due to insufficient RAM/VRAM", {
            workerId: s.workerId,
            modelId,
            code: admission.code,
            reason: admission.reason,
          });
          continue;
        }
        candidates.push(s);
      }
    }
    if (candidates.length === 0) return null;

    // ControlNet + multi-ref edit needs ~14.5 GB VRAM in resident mode; prefer >=15 GB GPUs when available.
    let pool = candidates;
    if (requiresControlNet) {
      const highVram = candidates.filter((s) => (s.vramTotalMb ?? 0) >= 15_000);
      if (highVram.length > 0) {
        pool = highVram;
      }
    }

    const scored = pool.map((s) => ({
      session: s,
      etaMs: this.estimateWorkerEtaMs(s, modelId),
    }));
    scored.sort((a, b) => a.etaMs - b.etaMs);
    const winner = scored[0];
    this.logger?.info("cluster", "scheduled full job via ETA routing", {
      modelId,
      requiresControlNet,
      selected: winner.session.workerId,
      etaMs: winner.etaMs,
      candidates: scored.map((c) => `${c.session.workerId}:${Math.round(c.etaMs / 1000)}s(q=${c.session.pendingJobs.size})`),
    });
    return winner.session;
  }

  private estimateEncodeEtaMs(enc: WorkerSession, isEdit: boolean): number {
    const baseMs =
      enc.ewmaEncodeMs !== null && Number.isFinite(enc.ewmaEncodeMs) && enc.ewmaEncodeMs > 0
        ? enc.ewmaEncodeMs
        : isEdit
          ? 20_000
          : 2_000;
    const inFlight = Math.max(enc.pendingEncodes.size + enc.pendingJobs.size, enc.queuedJobs);
    const queueWaitMs = inFlight * baseMs;
    const coldMs = enc.modelsLoaded ? 0 : 12_000;
    return Math.round(queueWaitMs + coldMs + baseMs + (enc.rttMs ?? 20));
  }

  private selectExecutionPlan(
    modelId: string,
    options: GenerateOptions,
    conditionKey: string,
    excludeWorkerIds?: Set<string>,
    blockedReasons?: string[]
  ):
    | { mode: "full"; worker: WorkerSession; etaMs: number }
    | { mode: "split_cached"; denoiser: WorkerSession; encoder?: WorkerSession; etaMs: number }
    | { mode: "split"; encoder: WorkerSession; denoiser: WorkerSession; sameLan: boolean; etaMs: number }
    | null {
    const hasControlImage = Boolean(options.controlImageBuffer && options.controlImageBuffer.length > 0);
    const isEdit = (options.refImageBuffers?.length ?? 0) > 0;
    const requiredLoraName = options.loraPath ? path.basename(options.loraPath) : undefined;

    if (hasControlImage) {
      const w = this.selectWorker(modelId, true, excludeWorkerIds, requiredLoraName, blockedReasons);
      return w ? { mode: "full", worker: w, etaMs: this.estimateWorkerEtaMs(w, modelId) } : null;
    }

    const supportsModel = (s: WorkerSession) =>
      s.presets.length === 0 || s.presets.some((p) => p.id.toLowerCase() === modelId.toLowerCase());
    const hasRequiredLora = (s: WorkerSession) =>
      !requiredLoraName || s.availableLoras.includes(requiredLoraName);

    const online = [...this.sessions.values()].filter(
      (s) => s.state === "online" && !s.draining && !excludeWorkerIds?.has(s.workerId) && supportsModel(s)
    );
    if (online.length === 0) return null;

    const modelFamily = this.getModelFamily(online[0], modelId);
    const filterByResources = (
      sessions: WorkerSession[],
      kind: "image" | "encode" | "denoise"
    ): WorkerSession[] => {
      const eligible: WorkerSession[] = [];
      for (const s of sessions) {
        const admission = this.evaluateSessionResources(s, {
          kind,
          modelId,
          modelFamily: this.getModelFamily(s, modelId),
        });
        if (!admission.allowed) {
          blockedReasons?.push(`${s.workerId}: ${admission.reason}`);
          this.logger?.warn("cluster", "skipping worker due to insufficient RAM/VRAM", {
            workerId: s.workerId,
            modelId,
            kind,
            code: admission.code,
            reason: admission.reason,
          });
          continue;
        }
        eligible.push(s);
      }
      return eligible;
    };

    const fullWorkers = filterByResources(
      online.filter((s) => s.workerRoles.includes("full") && hasRequiredLora(s)),
      "image"
    );
    // Decoupled (encode -> denoise) split pipeline is supported by qwen-image-2.1 (QIC1) and flux3 (FXC1)
    const supportsSplit = modelFamily === "qwen-image-2.1" || modelFamily === "flux3";
    const encodeWorkers = supportsSplit
      ? filterByResources(online.filter((s) => s.workerRoles.includes("encode")), "encode")
      : [];
    const denoiseWorkers = supportsSplit
      ? filterByResources(online.filter((s) => s.workerRoles.includes("denoise") && hasRequiredLora(s)), "denoise")
      : [];

    type PlanCandidate =
      | { mode: "full"; worker: WorkerSession; etaMs: number; label: string }
      | { mode: "split_cached"; denoiser: WorkerSession; encoder?: WorkerSession; etaMs: number; label: string }
      | { mode: "split"; encoder: WorkerSession; denoiser: WorkerSession; sameLan: boolean; etaMs: number; label: string };

    const plans: PlanCandidate[] = [];

    // 1. Evaluate full workers (e.g. 16GB+ dedicated full GPUs, or dual-role encode+full / denoise+full fallbacks)
    for (const w of fullWorkers) {
      const hasSameLanEncoder =
        w.workerRoles.includes("denoise") &&
        encodeWorkers.some(
          (e) => e.workerId !== w.workerId && Boolean(w.lanGroup) && e.lanGroup === w.lanGroup
        );
      if (hasSameLanEncoder) {
        // Dual-role denoise+full workers (e.g. 12GB GPUs) keep `full` strictly as a fallback
        // when no same-LAN encoder is online (offline or moved to another network) or when
        // the encoder stage fails; never run `full` while a same-LAN encoder is available.
        continue;
      }
      const hasSameLanDenoiser =
        w.workerRoles.includes("encode") &&
        denoiseWorkers.some(
          (d) => d.workerId !== w.workerId && Boolean(w.lanGroup) && d.lanGroup === w.lanGroup
        );
      if (hasSameLanDenoiser) {
        // Symmetrical guard for dual-role encode+full workers (e.g. Apple Silicon unified-memory
        // node paired with a discrete LAN GPU): stay dedicated to fast encoding while a same-LAN
        // denoiser can handle the requested model + LoRA, and automatically fail over to `full`
        // whenever that denoiser is offline, reconnecting, draining, or missing the model/LoRA.
        continue;
      }
      let eta = this.estimateWorkerEtaMs(w, modelId);
      // If this full worker already has conditionKey hot (condition_cache + Edit KV cache), reward cache affinity
      if (w.modelsLoaded && w.cachedConditionKeys.has(conditionKey)) {
        eta = Math.max(5_000, eta - (isEdit ? 15_000 : 3_000));
      }
      plans.push({
        mode: "full",
        worker: w,
        etaMs: Math.round(eta),
        label: `full:${w.workerId}:${Math.round(eta / 1000)}s`,
      });
    }

    // 2. Evaluate decoupled (encode -> denoise) pairs and KV-cache-hot denoise fast paths
    for (const den of denoiseWorkers) {
      const denInFlight = Math.max(den.pendingJobs.size, den.queuedJobs);
      const denPureSpeed =
        den.ewmaDenoiseMs !== null && Number.isFinite(den.ewmaDenoiseMs) && den.ewmaDenoiseMs > 0
          ? den.ewmaDenoiseMs
          : den.workerRoles.includes("full")
            ? Math.max(8_000, Math.round(this.estimateNodeSpeedMs(den) * 0.55))
            : this.estimateNodeSpeedMs(den);
      const denQueueWait = denInFlight * denPureSpeed;
      const denCold = den.modelsLoaded && den.activeModelId?.toLowerCase() === modelId.toLowerCase() ? 0 : 10_000;

      // Fast path: denoiser already has conditionKey in RAM (+ likely Edit KV cache!) -> zero encode, zero transfer
      if (den.modelsLoaded && den.cachedConditionKeys.has(conditionKey)) {
        const fastRun = Math.max(5_000, Math.round(denPureSpeed * (isEdit ? 0.65 : 0.85)));
        const eta = Math.round(denQueueWait + fastRun + (den.rttMs ?? 20));
        const fallbackEnc = encodeWorkers.find((e) => e.workerId !== den.workerId && e.lanGroup && e.lanGroup === den.lanGroup)
          ?? encodeWorkers.find((e) => e.workerId !== den.workerId);
        plans.push({
          mode: "split_cached",
          denoiser: den,
          encoder: fallbackEnc,
          etaMs: eta,
          label: `cached:${den.workerId}:${Math.round(eta / 1000)}s`,
        });
        continue;
      }

      for (const enc of encodeWorkers) {
        if (enc.workerId === den.workerId) continue;
        const sameLan = Boolean(enc.lanGroup && den.lanGroup && enc.lanGroup === den.lanGroup && enc.lanUrl);
        const encodeEta = this.estimateEncodeEtaMs(enc, isEdit);
        const transferPenalty = sameLan ? 50 : 1_500;
        // Pipeline overlap: encoding runs concurrently with denoiser's existing queue
        const startDenoiseAt = Math.max(encodeEta + transferPenalty, denQueueWait);
        const eta = Math.round(startDenoiseAt + denCold + denPureSpeed + (den.rttMs ?? 20));
        plans.push({
          mode: "split",
          encoder: enc,
          denoiser: den,
          sameLan,
          etaMs: eta,
          label: `split:${enc.workerId}->${den.workerId}(${sameLan ? "lan" : "ws"}):${Math.round(eta / 1000)}s`,
        });
      }
    }

    if (plans.length === 0) return null;
    plans.sort((a, b) => a.etaMs - b.etaMs);
    const best = plans[0];
    this.logger?.info("cluster", "selected execution plan", {
      modelId,
      isEdit,
      conditionKey: conditionKey.slice(0, 12),
      selected: best.label,
      candidates: plans.slice(0, 6).map((p) => p.label),
    });
    return best;
  }

  private canSessionExecutePreset(s: WorkerSession, presetId: string, activeSessions: WorkerSession[]): boolean {
    if (s.workerRoles.includes("full")) return true;
    if (!s.workerRoles.includes("denoise")) return false;
    const family = this.getModelFamily(s, presetId);
    if (family !== "qwen-image-2.1" && family !== "flux3") return false;
    return activeSessions.some(
      (e) =>
        e.workerId !== s.workerId &&
        e.workerRoles.includes("encode") &&
        (e.presets.length === 0 || e.presets.some((p) => p.id.toLowerCase() === presetId.toLowerCase()))
    );
  }

  listPresets(fallback: EngineDescriptor[]): EngineDescriptor[] {
    const seen = new Map<string, EngineDescriptor>();
    // Prefer presets from online, non-draining workers that can actually execute the model
    // (exclude encode-only workers when no denoise/full partner is online for that preset).
    const activeSessions = [...this.sessions.values()].filter((s) => s.state === "online" && !s.draining);
    const sourceSessions = activeSessions.length > 0 ? activeSessions : [...this.sessions.values()];
    for (const s of sourceSessions) {
      for (const p of s.presets) {
        if (activeSessions.length > 0 && !this.canSessionExecutePreset(s, p.id, activeSessions)) {
          continue;
        }
        if (!seen.has(p.id)) {
          seen.set(p.id, {
            id: p.id,
            label: p.label,
            family: p.family,
            modelDir: "",
            isTurboModel: p.isTurboModel,
            defaultSteps: p.defaultSteps,
          });
        }
      }
    }
    if (seen.size > 0) return [...seen.values()];
    return fallback;
  }

  getClusterStatus() {
    const now = Date.now();
    const workers = [...this.sessions.values()].map((s) => ({
      workerId: s.workerId,
      sessionId: s.sessionId.slice(0, 8),
      state: s.state,
      draining: s.draining,
      gpuName: s.gpuName ?? null,
      vramTotalMb: s.vramTotalMb ?? null,
      vramUsedMb: s.vramUsedMb ?? null,
      selfVramUsedMb: s.selfVramUsedMb ?? null,
      freeVramMb:
        typeof s.vramTotalMb === "number" && typeof s.vramUsedMb === "number"
          ? Math.max(0, s.vramTotalMb - s.vramUsedMb)
          : null,
      gpuUtilPct: s.gpuUtilPct ?? null,
      gpuTempC: s.gpuTempC ?? null,
      gpuPowerW: s.gpuPowerW ?? null,
      cpuUsagePct: s.cpuUsagePct ?? null,
      cpuCores: s.cpuCores ?? null,
      loadAvg1m: s.loadAvg1m ?? null,
      ramTotalMb: s.ramTotalMb ?? null,
      ramUsedMb: s.ramUsedMb ?? null,
      freeRamMb:
        typeof s.ramTotalMb === "number" && typeof s.ramUsedMb === "number"
          ? Math.max(0, s.ramTotalMb - s.ramUsedMb)
          : null,
      processRssMb: s.processRssMb ?? null,
      diskTotalGb: s.diskTotalGb ?? null,
      diskUsedGb: s.diskUsedGb ?? null,
      diskFreeGb: s.diskFreeGb ?? null,
      platform: s.platform ?? null,
      arch: s.arch ?? null,
      modelsLoaded: s.modelsLoaded,
      activeModelId: s.activeModelId ?? null,
      activeJobId: s.activeJobId ?? null,
      queuedJobs: Math.max(
        s.pendingJobs.size + s.pendingVideos.size + s.pendingCutouts.size + s.pendingEncodes.size + s.pendingTts.size,
        s.queuedJobs
      ),
      pendingJobs:
        s.pendingJobs.size + s.pendingVideos.size + s.pendingCutouts.size + s.pendingEncodes.size + s.pendingTts.size,
      rttMs: s.rttMs ?? null,
      connectedAt: s.connectedAt,
      uptimeSec: Math.max(0, Math.floor((now - s.connectedAt) / 1000)),
      lastSeenAgoMs: Math.max(0, now - s.lastSeenAt),
      completedJobs: s.completedJobs,
      failedJobs: s.failedJobs,
      totalImages: s.totalImages,
      avgJobMs: s.completedJobs > 0 ? Math.round(s.totalJobMs / s.completedJobs) : null,
      ewmaJobMs: s.ewmaJobMs !== null ? Math.round(s.ewmaJobMs) : null,
      ewmaDenoiseMs: s.ewmaDenoiseMs !== null ? Math.round(s.ewmaDenoiseMs) : null,
      estJobMs: Math.round(this.estimateNodeSpeedMs(s)),
      resumeCount: s.resumeCount,
      outboxSize: s.outbox.size,
      controlnetAvailable: s.controlnetAvailable,
      cutoutAvailable: s.cutoutAvailable,
      faceAvailable: s.faceAvailable,
      upscaleAvailable: s.upscaleAvailable,
      ttsAvailable: s.ttsAvailable,
      ttsCapabilities: s.ttsCapabilities ?? null,
      availableLoras: s.availableLoras,
      workerRoles: s.workerRoles,
      lanGroup: s.lanGroup || null,
      lanUrl: s.lanUrl || null,
      ewmaEncodeMs: s.ewmaEncodeMs !== null ? Math.round(s.ewmaEncodeMs) : null,
      cachedConditions: s.cachedConditionKeys.size,
      presets: s.presets.map((p) => p.id),
    }));
    const onlineWorkers = workers.filter((w) => w.state === "online").length;
    const activeSchedulableWorkers = workers.filter((w) => w.state === "online" && !w.draining).length;
    const reconnectingWorkers = workers.filter((w) => w.state === "reconnecting").length;
    const queuedJobs = workers.reduce((acc, w) => acc + w.queuedJobs, 0);
    const totalCompletedJobs = workers.reduce((acc, w) => acc + w.completedJobs, 0);
    const totalImages = workers.reduce((acc, w) => acc + w.totalImages, 0);
    const rtts = workers.map((w) => w.rttMs).filter((x): x is number => typeof x === "number");
    const avgRttMs = rtts.length > 0 ? Math.round(rtts.reduce((a, b) => a + b, 0) / rtts.length) : null;
    const controlnetAvailable = workers.some((w) => w.state === "online" && w.controlnetAvailable);
    const cutoutAvailable = workers.some((w) => w.state === "online" && w.cutoutAvailable);
    const faceAvailable = workers.some((w) => w.state === "online" && w.faceAvailable);
    const upscaleAvailable = workers.some((w) => w.state === "online" && w.upscaleAvailable);
    const ttsAvailable = workers.some((w) => w.state === "online" && w.ttsAvailable);
    const ttsCapabilities =
      workers.find((w) => w.state === "online" && w.ttsAvailable && w.ttsCapabilities)?.ttsCapabilities ?? null;
    const availableLoras = [
      ...new Set(
        workers
          .filter(
            (w) =>
              w.state === "online" &&
              !w.draining &&
              (w.workerRoles.includes("denoise") || w.workerRoles.includes("full"))
          )
          .flatMap((w) => w.availableLoras || [])
      ),
    ];
    const activeOnlineSessions = [...this.sessions.values()].filter((s) => s.state === "online" && !s.draining);
    const modelAvailability: Record<string, number> = {};
    for (const s of activeOnlineSessions) {
      for (const p of s.presets) {
        if (!this.canSessionExecutePreset(s, p.id, activeOnlineSessions)) continue;
        modelAvailability[p.id] = (modelAvailability[p.id] ?? 0) + 1;
      }
    }
    const videoAvailable = (modelAvailability["minimax-h3-video"] ?? 0) > 0;
    return {
      onlineWorkers,
      activeSchedulableWorkers,
      reconnectingWorkers,
      queuedJobs,
      totalCompletedJobs,
      totalImages,
      avgRttMs,
      graceMs: this.graceMs,
      controlnetAvailable,
      cutoutAvailable,
      faceAvailable,
      upscaleAvailable,
      videoAvailable,
      ttsAvailable,
      ttsCapabilities,
      availableLoras,
      modelAvailability,
      workers,
    };
  }

  unloadAll(): void {
    for (const s of this.sessions.values()) {
      this.sendReliable(s, { type: "worker.unload" });
      s.modelsLoaded = false;
      s.cachedConditionKeys.clear();
    }
  }

  unloadWorker(workerId: string): boolean {
    const s = this.sessions.get(workerId);
    if (!s) return false;
    this.sendReliable(s, { type: "worker.unload" });
    s.modelsLoaded = false;
    s.cachedConditionKeys.clear();
    return true;
  }

  setWorkerDraining(workerId: string, draining: boolean): boolean {
    const s = this.sessions.get(workerId);
    if (!s) return false;
    s.draining = draining;
    this.logger?.info("cluster", draining ? "worker set to draining mode" : "worker resumed scheduling", {
      workerId,
      draining,
    });
    return true;
  }

  dropWorkerConnection(workerId: string): boolean {
    const s = this.sessions.get(workerId);
    if (!s || !s.ws) return false;
    const ws = s.ws;
    this.markSessionReconnecting(s);
    try {
      ws.close(4098, "admin reconnect test");
    } catch {
      // ignore
    }
    return true;
  }

  /** Test helper (enabled only when QI_ALLOW_DEBUG_DROP=1): drops physical WS sockets without failing logical sessions */
  forceDropAllPhysicalSockets(): number {
    let dropped = 0;
    for (const s of this.sessions.values()) {
      if (s.ws) {
        const ws = s.ws;
        this.markSessionReconnecting(s);
        try {
          ws.close(4099, "simulated network drop");
        } catch {
          // ignore
        }
        dropped++;
      }
    }
    return dropped;
  }

  createRemoteDriver(preset: EngineDescriptor): EngineDriver {
    return {
      capabilities: capabilitiesForFamily(preset.family),
      status: (): EngineStatus => {
        const cs = this.getClusterStatus();
        return {
          backend: "remote_ws",
          modelDir: preset.id,
          queuedJobs: cs.queuedJobs,
          ready: cs.onlineWorkers > 0,
          modelsLoaded: cs.workers.some((w) => w.modelsLoaded),
          idleUnloadSec: 0,
        };
      },
      unload: () => this.unloadAll(),
      generate: (options: GenerateOptions): Promise<GenerateResult> => {
        return this.dispatchJob(preset.id, options);
      },
    };
  }

  private async dispatchJob(defaultModelId: string, options: GenerateOptions): Promise<GenerateResult> {
    const modelId = options.modelId || defaultModelId;
    const hasControlImage = Boolean(options.controlImageBuffer && options.controlImageBuffer.length > 0);
    if (options.signal?.aborted) {
      throw new Error("cancelled");
    }

    const conditionKey = this.computeConditionKey(modelId, options);
    const excludeWorkerIds = new Set<string>();
    const blockedReasons: string[] = [];
    let lastWorkerError: Error | null = null;

    for (let attempt = 0; attempt < 3; attempt++) {
      if (options.signal?.aborted) {
        throw new Error("cancelled");
      }
      const plan = this.selectExecutionPlan(modelId, options, conditionKey, excludeWorkerIds, blockedReasons);
      if (!plan) {
        if (lastWorkerError) {
          throw lastWorkerError;
        }
        if (blockedReasons.length > 0) {
          throw new Error(
            `No GPU worker with sufficient free RAM/VRAM for model '${modelId}': ${[...new Set(blockedReasons)].join("; ")}`
          );
        }
        const loraName = options.loraPath ? path.basename(options.loraPath) : undefined;
        throw new Error(
          hasControlImage
            ? `No online GPU worker with ControlNet available for model '${modelId}'`
            : loraName
              ? `No online GPU worker with LoRA '${loraName}' available for model '${modelId}'`
              : `No online GPU worker available for model '${modelId}'`
        );
      }

      if (plan.mode === "full") {
        try {
          const res = await this.dispatchToWorker(plan.worker, modelId, options);
          this.rememberConditionKey(plan.worker, conditionKey);
          return res;
        } catch (err) {
          if (err instanceof WorkerResourceRejectedError) {
            excludeWorkerIds.add(err.workerId);
            blockedReasons.push(err.message);
            continue;
          }
          const e = err instanceof Error ? err : new Error(String(err));
          if (options.signal?.aborted || e.message.toLowerCase().includes("cancel")) {
            throw e;
          }
          lastWorkerError = e;
          excludeWorkerIds.add(plan.worker.workerId);
          this.logger?.warn("cluster", "image worker failed; attempting failover to next healthy worker", {
            failedWorker: plan.worker.workerId,
            modelId,
            attempt: attempt + 1,
            error: e.message,
          });
          continue;
        }
      }

      if (plan.mode === "split_cached") {
        if (options.jobId) {
          try {
            this.onJobAssigned?.(options.jobId, plan.denoiser.workerId);
          } catch {
            // ignore DB attribution error
          }
        }
        try {
          const res = await this.dispatchToWorker(plan.denoiser, modelId, options, {
            conditionKey,
            conditionIsEdit: (options.refImageBuffers?.length ?? 0) > 0,
            conditionCachedOnWorker: true,
          });
          this.rememberConditionKey(plan.denoiser, conditionKey);
          return res;
        } catch (err) {
          if (err instanceof WorkerResourceRejectedError) {
            excludeWorkerIds.add(err.workerId);
            blockedReasons.push(err.message);
            continue;
          }
          const msg = err instanceof Error ? err.message : String(err);
          if (options.signal?.aborted || msg.toLowerCase().includes("cancel")) {
            throw err;
          }
          // Cache was evicted on denoiser; transparently fall back to split encode or full
          plan.denoiser.cachedConditionKeys.delete(conditionKey);
          this.logger?.warn("cluster", "denoiser local condition cache miss; falling back to encode->denoise", {
            denoiser: plan.denoiser.workerId,
            error: msg,
          });
          if (plan.encoder && plan.encoder.state === "online") {
            const sameLan = Boolean(
              plan.encoder.lanGroup &&
                plan.denoiser.lanGroup &&
                plan.encoder.lanGroup === plan.denoiser.lanGroup &&
                plan.encoder.lanUrl
            );
            return this.executeSplitPlan(plan.encoder, plan.denoiser, sameLan, modelId, options, conditionKey);
          }
          const fallbackFull = this.selectWorker(
            modelId,
            hasControlImage,
            excludeWorkerIds,
            options.loraPath ? path.basename(options.loraPath) : undefined,
            blockedReasons
          );
          if (fallbackFull) {
            const res = await this.dispatchToWorker(fallbackFull, modelId, options);
            this.rememberConditionKey(fallbackFull, conditionKey);
            return res;
          }
          throw err;
        }
      }

      try {
        return await this.executeSplitPlan(plan.encoder, plan.denoiser, plan.sameLan, modelId, options, conditionKey);
      } catch (err) {
        if (err instanceof WorkerResourceRejectedError) {
          excludeWorkerIds.add(err.workerId);
          blockedReasons.push(err.message);
          continue;
        }
        throw err;
      }
    }

    throw new Error(
      `No GPU worker with sufficient free RAM/VRAM for model '${modelId}': ${[...new Set(blockedReasons)].join("; ")}`
    );
  }

  private async executeSplitPlan(
    encoder: WorkerSession,
    denoiser: WorkerSession,
    sameLan: boolean,
    modelId: string,
    options: GenerateOptions,
    conditionKey: string
  ): Promise<GenerateResult> {
    const t0 = Date.now();
    const jobId = options.jobId || crypto.randomUUID();
    const encJobId = `${jobId}:enc`;
    const isEdit = (options.refImageBuffers?.length ?? 0) > 0;

    try {
      this.onJobAssigned?.(jobId, `${encoder.workerId}+${denoiser.workerId}`);
    } catch {
      // ignore
    }

    let encResult: {
      conditionKey: string;
      isEdit: boolean;
      conditionBytes: number;
      conditionUrl?: string;
      conditionData?: Buffer;
      timings: StageTimings;
      backend: string;
    };

    try {
      const flightKey = `${encoder.workerId}:${conditionKey}:${sameLan ? "lan" : "ws"}`;
      let entry = this.inflightEncodes.get(flightKey);
      if (!entry) {
        const controller = new AbortController();
        const promise = this.dispatchEncodeToWorker(
          encoder,
          encJobId,
          modelId,
          { ...options, signal: controller.signal },
          conditionKey,
          sameLan
        ).finally(() => {
          if (this.inflightEncodes.get(flightKey)?.promise === promise) {
            this.inflightEncodes.delete(flightKey);
          }
        });
        entry = { promise, controller, waiters: 0 };
        this.inflightEncodes.set(flightKey, entry);
      } else {
        this.logger?.info("cluster", "coalesced concurrent encode_condition request", {
          jobId,
          encoder: encoder.workerId,
          conditionKey: conditionKey.slice(0, 12),
          waiters: entry.waiters + 1,
        });
      }

      entry.waiters += 1;
      const curEntry = entry;
      const onCallerAbort = () => {
        curEntry.waiters = Math.max(0, curEntry.waiters - 1);
        if (curEntry.waiters === 0) {
          curEntry.controller.abort();
        }
      };
      if (options.signal) {
        if (options.signal.aborted) {
          onCallerAbort();
          throw new Error("cancelled");
        }
        options.signal.addEventListener("abort", onCallerAbort, { once: true });
      }
      try {
        encResult = await curEntry.promise;
        if (options.signal?.aborted) {
          throw new Error("cancelled");
        }
      } finally {
        if (options.signal) {
          options.signal.removeEventListener("abort", onCallerAbort);
        }
        curEntry.waiters = Math.max(0, curEntry.waiters - 1);
      }
    } catch (err) {
      if (err instanceof WorkerResourceRejectedError) {
        throw err;
      }
      const msg = err instanceof Error ? err.message : String(err);
      if (options.signal?.aborted || msg.toLowerCase().includes("cancel")) {
        throw err;
      }
      this.logger?.warn("cluster", "encoder stage failed; attempting fallback to full worker", {
        jobId,
        encoder: encoder.workerId,
        denoiser: denoiser.workerId,
        error: msg,
      });
      const requiredLoraName = options.loraPath ? path.basename(options.loraPath) : undefined;
      const denoiserEligible =
        denoiser.workerRoles.includes("full") &&
        (!requiredLoraName || denoiser.availableLoras.includes(requiredLoraName)) &&
        this.evaluateSessionResources(denoiser, {
          kind: "image",
          modelId,
          modelFamily: this.getModelFamily(denoiser, modelId),
        }).allowed;
      const fallback = denoiserEligible
        ? denoiser
        : this.selectWorker(modelId, false, undefined, requiredLoraName);
      if (fallback) {
        const res = await this.dispatchToWorker(fallback, modelId, options);
        this.rememberConditionKey(fallback, conditionKey);
        return res;
      }
      throw err;
    }

    if (options.signal?.aborted) {
      throw new Error("cancelled");
    }

    let denResult: GenerateResult;
    try {
      denResult = await this.dispatchToWorker(denoiser, modelId, options, {
        conditionKey: encResult.conditionKey || conditionKey,
        conditionIsEdit: encResult.isEdit,
        conditionUrl: encResult.conditionUrl,
        conditionData: encResult.conditionData,
      });
    } catch (err) {
      if (err instanceof WorkerResourceRejectedError) {
        throw err;
      }
      const msg = err instanceof Error ? err.message : String(err);
      if (options.signal?.aborted || msg.toLowerCase().includes("cancel")) {
        throw err;
      }
      // If direct LAN HTTP fetch was blocked (e.g. firewall), retry once via WS relay (encoder hits its warm cache in ~0ms)
      if (sameLan && msg.includes("LAN condition fetch failed")) {
        this.logger?.warn("cluster", "LAN condition fetch failed; retrying via WS relay", {
          jobId,
          encoder: encoder.workerId,
          denoiser: denoiser.workerId,
          error: msg,
        });
        const wsEnc = await this.dispatchEncodeToWorker(encoder, `${jobId}:enc2`, modelId, options, conditionKey, false);
        denResult = await this.dispatchToWorker(denoiser, modelId, options, {
          conditionKey: wsEnc.conditionKey || conditionKey,
          conditionIsEdit: wsEnc.isEdit,
          conditionData: wsEnc.conditionData,
        });
      } else {
        throw err;
      }
    }
    this.rememberConditionKey(denoiser, encResult.conditionKey || conditionKey);

    const pureTotalMs =
      (encResult.timings.totalMs > 0 || denResult.timings.totalMs > 0)
        ? Math.round((encResult.timings.totalMs || 0) + (denResult.timings.totalMs || 0))
        : Date.now() - t0;
    const mergedTimings: StageTimings = {
      visionMs: encResult.timings.visionMs || denResult.timings.visionMs,
      textEncoderMs: encResult.timings.textEncoderMs || denResult.timings.textEncoderMs,
      vaeEncoderMs: encResult.timings.vaeEncoderMs || denResult.timings.vaeEncoderMs,
      transformerMs: denResult.timings.transformerMs,
      vaeDecoderMs: denResult.timings.vaeDecoderMs,
      totalMs: pureTotalMs,
    };

    return {
      images: denResult.images,
      timings: mergedTimings,
      backend: `split(${isEdit ? "edit" : "t2i"}):${encoder.workerId}->${denoiser.workerId}`,
    };
  }

  private dispatchEncodeToWorker(
    encoder: WorkerSession,
    encJobId: string,
    modelId: string,
    options: GenerateOptions,
    conditionKey: string,
    preferLan: boolean
  ): Promise<{
    conditionKey: string;
    isEdit: boolean;
    conditionBytes: number;
    conditionUrl?: string;
    conditionData?: Buffer;
    timings: StageTimings;
    backend: string;
  }> {
    const refs = options.refImageBuffers ?? [];
    return new Promise((resolve, reject) => {
      const pending: PendingEncode = {
        jobId: encJobId,
        modelId,
        resolve,
        reject,
        signal: options.signal,
        createdAt: Date.now(),
      };

      const encodeTimeout = setTimeout(() => {
        if (encoder.pendingEncodes.delete(encJobId)) {
          this.sendReliable(encoder, { type: "job.cancel", jobId: encJobId } as JobCancelHeader);
          if (options.signal && pending.onAbort) {
            options.signal.removeEventListener("abort", pending.onAbort);
          }
          reject(new Error(`Encoder '${encoder.workerId}' timed out after 600s`));
        }
      }, 600_000);
      const origResolve = pending.resolve;
      const origReject = pending.reject;
      pending.resolve = (v) => {
        clearTimeout(encodeTimeout);
        origResolve(v);
      };
      pending.reject = (e) => {
        clearTimeout(encodeTimeout);
        origReject(e);
      };

      if (options.signal) {
        const onAbort = () => {
          clearTimeout(encodeTimeout);
          this.sendReliable(encoder, { type: "job.cancel", jobId: encJobId } as JobCancelHeader);
          if (encoder.pendingEncodes.delete(encJobId)) {
            reject(new Error("cancelled"));
          }
        };
        pending.onAbort = onAbort;
        options.signal.addEventListener("abort", onAbort, { once: true });
      }

      encoder.pendingEncodes.set(encJobId, pending);

      for (let i = 0; i < refs.length; i++) {
        const refHeader: JobRefHeader = {
          type: "job.ref",
          jobId: encJobId,
          refIndex: i,
          refTotal: refs.length,
        };
        this.sendReliable(encoder, refHeader, refs[i]);
      }

      const encHeader: JobEncodeDispatchHeader = {
        type: "job.encode.dispatch",
        jobId: encJobId,
        modelId,
        prompt: options.prompt,
        negativePrompt: options.negativePrompt,
        guidanceScale: options.guidanceScale,
        width: options.width ?? 1024,
        height: options.height ?? 1024,
        steps: options.steps,
        refCount: refs.length,
        conditionKey,
        preferLan,
      };
      this.sendReliable(encoder, encHeader);
    });
  }

  private dispatchToWorker(
    session: WorkerSession,
    modelId: string,
    options: GenerateOptions,
    precomputed?: {
      conditionKey: string;
      conditionIsEdit: boolean;
      conditionUrl?: string;
      conditionData?: Buffer;
      conditionCachedOnWorker?: boolean;
    }
  ): Promise<GenerateResult> {
    if (options.signal?.aborted) {
      return Promise.reject(new Error("cancelled"));
    }

    const jobId = options.jobId || crypto.randomUUID();
    const refs = precomputed ? [] : (options.refImageBuffers ?? []);
    const hasControlImage = Boolean(options.controlImageBuffer && options.controlImageBuffer.length > 0);
    const batch = Math.max(1, options.batch ?? 1);
    if (!precomputed) {
      try {
        this.onJobAssigned?.(jobId, session.workerId);
      } catch {
        // ignore DB attribution error
      }
    }

    return new Promise<GenerateResult>((resolve, reject) => {
      const pending: PendingJob = {
        jobId,
        modelId,
        expectedCount: batch,
        images: [],
        lastTimings: {
          visionMs: 0,
          textEncoderMs: 0,
          vaeEncoderMs: 0,
          transformerMs: 0,
          vaeDecoderMs: 0,
          totalMs: 0,
        },
        backend: `remote@${session.workerId}`,
        resolve,
        reject,
        signal: options.signal,
        decoupled: Boolean(precomputed),
        createdAt: Date.now(),
      };

      if (options.signal) {
        const onAbort = () => {
          const elapsedMs = Math.max(0, Date.now() - pending.createdAt);
          const curEst = this.estimateNodeSpeedMs(session);
          if (elapsedMs > curEst) {
            const nudged = Math.round(0.5 * elapsedMs + 0.5 * curEst);
            session.ewmaJobMs = nudged;
            this.historicalSpeeds.set(session.workerId, nudged);
          }
          this.logger?.info("cluster", "forwarding client abort as job.cancel to worker", {
            workerId: session.workerId,
            jobId,
            elapsedMs,
          });
          const cancelHeader: JobCancelHeader = {
            type: "job.cancel",
            jobId,
          };
          this.sendReliable(session, cancelHeader);
          if (session.pendingJobs.delete(jobId)) {
            reject(new Error("cancelled"));
          }
        };
        pending.onAbort = onAbort;
        options.signal.addEventListener("abort", onAbort, { once: true });
      }

      session.pendingJobs.set(jobId, pending);

      // Stream reference images only for full-mode jobs (decoupled denoise jobs receive precomputed condition instead)
      for (let i = 0; i < refs.length; i++) {
        const refHeader: JobRefHeader = {
          type: "job.ref",
          jobId,
          refIndex: i,
          refTotal: refs.length,
        };
        this.sendReliable(session, refHeader, refs[i]);
      }

      if (hasControlImage) {
        const ctrlHeader: JobControlHeader = {
          type: "job.control",
          jobId,
        };
        this.sendReliable(session, ctrlHeader, options.controlImageBuffer);
      }

      const conditionInline = Boolean(precomputed?.conditionData && precomputed.conditionData.byteLength > 0 && !precomputed.conditionUrl);
      if (conditionInline && precomputed?.conditionData) {
        const condHeader: JobConditionHeader = {
          type: "job.condition",
          jobId,
          conditionKey: precomputed.conditionKey,
          isEdit: precomputed.conditionIsEdit,
        };
        this.sendReliable(session, condHeader, precomputed.conditionData);
      }

      const dispatchHeader: JobDispatchHeader = {
        type: "job.dispatch",
        jobId,
        modelId,
        source: options.source ?? ((options.refImageBuffers?.length ?? 0) > 0 ? "openai_edit" : "openai_gen"),
        prompt: options.prompt,
        negativePrompt: options.negativePrompt,
        guidanceScale: options.guidanceScale,
        width: options.width ?? 1024,
        height: options.height ?? 1024,
        steps: options.steps,
        batch,
        seed: options.seed,
        outputFormat: options.outputFormat ?? "png",
        loraPath: options.loraPath,
        loraScale: options.loraScale,
        refCount: refs.length,
        hasControlImage,
        controlScale: options.controlScale,
        conditionKey: precomputed?.conditionKey,
        conditionIsEdit: precomputed?.conditionIsEdit,
        conditionUrl: precomputed?.conditionUrl,
        conditionInline: conditionInline || undefined,
        conditionCachedOnWorker: precomputed?.conditionCachedOnWorker,
      };
      this.sendReliable(session, dispatchHeader);
    });
  }

  async dispatchCutout(options: CutoutOptions): Promise<CutoutResult> {
    const tried = new Set<string>();
    let lastError: Error | null = null;

    for (let attempt = 0; attempt < 2; attempt++) {
      if (options.signal?.aborted) {
        throw new Error("cancelled");
      }
      const candidates: WorkerSession[] = [];
      for (const s of this.sessions.values()) {
        if (s.state !== "online" || s.draining || !s.cutoutAvailable) continue;
        if (tried.has(s.workerId)) continue;
        candidates.push(s);
      }
      if (candidates.length === 0) {
        if (lastError) throw lastError;
        throw new Error("No online GPU worker with BiRefNet cutout available");
      }

      // Schedule via heterogeneous ETA routing (calibrated cutout EWMA + queue + diffusion contention + cooldown)
      const ranked = candidates
        .map((s) => ({ session: s, etaMs: this.estimateCutoutEtaMs(s) }))
        .sort((a, b) => a.etaMs - b.etaMs);
      const chosen = ranked[0];
      const session = chosen.session;
      tried.add(session.workerId);
      this.logger?.info("cluster", "scheduled cutout via ETA routing", {
        selected: session.workerId,
        attempt: attempt + 1,
        etaMs: chosen.etaMs,
        candidates: ranked.map(
          (r) =>
            `${r.session.workerId}:${r.etaMs}ms(c=${r.session.pendingCutouts.size},g=${Math.max(r.session.pendingJobs.size, r.session.queuedJobs)})`
        ),
      });

      const jobId = attempt === 0 && options.jobId ? options.jobId : crypto.randomUUID();
      try {
        return await new Promise<CutoutResult>((resolve, reject) => {
          const pending: PendingCutout = {
            jobId,
            resolve,
            reject,
            signal: options.signal,
            createdAt: Date.now(),
          };
          if (options.signal) {
            const onAbort = () => {
              if (session.pendingCutouts.delete(jobId)) {
                reject(new Error("cancelled"));
              }
            };
            pending.onAbort = onAbort;
            options.signal.addEventListener("abort", onAbort, { once: true });
          }
          session.pendingCutouts.set(jobId, pending);

          const dispatchHdr: CutoutDispatchHeader = {
            type: "cutout.dispatch",
            jobId,
            bg: options.bg ?? "white",
            outputFormat: options.outputFormat,
            returnMask: Boolean(options.returnMask),
          };
          this.sendReliable(session, dispatchHdr, options.imageBuffer);
        });
      } catch (err) {
        lastError = err instanceof Error ? err : new Error(String(err));
        if (lastError.message === "cancelled" || options.signal?.aborted) {
          throw lastError;
        }
        this.logger?.warn("cluster", "cutout worker failed; attempting failover to next worker", {
          failedWorker: session.workerId,
          error: lastError.message,
        });
      }
    }

    throw lastError ?? new Error("Cutout dispatch failed");
  }

  private onFaceResult(session: WorkerSession, header: FaceResultHeader, payload: Buffer): void {
    const pending = session.pendingFaces.get(header.jobId);
    if (!pending) return;
    if (pending.timer) clearTimeout(pending.timer);
    session.pendingFaces.delete(header.jobId);
    try {
      const parsed = JSON.parse(payload.toString("utf8")) as FaceDetectResult;
      pending.resolve(parsed);
    } catch (err) {
      pending.reject(new Error(`Invalid face.result JSON from worker: ${err instanceof Error ? err.message : String(err)}`));
    }
  }

  private onFaceError(session: WorkerSession, header: FaceErrorHeader): void {
    const pending = session.pendingFaces.get(header.jobId);
    if (!pending) return;
    if (pending.timer) clearTimeout(pending.timer);
    session.pendingFaces.delete(header.jobId);
    pending.reject(new Error(header.message || "Worker face detection failed"));
  }

  hasFaceWorker(): boolean {
    for (const s of this.sessions.values()) {
      if (s.state === "online" && !s.draining && s.faceAvailable) return true;
    }
    return false;
  }

  async dispatchFace(options: FaceDetectOptions): Promise<FaceDetectResult> {
    const tried = new Set<string>();
    let lastError: Error | null = null;
    const timeoutMs = 30_000;

    for (let attempt = 0; attempt < 2; attempt++) {
      const candidates: WorkerSession[] = [];
      for (const s of this.sessions.values()) {
        if (s.state !== "online" || s.draining || !s.faceAvailable) continue;
        if (tried.has(s.workerId)) continue;
        candidates.push(s);
      }
      if (candidates.length === 0) {
        if (lastError) throw lastError;
        throw new Error("No online worker with dual-core FaceEngine available");
      }
      candidates.sort((a, b) => a.pendingFaces.size - b.pendingFaces.size || (a.rttMs ?? 20) - (b.rttMs ?? 20));
      const session = candidates[0];
      tried.add(session.workerId);
      const jobId = crypto.randomUUID();

      try {
        return await new Promise<FaceDetectResult>((resolve, reject) => {
          const timer = setTimeout(() => {
            if (session.pendingFaces.delete(jobId)) {
              reject(new Error(`Worker '${session.workerId}' face detection timed out after ${timeoutMs}ms`));
            }
          }, timeoutMs);
          session.pendingFaces.set(jobId, { jobId, resolve, reject, timer, createdAt: Date.now() });
          const hdr: FaceDispatchHeader = {
            type: "face.dispatch",
            jobId,
            scoreThreshold: options.scoreThreshold,
            nmsThreshold: options.nmsThreshold,
            maxFaces: options.maxFaces,
            extractEmbeddings: options.extractEmbeddings ?? true,
          };
          this.sendReliable(session, hdr, options.imageBuffer);
        });
      } catch (err) {
        lastError = err instanceof Error ? err : new Error(String(err));
        this.logger?.warn("cluster", "face worker failed; attempting failover to next worker", {
          failedWorker: session.workerId,
          error: lastError.message,
        });
      }
    }

    throw lastError ?? new Error("Face detection dispatch failed");
  }

  private onUpscaleProgress(session: WorkerSession, header: UpscaleProgressHeader): void {
    const pending = session.pendingUpscales.get(header.jobId);
    if (!pending) return;
    session.lastUpscaleActivityAt = Date.now();
    pending.onProgress?.({
      stage: header.stage,
      pct: header.pct,
      message: header.message,
    });
  }

  private onUpscaleResult(session: WorkerSession, header: UpscaleResultHeader, payload: Buffer): void {
    const pending = session.pendingUpscales.get(header.jobId);
    if (!pending) return;
    session.pendingUpscales.delete(header.jobId);
    session.lastUpscaleActivityAt = Date.now();
    if (pending.signal && pending.onAbort) {
      pending.signal.removeEventListener("abort", pending.onAbort);
    }
    const wallMs = Math.max(100, Date.now() - pending.createdAt);
    const outMp =
      header.width > 0 && header.height > 0
        ? Math.max(0.25, (header.width * header.height) / 1_000_000)
        : header.scale * header.scale;
    const msPerMp = Math.round(wallMs / outMp);
    session.ewmaUpscaleMs =
      session.ewmaUpscaleMs === null
        ? msPerMp
        : Math.round(session.ewmaUpscaleMs * 0.65 + msPerMp * 0.35);
    session.upscaleFailCooldownUntil = 0;
    const thumbData =
      typeof header.thumbB64 === "string" && header.thumbB64.length > 0 && header.thumbB64.length <= 360_000
        ? Buffer.from(header.thumbB64, "base64")
        : undefined;
    pending.resolve({
      data: Buffer.from(payload),
      contentType: header.contentType,
      width: header.width,
      height: header.height,
      sourceWidth: header.sourceWidth,
      sourceHeight: header.sourceHeight,
      scale: header.scale,
      creativity: header.creativity,
      timings: header.timings,
      model: header.model,
      workerId: session.workerId,
      thumbData,
      thumbMime: thumbData ? (header.thumbMime ?? "image/webp") : undefined,
    });
  }

  private onUpscaleError(session: WorkerSession, header: UpscaleErrorHeader): void {
    const pending = session.pendingUpscales.get(header.jobId);
    if (!pending) return;
    session.pendingUpscales.delete(header.jobId);
    if (pending.signal && pending.onAbort) {
      pending.signal.removeEventListener("abort", pending.onAbort);
    }
    if (header.resourceExhausted) {
      this.applyResourceTelemetryFromError(session, header);
      pending.reject(
        new WorkerResourceRejectedError(session.workerId, header.message || "Worker upscale resources exhausted")
      );
      return;
    }
    if (header.cancelled) {
      session.lastUpscaleActivityAt = Date.now();
    } else {
      session.upscaleFailCooldownUntil = Date.now() + 60_000;
    }
    pending.reject(new Error(header.cancelled ? "cancelled" : header.message || "Worker upscale failed"));
  }

  private estimateUpscaleEtaMs(s: WorkerSession, scale: number): number {
    const gpu = (s.gpuName || "").toLowerCase();
    // Default cold-start ms per output megapixel (MP)
    const defaultMsPerMp = /apple\s+m[1-9]|moltenvk/.test(gpu) || s.platform === "darwin"
      ? 23_000
      : /rtx|geforce|a100|h100|l40|radeon\s+rx/.test(gpu)
        ? 15_000
        : 20_000;
    const baseMsPerMp = s.ewmaUpscaleMs ?? defaultMsPerMp;
    const estOutMp = scale === 1 ? 1.2 : scale === 2 ? 4.0 : 12.0;
    const estThisMs = baseMsPerMp * estOutMp;
    const queueWaitMs =
      s.pendingUpscales.size * estThisMs +
      s.pendingJobs.size * 20_000 +
      s.pendingVideos.size * 90_000;
    const failPenaltyMs = Date.now() < s.upscaleFailCooldownUntil ? 60_000 : 0;
    return Math.round(estThisMs + queueWaitMs + failPenaltyMs + (s.rttMs ?? 20));
  }

  async dispatchUpscale(options: UpscaleOptions): Promise<UpscaleResult> {
    const tried = new Set<string>();
    let lastError: Error | null = null;
    const scale = options.scale === 1 || options.scale === 4 ? options.scale : 2;
    const creativity = Math.max(0, Math.min(8, Math.round(options.creativity ?? 4)));
    const outputFormat: "png" | "jpeg" | "webp" =
      options.outputFormat === "jpeg" || options.outputFormat === "webp" ? options.outputFormat : "png";

    for (let attempt = 0; attempt < 2; attempt++) {
      if (options.signal?.aborted) {
        throw new Error("cancelled");
      }
      const candidates: WorkerSession[] = [];
      const blockedReasons: string[] = [];
      for (const s of this.sessions.values()) {
        if (s.state !== "online" || s.draining || !s.upscaleAvailable) continue;
        if (tried.has(s.workerId)) continue;
        const admission = this.evaluateSessionResources(s, { kind: "upscale" });
        if (!admission.allowed) {
          blockedReasons.push(`${s.workerId}: ${admission.reason}`);
          continue;
        }
        candidates.push(s);
      }
      if (candidates.length === 0) {
        if (lastError) throw lastError;
        if (blockedReasons.length > 0) {
          throw new Error(
            `No GPU worker with sufficient free RAM/VRAM for Kandinsky-SR upscale: ${blockedReasons.join("; ")}`
          );
        }
        throw new Error("No online GPU worker with Kandinsky-SR upscale available");
      }

      const ranked = candidates
        .map((s) => ({ session: s, etaMs: this.estimateUpscaleEtaMs(s, scale) }))
        .sort((a, b) => a.etaMs - b.etaMs);
      const chosen = ranked[0];
      const session = chosen.session;
      tried.add(session.workerId);
      this.logger?.info("cluster", "scheduled upscale via ETA routing", {
        selected: session.workerId,
        scale,
        creativity,
        attempt: attempt + 1,
        etaMs: chosen.etaMs,
        candidates: ranked.map((r) => `${r.session.workerId}:${r.etaMs}ms`),
      });

      const jobId = attempt === 0 && options.jobId ? options.jobId : crypto.randomUUID();
      try {
        return await new Promise<UpscaleResult>((resolve, reject) => {
          const pending: PendingUpscale = {
            jobId,
            resolve,
            reject,
            onProgress: options.onProgress,
            signal: options.signal,
            createdAt: Date.now(),
          };
          if (options.signal) {
            const onAbort = () => {
              if (session.pendingUpscales.delete(jobId)) {
                const cancelHdr: UpscaleCancelHeader = {
                  type: "upscale.cancel",
                  jobId,
                };
                this.sendReliable(session, cancelHdr);
                reject(new Error("cancelled"));
              }
            };
            pending.onAbort = onAbort;
            options.signal.addEventListener("abort", onAbort, { once: true });
          }
          session.pendingUpscales.set(jobId, pending);
          session.lastUpscaleActivityAt = Date.now();

          const dispatchHdr: UpscaleDispatchHeader = {
            type: "upscale.dispatch",
            jobId,
            scale,
            creativity,
            outputFormat,
          };
          this.sendReliable(session, dispatchHdr, options.imageBuffer);
        });
      } catch (err) {
        lastError = err instanceof Error ? err : new Error(String(err));
        if (lastError.message === "cancelled" || options.signal?.aborted) {
          throw lastError;
        }
        this.logger?.warn("cluster", "upscale worker failed; attempting failover to next worker", {
          failedWorker: session.workerId,
          error: lastError.message,
        });
      }
    }

    throw lastError ?? new Error("Upscale dispatch failed");
  }

  private onVideoProgress(session: WorkerSession, header: VideoProgressHeader): void {
    const pending = session.pendingVideos.get(header.jobId);
    if (!pending) return;
    pending.onProgress?.({
      stage: header.stage,
      step: header.step,
      totalSteps: header.totalSteps,
      pct: header.pct,
      message: header.message,
    });
  }

  private onVideoResult(session: WorkerSession, header: VideoResultHeader, payload: Buffer): void {
    const pending = session.pendingVideos.get(header.jobId);
    if (!pending) return;
    session.pendingVideos.delete(header.jobId);
    if (pending.signal && pending.onAbort) {
      pending.signal.removeEventListener("abort", pending.onAbort);
    }
    session.completedJobs += 1;
    const thumbData =
      typeof header.thumbB64 === "string" && header.thumbB64.length > 0 && header.thumbB64.length <= 360_000
        ? Buffer.from(header.thumbB64, "base64")
        : undefined;
    pending.resolve({
      mp4Data: Buffer.from(payload),
      width: header.width,
      height: header.height,
      frames: header.frames,
      seed: header.seed,
      durationMs: header.durationMs,
      backend: `${header.backend}@${session.workerId}`,
      workerId: session.workerId,
      thumbData,
      thumbMime: thumbData ? (header.thumbMime ?? "image/webp") : undefined,
    });
  }

  private onVideoError(session: WorkerSession, header: VideoErrorHeader): void {
    const pending = session.pendingVideos.get(header.jobId);
    if (!pending) return;
    session.pendingVideos.delete(header.jobId);
    if (pending.signal && pending.onAbort) {
      pending.signal.removeEventListener("abort", pending.onAbort);
    }
    if (header.resourceExhausted) {
      this.applyResourceTelemetryFromError(session, header);
      this.logger?.warn("cluster", "worker refused video job due to local resource pressure", {
        jobId: header.jobId,
        workerId: session.workerId,
        message: header.message,
      });
      pending.reject(
        new WorkerResourceRejectedError(session.workerId, header.message || "Worker video resources exhausted")
      );
      return;
    }
    session.failedJobs += 1;
    this.logger?.error("cluster", "video job failed", {
      jobId: header.jobId,
      workerId: session.workerId,
      error: header.message,
    });
    pending.reject(new Error(header.message || (header.cancelled ? "cancelled" : "Worker video generation failed")));
  }

  async dispatchVideoJob(options: VideoGenerateOptions, modelId = "minimax-h3-video"): Promise<VideoGenerateResult> {
    if (options.signal?.aborted) {
      throw new Error("cancelled");
    }
    const tried = new Set<string>();
    const blockedReasons: string[] = [];

    for (let attempt = 0; attempt < 3; attempt++) {
      if (options.signal?.aborted) {
        throw new Error("cancelled");
      }
      const candidates: WorkerSession[] = [];
      for (const s of this.sessions.values()) {
        if (s.state !== "online" || s.draining || tried.has(s.workerId)) continue;
        if (!s.presets.some((p) => p.id.toLowerCase() === modelId.toLowerCase())) continue;
        const admission = this.evaluateSessionResources(s, {
          kind: "video",
          modelId,
          modelFamily: "h3video",
        });
        if (!admission.allowed) {
          blockedReasons.push(`${s.workerId}: ${admission.reason}`);
          this.logger?.warn("cluster", "skipping video worker due to insufficient RAM/VRAM", {
            workerId: s.workerId,
            modelId,
            code: admission.code,
            reason: admission.reason,
          });
          continue;
        }
        candidates.push(s);
      }
      if (candidates.length === 0) {
        if (blockedReasons.length > 0) {
          throw new Error(
            `No GPU worker with sufficient free RAM/VRAM for video model '${modelId}': ${[...new Set(blockedReasons)].join("; ")}`
          );
        }
        throw new Error(`No online GPU worker available for video model '${modelId}'`);
      }
      candidates.sort((a, b) => {
        const loadA = a.pendingVideos.size * 90_000 + (a.pendingJobs.size + a.pendingEncodes.size) * 15_000 + a.pendingCutouts.size * 500;
        const loadB = b.pendingVideos.size * 90_000 + (b.pendingJobs.size + b.pendingEncodes.size) * 15_000 + b.pendingCutouts.size * 500;
        return loadA - loadB || (a.rttMs ?? 20) - (b.rttMs ?? 20);
      });
      const session = candidates[0];
      tried.add(session.workerId);
      const jobId = crypto.randomUUID();
      this.logger?.info("cluster", "scheduled video job", {
        jobId,
        modelId,
        mode: options.mode,
        workerId: session.workerId,
        attempt: attempt + 1,
      });

      try {
        return await this.sendVideoToWorker(session, jobId, modelId, options);
      } catch (err) {
        if (err instanceof WorkerResourceRejectedError) {
          blockedReasons.push(err.message);
          continue;
        }
        throw err;
      }
    }

    throw new Error(
      `No GPU worker with sufficient free RAM/VRAM for video model '${modelId}': ${[...new Set(blockedReasons)].join("; ")}`
    );
  }

  private sendVideoToWorker(
    session: WorkerSession,
    jobId: string,
    modelId: string,
    options: VideoGenerateOptions
  ): Promise<VideoGenerateResult> {
    return new Promise<VideoGenerateResult>((resolve, reject) => {
      const pending: PendingVideo = {
        jobId,
        resolve,
        reject,
        onProgress: options.onProgress,
        signal: options.signal,
        createdAt: Date.now(),
      };
      if (options.signal) {
        const onAbort = () => {
          const cancelHdr: VideoCancelHeader = { type: "video.cancel", jobId };
          this.sendReliable(session, cancelHdr);
          if (session.pendingVideos.delete(jobId)) {
            reject(new Error("cancelled"));
          }
        };
        pending.onAbort = onAbort;
        options.signal.addEventListener("abort", onAbort, { once: true });
      }
      session.pendingVideos.set(jobId, pending);

      if (options.firstFrameBuffer && options.firstFrameBuffer.length > 0) {
        const fh: VideoFrameHeader = { type: "video.frame", jobId, slot: "first" };
        this.sendReliable(session, fh, options.firstFrameBuffer);
      }
      if (options.lastFrameBuffer && options.lastFrameBuffer.length > 0) {
        const lh: VideoFrameHeader = { type: "video.frame", jobId, slot: "last" };
        this.sendReliable(session, lh, options.lastFrameBuffer);
      }
      const refs = options.refImageBuffers ?? [];
      for (let i = 0; i < refs.length; i++) {
        const rh: VideoFrameHeader = { type: "video.frame", jobId, slot: "ref", refIndex: i };
        this.sendReliable(session, rh, refs[i]);
      }
      if (options.refAudioBuffer && options.refAudioBuffer.length > 0) {
        const ah: VideoFrameHeader = { type: "video.frame", jobId, slot: "ref_audio" };
        this.sendReliable(session, ah, options.refAudioBuffer);
      }

      const dispatchHdr: VideoDispatchHeader = {
        type: "video.dispatch",
        jobId,
        modelId,
        mode: options.mode,
        prompt: options.prompt,
        width: options.width,
        height: options.height,
        frames: options.frames,
        steps: options.steps,
        seed: options.seed,
        sampler: options.sampler,
        sigmas: options.sigmas,
        roughMode: options.roughMode,
        useRelayVsr2x: options.useRelayVsr2x,
        vsrDetail: options.vsrDetail,
        mdWindow: options.mdWindow,
        mdOverlap: options.mdOverlap,
        mdBlend: options.mdBlend,
        dpbRefreshBeat: options.dpbRefreshBeat,
        codecSkip: options.codecSkip,
        codecGop: options.codecGop,
        spark: options.spark,
        spectral: options.spectral,
        refCount: refs.length,
        hasFirstFrame: Boolean(options.firstFrameBuffer && options.firstFrameBuffer.length > 0),
        hasLastFrame: Boolean(options.lastFrameBuffer && options.lastFrameBuffer.length > 0),
      };
      this.sendReliable(session, dispatchHdr);
    });
  }

  hasTtsWorker(): boolean {
    for (const s of this.sessions.values()) {
      if (s.state === "online" && !s.draining && s.ttsAvailable) return true;
    }
    return false;
  }

  getTtsCapabilities(): TtsCapabilities | null {
    for (const s of this.sessions.values()) {
      if (s.state === "online" && !s.draining && s.ttsAvailable && s.ttsCapabilities) {
        return s.ttsCapabilities;
      }
    }
    return null;
  }

  private onTtsResult(session: WorkerSession, header: TtsResultHeader, payload: Buffer): void {
    const pending = session.pendingTts.get(header.jobId);
    if (!pending) return;
    session.pendingTts.delete(header.jobId);
    if (pending.signal && pending.onAbort) {
      pending.signal.removeEventListener("abort", pending.onAbort);
    }
    session.completedJobs += 1;
    pending.resolve({
      action: header.action,
      data: Buffer.from(payload),
      contentType: header.contentType,
      sampleRate: header.sampleRate,
      durationMs: header.durationMs,
      inferMs: header.inferMs,
      backend: `${header.backend}@${session.workerId}`,
      speakers: header.speakers,
      customVoiceInstruct: header.customVoiceInstruct,
      workerId: session.workerId,
    });
  }

  private onTtsError(session: WorkerSession, header: TtsErrorHeader): void {
    const pending = session.pendingTts.get(header.jobId);
    if (!pending) return;
    session.pendingTts.delete(header.jobId);
    if (pending.signal && pending.onAbort) {
      pending.signal.removeEventListener("abort", pending.onAbort);
    }
    session.failedJobs += 1;
    this.logger?.error("cluster", "tts job failed", {
      jobId: header.jobId,
      workerId: session.workerId,
      error: header.message,
    });
    pending.reject(new Error(header.message || "Worker TTS synthesis failed"));
  }

  async dispatchTtsJob(options: TtsRequestOptions): Promise<TtsResult> {
    if (options.signal?.aborted) {
      throw new Error("cancelled");
    }
    const candidates = [...this.sessions.values()].filter(
      (s) => s.state === "online" && !s.draining && s.ttsAvailable
    );
    if (candidates.length === 0) {
      throw new Error("No online GPU worker with Qwen3-TTS available");
    }
    candidates.sort((a, b) => {
      const loadA =
        a.pendingVideos.size * 90_000 +
        (a.pendingJobs.size + a.pendingEncodes.size) * 15_000 +
        a.pendingTts.size * 2_000 +
        a.pendingCutouts.size * 500;
      const loadB =
        b.pendingVideos.size * 90_000 +
        (b.pendingJobs.size + b.pendingEncodes.size) * 15_000 +
        b.pendingTts.size * 2_000 +
        b.pendingCutouts.size * 500;
      return loadA - loadB || (a.rttMs ?? 20) - (b.rttMs ?? 20);
    });

    const session = candidates[0];
    const jobId = crypto.randomUUID();
    this.logger?.info("cluster", "scheduled tts job", {
      jobId,
      action: options.action,
      voice: options.voice,
      workerId: session.workerId,
    });

    return await new Promise<TtsResult>((resolve, reject) => {
      const pending: PendingTts = {
        jobId,
        resolve,
        reject,
        signal: options.signal,
        createdAt: Date.now(),
      };
      if (options.signal) {
        const onAbort = () => {
          if (session.pendingTts.delete(jobId)) {
            reject(new Error("cancelled"));
          }
        };
        pending.onAbort = onAbort;
        options.signal.addEventListener("abort", onAbort, { once: true });
      }
      session.pendingTts.set(jobId, pending);

      if (options.refAudioBuffer && options.refAudioBuffer.length > 0) {
        const rh: TtsRefAudioHeader = {
          type: "tts.ref_audio",
          jobId,
          ext: options.refAudioExt,
        };
        this.sendReliable(session, rh, options.refAudioBuffer);
      }
      if (options.embeddingBuffer && options.embeddingBuffer.length > 0) {
        const eh: TtsRefEmbeddingHeader = {
          type: "tts.ref_embedding",
          jobId,
        };
        this.sendReliable(session, eh, options.embeddingBuffer);
      }

      const dispatchHdr: TtsDispatchHeader = {
        type: "tts.dispatch",
        jobId,
        action: options.action,
        modelSize: options.modelSize,
        text: options.text,
        voice: options.voice,
        instruct: options.instruct,
        language: options.language,
        seed: options.seed,
        chunkFrames: options.chunkFrames,
        pronunciations: options.pronunciations,
        refText: options.refText,
        responseFormat: options.responseFormat,
        hasRefAudio: Boolean(options.refAudioBuffer && options.refAudioBuffer.length > 0),
        hasEmbedding: Boolean(options.embeddingBuffer && options.embeddingBuffer.length > 0),
      };
      this.sendReliable(session, dispatchHdr);
    });
  }
}
