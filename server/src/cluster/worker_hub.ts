import type { ServerWebSocket } from "bun";
import type { EngineCapabilities, EngineDescriptor, EngineDriver } from "../engines/driver";
import type { RotatingLogger } from "../logger";
import type {
  CutoutOptions,
  CutoutResult,
  EngineStatus,
  GeneratedImage,
  GenerateOptions,
  GenerateResult,
  StageTimings,
} from "../types";
import {
  decodeEnvelope,
  encodeEnvelope,
  type CutoutDispatchHeader,
  type CutoutErrorHeader,
  type CutoutMaskHeader,
  type CutoutResultHeader,
  type EnvelopeHeader,
  type JobCancelHeader,
  type JobControlHeader,
  type JobDispatchHeader,
  type JobErrorHeader,
  type JobImageHeader,
  type JobRefHeader,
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
  createdAt: number;
}

interface PendingCutout {
  jobId: string;
  maskData?: Buffer;
  resolve: (result: CutoutResult) => void;
  reject: (err: Error) => void;
  signal?: AbortSignal;
  onAbort?: () => void;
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
  platform?: string;
  arch?: string;
  modelsLoaded: boolean;
  queuedJobs: number;
  activeModelId?: string;
  activeJobId?: string | null;
  controlnetAvailable: boolean;
  cutoutAvailable: boolean;
  availableLoras: string[];
  connectedAt: number;
  lastSeenAt: number;
  rttMs?: number;
  completedJobs: number;
  failedJobs: number;
  totalImages: number;
  totalJobMs: number;
  ewmaJobMs: number | null;
  ewmaCutoutMs: number | null;
  cutoutFailCooldownUntil: number;
  resumeCount: number;
  nextServerSeq: number;
  lastWorkerSeq: number;
  outbox: Map<number, OutboxItem>;
  pendingJobs: Map<string, PendingJob>;
  pendingCutouts: Map<string, PendingCutout>;
  graceTimer: ReturnType<typeof setTimeout> | null;
}

const DEFAULT_CAPABILITIES: EngineCapabilities = {
  family: "qwen-image-2.1",
  maxRefImages: 10,
  supportsNegativePrompt: true,
  refTagFormat: "<image{n}>",
};

export class WorkerHub {
  private readonly sessions = new Map<string, WorkerSession>();
  private readonly historicalSpeeds = new Map<string, number>();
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
    for (const cj of session.pendingCutouts.values()) {
      if (cj.signal && cj.onAbort) {
        cj.signal.removeEventListener("abort", cj.onAbort);
      }
      cj.reject(new Error(reason));
    }
    session.pendingCutouts.clear();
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
      if (typeof header.modelsLoaded === "boolean") session.modelsLoaded = header.modelsLoaded;
      if (typeof header.queuedJobs === "number") session.queuedJobs = header.queuedJobs;
      if (typeof header.activeModelId === "string") session.activeModelId = header.activeModelId;
      if (typeof header.gpuName === "string") session.gpuName = header.gpuName;
      if (typeof header.vramTotalMb === "number") session.vramTotalMb = header.vramTotalMb;
      if (typeof header.vramUsedMb === "number") session.vramUsedMb = header.vramUsedMb;
      if (typeof header.platform === "string") session.platform = header.platform;
      if (typeof header.arch === "string") session.arch = header.arch;
      if (header.activeJobId !== undefined) session.activeJobId = header.activeJobId ? String(header.activeJobId) : null;
      if (typeof header.controlnetAvailable === "boolean") session.controlnetAvailable = header.controlnetAvailable;
      if (typeof header.cutoutAvailable === "boolean") session.cutoutAvailable = header.cutoutAvailable;
      if (Array.isArray(header.availableLoras)) session.availableLoras = header.availableLoras.map(String);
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
      existing.platform = hello.platform ?? existing.platform;
      existing.arch = hello.arch ?? existing.arch;
      existing.modelsLoaded = Boolean(hello.modelsLoaded);
      existing.queuedJobs = Number(hello.queuedJobs ?? 0);
      existing.activeModelId = hello.activeModelId ?? existing.activeModelId;
      existing.activeJobId = hello.activeJobId ?? existing.activeJobId;
      existing.controlnetAvailable = Boolean(hello.controlnetAvailable);
      existing.cutoutAvailable = Boolean(hello.cutoutAvailable);
      existing.availableLoras = Array.isArray(hello.availableLoras) ? hello.availableLoras : existing.availableLoras;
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
        platform: hello.platform,
        arch: hello.arch,
        modelsLoaded: Boolean(hello.modelsLoaded),
        queuedJobs: Number(hello.queuedJobs ?? 0),
        activeModelId: hello.activeModelId,
        activeJobId: hello.activeJobId ?? null,
        controlnetAvailable: Boolean(hello.controlnetAvailable),
        cutoutAvailable: Boolean(hello.cutoutAvailable),
        availableLoras: Array.isArray(hello.availableLoras) ? hello.availableLoras : [],
        connectedAt: Date.now(),
        lastSeenAt: Date.now(),
        completedJobs: 0,
        failedJobs: 0,
        totalImages: 0,
        totalJobMs: 0,
        ewmaJobMs: this.historicalSpeeds.get(workerId) ?? null,
        ewmaCutoutMs: null,
        cutoutFailCooldownUntil: 0,
        resumeCount: 0,
        nextServerSeq: 1,
        lastWorkerSeq: 0,
        outbox: new Map(),
        pendingJobs: new Map(),
        pendingCutouts: new Map(),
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
    job.images[idx] = {
      data: imgCopy,
      width: header.width,
      height: header.height,
      seed: header.seed,
    };
    job.lastTimings = header.timings;
    job.backend = `${header.backend}@${session.workerId}`;
    session.activeModelId = job.modelId;
    session.modelsLoaded = true;

    const receivedCount = job.images.filter(Boolean).length;
    if (receivedCount >= total) {
      session.pendingJobs.delete(header.jobId);
      session.completedJobs += 1;
      session.totalImages += receivedCount;
      const wallMs = Math.max(0, Date.now() - job.createdAt);
      session.totalJobMs += wallMs;
      // Update EWMA with pure per-image inference time (excludes queue wait)
      const pureMs = job.lastTimings?.totalMs > 0 ? job.lastTimings.totalMs : Math.max(1000, wallMs);
      const perImgMs = pureMs / Math.max(1, receivedCount);
      session.ewmaJobMs =
        session.ewmaJobMs === null ? perImgMs : Math.round(0.35 * perImgMs + 0.65 * session.ewmaJobMs);
      this.historicalSpeeds.set(session.workerId, session.ewmaJobMs);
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

  private onJobError(session: WorkerSession, header: JobErrorHeader): void {
    const job = session.pendingJobs.get(header.jobId);
    if (!job) return;
    session.pendingJobs.delete(header.jobId);
    session.failedJobs += 1;
    if (session.activeJobId === header.jobId) session.activeJobId = null;
    if (job.signal && job.onAbort) {
      job.signal.removeEventListener("abort", job.onAbort);
    }
    job.reject(new Error(header.message || (header.cancelled ? "cancelled" : "Worker inference failed")));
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
    const activeGenJobs = Math.max(s.pendingJobs.size, s.queuedJobs);
    const genContentionMs = activeGenJobs > 0 ? Math.min(20_000, activeGenJobs * 5_000) : 0;
    const failPenaltyMs = Date.now() < s.cutoutFailCooldownUntil ? 60_000 : 0;
    return Math.round(estCutoutMs + cutoutWaitMs + genContentionMs + failPenaltyMs + (s.rttMs ?? 20));
  }

  private estimateNodeSpeedMs(s: WorkerSession): number {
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
    const estJobMs = this.estimateNodeSpeedMs(s);
    const inFlight = Math.max(s.pendingJobs.size, s.queuedJobs);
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
    const coldPenaltyMs = isHot ? 0 : isApple ? 25_000 : 8_000;
    // Penalize GPUs whose free VRAM is severely occupied by unrelated local processes (e.g. local LLM/TTS).
    // Use <8.5 GB free threshold (Windows DWM/browsers normally use 2-5 GB on 16 GB cards) and a moderate 60s penalty.
    const externalVramBusy =
      !s.modelsLoaded &&
      typeof s.vramTotalMb === "number" &&
      typeof s.vramUsedMb === "number" &&
      s.vramTotalMb > 0 &&
      s.vramTotalMb - s.vramUsedMb < 8_500;
    const vramPenaltyMs = externalVramBusy ? 60_000 : 0;
    const rttMs = s.rttMs ?? 20;
    return Math.round(queueWaitMs + coldPenaltyMs + vramPenaltyMs + estJobMs + rttMs);
  }

  private selectWorker(modelId: string, requiresControlNet = false): WorkerSession | null {
    const candidates: WorkerSession[] = [];
    for (const s of this.sessions.values()) {
      if (s.state !== "online" || s.draining) continue;
      if (requiresControlNet && !s.controlnetAvailable) continue;
      if (s.presets.length === 0 || s.presets.some((p) => p.id.toLowerCase() === modelId.toLowerCase())) {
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

    // Heterogeneous ETA-Aware Scheduling (Least Expected Completion Time):
    // Minimizes total makespan across mixed GPUs (e.g. discrete GPU + unified-memory GPU)
    // using per-node EWMA speed, in-flight remaining queue wait, hot-model stickiness, VRAM headroom, and RTT.
    const scored = pool.map((s) => ({
      session: s,
      etaMs: this.estimateWorkerEtaMs(s, modelId),
    }));
    scored.sort((a, b) => a.etaMs - b.etaMs);
    const winner = scored[0];
    this.logger?.info("cluster", "scheduled job via ETA routing", {
      modelId,
      requiresControlNet,
      selected: winner.session.workerId,
      etaMs: winner.etaMs,
      candidates: scored.map((c) => `${c.session.workerId}:${Math.round(c.etaMs / 1000)}s(q=${c.session.pendingJobs.size})`),
    });
    return winner.session;
  }

  listPresets(fallback: EngineDescriptor[]): EngineDescriptor[] {
    const seen = new Map<string, EngineDescriptor>();
    for (const s of this.sessions.values()) {
      for (const p of s.presets) {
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
      platform: s.platform ?? null,
      arch: s.arch ?? null,
      modelsLoaded: s.modelsLoaded,
      activeModelId: s.activeModelId ?? null,
      activeJobId: s.activeJobId ?? null,
      queuedJobs: Math.max(s.pendingJobs.size, s.queuedJobs),
      pendingJobs: s.pendingJobs.size,
      rttMs: s.rttMs ?? null,
      connectedAt: s.connectedAt,
      uptimeSec: Math.max(0, Math.floor((now - s.connectedAt) / 1000)),
      lastSeenAgoMs: Math.max(0, now - s.lastSeenAt),
      completedJobs: s.completedJobs,
      failedJobs: s.failedJobs,
      totalImages: s.totalImages,
      avgJobMs: s.completedJobs > 0 ? Math.round(s.totalJobMs / s.completedJobs) : null,
      ewmaJobMs: s.ewmaJobMs !== null ? Math.round(s.ewmaJobMs) : null,
      estJobMs: Math.round(this.estimateNodeSpeedMs(s)),
      resumeCount: s.resumeCount,
      outboxSize: s.outbox.size,
      controlnetAvailable: s.controlnetAvailable,
      cutoutAvailable: s.cutoutAvailable,
      availableLoras: s.availableLoras,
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
    const availableLoras = [...new Set(workers.flatMap((w) => w.availableLoras || []))];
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
      availableLoras,
      workers,
    };
  }

  unloadAll(): void {
    for (const s of this.sessions.values()) {
      this.sendReliable(s, { type: "worker.unload" });
      s.modelsLoaded = false;
    }
  }

  unloadWorker(workerId: string): boolean {
    const s = this.sessions.get(workerId);
    if (!s) return false;
    this.sendReliable(s, { type: "worker.unload" });
    s.modelsLoaded = false;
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
      capabilities: DEFAULT_CAPABILITIES,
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

  private dispatchJob(defaultModelId: string, options: GenerateOptions): Promise<GenerateResult> {
    const modelId = options.modelId || defaultModelId;
    const hasControlImage = Boolean(options.controlImageBuffer && options.controlImageBuffer.length > 0);
    const session = this.selectWorker(modelId, hasControlImage);
    if (!session) {
      return Promise.reject(
        new Error(
          hasControlImage
            ? `No online GPU worker with ControlNet available for model '${modelId}'`
            : `No online GPU worker available for model '${modelId}'`
        )
      );
    }
    if (options.signal?.aborted) {
      return Promise.reject(new Error("cancelled"));
    }

    const jobId = options.jobId || crypto.randomUUID();
    const refs = options.refImageBuffers ?? [];
    const batch = Math.max(1, options.batch ?? 1);
    // Persist worker attribution immediately on dispatch so running/failed/cancelled/interrupted jobs record the true worker.
    try {
      this.onJobAssigned?.(jobId, session.workerId);
    } catch {
      // ignore DB attribution error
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
        createdAt: Date.now(),
      };

      if (options.signal) {
        const onAbort = () => {
          const elapsedMs = Math.max(0, Date.now() - pending.createdAt);
          const curEst = this.estimateNodeSpeedMs(session);
          // If a client cancelled a slow job after waiting longer than our estimate, nudge EWMA upward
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
          // Reliable send: even if worker is momentarily reconnecting, cancel will replay on resume!
          this.sendReliable(session, cancelHeader);
          if (session.pendingJobs.delete(jobId)) {
            reject(new Error("cancelled"));
          }
        };
        pending.onAbort = onAbort;
        options.signal.addEventListener("abort", onAbort, { once: true });
      }

      session.pendingJobs.set(jobId, pending);

      // Stream each reference image in its own self-describing binary envelope first
      for (let i = 0; i < refs.length; i++) {
        const refHeader: JobRefHeader = {
          type: "job.ref",
          jobId,
          refIndex: i,
          refTotal: refs.length,
        };
        this.sendReliable(session, refHeader, refs[i]);
      }

      // Stream optional ControlNet condition image in its own binary envelope
      if (hasControlImage) {
        const ctrlHeader: JobControlHeader = {
          type: "job.control",
          jobId,
        };
        this.sendReliable(session, ctrlHeader, options.controlImageBuffer);
      }

      const dispatchHeader: JobDispatchHeader = {
        type: "job.dispatch",
        jobId,
        modelId,
        source: options.source ?? (refs.length > 0 ? "openai_edit" : "openai_gen"),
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
}
