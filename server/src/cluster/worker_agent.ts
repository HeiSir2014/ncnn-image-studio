import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import type { ServerConfig } from "../config";
import type { EngineDriver } from "../engines/driver";
import type { EngineRegistry } from "../engines/registry";
import type { HistoryStore } from "../history";
import type { RotatingLogger } from "../logger";
import type { NativeCutoutEngine } from "../types";
import { resolveSafeLoraPath, saveGeneratedImage } from "../utils";
import {
  decodeEnvelope,
  encodeEnvelope,
  presetToWorkerInfo,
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
  type WorkerWelcomeHeader,
} from "./protocol";

interface OutboxEntry {
  seq: number;
  header: EnvelopeHeader;
  /** Disk-backed payload path for job.image so replay buffer uses near-zero RAM */
  payloadFilePath?: string;
}

export class WorkerAgent {
  private readonly cfg: ServerConfig;
  private readonly registry: EngineRegistry;
  private readonly cutoutEngine: NativeCutoutEngine | null;
  private readonly history: HistoryStore;
  private readonly logger: RotatingLogger;
  private readonly sessionId = crypto.randomUUID();

  private ws: WebSocket | null = null;
  private stopped = false;
  private lastRxAt = 0;
  private reconnectDelayMs = 500;
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  private pingTimer: ReturnType<typeof setInterval> | null = null;

  private nextWorkerSeq = 1;
  private lastServerSeq = 0;
  private readonly outbox = new Map<number, OutboxEntry>();
  private readonly stagedRefs = new Map<string, Buffer[]>();
  private readonly stagedControls = new Map<string, Buffer>();
  private readonly jobQueue: JobDispatchHeader[] = [];
  private readonly cancelledJobs = new Set<string>();
  private processingQueue = false;
  private activeJobId: string | null = null;
  private activeDriver: EngineDriver | null = null;
  private gpuCache: { gpuName?: string; vramTotalMb?: number; vramUsedMb?: number; ts: number } = { ts: 0 };
  private gpuSampling = false;

  private refreshGpuMetricsAsync(): void {
    const now = Date.now();
    if (this.gpuSampling || now - this.gpuCache.ts < 10_000) return;
    this.gpuSampling = true;
    void (async () => {
      try {
        if (process.platform === "darwin") {
          const pCpu = Bun.spawn(["sysctl", "-n", "machdep.cpu.brand_string"], { stdout: "pipe", stderr: "ignore" });
          const pMem = Bun.spawn(["sysctl", "-n", "hw.memsize"], { stdout: "pipe", stderr: "ignore" });
          const [cpuText, memText] = await Promise.all([
            new Response(pCpu.stdout).text(),
            new Response(pMem.stdout).text(),
          ]);
          const [c1, c2] = await Promise.all([pCpu.exited, pMem.exited]);
          const brand = c1 === 0 && cpuText.trim() ? cpuText.trim() : "Apple Silicon";
          const memBytes = c2 === 0 ? Number(memText.trim()) : 0;
          const totalMb = memBytes > 0 ? Math.round(memBytes / (1024 * 1024)) : undefined;
          this.gpuCache = {
            gpuName: `${brand} (MoltenVK Unified)`,
            vramTotalMb: totalMb,
            vramUsedMb: undefined,
            ts: Date.now(),
          };
          return;
        }
        const proc = Bun.spawn(
          ["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader,nounits"],
          { stdout: "pipe", stderr: "ignore" }
        );
        const text = await new Response(proc.stdout).text();
        if ((await proc.exited) === 0) {
          const line = text.trim().split(/\r?\n/)[0] ?? "";
          const parts = line.split(",").map((s) => s.trim());
          if (parts.length >= 3) {
            this.gpuCache = {
              gpuName: parts[0] || undefined,
              vramTotalMb: Number(parts[1]) || undefined,
              vramUsedMb: Number(parts[2]) || undefined,
              ts: Date.now(),
            };
          }
        }
      } catch {
        // nvidia-smi / sysctl unavailable; gracefully degrade
      } finally {
        this.gpuCache.ts = Date.now();
        this.gpuSampling = false;
      }
    })();
  }

  private sampleGpuMetrics(): { gpuName?: string; vramTotalMb?: number; vramUsedMb?: number } {
    this.refreshGpuMetricsAsync();
    return this.gpuCache;
  }

  private sampleLocalExtras(): { controlnetAvailable: boolean; availableLoras: string[] } {
    let controlnetAvailable = false;
    try {
      const modelsRoot = path.dirname(this.cfg.modelDir);
      const paramCandidates = [
        path.join(this.cfg.modelDir, "controlnet", "controlnet.ncnn.param"),
        path.join(modelsRoot, "qwenimage21", "controlnet", "controlnet.ncnn.param"),
      ];
      for (const p of paramCandidates) {
        const binPath = p.replace(/\.param$/, ".bin");
        if (fs.existsSync(p) && fs.existsSync(binPath)) {
          const sz = fs.statSync(binPath).size;
          // Ensure controlnet.ncnn.bin is complete (>= 1.5GB covers both Q4 ~2.2GB and BF16 ~7GB)
          if (sz >= 1500 * 1024 * 1024) {
            controlnetAvailable = true;
            break;
          }
        }
      }
    } catch {
      // ignore
    }

    const availableLoras: string[] = [];
    try {
      if (fs.existsSync(this.cfg.loraDir)) {
        for (const f of fs.readdirSync(this.cfg.loraDir)) {
          if (f.toLowerCase().endsWith(".safetensors")) {
            availableLoras.push(f);
          }
        }
      }
    } catch {
      // ignore
    }
    return { controlnetAvailable, availableLoras };
  }

  constructor(opts: {
    cfg: ServerConfig;
    registry: EngineRegistry;
    cutoutEngine?: NativeCutoutEngine | null;
    history: HistoryStore;
    logger: RotatingLogger;
  }) {
    this.cfg = opts.cfg;
    this.registry = opts.registry;
    this.cutoutEngine = opts.cutoutEngine ?? null;
    this.history = opts.history;
    this.logger = opts.logger;
  }

  start(): void {
    this.stopped = false;
    this.refreshGpuMetricsAsync();
    this.connect();
    this.pingTimer = setInterval(() => {
      if (this.ws && this.ws.readyState === WebSocket.OPEN) {
        if (this.lastRxAt > 0 && Date.now() - this.lastRxAt > 45_000) {
          this.logger.warn("worker", "gateway pong timeout (>45s), recycling half-open socket for resume", {
            sessionId: this.sessionId,
          });
          try {
            this.ws.close(4001, "pong timeout");
          } catch {
            // ignore
          }
          return;
        }
        const activePreset = this.registry.getActiveDescriptor();
        const activeDriver = this.registry.getActiveDriver();
        const st = activeDriver.status();
        const gpu = this.sampleGpuMetrics();
        const extras = this.sampleLocalExtras();
        this.sendRaw({
          type: "ping",
          ts: Date.now(),
          ack: this.lastServerSeq,
          gpuName: gpu.gpuName,
          vramTotalMb: gpu.vramTotalMb,
          vramUsedMb: gpu.vramUsedMb,
          platform: process.platform,
          arch: process.arch,
          modelsLoaded: st.modelsLoaded,
          queuedJobs: this.jobQueue.length + (this.activeJobId ? 1 : 0),
          activeModelId: activePreset.id,
          activeJobId: this.activeJobId,
          outboxSize: this.outbox.size,
          controlnetAvailable: extras.controlnetAvailable,
          cutoutAvailable: Boolean(this.cutoutEngine),
          availableLoras: extras.availableLoras,
        });
      }
    }, 15_000);
  }

  stop(): void {
    this.stopped = true;
    if (this.reconnectTimer) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    if (this.pingTimer) {
      clearInterval(this.pingTimer);
      this.pingTimer = null;
    }
    if (this.ws) {
      try {
        this.ws.close(1000, "worker stopping");
      } catch {
        // ignore
      }
      this.ws = null;
    }
  }

  /** Exposed for local loopback resume testing: forcibly drops only the physical WS without stopping inference */
  forceDropPhysicalSocket(): void {
    if (this.ws) {
      this.logger.warn("worker", "forcing physical ws drop for resume test", {
        sessionId: this.sessionId,
        activeJobId: this.activeJobId,
      });
      try {
        this.ws.close(4099, "simulated network drop");
      } catch {
        // ignore
      }
    }
  }

  private buildWsUrl(): string {
    const u = new URL(this.cfg.gatewayUrl);
    // Never place workerToken in query string (avoids leaking secret into Nginx access.log);
    // authentication is sent exclusively via Authorization: Bearer header.
    u.searchParams.set("workerId", this.cfg.workerId);
    return u.toString();
  }

  private connect(): void {
    if (this.stopped) return;
    const url = this.buildWsUrl();
    this.logger.info("worker", "connecting to gateway", {
      gatewayUrl: this.cfg.gatewayUrl,
      workerId: this.cfg.workerId,
      sessionId: this.sessionId,
      outboxSize: this.outbox.size,
    });

    const headers: Record<string, string> = {};
    if (this.cfg.workerToken) {
      headers["Authorization"] = `Bearer ${this.cfg.workerToken}`;
    }

    const ws = new WebSocket(url, { headers } as unknown as string[]);
    ws.binaryType = "arraybuffer";
    this.ws = ws;

    ws.onopen = () => {
      this.reconnectDelayMs = 500;
      this.lastRxAt = Date.now();
      const activePreset = this.registry.getActiveDescriptor();
      const activeDriver = this.registry.getActiveDriver();
      const st = activeDriver.status();
      const gpu = this.sampleGpuMetrics();
      const extras = this.sampleLocalExtras();
      const hello: WorkerHelloHeader = {
        type: "worker.hello",
        workerId: this.cfg.workerId,
        sessionId: this.sessionId,
        lastServerSeq: this.lastServerSeq,
        presets: this.registry.listPresets().map(presetToWorkerInfo),
        capabilities: activeDriver.capabilities,
        gpuName: gpu.gpuName,
        vramTotalMb: gpu.vramTotalMb,
        vramUsedMb: gpu.vramUsedMb,
        platform: process.platform,
        arch: process.arch,
        modelsLoaded: st.modelsLoaded,
        queuedJobs: this.jobQueue.length + (this.activeJobId ? 1 : 0),
        activeModelId: activePreset.id,
        activeJobId: this.activeJobId,
        controlnetAvailable: extras.controlnetAvailable,
        cutoutAvailable: Boolean(this.cutoutEngine),
        availableLoras: extras.availableLoras,
      };
      this.sendRaw(hello);
    };

    ws.onmessage = (evt) => {
      this.lastRxAt = Date.now();
      try {
        const raw = evt.data as string | ArrayBuffer | Uint8Array;
        const { header, payload } = decodeEnvelope(raw);
        this.handleMessage(header, payload);
      } catch (err) {
        this.logger.warn("worker", "failed to decode gateway frame", {
          error: err instanceof Error ? err.message : String(err),
        });
      }
    };

    ws.onclose = (evt) => {
      if (this.ws === ws) this.ws = null;
      if (this.stopped) return;
      // Do not storm-reconnect if explicitly superseded by another worker using the same workerId or rejected
      if (evt.code === 4000 || evt.code === 4002) {
        this.logger.error("worker", "gateway rejected or superseded this worker session; stopping reconnect to prevent thrashing", {
          code: evt.code,
          reason: evt.reason,
          workerId: this.cfg.workerId,
          sessionId: this.sessionId,
        });
        this.stop();
        return;
      }
      this.logger.warn("worker", "gateway ws closed; keeping in-flight jobs & scheduling reconnect", {
        code: evt.code,
        reason: evt.reason,
        activeJobId: this.activeJobId,
        outboxSize: this.outbox.size,
        retryInMs: this.reconnectDelayMs,
      });
      this.scheduleReconnect();
    };

    ws.onerror = () => {
      // onclose will handle reconnect
    };
  }

  private scheduleReconnect(): void {
    if (this.stopped || this.reconnectTimer) return;
    const delay = this.reconnectDelayMs;
    this.reconnectDelayMs = Math.min(15_000, Math.round(this.reconnectDelayMs * 1.8));
    this.reconnectTimer = setTimeout(() => {
      this.reconnectTimer = null;
      this.connect();
    }, delay);
  }

  private sendRaw(header: EnvelopeHeader, payload?: Buffer): boolean {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return false;
    try {
      this.ws.send(encodeEnvelope(header, payload));
      return true;
    } catch {
      return false;
    }
  }

  private sendReliable(header: EnvelopeHeader, payloadFilePath?: string, immediatePayload?: Buffer): number {
    const seq = this.nextWorkerSeq++;
    const fullHeader: EnvelopeHeader = { ...header, seq, ack: this.lastServerSeq };
    this.outbox.set(seq, { seq, header: fullHeader, payloadFilePath });
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      let payload = immediatePayload;
      if (!payload && payloadFilePath && fs.existsSync(payloadFilePath)) {
        payload = fs.readFileSync(payloadFilePath);
      }
      this.sendRaw(fullHeader, payload);
    }
    return seq;
  }

  private pruneOutbox(ack?: number): void {
    if (typeof ack !== "number" || ack <= 0) return;
    for (const seq of this.outbox.keys()) {
      if (seq <= ack) {
        this.outbox.delete(seq);
      }
    }
  }

  private replayOutbox(lastWorkerSeq: number): void {
    this.pruneOutbox(lastWorkerSeq);
    const pending = [...this.outbox.values()].sort((a, b) => a.seq - b.seq);
    for (const entry of pending) {
      if (entry.seq <= lastWorkerSeq) continue;
      let payload: Buffer | undefined;
      if (entry.payloadFilePath && fs.existsSync(entry.payloadFilePath)) {
        payload = fs.readFileSync(entry.payloadFilePath);
      }
      this.sendRaw({ ...entry.header, ack: this.lastServerSeq }, payload);
    }
    if (pending.length > 0) {
      this.logger.info("worker", "replayed buffered events after session resume", {
        replayedCount: pending.length,
        lastWorkerSeq,
      });
    }
  }

  private handleMessage(header: EnvelopeHeader, payload: Buffer): void {
    this.pruneOutbox(typeof header.ack === "number" ? header.ack : undefined);

    if (header.type === "worker.welcome") {
      const welcome = header as WorkerWelcomeHeader;
      if (!welcome.resumed) {
        // Gateway restarted or old session expired: reset sequence counters and drop orphaned queue items
        this.lastServerSeq = 0;
        this.nextWorkerSeq = 1;
        this.outbox.clear();
        this.stagedRefs.clear();
        this.stagedControls.clear();
        this.jobQueue.length = 0;
        if (this.activeJobId && this.activeDriver) {
          this.cancelledJobs.add(this.activeJobId);
          this.activeDriver.cancelCurrent?.();
        }
      }
      this.logger.info("worker", welcome.resumed ? "logical session resumed with gateway" : "registered new session with gateway", {
        sessionId: welcome.sessionId,
        lastWorkerSeq: welcome.lastWorkerSeq,
        graceMs: welcome.graceMs,
        outboxSize: this.outbox.size,
      });
      if (welcome.resumed) {
        this.replayOutbox(welcome.lastWorkerSeq);
      }
      return;
    }

    if (header.type === "ping") {
      this.sendRaw({ type: "pong", ts: header.ts ?? Date.now(), ack: this.lastServerSeq });
      return;
    }
    if (header.type === "pong" || header.type === "ack") {
      return;
    }

    // Deduplicate reliable server -> worker frames across reconnects
    if (typeof header.seq === "number") {
      if (header.seq <= this.lastServerSeq) {
        this.sendRaw({ type: "ack", ack: this.lastServerSeq });
        return;
      }
      this.lastServerSeq = header.seq;
      this.sendRaw({ type: "ack", ack: this.lastServerSeq });
    }

    if (header.type === "worker.unload") {
      this.registry.unloadActive();
      this.cutoutEngine?.unload();
      this.logger.info("worker", "unloaded local VRAM models on gateway request");
      return;
    }

    if (header.type === "cutout.dispatch") {
      const reqHdr = header as CutoutDispatchHeader;
      void this.executeCutout(reqHdr, Buffer.from(payload));
      return;
    }

    if (header.type === "job.ref") {
      const refHdr = header as JobRefHeader;
      let list = this.stagedRefs.get(refHdr.jobId);
      if (!list) {
        list = new Array<Buffer>(Math.max(1, refHdr.refTotal));
        this.stagedRefs.set(refHdr.jobId, list);
      }
      list[refHdr.refIndex] = Buffer.from(payload);
      return;
    }

    if (header.type === "job.control") {
      const ctrlHdr = header as JobControlHeader;
      this.stagedControls.set(ctrlHdr.jobId, Buffer.from(payload));
      return;
    }

    if (header.type === "job.cancel") {
      const cancelHdr = header as JobCancelHeader;
      this.stagedRefs.delete(cancelHdr.jobId);
      this.stagedControls.delete(cancelHdr.jobId);
      this.logger.info("worker", "received job.cancel from gateway", {
        jobId: cancelHdr.jobId,
        activeJobId: this.activeJobId,
      });
      // Immediately evict if still waiting in queue
      const qIdx = this.jobQueue.findIndex((j) => j.jobId === cancelHdr.jobId);
      if (qIdx >= 0) {
        this.jobQueue.splice(qIdx, 1);
        this.sendReliable({
          type: "job.error",
          jobId: cancelHdr.jobId,
          message: "cancelled",
          cancelled: true,
        } as JobErrorHeader);
        return;
      }
      if (this.activeJobId === cancelHdr.jobId && this.activeDriver) {
        this.cancelledJobs.add(cancelHdr.jobId);
        this.activeDriver.cancelCurrent?.();
      } else {
        // Cancel arrived slightly before dispatch; keep bounded set
        this.cancelledJobs.add(cancelHdr.jobId);
        if (this.cancelledJobs.size > 256) {
          const oldest = this.cancelledJobs.values().next().value;
          if (oldest) this.cancelledJobs.delete(oldest);
        }
      }
      return;
    }

    if (header.type === "job.dispatch") {
      const dispatch = header as JobDispatchHeader;
      this.jobQueue.push(dispatch);
      void this.drainQueue();
    }
  }

  private async drainQueue(): Promise<void> {
    if (this.processingQueue) return;
    this.processingQueue = true;
    try {
      while (this.jobQueue.length > 0 && !this.stopped) {
        const job = this.jobQueue.shift()!;
        await this.executeJob(job);
      }
    } finally {
      this.processingQueue = false;
    }
  }

  private async executeJob(job: JobDispatchHeader): Promise<void> {
    const refs = (this.stagedRefs.get(job.jobId) ?? []).filter(Boolean);
    this.stagedRefs.delete(job.jobId);
    const controlBuf = this.stagedControls.get(job.jobId);
    this.stagedControls.delete(job.jobId);

    if (this.cancelledJobs.has(job.jobId)) {
      this.cancelledJobs.delete(job.jobId);
      this.sendReliable({
        type: "job.error",
        jobId: job.jobId,
        message: "cancelled",
        cancelled: true,
      } as JobErrorHeader);
      return;
    }

    const t0 = performance.now();
    let historyStarted = false;

    try {
      const preset = this.registry.resolveDescriptor(job.modelId);
      const driver = this.registry.acquire(preset);

      // Local dual-write persistence: save reference & control images and start SQLite record with Gateway's jobId
      const refFiles = refs.length > 0 ? this.history.saveRefBuffers(refs) : [];
      let controlImagePath: string | undefined;
      if (controlBuf && controlBuf.length > 0) {
        const savedCtrl = this.history.saveRefBuffers([controlBuf]);
        if (savedCtrl[0]) {
          controlImagePath = path.join(this.cfg.staticDir, "refs", savedCtrl[0]);
          refFiles.push(savedCtrl[0]);
        }
      }
      const resolvedLoraPath = job.loraPath
        ? resolveSafeLoraPath(job.loraPath, this.cfg.loraDir)
        : preset.defaultLoraPath;
      this.history.startJob({
        id: job.jobId,
        workerId: this.cfg.workerId,
        source: job.source,
        model: preset.id,
        backend: this.cfg.backend,
        prompt: job.prompt,
        negativePrompt: job.negativePrompt,
        width: job.width,
        height: job.height,
        steps: job.steps,
        seed: job.seed,
        batch: job.batch,
        refCount: refs.length,
        refFiles,
      });
      historyStarted = true;

      this.activeJobId = job.jobId;
      this.activeDriver = driver;

      this.logger.info("worker", "executing remote job", {
        jobId: job.jobId,
        model: preset.id,
        size: `${job.width}x${job.height}`,
        steps: job.steps,
        batch: job.batch,
        refs: refs.length,
      });

      const result = await driver.generate({
        prompt: job.prompt,
        negativePrompt: job.negativePrompt,
        guidanceScale: job.guidanceScale,
        width: job.width,
        height: job.height,
        steps: job.steps,
        batch: job.batch,
        seed: job.seed,
        outputFormat: job.outputFormat,
        loraPath: resolvedLoraPath,
        loraScale: job.loraScale ?? preset.defaultLoraScale,
        controlImagePath,
        controlScale: controlImagePath ? (job.controlScale ?? 1.0) : undefined,
        refImageBuffers: refs.length > 0 ? refs : undefined,
      });

      // Save all generated images locally BEFORE sending over WS (guarantees local archive + disk-backed replay!)
      const localFileNames: string[] = [];
      const localFilePaths: string[] = [];
      for (const img of result.images) {
        const url = saveGeneratedImage(this.cfg.staticDir, this.cfg.publicBaseUrl, img.data, job.outputFormat);
        const fileName = url.slice(url.lastIndexOf("/") + 1);
        localFileNames.push(fileName);
        localFilePaths.push(path.join(this.cfg.staticDir, fileName));
      }
      this.history.completeJob(job.jobId, localFileNames, result.timings, this.cfg.workerId);

      this.logger.info("worker", "remote job completed & persisted locally", {
        jobId: job.jobId,
        count: localFileNames.length,
        wallMs: Math.round(performance.now() - t0),
        totalMs: Math.round(result.timings.totalMs),
      });

      for (let i = 0; i < result.images.length; i++) {
        const img = result.images[i];
        const imgHeader: JobImageHeader = {
          type: "job.image",
          jobId: job.jobId,
          index: i,
          total: result.images.length,
          width: img.width,
          height: img.height,
          seed: img.seed,
          format: job.outputFormat,
          timings: result.timings,
          backend: result.backend,
        };
        this.sendReliable(imgHeader, localFilePaths[i], img.data);
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      const isCancelled = this.cancelledJobs.has(job.jobId) || msg.toLowerCase().includes("cancel");
      if (historyStarted) {
        this.history.failJob(job.jobId, isCancelled ? "Cancelled by client" : msg);
      }
      this.logger.info("worker", isCancelled ? "remote job cancelled mid-inference" : "remote job failed", {
        jobId: job.jobId,
        wallMs: Math.round(performance.now() - t0),
        error: msg,
      });
      this.sendReliable({
        type: "job.error",
        jobId: job.jobId,
        message: isCancelled ? "cancelled" : msg,
        cancelled: isCancelled,
      } as JobErrorHeader);
    } finally {
      this.cancelledJobs.delete(job.jobId);
      if (this.activeJobId === job.jobId) {
        this.activeJobId = null;
        this.activeDriver = null;
      }
    }
  }

  private async executeCutout(job: CutoutDispatchHeader, imagePayload: Buffer): Promise<void> {
    if (!this.cutoutEngine) {
      this.sendReliable({
        type: "cutout.error",
        jobId: job.jobId,
        message: "BiRefNet cutout engine is not available on this worker",
      } as CutoutErrorHeader);
      return;
    }

    const t0 = performance.now();
    try {
      const result = await this.cutoutEngine.cutout({
        imageBuffer: imagePayload,
        bg: job.bg,
        outputFormat: job.outputFormat,
        returnMask: Boolean(job.returnMask),
      });

      const hasMask = Boolean(job.returnMask && result.maskData && result.maskData.length > 0);
      if (hasMask && result.maskData) {
        const maskHdr: CutoutMaskHeader = {
          type: "cutout.mask",
          jobId: job.jobId,
        };
        this.sendReliable(maskHdr, undefined, result.maskData);
      }

      const resHdr: CutoutResultHeader = {
        type: "cutout.result",
        jobId: job.jobId,
        contentType: result.contentType,
        width: result.width,
        height: result.height,
        foregroundRatio: result.foregroundRatio,
        timings: result.timings,
        model: result.model,
        hasMask,
      };
      this.sendReliable(resHdr, undefined, result.data);

      this.logger.info("worker", "remote cutout completed", {
        jobId: job.jobId,
        size: `${result.width}x${result.height}`,
        bg: job.bg,
        totalMs: Math.round(result.timings.totalMs),
        wallMs: Math.round(performance.now() - t0),
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.logger.error("worker", "remote cutout failed", {
        jobId: job.jobId,
        error: msg,
      });
      this.sendReliable({
        type: "cutout.error",
        jobId: job.jobId,
        message: msg,
      } as CutoutErrorHeader);
    }
  }
}
