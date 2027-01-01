import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import type { ServerConfig } from "../config";
import type { EngineDriver } from "../engines/driver";
import type { H3VideoRunner } from "../engines/h3video_driver";
import type { KandinskySrRunner } from "../engines/kandinsky_sr_driver";
import type { Qwen3TtsRunner } from "../engines/tts_driver";
import type { EngineRegistry } from "../engines/registry";
import { GpuScheduler } from "../gpu_scheduler";
import type { HistoryStore } from "../history";
import type { RotatingLogger } from "../logger";
import { isInternalLora } from "../lora_catalog";
import { generateImageThumbBuffer, sharedThumbnailEngine } from "../thumb";
import type { NativeCutoutEngine, NativeFaceEngine } from "../types";
import { resolveSafeLoraPath, saveGeneratedImage } from "../utils";
import { SystemMetricsSampler } from "./sys_metrics";
import {
  evaluateResourceAdmission,
  reconcileSelfVramAccounting,
  type ResourceAdmissionRequest,
  type ResourceAdmissionResult,
} from "./resource_guard";
import {
  decodeEnvelope,
  encodeEnvelope,
  presetToWorkerInfo,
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
  type WorkerWelcomeHeader,
} from "./protocol";

interface CachedLanCondition {
  id: string;
  data: Buffer;
  createdAt: number;
}

interface OutboxEntry {
  seq: number;
  header: EnvelopeHeader;
  /** Disk-backed payload path for job.image so replay buffer uses near-zero RAM */
  payloadFilePath?: string;
  /** In-memory payload for non-disk reliable frames (e.g. WS-relayed condition blobs) */
  inlinePayload?: Buffer;
}

export class WorkerAgent {
  private readonly cfg: ServerConfig;
  private readonly registry: EngineRegistry;
  private readonly cutoutEngine: NativeCutoutEngine | null;
  private readonly faceEngine: NativeFaceEngine | null;
  private readonly upscaleRunner: KandinskySrRunner | null;
  private readonly h3VideoRunner: H3VideoRunner | null;
  private readonly ttsRunner: Qwen3TtsRunner | null;
  private readonly stagedVideoFrames = new Map<string, { first?: Buffer; last?: Buffer; refs: Buffer[]; audio?: Buffer }>();
  private readonly stagedTtsInputs = new Map<string, { refAudio?: Buffer; refAudioExt?: string; embedding?: Buffer }>();
  private readonly activeVideoAborts = new Map<string, AbortController>();
  private readonly activeUpscaleAborts = new Map<string, AbortController>();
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
  private readonly stagedConditions = new Map<string, { data: Buffer; key: string; isEdit: boolean }>();
  private readonly gpuScheduler: GpuScheduler;
  private readonly cancelledJobs = new Set<string>();
  private readonly lanConditions = new Map<string, CachedLanCondition>();
  private lanConditionBytes = 0;
  private lanServer: ReturnType<typeof Bun.serve> | null = null;
  private activeJobId: string | null = null;
  private activeDriver: EngineDriver | null = null;
  private gpuCache: {
    gpuName?: string;
    vramTotalMb?: number;
    vramUsedMb?: number;
    gpuUtilPct?: number;
    gpuTempC?: number;
    gpuPowerW?: number;
    ts: number;
  } = { ts: 0 };
  private gpuSamplePromise: Promise<void> | null = null;
  private selfVramUsedMb = 0;
  /**
   * Last VRAM reading observed while ALL local worker GPU engines were unloaded and idle.
   * Used to derive our own footprint freshly from global nvidia-smi usage without stale sticky
   * deltas, while `anchoredSelfVramCeilingMb` prevents newly launched external GPU apps from
   * being misattributed as releasable worker VRAM.
   */
  private externalVramBaseMb: number | undefined = undefined;
  private anchoredModelId: string | undefined = undefined;
  private anchoredSelfVramCeilingMb: number | undefined = undefined;
  private nonImageEngineLoaded = false;
  private readonly sysMetrics: SystemMetricsSampler;

  private refreshGpuMetricsAsync(minAgeMs = 10_000): Promise<void> {
    const now = Date.now();
    if (this.gpuSamplePromise) return this.gpuSamplePromise;
    if (now - this.gpuCache.ts < minAgeMs) return Promise.resolve();
    this.gpuSamplePromise = (async () => {
      try {
        if (process.platform === "darwin") {
          const pCpu = Bun.spawn(["sysctl", "-n", "machdep.cpu.brand_string"], { stdout: "pipe", stderr: "ignore" });
          const pMem = Bun.spawn(["sysctl", "-n", "hw.memsize"], { stdout: "pipe", stderr: "ignore" });
          const pVm = Bun.spawn(["vm_stat"], { stdout: "pipe", stderr: "ignore" });
          const [cpuText, memText, vmText] = await Promise.all([
            new Response(pCpu.stdout).text(),
            new Response(pMem.stdout).text(),
            new Response(pVm.stdout).text(),
          ]);
          const [c1, c2, c3] = await Promise.all([pCpu.exited, pMem.exited, pVm.exited]);
          const brand = c1 === 0 && cpuText.trim() ? cpuText.trim() : "Apple Silicon";
          const memBytes = c2 === 0 ? Number(memText.trim()) : 0;
          const totalMb = memBytes > 0 ? Math.round(memBytes / (1024 * 1024)) : undefined;
          let usedMb: number | undefined;
          if (c3 === 0 && vmText) {
            const psMatch = vmText.match(/page size of (\d+) bytes/i);
            const pageSize = psMatch ? Number(psMatch[1]) : 16384;
            const grab = (re: RegExp) => {
              const m = vmText.match(re);
              return m ? Number(m[1]) : 0;
            };
            // Match macOS Activity Monitor "Memory Used": exclude clean file-backed cache
            // (e.g. mmap'd model weights) which macOS reclaims immediately on allocation.
            const anon = grab(/Anonymous pages:\s+(\d+)/i);
            const purgeable = grab(/Pages purgeable:\s+(\d+)/i);
            const active = grab(/Pages active:\s+(\d+)/i);
            const wired = grab(/Pages wired down:\s+(\d+)/i);
            const comp = grab(/Pages occupied by compressor:\s+(\d+)/i);
            const usedPages =
              anon > 0
                ? Math.max(0, anon - purgeable) + wired + comp
                : active + wired + comp;
            const usedBytes = usedPages * pageSize;
            if (usedBytes > 0) usedMb = Math.round(usedBytes / (1024 * 1024));
          }
          this.gpuCache = {
            gpuName: `${brand} (MoltenVK Unified)`,
            vramTotalMb: totalMb,
            vramUsedMb: usedMb,
            ts: Date.now(),
          };
          return;
        }
        const proc = Bun.spawn(
          [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.used,utilization.gpu,temperature.gpu,power.draw",
            "--format=csv,noheader,nounits",
          ],
          { stdout: "pipe", stderr: "ignore" }
        );
        const text = await new Response(proc.stdout).text();
        if ((await proc.exited) === 0) {
          const line = text.trim().split(/\r?\n/)[0] ?? "";
          const parts = line.split(",").map((s) => s.trim());
          if (parts.length >= 3) {
            const parseOptNum = (s?: string) => {
              if (!s || s === "[N/A]") return undefined;
              const n = Number(s);
              return Number.isFinite(n) ? n : undefined;
            };
            const powerRaw = parseOptNum(parts[5]);
            this.gpuCache = {
              gpuName: parts[0] || undefined,
              vramTotalMb: parseOptNum(parts[1]),
              vramUsedMb: parseOptNum(parts[2]),
              gpuUtilPct: parseOptNum(parts[3]),
              gpuTempC: parseOptNum(parts[4]),
              gpuPowerW: powerRaw !== undefined ? Math.round(powerRaw * 10) / 10 : undefined,
              ts: Date.now(),
            };
          }
        }
      } catch {
        // nvidia-smi / sysctl unavailable; gracefully degrade
      } finally {
        this.gpuCache.ts = Date.now();
        this.gpuSamplePromise = null;
      }
    })();
    return this.gpuSamplePromise;
  }

  private async refreshGpuMetricsNow(maxAgeMs = 3_000): Promise<void> {
    try {
      await Promise.race([
        this.refreshGpuMetricsAsync(maxAgeMs),
        new Promise<void>((resolve) => setTimeout(resolve, 2_500)),
      ]);
    } catch {
      // ignore timeout/errors
    }
  }

  private canRefreshExternalBaseline(): boolean {
    return this.gpuScheduler.depth === 0 && !this.nonImageEngineLoaded;
  }

  private currentSelfVramUsedMb(
    modelsLoaded: boolean,
    vramUsedMb: number | undefined = this.gpuCache.vramUsedMb,
    allowBaselineRefresh = false,
    applyCeiling = true
  ): number {
    if (!modelsLoaded) {
      this.anchoredModelId = undefined;
      this.anchoredSelfVramCeilingMb = undefined;
    }
    const next = reconcileSelfVramAccounting({
      modelsLoaded,
      vramUsedMb,
      externalVramBaseMb: this.externalVramBaseMb,
      previousSelfVramMb: this.selfVramUsedMb,
      allowBaselineRefresh: allowBaselineRefresh && !this.nonImageEngineLoaded,
      maxSelfVramMb: applyCeiling ? this.anchoredSelfVramCeilingMb : undefined,
    });
    this.selfVramUsedMb = next.selfVramUsedMb;
    this.externalVramBaseMb = next.externalVramBaseMb;
    return next.selfVramUsedMb;
  }

  private async sendTelemetryPing(refreshGpu = true): Promise<void> {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return;
    if (refreshGpu) {
      await this.refreshGpuMetricsNow(0);
      if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return;
    }
    const activePreset = this.registry.getActiveDescriptor();
    const activeDriver = this.registry.getActiveDriver();
    const st = activeDriver.status();
    const gpu = this.gpuCache;
    const sys = this.sysMetrics.sample();
    const extras = this.sampleLocalExtras();
    this.sendRaw({
      type: "ping",
      ts: Date.now(),
      ack: this.lastServerSeq,
      gpuName: gpu.gpuName,
      vramTotalMb: gpu.vramTotalMb,
      vramUsedMb: gpu.vramUsedMb,
      selfVramUsedMb: this.currentSelfVramUsedMb(st.modelsLoaded, gpu.vramUsedMb, this.canRefreshExternalBaseline()),
      gpuUtilPct: gpu.gpuUtilPct,
      gpuTempC: gpu.gpuTempC,
      gpuPowerW: gpu.gpuPowerW,
      cpuUsagePct: sys.cpuUsagePct,
      cpuCores: sys.cpuCores,
      loadAvg1m: sys.loadAvg1m,
      ramTotalMb: sys.ramTotalMb,
      ramUsedMb: process.platform === "darwin" && gpu.vramUsedMb ? gpu.vramUsedMb : sys.ramUsedMb,
      processRssMb: sys.processRssMb,
      diskTotalGb: sys.diskTotalGb,
      diskUsedGb: sys.diskUsedGb,
      diskFreeGb: sys.diskFreeGb,
      platform: process.platform,
      arch: process.arch,
      modelsLoaded: st.modelsLoaded,
      queuedJobs: this.gpuScheduler.depth,
      activeModelId: activePreset.id,
      activeJobId: this.gpuScheduler.activeJobId,
      outboxSize: this.outbox.size,
      controlnetAvailable: extras.controlnetAvailable,
      cutoutAvailable: Boolean(this.cutoutEngine),
      faceAvailable: Boolean(this.faceEngine),
      upscaleAvailable: Boolean(this.upscaleRunner?.available),
      ttsAvailable: Boolean(this.ttsRunner?.available),
      ttsCapabilities: this.ttsRunner?.available ? this.ttsRunner.capabilities : undefined,
      availableLoras: extras.availableLoras,
      workerRoles: this.cfg.workerRoles,
      lanGroup: this.cfg.workerLanGroup || undefined,
      lanUrl: this.lanServer && this.cfg.workerLanUrl ? this.cfg.workerLanUrl : undefined,
    });
  }

  private async syncSelfVramAfterWorkload(pushTelemetry = true): Promise<void> {
    await this.refreshGpuMetricsNow(0);
    const activePreset = this.registry.getActiveDescriptor();
    const st = this.registry.getActiveDriver().status();
    // Re-measure uncapped right after our own workload finishes so a staged load
    // (e.g. encodeCondition loading only the text encoder ~5GB, followed by generate
    // loading the full DiT ~11.5GB) raises the ceiling instead of staying clamped low.
    // Idle pings / admission checks still enforce `anchoredSelfVramCeilingMb` to block
    // newly launched external GPU apps from being counted as releasable self VRAM.
    const measured = this.currentSelfVramUsedMb(
      st.modelsLoaded,
      this.gpuCache.vramUsedMb,
      true,
      false
    );
    if (st.modelsLoaded && measured > 0) {
      const nextCeiling = Math.max(measured + 2_048, Math.round(measured * 1.25));
      if (this.anchoredModelId !== activePreset.id) {
        this.anchoredModelId = activePreset.id;
        this.anchoredSelfVramCeilingMb = nextCeiling;
      } else {
        this.anchoredSelfVramCeilingMb = Math.max(this.anchoredSelfVramCeilingMb ?? 0, nextCeiling);
      }
    }
    if (pushTelemetry) {
      // Defer ping to the next macrotask so GpuScheduler's finally block has already
      // decremented `depth` and cleared `activeJobId` before we report idle telemetry.
      setTimeout(() => {
        void this.sendTelemetryPing(false).catch(() => {});
      }, 0);
    }
  }

  private async checkLocalResourceAdmission(
    req: ResourceAdmissionRequest
  ): Promise<{ result: ResourceAdmissionResult; ramUsedMb: number; vramUsedMb?: number; selfVramUsedMb: number }> {
    // Force a fresh nvidia-smi sample: the single-concurrency scheduler is idle here, so stale
    // mid-inference peaks or already-freed VRAM from the previous job must not skew admission.
    await this.refreshGpuMetricsNow(0);
    const activePreset = this.registry.getActiveDescriptor();
    const st = this.registry.getActiveDriver().status();
    const gpu = this.gpuCache;
    const sys = this.sysMetrics.sample();
    const ramUsedMb = process.platform === "darwin" && gpu.vramUsedMb ? gpu.vramUsedMb : sys.ramUsedMb;
    const selfVramUsedMb = this.currentSelfVramUsedMb(st.modelsLoaded, gpu.vramUsedMb, true);
    const result = evaluateResourceAdmission(
      {
        ramTotalMb: sys.ramTotalMb,
        ramUsedMb,
        processRssMb: sys.processRssMb,
        vramTotalMb: gpu.vramTotalMb,
        vramUsedMb: gpu.vramUsedMb,
        selfVramUsedMb,
        gpuName: gpu.gpuName,
        platform: process.platform,
        modelsLoaded: st.modelsLoaded,
        activeModelId: activePreset.id,
      },
      req
    );
    return { result, ramUsedMb, vramUsedMb: gpu.vramUsedMb, selfVramUsedMb };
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
    faceEngine?: NativeFaceEngine | null;
    upscaleRunner?: KandinskySrRunner | null;
    h3VideoRunner?: H3VideoRunner | null;
    ttsRunner?: Qwen3TtsRunner | null;
    history: HistoryStore;
    logger: RotatingLogger;
  }) {
    this.cfg = opts.cfg;
    this.registry = opts.registry;
    this.cutoutEngine = opts.cutoutEngine ?? null;
    this.faceEngine = opts.faceEngine ?? null;
    this.upscaleRunner = opts.upscaleRunner ?? null;
    this.h3VideoRunner = opts.h3VideoRunner ?? null;
    this.ttsRunner = opts.ttsRunner ?? null;
    this.history = opts.history;
    this.logger = opts.logger;
    this.sysMetrics = new SystemMetricsSampler(opts.cfg.staticDir);
    this.gpuScheduler = new GpuScheduler({
      onBeforeWorkloadSwitch: (prevKind, nextKind) => {
        if (nextKind === "video" && prevKind !== "video") {
          this.logger.info("worker", "GPU VRAM handoff: unloading image/cutout/tts engines before H3-Video", {
            prevKind,
            nextKind,
          });
          this.registry.unloadActive();
          this.selfVramUsedMb = 0;
          this.anchoredModelId = undefined;
          this.anchoredSelfVramCeilingMb = undefined;
          this.cutoutEngine?.unload();
          this.ttsRunner?.unload();
        } else if (nextKind === "upscale" && prevKind !== "upscale") {
          this.logger.info("worker", "GPU VRAM handoff: unloading resident engines before Kandinsky-SR", {
            prevKind,
            nextKind,
          });
          this.registry.unloadActive();
          this.selfVramUsedMb = 0;
          this.anchoredModelId = undefined;
          this.anchoredSelfVramCeilingMb = undefined;
          this.cutoutEngine?.unload();
          this.h3VideoRunner?.unload();
          this.ttsRunner?.unload();
          this.nonImageEngineLoaded = false;
          Bun.gc(true);
        } else if (nextKind === "tts" && prevKind !== "tts") {
          this.logger.info("worker", "GPU VRAM handoff: unloading image/cutout/video engines before Qwen3-TTS", {
            prevKind,
            nextKind,
          });
          this.registry.unloadActive();
          this.selfVramUsedMb = 0;
          this.anchoredModelId = undefined;
          this.anchoredSelfVramCeilingMb = undefined;
          this.cutoutEngine?.unload();
          this.h3VideoRunner?.unload();
        } else if (prevKind === "video" && nextKind !== "video") {
          this.logger.info("worker", "GPU VRAM handoff: unloading H3-Video --serve before image/cutout", {
            prevKind,
            nextKind,
          });
          this.h3VideoRunner?.unload();
          if (nextKind === "image") this.nonImageEngineLoaded = false;
        } else if (prevKind === "tts" && nextKind !== "tts") {
          this.logger.info("worker", "GPU VRAM handoff: unloading Qwen3-TTS before image/cutout", {
            prevKind,
            nextKind,
          });
          this.ttsRunner?.unload();
          if (nextKind === "image") this.nonImageEngineLoaded = false;
        }
      },
      onLog: (level, msg, meta) => this.logger[level]("worker", msg, meta),
    });
  }

  start(): void {
    this.stopped = false;
    this.startLanConditionServerIfNeeded();
    this.refreshGpuMetricsAsync();
    this.connect();
    this.pingTimer = setInterval(() => {
      if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return;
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
      // Refresh nvidia-smi before reporting telemetry so a job that just finished/cancelled does
      // not leave stale high VRAM usage in the gateway session for another 15s ping cycle.
      void this.sendTelemetryPing(true).catch(() => {});
    }, 15_000);
  }

  stop(): void {
    this.stopped = true;
    this.ttsRunner?.unload();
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
    if (this.lanServer) {
      try {
        this.lanServer.stop(true);
      } catch {
        // ignore
      }
      this.lanServer = null;
    }
    this.lanConditions.clear();
    this.lanConditionBytes = 0;
  }

  private startLanConditionServerIfNeeded(): void {
    if (this.lanServer) return;
    if (!this.cfg.workerRoles.includes("encode") || this.cfg.workerLanPort <= 0) return;
    try {
      const token = this.cfg.workerToken;
      this.lanServer = Bun.serve({
        hostname: "0.0.0.0",
        port: this.cfg.workerLanPort,
        fetch: (req) => {
          const url = new URL(req.url);
          if (req.method === "GET" && url.pathname === "/health") {
            return new Response("ok");
          }
          if (req.method === "GET" && url.pathname.startsWith("/conditions/")) {
            if (token) {
              const auth = req.headers.get("authorization") ?? "";
              if (auth !== `Bearer ${token}`) {
                return new Response("unauthorized", { status: 401 });
              }
            }
            const id = url.pathname.slice("/conditions/".length);
            const entry = this.lanConditions.get(id);
            if (!entry) {
              return new Response("not found", { status: 404 });
            }
            return new Response(new Uint8Array(entry.data), {
              headers: {
                "Content-Type": "application/octet-stream",
                "Cache-Control": "no-store",
              },
            });
          }
          return new Response("not found", { status: 404 });
        },
      });
      this.logger.info("worker", "LAN condition HTTP server listening", {
        port: this.cfg.workerLanPort,
        lanUrl: this.cfg.workerLanUrl,
        lanGroup: this.cfg.workerLanGroup,
      });
    } catch (err) {
      this.lanServer = null;
      this.logger.warn("worker", "failed to start LAN condition HTTP server; will fall back to WS relay", {
        port: this.cfg.workerLanPort,
        error: err instanceof Error ? err.message : String(err),
      });
    }
  }

  private storeLanCondition(data: Buffer): string {
    const now = Date.now();
    const maxAgeMs = 5 * 60_000;
    const maxBytes = 64 * 1024 * 1024;
    const maxEntries = 8;

    for (const [k, v] of this.lanConditions.entries()) {
      if (now - v.createdAt > maxAgeMs) {
        this.lanConditions.delete(k);
        this.lanConditionBytes = Math.max(0, this.lanConditionBytes - v.data.byteLength);
      }
    }
    while (
      (this.lanConditions.size >= maxEntries || this.lanConditionBytes + data.byteLength > maxBytes) &&
      this.lanConditions.size > 0
    ) {
      const oldestKey = this.lanConditions.keys().next().value;
      if (!oldestKey) break;
      const oldest = this.lanConditions.get(oldestKey);
      this.lanConditions.delete(oldestKey);
      if (oldest) {
        this.lanConditionBytes = Math.max(0, this.lanConditionBytes - oldest.data.byteLength);
      }
    }

    const id = crypto.randomUUID();
    this.lanConditions.set(id, { id, data, createdAt: now });
    this.lanConditionBytes += data.byteLength;
    return id;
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

    ws.onopen = async () => {
      this.reconnectDelayMs = 500;
      this.lastRxAt = Date.now();
      // Gateway may dispatch jobs immediately after worker.hello; make sure the telemetry in it
      // reflects the current post-unload/post-job VRAM rather than a cached mid-inference sample.
      await this.refreshGpuMetricsNow(0);
      if (this.ws !== ws) return;
      const activePreset = this.registry.getActiveDescriptor();
      const activeDriver = this.registry.getActiveDriver();
      const st = activeDriver.status();
      const gpu = this.gpuCache;
      const sys = this.sysMetrics.sample();
      const extras = this.sampleLocalExtras();
      const hello: WorkerHelloHeader = {
        type: "worker.hello",
        workerId: this.cfg.workerId,
        sessionId: this.sessionId,
        lastServerSeq: this.lastServerSeq,
        presets: [
          ...this.registry.listPresets().map(presetToWorkerInfo),
          ...(this.h3VideoRunner?.available
            ? (() => {
                const base = path.basename(this.cfg.h3VideoModelDir.replace(/[\\/]+$/, "")).toLowerCase();
                const isQ4Sq = base.includes("q4sq");
                const isPika6 = base.includes("pika6");
                const isTurbo4 = base.includes("turbo4");
                const hasVsr = Boolean(this.cfg.h3RelayVsrWanPath && this.cfg.h3RelayVsrVaePath);
                const vsrTag = hasVsr ? " + RelayVSR 2x 1080P" : "";
                const tag = `${isQ4Sq ? "Q4_SQ" : "Q4_1"} ${isPika6 ? "Pika 6-Step" : isTurbo4 ? "4-Step" : "原生 8-Step"}${vsrTag}`;
                const list = [
                  {
                    id: "minimax-h3-video",
                    label: `MiniMax H3-Video（${tag} · T2VA/FL2VA/Ref2VA）`,
                    family: "h3video",
                    isTurboModel: true,
                    defaultSteps: isPika6 ? 6 : isTurbo4 ? 4 : 8,
                  },
                ];
                if (this.cfg.h3VideoPika6ModelDir) {
                  list.push({
                    id: "minimax-h3-video-pika6",
                    label: `MiniMax H3-Video Pika（Q4_SQ 6-Step${vsrTag} · Ref2VA 极速）`,
                    family: "h3video",
                    isTurboModel: true,
                    defaultSteps: 6,
                  });
                }
                return list;
              })()
            : []),
        ],
        capabilities: activeDriver.capabilities,
        gpuName: gpu.gpuName,
        vramTotalMb: gpu.vramTotalMb,
        vramUsedMb: gpu.vramUsedMb,
        selfVramUsedMb: this.currentSelfVramUsedMb(st.modelsLoaded, gpu.vramUsedMb, this.canRefreshExternalBaseline()),
        gpuUtilPct: gpu.gpuUtilPct,
        gpuTempC: gpu.gpuTempC,
        gpuPowerW: gpu.gpuPowerW,
        cpuUsagePct: sys.cpuUsagePct,
        cpuCores: sys.cpuCores,
        loadAvg1m: sys.loadAvg1m,
        ramTotalMb: sys.ramTotalMb,
        ramUsedMb: process.platform === "darwin" && gpu.vramUsedMb ? gpu.vramUsedMb : sys.ramUsedMb,
        processRssMb: sys.processRssMb,
        diskTotalGb: sys.diskTotalGb,
        diskUsedGb: sys.diskUsedGb,
        diskFreeGb: sys.diskFreeGb,
        platform: process.platform,
        arch: process.arch,
        modelsLoaded: st.modelsLoaded,
        queuedJobs: this.gpuScheduler.depth,
        activeModelId: activePreset.id,
        activeJobId: this.gpuScheduler.activeJobId,
        controlnetAvailable: extras.controlnetAvailable,
        cutoutAvailable: Boolean(this.cutoutEngine),
        faceAvailable: Boolean(this.faceEngine),
        upscaleAvailable: Boolean(this.upscaleRunner?.available),
        ttsAvailable: Boolean(this.ttsRunner?.available),
        ttsCapabilities: this.ttsRunner?.available ? this.ttsRunner.capabilities : undefined,
        availableLoras: extras.availableLoras,
        workerRoles: this.cfg.workerRoles,
        lanGroup: this.cfg.workerLanGroup || undefined,
        lanUrl: this.lanServer && this.cfg.workerLanUrl ? this.cfg.workerLanUrl : undefined,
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
      const reasonLower = String(evt.reason || "").toLowerCase();
      if (evt.code === 1009 || reasonLower.includes("too big") || reasonLower.includes("payload")) {
        // Poison-pill protection: evict oversize outbox payloads so we never enter an infinite
        // reconnect -> replay -> "Received too big message" loop.
        for (const [seq, entry] of [...this.outbox.entries()]) {
          const payloadBytes = entry.inlinePayload?.byteLength ?? 0;
          if (payloadBytes > 8 * 1024 * 1024) {
            this.outbox.delete(seq);
            const h = entry.header as { type?: string; jobId?: string };
            this.logger.error("worker", "evicted oversize outbox frame rejected by gateway", {
              seq,
              type: h.type,
              jobId: h.jobId,
              payloadBytes,
            });
            if (h.jobId && h.type === "job.encode.result") {
              this.sendReliable({
                type: "job.encode.error",
                jobId: h.jobId,
                message: `Condition blob (${Math.round(payloadBytes / (1024 * 1024))} MB) exceeded WebSocket frame limit`,
              } as JobEncodeErrorHeader);
            } else if (h.jobId && h.type === "job.image") {
              this.sendReliable({
                type: "job.error",
                jobId: h.jobId,
                message: `Image payload (${Math.round(payloadBytes / (1024 * 1024))} MB) exceeded WebSocket frame limit`,
              } as JobErrorHeader);
            }
          }
        }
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
      const encoded = encodeEnvelope(header, payload);
      // Copy into an ArrayBuffer-backed Uint8Array so WebSocket.send satisfies strict TS BufferSource typing.
      const frame = new Uint8Array(encoded.byteLength);
      frame.set(encoded);
      this.ws.send(frame);
      return true;
    } catch {
      return false;
    }
  }

  private sendReliable(header: EnvelopeHeader, payloadFilePath?: string, immediatePayload?: Buffer): number {
    const seq = this.nextWorkerSeq++;
    const fullHeader: EnvelopeHeader = { ...header, seq, ack: this.lastServerSeq };
    this.outbox.set(seq, {
      seq,
      header: fullHeader,
      payloadFilePath,
      inlinePayload: payloadFilePath ? undefined : immediatePayload,
    });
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
      let payload: Buffer | undefined = entry.inlinePayload;
      if (!payload && entry.payloadFilePath && fs.existsSync(entry.payloadFilePath)) {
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
        this.stagedConditions.clear();
        this.stagedVideoFrames.clear();
        this.gpuScheduler.clearQueued("gateway session reset", true);
        if (this.activeJobId && this.activeDriver) {
          this.cancelledJobs.add(this.activeJobId);
          this.activeDriver.cancelCurrent?.();
        }
        for (const ac of this.activeVideoAborts.values()) {
          ac.abort();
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
      const doUnload = async () => {
        this.registry.unloadActive();
        this.selfVramUsedMb = 0;
        this.anchoredModelId = undefined;
        this.anchoredSelfVramCeilingMb = undefined;
        this.cutoutEngine?.unload();
        this.h3VideoRunner?.unload();
        this.ttsRunner?.unload();
        this.nonImageEngineLoaded = false;
        this.lanConditions.clear();
        this.lanConditionBytes = 0;
        this.gpuScheduler.markUnloaded();
        Bun.gc(false);
        await this.syncSelfVramAfterWorkload();
        this.logger.info("worker", "unloaded local VRAM models (image + cutout + video + tts) on gateway request");
      };
      if (this.gpuScheduler.depth === 0) {
        void doUnload();
      } else {
        this.logger.info("worker", "deferring worker.unload until active GPU workload finishes", {
          activeJobId: this.gpuScheduler.activeJobId,
          queued: this.gpuScheduler.queuedCount,
        });
        void this.gpuScheduler
          .schedule({ id: `unload-${Date.now()}`, kind: "cutout", priority: -10 }, async () => {
            await doUnload();
          })
          .catch(() => {});
      }
      return;
    }

    if (header.type === "cutout.dispatch") {
      const reqHdr = header as CutoutDispatchHeader;
      const imgCopy = Buffer.from(payload);
      void this.gpuScheduler
        .schedule({ id: reqHdr.jobId, kind: "cutout" }, () => this.executeCutout(reqHdr, imgCopy))
        .catch(() => {});
      return;
    }

    if (header.type === "face.dispatch") {
      const reqHdr = header as FaceDispatchHeader;
      const imgCopy = Buffer.from(payload);
      // FaceEngine defaults to CPU (0 MiB VRAM), so execute directly without waiting on GPU diffusion jobs.
      void this.executeFace(reqHdr, imgCopy).catch(() => {});
      return;
    }

    if (header.type === "upscale.dispatch") {
      const reqHdr = header as UpscaleDispatchHeader;
      const imgCopy = Buffer.from(payload);
      const ac = new AbortController();
      this.activeUpscaleAborts.set(reqHdr.jobId, ac);
      void this.gpuScheduler
        .schedule(
          {
            id: reqHdr.jobId,
            kind: "upscale",
            signal: ac.signal,
            onCancelQueued: () => {
              this.activeUpscaleAborts.delete(reqHdr.jobId);
              this.sendReliable({
                type: "upscale.error",
                jobId: reqHdr.jobId,
                message: "cancelled",
                cancelled: true,
              } as UpscaleErrorHeader);
            },
          },
          () => this.executeUpscale(reqHdr, imgCopy, ac)
        )
        .catch(() => {});
      return;
    }

    if (header.type === "upscale.cancel") {
      const ch = header as UpscaleCancelHeader;
      this.cancelledJobs.add(ch.jobId);
      const ac = this.activeUpscaleAborts.get(ch.jobId);
      if (ac) ac.abort();
      return;
    }

    if (header.type === "tts.ref_audio") {
      const rh = header as TtsRefAudioHeader;
      const staged = this.stagedTtsInputs.get(rh.jobId) ?? {};
      staged.refAudio = Buffer.from(payload);
      staged.refAudioExt = rh.ext;
      this.stagedTtsInputs.set(rh.jobId, staged);
      return;
    }

    if (header.type === "tts.ref_embedding") {
      const eh = header as TtsRefEmbeddingHeader;
      const staged = this.stagedTtsInputs.get(eh.jobId) ?? {};
      staged.embedding = Buffer.from(payload);
      this.stagedTtsInputs.set(eh.jobId, staged);
      return;
    }

    if (header.type === "tts.dispatch") {
      const th = header as TtsDispatchHeader;
      void this.gpuScheduler
        .schedule(
          {
            id: th.jobId,
            kind: "tts",
            onCancelQueued: () => {
              this.stagedTtsInputs.delete(th.jobId);
            },
          },
          () => this.executeTts(th)
        )
        .catch(() => {});
      return;
    }

    if (header.type === "video.frame") {
      const fh = header as VideoFrameHeader;
      let staged = this.stagedVideoFrames.get(fh.jobId);
      if (!staged) {
        staged = { refs: [] };
        this.stagedVideoFrames.set(fh.jobId, staged);
      }
      const copy = Buffer.from(payload);
      if (fh.slot === "first") staged.first = copy;
      else if (fh.slot === "last") staged.last = copy;
      else if (fh.slot === "ref") staged.refs[fh.refIndex ?? staged.refs.length] = copy;
      else if (fh.slot === "ref_audio") staged.audio = copy;
      return;
    }

    if (header.type === "video.cancel") {
      const ch = header as VideoCancelHeader;
      this.stagedVideoFrames.delete(ch.jobId);
      if (this.gpuScheduler.cancelQueued(ch.jobId)) {
        return;
      }
      const ac = this.activeVideoAborts.get(ch.jobId);
      if (ac) {
        ac.abort();
      } else {
        this.cancelledJobs.add(ch.jobId);
        if (this.cancelledJobs.size > 256) {
          const oldest = this.cancelledJobs.values().next().value;
          if (oldest) this.cancelledJobs.delete(oldest);
        }
      }
      return;
    }

    if (header.type === "video.dispatch") {
      const vh = header as VideoDispatchHeader;
      void this.gpuScheduler
        .schedule(
          {
            id: vh.jobId,
            kind: "video",
            onCancelQueued: () => {
              this.stagedVideoFrames.delete(vh.jobId);
              this.sendReliable({
                type: "video.error",
                jobId: vh.jobId,
                message: "cancelled",
                cancelled: true,
              } as VideoErrorHeader);
            },
          },
          () => this.executeVideo(vh)
        )
        .catch(() => {});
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

    if (header.type === "job.condition") {
      const condHdr = header as JobConditionHeader;
      this.stagedConditions.set(condHdr.jobId, {
        data: Buffer.from(payload),
        key: condHdr.conditionKey,
        isEdit: condHdr.isEdit,
      });
      return;
    }

    if (header.type === "job.cancel") {
      const cancelHdr = header as JobCancelHeader;
      this.stagedRefs.delete(cancelHdr.jobId);
      this.stagedControls.delete(cancelHdr.jobId);
      this.stagedConditions.delete(cancelHdr.jobId);
      this.logger.info("worker", "received job.cancel from gateway", {
        jobId: cancelHdr.jobId,
        activeJobId: this.activeJobId,
      });
      // Immediately evict if still waiting in unified GPU queue
      if (this.gpuScheduler.cancelQueued(cancelHdr.jobId)) {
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
      void this.gpuScheduler
        .schedule(
          {
            id: dispatch.jobId,
            kind: "image",
            onCancelQueued: () => {
              this.stagedRefs.delete(dispatch.jobId);
              this.stagedControls.delete(dispatch.jobId);
              this.stagedConditions.delete(dispatch.jobId);
              this.sendReliable({
                type: "job.error",
                jobId: dispatch.jobId,
                message: "cancelled",
                cancelled: true,
              } as JobErrorHeader);
            },
          },
          () => this.executeJob(dispatch)
        )
        .catch(() => {});
      return;
    }

    if (header.type === "job.encode.dispatch") {
      const encDispatch = header as JobEncodeDispatchHeader;
      void this.gpuScheduler
        .schedule(
          {
            id: encDispatch.jobId,
            kind: "encode",
            onCancelQueued: () => {
              this.stagedRefs.delete(encDispatch.jobId);
              this.sendReliable({
                type: "job.encode.error",
                jobId: encDispatch.jobId,
                message: "cancelled",
                cancelled: true,
              } as JobEncodeErrorHeader);
            },
          },
          () => this.executeEncodeJob(encDispatch)
        )
        .catch(() => {});
    }
  }

  private async executeEncodeJob(job: JobEncodeDispatchHeader): Promise<void> {
    const refs = (this.stagedRefs.get(job.jobId) ?? []).filter(Boolean);
    this.stagedRefs.delete(job.jobId);

    if (this.cancelledJobs.has(job.jobId)) {
      this.cancelledJobs.delete(job.jobId);
      this.sendReliable({
        type: "job.encode.error",
        jobId: job.jobId,
        message: "cancelled",
        cancelled: true,
      } as JobEncodeErrorHeader);
      return;
    }

    const t0 = performance.now();
    try {
      const preset = this.registry.resolveDescriptor(job.modelId);
      const admission = await this.checkLocalResourceAdmission({
        kind: "encode",
        modelId: preset.id,
        modelFamily: preset.family,
      });
      if (!admission.result.allowed) {
        const msg = `Worker '${this.cfg.workerId}' refused encode job: ${admission.result.reason}`;
        this.logger.warn("worker", "refusing remote encode_condition due to local resource pressure", {
          jobId: job.jobId,
          model: preset.id,
          code: admission.result.code,
          reason: admission.result.reason,
          ramUsedMb: admission.ramUsedMb,
          vramUsedMb: admission.vramUsedMb,
          selfVramUsedMb: admission.selfVramUsedMb,
        });
        this.sendReliable({
          type: "job.encode.error",
          jobId: job.jobId,
          message: msg,
          retryable: true,
          resourceExhausted: true,
          ramUsedMb: admission.ramUsedMb,
          vramUsedMb: admission.vramUsedMb,
          selfVramUsedMb: admission.selfVramUsedMb,
        } as JobEncodeErrorHeader);
        return;
      }

      const driver = this.registry.acquire(preset);
      if (!driver.encodeCondition) {
        throw new Error("worker native addon does not support encodeCondition");
      }

      this.activeJobId = job.jobId;
      this.activeDriver = driver;

      this.logger.info("worker", "executing remote encode_condition job", {
        jobId: job.jobId,
        model: preset.id,
        size: `${job.width}x${job.height}`,
        refs: refs.length,
        preferLan: Boolean(job.preferLan),
      });

      const enc = await driver.encodeCondition({
        prompt: job.prompt,
        negativePrompt: job.negativePrompt,
        guidanceScale: job.guidanceScale,
        width: job.width,
        height: job.height,
        steps: job.steps,
        refImageBuffers: refs.length > 0 ? refs : undefined,
        precomputedConditionKey: job.conditionKey,
        precomputedConditionIsEdit: refs.length > 0,
      });

      const useLan = Boolean(job.preferLan && this.lanServer && this.cfg.workerLanUrl);
      let conditionUrl: string | undefined;
      let wsPayload: Buffer | undefined;
      if (useLan) {
        const condId = this.storeLanCondition(enc.conditionData);
        conditionUrl = `${this.cfg.workerLanUrl.replace(/\/+$/, "")}/conditions/${condId}`;
      } else {
        wsPayload = enc.conditionData;
      }

      this.logger.info("worker", "remote encode_condition completed", {
        jobId: job.jobId,
        isEdit: enc.isEdit,
        bytes: enc.conditionData.byteLength,
        transport: useLan ? "lan_http" : "ws_relay",
        wallMs: Math.round(performance.now() - t0),
        totalMs: Math.round(enc.timings.totalMs),
      });

      const resHdr: JobEncodeResultHeader = {
        type: "job.encode.result",
        jobId: job.jobId,
        conditionKey: enc.conditionKey || job.conditionKey,
        isEdit: enc.isEdit,
        conditionBytes: enc.conditionData.byteLength,
        conditionUrl,
        timings: enc.timings,
        backend: enc.backend,
      };
      this.sendReliable(resHdr, undefined, wsPayload);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      const isCancelled = this.cancelledJobs.has(job.jobId) || msg.toLowerCase().includes("cancel");
      if (!isCancelled) {
        // Release potentially wedged/OOM native engine weights (e.g. MoltenVK/Vulkan failure)
        // so subsequent jobs start from a clean memory state instead of cascading failures.
        this.registry.unloadActive();
        this.selfVramUsedMb = 0;
        this.anchoredModelId = undefined;
        this.anchoredSelfVramCeilingMb = undefined;
      }
      this.logger.info("worker", isCancelled ? "remote encode_condition cancelled" : "remote encode_condition failed", {
        jobId: job.jobId,
        wallMs: Math.round(performance.now() - t0),
        error: msg,
      });
      this.sendReliable({
        type: "job.encode.error",
        jobId: job.jobId,
        message: isCancelled ? "cancelled" : msg,
        cancelled: isCancelled,
      } as JobEncodeErrorHeader);
    } finally {
      this.cancelledJobs.delete(job.jobId);
      if (this.activeJobId === job.jobId) {
        this.activeJobId = null;
        this.activeDriver = null;
      }
      await this.syncSelfVramAfterWorkload();
    }
  }

  private async executeJob(job: JobDispatchHeader): Promise<void> {
    const refs = (this.stagedRefs.get(job.jobId) ?? []).filter(Boolean);
    this.stagedRefs.delete(job.jobId);
    const controlBuf = this.stagedControls.get(job.jobId);
    this.stagedControls.delete(job.jobId);
    const stagedCond = this.stagedConditions.get(job.jobId);
    this.stagedConditions.delete(job.jobId);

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
      const admission = await this.checkLocalResourceAdmission({
        kind: job.conditionKey ? "denoise" : "image",
        modelId: preset.id,
        modelFamily: preset.family,
        requiresControlNet: Boolean(controlBuf && controlBuf.length > 0),
      });
      if (!admission.result.allowed) {
        const msg = `Worker '${this.cfg.workerId}' refused job: ${admission.result.reason}`;
        this.logger.warn("worker", "refusing remote job due to local resource pressure", {
          jobId: job.jobId,
          model: preset.id,
          code: admission.result.code,
          reason: admission.result.reason,
          ramUsedMb: admission.ramUsedMb,
          vramUsedMb: admission.vramUsedMb,
          selfVramUsedMb: admission.selfVramUsedMb,
        });
        this.sendReliable({
          type: "job.error",
          jobId: job.jobId,
          message: msg,
          retryable: true,
          resourceExhausted: true,
          ramUsedMb: admission.ramUsedMb,
          vramUsedMb: admission.vramUsedMb,
          selfVramUsedMb: admission.selfVramUsedMb,
        } as JobErrorHeader);
        return;
      }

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
      const styleLoraName =
        job.loraPath && !isInternalLora(path.basename(job.loraPath)) ? path.basename(job.loraPath) : undefined;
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
        loraPath: styleLoraName,
        loraScale: styleLoraName ? (job.loraScale ?? preset.defaultLoraScale) : undefined,
        refCount: refs.length,
        refFiles,
      });
      historyStarted = true;

      this.activeJobId = job.jobId;
      this.activeDriver = driver;

      let precomputedConditionData: Buffer | undefined;
      let precomputedConditionKey: string | undefined;
      let precomputedConditionIsEdit: boolean | undefined;

      if (job.conditionKey) {
        precomputedConditionKey = job.conditionKey;
        precomputedConditionIsEdit = Boolean(job.conditionIsEdit);
        const alreadyCached = driver.hasCondition?.(precomputedConditionKey, precomputedConditionIsEdit) ?? false;
        if (alreadyCached) {
          this.logger.info("worker", "precomputed condition hit local cache (skipping fetch)", {
            jobId: job.jobId,
            conditionKey: precomputedConditionKey.slice(0, 12),
            isEdit: precomputedConditionIsEdit,
          });
        } else if (stagedCond && stagedCond.data.byteLength > 0) {
          precomputedConditionData = stagedCond.data;
        } else if (job.conditionUrl) {
          const fetchBegin = performance.now();
          const headers: Record<string, string> = {};
          if (this.cfg.workerToken) {
            headers["Authorization"] = `Bearer ${this.cfg.workerToken}`;
          }
          const resp = await fetch(job.conditionUrl, {
            headers,
            signal: AbortSignal.timeout(15_000),
          });
          if (!resp.ok) {
            throw new Error(`LAN condition fetch failed (${resp.status}) from ${job.conditionUrl}`);
          }
          precomputedConditionData = Buffer.from(await resp.arrayBuffer());
          this.logger.info("worker", "fetched condition blob over LAN HTTP", {
            jobId: job.jobId,
            bytes: precomputedConditionData.byteLength,
            fetchMs: Math.round(performance.now() - fetchBegin),
          });
        } else if (!job.conditionCachedOnWorker) {
          throw new Error("missing precomputed condition payload and conditionUrl");
        }
      }

      this.logger.info("worker", "executing remote job", {
        jobId: job.jobId,
        model: preset.id,
        size: `${job.width}x${job.height}`,
        steps: job.steps,
        batch: job.batch,
        refs: refs.length,
        decoupled: Boolean(precomputedConditionKey),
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
        refImageBuffers: precomputedConditionKey ? undefined : (refs.length > 0 ? refs : undefined),
        precomputedConditionData,
        precomputedConditionKey,
        precomputedConditionIsEdit,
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
        const preThumb = await generateImageThumbBuffer(img.data);
        if (preThumb && localFileNames[i]) {
          sharedThumbnailEngine.savePrecomputedThumb(
            this.cfg.staticDir,
            localFileNames[i],
            preThumb.data,
            preThumb.mime,
            "static"
          );
        }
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
          ...(preThumb ? { thumbB64: preThumb.data.toString("base64"), thumbMime: preThumb.mime } : {}),
        };
        this.sendReliable(imgHeader, localFilePaths[i], img.data);
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      const isCancelled = this.cancelledJobs.has(job.jobId) || msg.toLowerCase().includes("cancel");
      if (historyStarted) {
        this.history.failJob(job.jobId, isCancelled ? "Cancelled by client" : msg);
      }
      if (!isCancelled) {
        // Unload active engine after a non-cancel inference failure so wedged GPU/unified-memory
        // allocations (e.g. MoltenVK single_blocks failure) are returned immediately.
        this.registry.unloadActive();
        this.selfVramUsedMb = 0;
        this.anchoredModelId = undefined;
        this.anchoredSelfVramCeilingMb = undefined;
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
      await this.syncSelfVramAfterWorkload();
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
      this.nonImageEngineLoaded = true;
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

      const preThumb = await generateImageThumbBuffer(result.data);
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
        ...(preThumb ? { thumbB64: preThumb.data.toString("base64"), thumbMime: preThumb.mime } : {}),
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

  private async executeFace(job: FaceDispatchHeader, imagePayload: Buffer): Promise<void> {
    if (!this.faceEngine) {
      this.sendReliable({
        type: "face.error",
        jobId: job.jobId,
        message: "Dual-core FaceEngine is not available on this worker",
      } as FaceErrorHeader);
      return;
    }
    try {
      const result = await this.faceEngine.detect({
        imageBuffer: imagePayload,
        scoreThreshold: job.scoreThreshold,
        nmsThreshold: job.nmsThreshold,
        maxFaces: job.maxFaces,
        extractEmbeddings: job.extractEmbeddings ?? true,
      });
      const payloadBuf = Buffer.from(JSON.stringify(result), "utf8");
      const resHdr: FaceResultHeader = {
        type: "face.result",
        jobId: job.jobId,
      };
      this.sendReliable(resHdr, undefined, payloadBuf);
    } catch (err) {
      this.sendReliable({
        type: "face.error",
        jobId: job.jobId,
        message: err instanceof Error ? err.message : String(err),
      } as FaceErrorHeader);
    }
  }

  private async executeUpscale(
    job: UpscaleDispatchHeader,
    imagePayload: Buffer,
    ac: AbortController
  ): Promise<void> {
    if (!this.upscaleRunner?.available) {
      this.activeUpscaleAborts.delete(job.jobId);
      this.sendReliable({
        type: "upscale.error",
        jobId: job.jobId,
        message: "Kandinsky-SR upscale engine is not available on this worker",
      } as UpscaleErrorHeader);
      return;
    }
    if (this.cancelledJobs.has(job.jobId) || ac.signal.aborted) {
      this.cancelledJobs.delete(job.jobId);
      this.activeUpscaleAborts.delete(job.jobId);
      this.sendReliable({
        type: "upscale.error",
        jobId: job.jobId,
        message: "cancelled",
        cancelled: true,
      } as UpscaleErrorHeader);
      return;
    }

    const t0 = performance.now();
    try {
      const admission = await this.checkLocalResourceAdmission({ kind: "upscale" });
      if (!admission.result.allowed) {
        const msg = `Worker '${this.cfg.workerId}' refused upscale job: ${admission.result.reason}`;
        this.logger.warn("worker", "refusing remote upscale due to local resource pressure", {
          jobId: job.jobId,
          code: admission.result.code,
          reason: admission.result.reason,
          ramUsedMb: admission.ramUsedMb,
          vramUsedMb: admission.vramUsedMb,
        });
        this.sendReliable({
          type: "upscale.error",
          jobId: job.jobId,
          message: msg,
          retryable: true,
          resourceExhausted: true,
          ramUsedMb: admission.ramUsedMb,
          vramUsedMb: admission.vramUsedMb,
          selfVramUsedMb: admission.selfVramUsedMb,
        } as UpscaleErrorHeader);
        return;
      }

      const result = await this.upscaleRunner.upscale({
        imageBuffer: imagePayload,
        scale: job.scale,
        creativity: job.creativity,
        outputFormat: job.outputFormat,
        jobId: job.jobId,
        signal: ac.signal,
        onProgress: (ev) => {
          this.sendRaw({
            type: "upscale.progress",
            jobId: job.jobId,
            stage: ev.stage,
            pct: ev.pct,
            message: ev.message,
          } as UpscaleProgressHeader);
        },
      });

      const preThumb = await generateImageThumbBuffer(result.data);
      const resHdr: UpscaleResultHeader = {
        type: "upscale.result",
        jobId: job.jobId,
        contentType: result.contentType,
        width: result.width,
        height: result.height,
        sourceWidth: result.sourceWidth,
        sourceHeight: result.sourceHeight,
        scale: result.scale,
        creativity: result.creativity,
        timings: result.timings,
        model: result.model,
        ...(preThumb ? { thumbB64: preThumb.data.toString("base64"), thumbMime: preThumb.mime } : {}),
      };
      this.sendReliable(resHdr, undefined, result.data);
      this.logger.info("worker", "remote upscale completed", {
        jobId: job.jobId,
        scale: result.scale,
        creativity: result.creativity,
        size: `${result.sourceWidth}x${result.sourceHeight}->${result.width}x${result.height}`,
        totalMs: Math.round(result.timings.totalMs),
        wallMs: Math.round(performance.now() - t0),
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      const isCancelled = msg === "cancelled" || ac.signal.aborted;
      if (!isCancelled) {
        this.logger.error("worker", "remote upscale failed", { jobId: job.jobId, error: msg });
      }
      this.sendReliable({
        type: "upscale.error",
        jobId: job.jobId,
        message: isCancelled ? "cancelled" : msg,
        cancelled: isCancelled,
      } as UpscaleErrorHeader);
    } finally {
      this.activeUpscaleAborts.delete(job.jobId);
      this.cancelledJobs.delete(job.jobId);
      await this.syncSelfVramAfterWorkload();
    }
  }

  private async executeVideo(job: VideoDispatchHeader): Promise<void> {
    const staged = this.stagedVideoFrames.get(job.jobId);
    this.stagedVideoFrames.delete(job.jobId);
    if (this.cancelledJobs.has(job.jobId)) {
      this.cancelledJobs.delete(job.jobId);
      this.sendReliable({
        type: "video.error",
        jobId: job.jobId,
        message: "cancelled",
        cancelled: true,
      } as VideoErrorHeader);
      return;
    }
    if (!this.h3VideoRunner?.available) {
      this.sendReliable({
        type: "video.error",
        jobId: job.jobId,
        message: "H3-Video runner is not available on this worker",
      } as VideoErrorHeader);
      return;
    }
    const admission = await this.checkLocalResourceAdmission({
      kind: "video",
      modelId: job.modelId,
      modelFamily: "h3video",
    });
    if (!admission.result.allowed) {
      const msg = `Worker '${this.cfg.workerId}' refused video job: ${admission.result.reason}`;
      this.logger.warn("worker", "refusing remote video job due to local resource pressure", {
        jobId: job.jobId,
        model: job.modelId,
        code: admission.result.code,
        reason: admission.result.reason,
        ramUsedMb: admission.ramUsedMb,
        vramUsedMb: admission.vramUsedMb,
      });
      this.sendReliable({
        type: "video.error",
        jobId: job.jobId,
        message: msg,
        retryable: true,
        resourceExhausted: true,
        ramUsedMb: admission.ramUsedMb,
        vramUsedMb: admission.vramUsedMb,
        selfVramUsedMb: admission.selfVramUsedMb,
      } as VideoErrorHeader);
      return;
    }
    const ac = new AbortController();
    this.activeVideoAborts.set(job.jobId, ac);
    this.logger.info("worker", "executing remote video job", {
      jobId: job.jobId,
      mode: job.mode,
      size: `${job.width}x${job.height}`,
      frames: job.frames,
      steps: job.steps,
      refs: staged?.refs.filter(Boolean).length ?? 0,
    });
    try {
      this.nonImageEngineLoaded = true;
      const result = await this.h3VideoRunner.generate({
        model: job.modelId,
        mode: job.mode,
        prompt: job.prompt,
        width: job.width,
        height: job.height,
        frames: job.frames,
        steps: job.steps,
        seed: job.seed,
        sampler: job.sampler,
        sigmas: job.sigmas,
        roughMode: job.roughMode,
        useRelayVsr2x: job.useRelayVsr2x,
        vsrDetail: job.vsrDetail,
        mdWindow: job.mdWindow,
        mdOverlap: job.mdOverlap,
        mdBlend: job.mdBlend,
        dpbRefreshBeat: job.dpbRefreshBeat,
        codecSkip: job.codecSkip,
        codecGop: job.codecGop,
        spark: job.spark,
        spectral: job.spectral,
        firstFrameBuffer: staged?.first,
        lastFrameBuffer: staged?.last,
        refImageBuffers: staged?.refs.filter(Boolean),
        refAudioBuffer: staged?.audio,
        signal: ac.signal,
        onProgress: (ev) => {
          const prog: VideoProgressHeader = {
            type: "video.progress",
            jobId: job.jobId,
            stage: ev.stage,
            step: ev.step,
            totalSteps: ev.totalSteps,
            pct: ev.pct,
            message: ev.message,
          };
          this.sendRaw(prog);
        },
      });
      // Pre-compute compact WebP video poster on worker (zero ffmpeg when FL2VA has first frame)
      const preThumb = staged?.first ? await generateImageThumbBuffer(staged.first) : null;
      const resHdr: VideoResultHeader = {
        type: "video.result",
        jobId: job.jobId,
        width: result.width,
        height: result.height,
        frames: result.frames,
        seed: result.seed,
        durationMs: result.durationMs,
        backend: result.backend,
        ...(preThumb ? { thumbB64: preThumb.data.toString("base64"), thumbMime: preThumb.mime } : {}),
      };
      this.logger.info("worker", "remote video job completed", {
        jobId: job.jobId,
        durationMs: result.durationMs,
        bytes: result.mp4Data.length,
      });
      this.sendReliable(resHdr, undefined, result.mp4Data);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.logger.error("worker", "remote video job failed", { jobId: job.jobId, error: msg });
      this.sendReliable({
        type: "video.error",
        jobId: job.jobId,
        message: msg,
        cancelled: msg.toLowerCase().includes("cancel"),
      } as VideoErrorHeader);
    } finally {
      this.cancelledJobs.delete(job.jobId);
      this.activeVideoAborts.delete(job.jobId);
      await this.syncSelfVramAfterWorkload();
    }
  }

  private async executeTts(job: TtsDispatchHeader): Promise<void> {
    const staged = this.stagedTtsInputs.get(job.jobId);
    this.stagedTtsInputs.delete(job.jobId);

    if (!this.ttsRunner || !this.ttsRunner.available) {
      this.sendReliable({
        type: "tts.error",
        jobId: job.jobId,
        message: "Qwen3-TTS engine is not available on this worker",
      } as TtsErrorHeader);
      return;
    }

    this.logger.info("worker", "executing remote TTS job", {
      jobId: job.jobId,
      action: job.action,
      voice: job.voice,
      language: job.language,
      textLen: job.text?.length ?? 0,
      hasRefAudio: Boolean(staged?.refAudio),
      hasEmbedding: Boolean(staged?.embedding),
    });

    try {
      this.nonImageEngineLoaded = true;
      const result = await this.ttsRunner.run({
        action: job.action,
        modelSize: job.modelSize,
        text: job.text,
        voice: job.voice,
        instruct: job.instruct,
        language: job.language,
        seed: job.seed,
        chunkFrames: job.chunkFrames,
        pronunciations: job.pronunciations,
        refAudioBuffer: staged?.refAudio,
        refAudioExt: staged?.refAudioExt,
        refText: job.refText,
        embeddingBuffer: staged?.embedding,
        responseFormat: job.responseFormat,
      });

      const resHdr: TtsResultHeader = {
        type: "tts.result",
        jobId: job.jobId,
        action: result.action,
        contentType: result.contentType,
        sampleRate: result.sampleRate,
        durationMs: result.durationMs,
        inferMs: result.inferMs,
        backend: result.backend,
        speakers: result.speakers,
        customVoiceInstruct: result.customVoiceInstruct,
      };
      this.logger.info("worker", "remote TTS job completed", {
        jobId: job.jobId,
        action: result.action,
        durationMs: result.durationMs,
        inferMs: result.inferMs,
        bytes: result.data.length,
      });
      this.sendReliable(resHdr, undefined, result.data);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.logger.error("worker", "remote TTS job failed", { jobId: job.jobId, action: job.action, error: msg });
      this.sendReliable({
        type: "tts.error",
        jobId: job.jobId,
        message: msg,
      } as TtsErrorHeader);
    } finally {
      await this.syncSelfVramAfterWorkload();
    }
  }
}
