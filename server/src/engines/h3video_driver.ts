import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

export type H3VideoMode = "t2va" | "fl2va" | "ref2va";
export type H3VideoSampler = "res_multistep" | "euler" | "lcm";
export type H3VideoMdBlend = "pin" | "dpb" | "warmup" | "average";
export type H3VideoSpectralMode = "off" | "on" | "speed";

const PIKA_6STEP_SIGMAS = "1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0";

export interface VideoProgressEvent {
  stage: "prepare" | "encode" | "denoise" | "vae" | "mux";
  step?: number;
  totalSteps?: number;
  pct: number;
  message: string;
}

export interface VideoGenerateOptions {
  model?: string;
  mode: H3VideoMode;
  prompt: string;
  width: number;
  height: number;
  frames: number;
  steps?: number;
  seed?: number;
  sampler?: H3VideoSampler;
  sigmas?: string;
  roughMode?: number;
  draftScale?: number;
  draftSteps?: number;
  useLatentUpscaler?: boolean;
  useRelayVsr2x?: boolean;
  vsrDetail?: number;
  mdWindow?: number;
  mdOverlap?: number;
  mdBlend?: H3VideoMdBlend;
  dpbRefreshBeat?: boolean;
  dpbIdImageBuffer?: Buffer;
  codecSkip?: number;
  codecGop?: number;
  codecRefPrune?: number;
  vlmDrop?: boolean;
  spark?: number;
  spectral?: H3VideoSpectralMode;
  firstFrameBuffer?: Buffer;
  lastFrameBuffer?: Buffer;
  refImageBuffers?: Buffer[];
  refAudioBuffer?: Buffer;
  jobId?: string;
  onProgress?: (ev: VideoProgressEvent) => void;
  signal?: AbortSignal;
}

export interface VideoGenerateResult {
  mp4Data: Buffer;
  width: number;
  height: number;
  frames: number;
  seed: number;
  durationMs: number;
  backend: string;
  workerId?: string;
  thumbData?: Buffer;
  thumbMime?: "image/webp" | "image/jpeg";
}

export interface VideoRunner {
  readonly available: boolean;
  generate(options: VideoGenerateOptions): Promise<VideoGenerateResult>;
}

/**
 * Local subprocess runner for `h3-ncnn-vulkan` (MiniMax H3-Video: T2VA / FL2VA / Ref2VA + 48kHz stereo audio).
 * Always unloads resident image engines before spawning so the GPU has full VRAM headroom.
 */
export class H3VideoRunner implements VideoRunner {
  private readonly binPath: string;
  private readonly modelDir: string;
  private readonly pika6ModelDir?: string;
  private readonly latentUpscalerDir?: string;
  private readonly relayVsrWanPath?: string;
  private readonly relayVsrVaePath?: string;
  private readonly gpuId?: number;
  private readonly beforeRun?: () => void;
  private readonly onLog?: (level: "info" | "warn" | "error", msg: string) => void;
  private activeQueue: Promise<void> = Promise.resolve();

  // Persistent `--serve` worker state (keeps Vulkan device + prompt/vision conditioning cache warm).
  private workerProc: ReturnType<typeof Bun.spawn> | null = null;
  private workerReady = false;
  private workerStdoutReader: ReadableStreamDefaultReader<Uint8Array> | null = null;
  private workerStdoutDecoder = new TextDecoder();
  private workerStdoutBuf = "";
  private activeLineHandler: ((line: string) => void) | null = null;

  constructor(opts: {
    binPath: string;
    modelDir: string;
    pika6ModelDir?: string;
    latentUpscalerDir?: string;
    relayVsrWanPath?: string;
    relayVsrVaePath?: string;
    gpuId?: number;
    beforeRun?: () => void;
    onLog?: (level: "info" | "warn" | "error", msg: string) => void;
  }) {
    this.binPath = opts.binPath;
    this.modelDir = opts.modelDir;
    this.pika6ModelDir = opts.pika6ModelDir;
    this.latentUpscalerDir = opts.latentUpscalerDir;
    this.relayVsrWanPath = opts.relayVsrWanPath;
    this.relayVsrVaePath = opts.relayVsrVaePath;
    this.gpuId = opts.gpuId;
    this.beforeRun = opts.beforeRun;
    this.onLog = opts.onLog;
  }

  unload(): void {
    const proc = this.workerProc;
    this.workerProc = null;
    this.workerReady = false;
    this.workerStdoutReader = null;
    this.workerStdoutDecoder = new TextDecoder();
    this.workerStdoutBuf = "";
    this.activeLineHandler = null;
    if (proc) {
      try {
        proc.kill();
      } catch {
        // ignore
      }
    }
  }

  private async readWorkerStdoutLine(): Promise<string | null> {
    if (!this.workerStdoutReader) return null;
    while (true) {
      const nl = this.workerStdoutBuf.indexOf("\n");
      if (nl !== -1) {
        const line = this.workerStdoutBuf.slice(0, nl).replace(/\r$/, "");
        this.workerStdoutBuf = this.workerStdoutBuf.slice(nl + 1);
        return line;
      }
      const { value, done } = await this.workerStdoutReader.read();
      if (done) {
        this.workerStdoutBuf += this.workerStdoutDecoder.decode();
        if (this.workerStdoutBuf.length > 0) {
          const rest = this.workerStdoutBuf.replace(/\r$/, "");
          this.workerStdoutBuf = "";
          return rest;
        }
        return null;
      }
      this.workerStdoutBuf += this.workerStdoutDecoder.decode(value, { stream: true });
    }
  }

  private async ensureWorker(): Promise<void> {
    if (this.workerProc && this.workerReady) return;
    this.unload();

    const proc = Bun.spawn([this.binPath, "--serve"], {
      stdin: "pipe",
      stdout: "pipe",
      stderr: "pipe",
    });
    this.workerProc = proc;
    this.workerStdoutReader = (proc.stdout as ReadableStream<Uint8Array>).getReader();
    this.workerStdoutBuf = "";

    // Background stderr pump routed to whichever job is currently active.
    void (async () => {
      const reader = (proc.stderr as ReadableStream<Uint8Array>).getReader();
      const decoder = new TextDecoder();
      let buf = "";
      try {
        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          buf += decoder.decode(value, { stream: true });
          const parts = buf.split(/\r?\n/);
          buf = parts.pop() ?? "";
          for (const p of parts) this.activeLineHandler?.(p);
        }
        if (buf.trim()) this.activeLineHandler?.(buf);
      } catch {
        // stream closed on kill
      }
    })();

    const readyLine = await this.readWorkerStdoutLine();
    if (readyLine !== "H3_SERVE_READY") {
      this.unload();
      throw new Error(`h3-ncnn-vulkan --serve failed to start (got: ${readyLine ?? "EOF"})`);
    }
    this.workerReady = true;
    this.onLog?.("info", `persistent worker ready (${path.basename(this.binPath)} --serve)`);
  }

  get available(): boolean {
    return (
      fs.existsSync(this.binPath) &&
      (fs.existsSync(path.join(this.modelDir, "transformer", "fl2va", "transformer-core.ncnn.bin")) ||
        fs.existsSync(path.join(this.modelDir, "transformer", "ref2va", "transformer-core.ncnn.bin")))
    );
  }

  async generate(options: VideoGenerateOptions): Promise<VideoGenerateResult> {
    if (!this.available) {
      throw new Error(`H3-Video unavailable (bin=${this.binPath}, modelDir=${this.modelDir})`);
    }
    let release!: () => void;
    const prev = this.activeQueue;
    this.activeQueue = new Promise<void>((r) => {
      release = r;
    });
    await prev;
    try {
      return await this.runOnce(options);
    } finally {
      release();
    }
  }

  private async runOnce(options: VideoGenerateOptions): Promise<VideoGenerateResult> {
    if (options.signal?.aborted) {
      throw new Error("cancelled");
    }

    const t0 = Date.now();
    const seed =
      typeof options.seed === "number" && Number.isFinite(options.seed)
        ? Math.max(0, Math.floor(options.seed))
        : Math.floor(Math.random() * 2147483647);
    const width = Math.max(256, Math.min(1280, Math.round(options.width / 32) * 32));
    const height = Math.max(256, Math.min(1280, Math.round(options.height / 32) * 32));
    const frames = Math.max(24, Math.min(4325, Math.round(options.frames)));
    const wantPika6 = Boolean(options.model && options.model.toLowerCase().includes("pika"));
    const canUsePika6 =
      wantPika6 &&
      Boolean(this.pika6ModelDir) &&
      options.mode === "ref2va" &&
      fs.existsSync(path.join(this.pika6ModelDir!, "transformer", "ref2va", "transformer-core.ncnn.bin"));
    const activeModelDir = canUsePika6 ? this.pika6ModelDir! : this.modelDir;
    if (wantPika6 && !canUsePika6) {
      this.onLog?.("warn", `Pika 6-Step requires ref2va + h3-pika6-q4sq; falling back to ${path.basename(this.modelDir)}`);
    }
    const isPikaModel = path.basename(activeModelDir.replace(/[\\/]+$/, "")).toLowerCase().includes("pika6");
    const defaultSteps = isPikaModel ? 6 : 8;
    const steps = Math.max(4, Math.min(40, Math.round(options.steps ?? defaultSteps)));
    const roughMode = Math.max(0, Math.min(3, Math.round(options.roughMode ?? 0)));

    this.beforeRun?.();
    options.onProgress?.({ stage: "prepare", pct: 2, message: "释放图像显存并准备视频任务..." });

    const tmpDir = path.join(os.tmpdir(), `h3video-${crypto.randomUUID().slice(0, 8)}`);
    fs.mkdirSync(tmpDir, { recursive: true });
    const outPath = path.join(tmpDir, "output.webm");

    try {
      const args: string[] = [
        "-m",
        activeModelDir,
        "-t",
        options.mode,
        "-p",
        options.prompt,
        "-o",
        outPath,
        "-s",
        `${width},${height}`,
        "-f",
        String(frames),
        "-l",
        String(steps + 1),
        "-r",
        String(seed),
      ];
      if (this.gpuId !== undefined) {
        args.push("-g", String(this.gpuId));
      }
      const envVramBudget = Number(process.env.H3VIDEO_VRAM_BUDGET_MB ?? 0);
      let vramBudgetMb = Number.isFinite(envVramBudget) && envVramBudget > 0 ? Math.floor(envVramBudget) : 0;
      if (vramBudgetMb === 0) {
        try {
          const smi = Bun.spawnSync(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            { stdout: "pipe", stderr: "ignore" }
          );
          if (smi.exitCode === 0) {
            const lines = new TextDecoder().decode(smi.stdout).trim().split(/\r?\n/);
            const idx = this.gpuId !== undefined && this.gpuId >= 0 ? this.gpuId : 0;
            const freeMb = Number((lines[idx] ?? lines[0] ?? "").trim());
            // Reserve 1024 MiB headroom for Windows DWM / browser / Vulkan allocator fragmentation
            if (Number.isFinite(freeMb) && freeMb > 5120) {
              vramBudgetMb = Math.floor(freeMb - 1024);
            }
          }
        } catch {
          // Non-NVIDIA GPU or nvidia-smi unavailable: keep auto budget
        }
      }
      if (vramBudgetMb > 0) {
        args.push("--vram-budget", String(vramBudgetMb));
      }
      if (roughMode > 0) {
        args.push("--rough-mode", String(roughMode));
      }

      // Codec-Native H3 controls: DPB streaming GOP (O(1) VRAM), Beat LTP refresh, CTU dynamic skip, GOP I/B pyramid.
      let mdWindow =
        typeof options.mdWindow === "number" && Number.isFinite(options.mdWindow) && options.mdWindow > 0
          ? Math.floor(options.mdWindow)
          : 0;
      let mdOverlap =
        typeof options.mdOverlap === "number" && Number.isFinite(options.mdOverlap) && options.mdOverlap > 0
          ? Math.floor(options.mdOverlap)
          : 0;
      let mdBlend: H3VideoMdBlend | undefined = options.mdBlend;
      const hasMultiBeats = options.prompt.includes("||");
      // Auto-engage DPB O(1) streaming GOP when generating long takes (>175f / >7.3s) without an explicit window.
      // Use native 5s full-attention windows (121f) on <=550k-px canvases (e.g. 544x960 / 960x544 / 832x480)
      // to eliminate 1.4s short-window action repetition while staying 100% resident in 16 GB VRAM.
      if (frames > 175 && mdWindow === 0) {
        const pixels = width * height;
        const isNative720p = pixels > 560_000;
        mdWindow = isNative720p ? 56 : 121;
        if (mdOverlap === 0 && !hasMultiBeats) {
          mdOverlap = isNative720p ? 13 : 25;
        }
        if (!mdBlend) mdBlend = "dpb";
      }
      if (mdWindow > 0) {
        args.push("--md-window", String(mdWindow));
        args.push("--md-overlap", String(mdOverlap));
        if (mdBlend) args.push("--md-blend", mdBlend);
        if ((mdBlend ?? "pin") === "dpb") {
          if (hasMultiBeats && !options.dpbRefreshBeat) {
            args.push("--dpb-idr-beat");
          } else if (options.dpbRefreshBeat) {
            args.push("--dpb-refresh-beat");
          }
        }
        if (options.dpbIdImageBuffer && options.dpbIdImageBuffer.length > 0 && (mdBlend ?? "pin") === "dpb") {
          const pDpbId = path.join(tmpDir, "dpb_id.png");
          fs.writeFileSync(pDpbId, options.dpbIdImageBuffer);
          args.push("--dpb-id-image", pDpbId);
        }
        // Zero-FFmpeg live WebM Cluster streaming + progressive sidecar Video VAE for DPB long takes
        if ((mdBlend ?? "pin") === "dpb" && frames > mdWindow) {
          args.push("--stream-vae");
          const previewDir = process.env.NCNN_PREVIEW_DIR;
          if (previewDir) {
            args.push("--preview-dir", previewDir);
            const safeJob = (options.jobId || "").replace(/[^a-zA-Z0-9_-]/g, "");
            if (safeJob.length >= 4) {
              const liveWebmPath = path.join(previewDir, `live_${safeJob}.webm`);
              args.push("--live-webm", liveWebmPath);
            }
          }
        }
      }
      if (typeof options.codecSkip === "number" && Number.isFinite(options.codecSkip) && options.codecSkip > 0) {
        const skipVal = Math.max(0, Math.min(0.9, options.codecSkip));
        args.push("--codec-skip", String(skipVal));
      }
      if (typeof options.codecGop === "number" && Number.isFinite(options.codecGop) && options.codecGop > 0) {
        args.push("--codec-gop", String(Math.floor(options.codecGop)));
      }
      if (typeof options.codecRefPrune === "number" && Number.isFinite(options.codecRefPrune) && options.codecRefPrune > 0) {
        args.push("--codec-ref-prune", String(Math.max(0, Math.min(0.9, options.codecRefPrune))));
        if (options.vlmDrop !== false) {
          args.push("--vlm-drop");
        }
      } else if (options.vlmDrop) {
        args.push("--vlm-drop");
      }
      if (typeof options.spark === "number" && Number.isFinite(options.spark) && options.spark > 0 && options.spark < 1) {
        args.push("--spark", String(options.spark));
      }
      if (options.spectral === "on" || options.spectral === "speed") {
        args.push("--spectral", options.spectral);
      }

      // Coarse-to-Fine + FP16 CoopMat 3D Latent Upscaler (commercial 2-step refine default for 720P).
      const hasUpscaler =
        options.useLatentUpscaler !== false &&
        Boolean(this.latentUpscalerDir) &&
        fs.existsSync(path.join(this.latentUpscalerDir!, "upscaler_in.ncnn.bin"));
      const maxEdge = Math.max(width, height);
      const draftScale =
        typeof options.draftScale === "number" && Number.isFinite(options.draftScale) ? options.draftScale : 0;
      const draftSteps =
        typeof options.draftSteps === "number" && Number.isFinite(options.draftSteps)
          ? Math.floor(options.draftSteps)
          : 0;
      if (draftScale > 0 && draftScale < 1) {
        args.push("--draft-scale", String(draftScale));
        if (draftSteps > 0) {
          args.push("--draft-steps", String(draftSteps));
        }
        if (hasUpscaler && maxEdge >= 960) {
          args.push("--latent-upscaler", this.latentUpscalerDir!);
        }
      }

      const sampler: H3VideoSampler = options.sampler ?? (isPikaModel ? "lcm" : "res_multistep");
      const sigmas = options.sigmas ?? (isPikaModel && sampler === "lcm" ? PIKA_6STEP_SIGMAS : undefined);
      args.push("--sampler", sampler);
      if (sigmas) {
        args.push("--sigmas", sigmas);
      }

      const hasRelayVsr =
        Boolean(options.useRelayVsr2x) &&
        Boolean(this.relayVsrWanPath) &&
        Boolean(this.relayVsrVaePath) &&
        fs.existsSync(this.relayVsrWanPath!) &&
        fs.existsSync(this.relayVsrVaePath!);
      if (hasRelayVsr) {
        args.push("--vsr-2x", this.relayVsrWanPath!, "--vsr-vae", this.relayVsrVaePath!);
        if (typeof options.vsrDetail === "number" && Number.isFinite(options.vsrDetail)) {
          args.push("--vsr-detail", String(Math.max(0, Math.min(1, options.vsrDetail))));
        }
      }

      if (options.mode === "fl2va") {
        if (options.firstFrameBuffer && options.firstFrameBuffer.length > 0) {
          const pFirst = path.join(tmpDir, "first.png");
          fs.writeFileSync(pFirst, options.firstFrameBuffer);
          args.push("-i", pFirst);
        }
        if (options.lastFrameBuffer && options.lastFrameBuffer.length > 0) {
          const pLast = path.join(tmpDir, "last.png");
          fs.writeFileSync(pLast, options.lastFrameBuffer);
          args.push("--last-image", pLast);
        }
      } else if (options.mode === "ref2va" && options.refImageBuffers && options.refImageBuffers.length > 0) {
        // Cap ref2va short edge to 512 (safe under Vulkan's maxStorageBufferRange for high-res 1344x768 refs)
        args.push("--reference-short-edge", "512");
        for (let i = 0; i < Math.min(5, options.refImageBuffers.length); i++) {
          const pRef = path.join(tmpDir, `ref_${i}.png`);
          fs.writeFileSync(pRef, options.refImageBuffers[i]);
          args.push("-i", pRef);
        }
      }
      if (options.refAudioBuffer && options.refAudioBuffer.length > 0 && options.mode !== "t2va") {
        const pAud = path.join(tmpDir, "ref_audio.wav");
        fs.writeFileSync(pAud, options.refAudioBuffer);
        args.push("--reference-audio", pAud);
      }

      this.onLog?.(
        "info",
        `dispatching ${path.basename(this.binPath)} --serve mode=${options.mode} size=${width}x${height} frames=${frames} steps=${steps} seed=${seed} draftScale=${draftScale > 0 ? draftScale : 0}`
      );
      await this.ensureWorker();

      const onAbort = () => {
        this.unload();
      };
      options.signal?.addEventListener("abort", onAbort, { once: true });

      const stderrLines: string[] = [];
      let lastOutputAt = Date.now();
      let stalled = false;
      const rawStallMs = Number(process.env.H3VIDEO_STALL_TIMEOUT_MS);
      const stallTimeoutMs =
        Number.isFinite(rawStallMs) && rawStallMs > 0 ? Math.max(60_000, rawStallMs) : 180_000;
      const parseLine = (line: string) => {
        const trimmed = line.trim();
        if (!trimmed) return;
        lastOutputAt = Date.now();
        stderrLines.push(trimmed);
        if (stderrLines.length > 80) stderrLines.shift();
        this.onLog?.("info", trimmed);

        const stepMatch = trimmed.match(/\b(?:DiT(?:\[[^\]]+\])?|step)\s+(\d+)\s*\/\s*(\d+)/i);
        if (stepMatch) {
          const cur = Number(stepMatch[1]);
          const tot = Math.max(1, Number(stepMatch[2]));
          const pct = Math.min(82, Math.round(12 + (cur / tot) * 70));
          options.onProgress?.({
            stage: "denoise",
            step: cur,
            totalSteps: tot,
            pct,
            message: `DiT 去噪 ${cur}/${tot}`,
          });
          return;
        }
        if (/latent upscaler 3D/i.test(trimmed)) {
          options.onProgress?.({ stage: "denoise", pct: 76, message: "FP16 3D 潜空间超分中..." });
        } else if (/text_encoder|encode|vision|conditioning/i.test(trimmed)) {
          options.onProgress?.({ stage: "encode", pct: 8, message: "编码提示词与参考图..." });
        } else if (/\[RelayVSR\]/i.test(trimmed)) {
          options.onProgress?.({ stage: "vae", pct: 92, message: "RelayVSR 2x 1080P 超分中..." });
        } else if (/video_vae|vae_decode|decode_video|video VAE/i.test(trimmed)) {
          options.onProgress?.({ stage: "vae", pct: 86, message: "Video VAE 解码中..." });
        } else if (/audio_vae|mux|mp4|saved/i.test(trimmed)) {
          options.onProgress?.({ stage: "mux", pct: 95, message: "合成 48kHz 立体声音轨..." });
        }
      };

      this.activeLineHandler = parseLine;
      let reply: string | null = null;
      const stallTimer = setInterval(() => {
        if (Date.now() - lastOutputAt >= stallTimeoutMs) {
          stalled = true;
          clearInterval(stallTimer);
          this.onLog?.(
            "error",
            `h3-ncnn-vulkan stalled for >${Math.round(stallTimeoutMs / 1000)}s without progress (likely Windows WDDM VRAM spill); killing --serve to recover GPU`
          );
          this.unload();
        }
      }, 10_000);
      try {
        const escapeArg = (s: string) => s.replace(/\\/g, "\\\\").replace(/\r/g, "\\r").replace(/\n/g, "\\n");
        const payload = `RUN ${args.length}\n${args.map(escapeArg).join("\n")}\n`;
        const stdin = this.workerProc!.stdin as { write: (data: string) => unknown; flush?: () => unknown };
        stdin.write(payload);
        stdin.flush?.();

        reply = await this.readWorkerStdoutLine();
      } finally {
        clearInterval(stallTimer);
        this.activeLineHandler = null;
        options.signal?.removeEventListener("abort", onAbort);
      }

      if (stalled) {
        throw new Error(`h3-ncnn-vulkan stalled (>${Math.round(stallTimeoutMs / 1000)}s without progress; WDDM VRAM spill)`);
      }
      if (options.signal?.aborted) {
        throw new Error("cancelled");
      }
      if (reply === null) {
        this.unload();
        const tail = stderrLines.slice(-6).join(" | ");
        const errMsg = `h3-ncnn-vulkan worker exited unexpectedly: ${tail || "EOF"}`;
        this.onLog?.("error", errMsg);
        throw new Error(errMsg);
      }
      if (!reply.startsWith("H3_SERVE_OK") || !fs.existsSync(outPath)) {
        const tail = stderrLines.slice(-6).join(" | ");
        const errMsg = `h3-ncnn-vulkan failed (${reply}): ${tail || "no output webm"}`;
        this.onLog?.("error", errMsg);
        throw new Error(errMsg);
      }

      const mp4Data = fs.readFileSync(outPath);
      return {
        mp4Data,
        width: hasRelayVsr ? width * 2 : width,
        height: hasRelayVsr ? height * 2 : height,
        frames,
        seed,
        durationMs: Date.now() - t0,
        backend: hasRelayVsr ? "h3-ncnn-vulkan+RelayVSR2x" : "h3-ncnn-vulkan",
      };
    } finally {
      try {
        fs.rmSync(tmpDir, { recursive: true, force: true });
      } catch {
        // ignore
      }
    }
  }
}
