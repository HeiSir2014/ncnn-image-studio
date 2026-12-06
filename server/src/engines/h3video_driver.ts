import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

export type H3VideoMode = "t2va" | "fl2va" | "ref2va";

export interface VideoProgressEvent {
  stage: "prepare" | "encode" | "denoise" | "vae" | "mux";
  step?: number;
  totalSteps?: number;
  pct: number;
  message: string;
}

export interface VideoGenerateOptions {
  mode: H3VideoMode;
  prompt: string;
  width: number;
  height: number;
  frames: number;
  steps?: number;
  seed?: number;
  roughMode?: number;
  firstFrameBuffer?: Buffer;
  lastFrameBuffer?: Buffer;
  refImageBuffers?: Buffer[];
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
  private readonly gpuId?: number;
  private readonly beforeRun?: () => void;
  private readonly onLog?: (level: "info" | "warn" | "error", msg: string) => void;
  private activeQueue: Promise<void> = Promise.resolve();

  constructor(opts: {
    binPath: string;
    modelDir: string;
    gpuId?: number;
    beforeRun?: () => void;
    onLog?: (level: "info" | "warn" | "error", msg: string) => void;
  }) {
    this.binPath = opts.binPath;
    this.modelDir = opts.modelDir;
    this.gpuId = opts.gpuId;
    this.beforeRun = opts.beforeRun;
    this.onLog = opts.onLog;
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
    const frames = Math.max(24, Math.min(362, Math.round(options.frames)));
    const steps = Math.max(4, Math.min(40, Math.round(options.steps ?? 8)));
    const roughMode = Math.max(0, Math.min(3, Math.round(options.roughMode ?? 0)));

    this.beforeRun?.();
    options.onProgress?.({ stage: "prepare", pct: 2, message: "释放图像显存并准备视频任务..." });

    const tmpDir = path.join(os.tmpdir(), `h3video-${crypto.randomUUID().slice(0, 8)}`);
    fs.mkdirSync(tmpDir, { recursive: true });
    const outPath = path.join(tmpDir, "output.webm");

    try {
      const args: string[] = [
        "-m",
        this.modelDir,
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
        // Cap ref2va short edge to 768 (16:9 long edge ~1365, safe under Vulkan's 4GB maxStorageBufferRange)
        args.push("--reference-short-edge", "768");
        for (let i = 0; i < Math.min(5, options.refImageBuffers.length); i++) {
          const pRef = path.join(tmpDir, `ref_${i}.png`);
          fs.writeFileSync(pRef, options.refImageBuffers[i]);
          args.push("-i", pRef);
        }
      }

      this.onLog?.("info", `spawning ${path.basename(this.binPath)} mode=${options.mode} size=${width}x${height} frames=${frames} steps=${steps} seed=${seed}`);
      const proc = Bun.spawn([this.binPath, ...args], {
        stdout: "pipe",
        stderr: "pipe",
      });

      const onAbort = () => {
        try {
          proc.kill();
        } catch {
          // ignore
        }
      };
      options.signal?.addEventListener("abort", onAbort, { once: true });

      const stderrLines: string[] = [];
      const parseLine = (line: string) => {
        const trimmed = line.trim();
        if (!trimmed) return;
        stderrLines.push(trimmed);
        if (stderrLines.length > 80) stderrLines.shift();
        this.onLog?.("info", trimmed);

        const stepMatch = trimmed.match(/\b(?:DiT|step)\s+(\d+)\s*\/\s*(\d+)/i);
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
        if (/text_encoder|encode|vision/i.test(trimmed)) {
          options.onProgress?.({ stage: "encode", pct: 8, message: "编码提示词与参考图..." });
        } else if (/video_vae|vae_decode|decode_video/i.test(trimmed)) {
          options.onProgress?.({ stage: "vae", pct: 86, message: "Q4_1 Video VAE 解码中..." });
        } else if (/audio_vae|mux|mp4|saved/i.test(trimmed)) {
          options.onProgress?.({ stage: "mux", pct: 95, message: "合成 48kHz 立体声音轨与 MP4..." });
        }
      };

      const pumpStream = async (stream: ReadableStream<Uint8Array> | null) => {
        if (!stream) return;
        const reader = stream.getReader();
        const decoder = new TextDecoder();
        let buf = "";
        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          buf += decoder.decode(value, { stream: true });
          const parts = buf.split(/\r?\n/);
          buf = parts.pop() ?? "";
          for (const p of parts) parseLine(p);
        }
        if (buf.trim()) parseLine(buf);
      };

      await Promise.all([pumpStream(proc.stderr), pumpStream(proc.stdout)]);
      const code = await proc.exited;
      options.signal?.removeEventListener("abort", onAbort);

      if (options.signal?.aborted) {
        throw new Error("cancelled");
      }
      if (code !== 0 || !fs.existsSync(outPath)) {
        const tail = stderrLines.slice(-6).join(" | ");
        const errMsg = `h3-ncnn-vulkan failed (exit=${code}): ${tail || "no output webm"}`;
        this.onLog?.("error", errMsg);
        throw new Error(errMsg);
      }

      const mp4Data = fs.readFileSync(outPath);
      return {
        mp4Data,
        width,
        height,
        frames,
        seed,
        durationMs: Date.now() - t0,
        backend: "h3-ncnn-vulkan",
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
