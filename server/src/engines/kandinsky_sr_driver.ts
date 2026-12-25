import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import type { UpscaleOptions, UpscaleProgressEvent, UpscaleResult, UpscaleScale, UpscaleTimings } from "../types";

const REQUIRED_MODEL_FILES = [
  "transformer/tables.bin",
  "transformer/dit_0.ncnn.param",
  "transformer/dit_0.ncnn.bin",
  "transformer/dit_1.ncnn.param",
  "transformer/dit_1.ncnn.bin",
  "transformer/dit_2.ncnn.param",
  "transformer/dit_2.ncnn.bin",
  "transformer/dit_3.ncnn.param",
  "transformer/dit_3.ncnn.bin",
  "vae/vae_encoder.ncnn.param",
  "vae/vae_encoder.ncnn.bin",
  "vae/vae_decoder.ncnn.param",
  "vae/vae_decoder.ncnn.bin",
];

export function hasUpscaleModelFiles(modelDir: string): boolean {
  try {
    return REQUIRED_MODEL_FILES.every((rel) => fs.existsSync(path.join(modelDir, rel)));
  } catch {
    return false;
  }
}

export function parseKsrProgressLine(line: string): UpscaleProgressEvent | null {
  const m = /\[ksr-progress\]\s+stage=([a-z0-9_]+)\s+pct=(\d+)/i.exec(line);
  if (!m) return null;
  const rawStage = m[1].toLowerCase();
  const pct = Math.max(0, Math.min(100, Number(m[2])));
  if (rawStage === "vae_enc") {
    return { stage: "vae_enc", pct, message: "VAE 潜空间编码中…" };
  }
  if (rawStage.startsWith("dit")) {
    const idx = rawStage === "dit_0" ? 1 : rawStage === "dit_1" ? 2 : rawStage === "dit_2" ? 3 : 4;
    return { stage: "dit", pct, message: `DiT 47层细节精修 (${idx}/4)…` };
  }
  if (rawStage === "vae_dec") {
    return { stage: "vae_dec", pct, message: "VAE 高清解码重建中…" };
  }
  if (rawStage === "wavelet") {
    return { stage: "wavelet", pct, message: "5 层小波色彩校正中…" };
  }
  return null;
}

export function parseKsrSummaryLine(line: string): {
  sourceWidth: number;
  sourceHeight: number;
  width: number;
  height: number;
  timings: UpscaleTimings;
} | null {
  const m =
    /\[Kandinsky-SR-2B\]\s+(\d+)x(\d+)\s+->\s+(\d+)x(\d+)\s+\([^)]+\)\s+\|\s+pre=(\d+)ms\s+vae_enc=(\d+)ms\s+dit_load=(\d+)ms\s+dit=(\d+)ms\s+vae_dec=(\d+)ms\s+wav=(\d+)ms\s+total=(\d+)ms/.exec(
      line
    );
  if (!m) return null;
  return {
    sourceWidth: Number(m[1]),
    sourceHeight: Number(m[2]),
    width: Number(m[3]),
    height: Number(m[4]),
    timings: {
      preprocessMs: Number(m[5]),
      vaeEncodeMs: Number(m[6]),
      ditLoadMs: Number(m[7]),
      ditMs: Number(m[8]),
      vaeDecodeMs: Number(m[9]),
      waveletMs: Number(m[10]),
      totalMs: Number(m[11]),
    },
  };
}

function detectImageExt(buf: Buffer): "png" | "jpg" | "webp" {
  if (buf.length >= 3 && buf[0] === 0xff && buf[1] === 0xd8 && buf[2] === 0xff) return "jpg";
  if (
    buf.length >= 12 &&
    buf.subarray(0, 4).toString("ascii") === "RIFF" &&
    buf.subarray(8, 12).toString("ascii") === "WEBP"
  ) {
    return "webp";
  }
  return "png";
}

function contentTypeForFormat(fmt: "png" | "jpeg" | "webp"): string {
  if (fmt === "jpeg") return "image/jpeg";
  if (fmt === "webp") return "image/webp";
  return "image/png";
}

/**
 * Local subprocess runner for `kandinsky-sr-ncnn-vulkan` (Kandinsky-ImageSR-2.0-Flash 2B).
 * Running as a dedicated short-lived Vulkan process guarantees 100% immediate VRAM reclamation
 * on exit (zero WDDM 12GB fragmentation on RTX 3060) with ~0.4s cold load overhead.
 */
export class KandinskySrRunner {
  private readonly binPath: string;
  private readonly modelDir: string;
  private readonly gpuId?: number;
  private readonly numThreads: number;
  private readonly beforeRun?: () => void;
  private readonly onLog?: (level: "info" | "warn" | "error", msg: string) => void;

  constructor(opts: {
    binPath: string;
    modelDir: string;
    gpuId?: number;
    numThreads?: number;
    beforeRun?: () => void;
    onLog?: (level: "info" | "warn" | "error", msg: string) => void;
  }) {
    this.binPath = opts.binPath;
    this.modelDir = opts.modelDir;
    this.gpuId = opts.gpuId;
    this.numThreads = opts.numThreads ?? Math.max(4, Math.min(8, os.cpus().length));
    this.beforeRun = opts.beforeRun;
    this.onLog = opts.onLog;
  }

  get available(): boolean {
    return Boolean(this.binPath && fs.existsSync(this.binPath) && hasUpscaleModelFiles(this.modelDir));
  }

  async upscale(options: UpscaleOptions): Promise<UpscaleResult> {
    if (!this.available) {
      throw new Error(
        `Kandinsky-SR binary or Q8_SQ model not found (bin=${this.binPath}, model=${this.modelDir})`
      );
    }
    if (options.signal?.aborted) {
      throw new Error("cancelled");
    }

    const scale: UpscaleScale = options.scale === 1 || options.scale === 4 ? options.scale : 2;
    const creativity = Math.max(0, Math.min(8, Math.round(options.creativity ?? 4)));
    const outputFormat: "png" | "jpeg" | "webp" =
      options.outputFormat === "jpeg" || options.outputFormat === "webp" ? options.outputFormat : "png";
    const outExt = outputFormat === "jpeg" ? "jpg" : outputFormat;

    this.beforeRun?.();

    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "ksr-"));
    const inExt = detectImageExt(options.imageBuffer);
    const inPath = path.join(tmpDir, `in.${inExt}`);
    const outPath = path.join(tmpDir, `out.${outExt}`);
    fs.writeFileSync(inPath, options.imageBuffer);

    const args = [
      this.binPath,
      "-m",
      this.modelDir,
      "-i",
      inPath,
      "-o",
      outPath,
      "-s",
      String(scale),
      "-c",
      String(creativity),
      "-g",
      String(this.gpuId ?? 0),
      "-j",
      String(this.numThreads),
    ];

    const t0 = performance.now();
    let proc: ReturnType<typeof Bun.spawn> | null = null;
    let aborted = false;
    const onAbort = () => {
      aborted = true;
      try {
        proc?.kill();
      } catch {
        // ignore kill race
      }
    };
    options.signal?.addEventListener("abort", onAbort, { once: true });

    try {
      proc = Bun.spawn(args, {
        stdout: "pipe",
        stderr: "pipe",
      });

      const stderrLines: string[] = [];
      let summary: ReturnType<typeof parseKsrSummaryLine> = null;

      if (proc.stderr && typeof proc.stderr !== "number") {
        const reader = proc.stderr.getReader();
        const decoder = new TextDecoder();
        let buf = "";
        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          buf += decoder.decode(value, { stream: true });
          let nl: number;
          while ((nl = buf.indexOf("\n")) !== -1) {
            const line = buf.slice(0, nl).replace(/\r$/, "");
            buf = buf.slice(nl + 1);
            if (!line) continue;
            stderrLines.push(line);
            const prog = parseKsrProgressLine(line);
            if (prog) {
              options.onProgress?.(prog);
            } else {
              const parsed = parseKsrSummaryLine(line);
              if (parsed) summary = parsed;
            }
          }
        }
        if (buf.trim()) {
          stderrLines.push(buf.trim());
          const parsed = parseKsrSummaryLine(buf.trim());
          if (parsed) summary = parsed;
        }
      }

      const exitCode = await proc.exited;
      if (aborted || options.signal?.aborted) {
        throw new Error("cancelled");
      }
      if (exitCode !== 0 || !fs.existsSync(outPath)) {
        const tail = stderrLines.slice(-6).join(" | ");
        this.onLog?.("error", `kandinsky-sr exited ${exitCode}: ${tail}`);
        throw new Error(`Kandinsky-SR failed (exit=${exitCode}): ${tail || "unknown error"}`);
      }

      const data = fs.readFileSync(outPath);
      const wallMs = Math.round(performance.now() - t0);
      const timings: UpscaleTimings = summary?.timings ?? {
        preprocessMs: 0,
        vaeEncodeMs: 0,
        ditLoadMs: 0,
        ditMs: wallMs,
        vaeDecodeMs: 0,
        waveletMs: 0,
        totalMs: wallMs,
      };

      const width = summary?.width ?? 0;
      const height = summary?.height ?? 0;
      const sourceWidth = summary?.sourceWidth ?? 0;
      const sourceHeight = summary?.sourceHeight ?? 0;

      this.onLog?.(
        "info",
        `upscale done ${sourceWidth}x${sourceHeight} -> ${width}x${height} (x${scale}, c=${creativity}) dit=${Math.round(timings.ditMs)}ms total=${Math.round(timings.totalMs)}ms`
      );

      return {
        data,
        contentType: contentTypeForFormat(outputFormat),
        width,
        height,
        sourceWidth,
        sourceHeight,
        scale,
        creativity,
        timings,
        model: "kandinsky-sr-2b",
      };
    } finally {
      options.signal?.removeEventListener("abort", onAbort);
      try {
        fs.rmSync(tmpDir, { recursive: true, force: true });
      } catch {
        // ignore temp cleanup failure
      }
    }
  }
}

export function createKandinskySrJobId(): string {
  return crypto.randomUUID();
}
