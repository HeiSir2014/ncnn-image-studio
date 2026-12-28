import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";

export const SAFE_THUMB_IMAGE_RE = /^[a-zA-Z0-9._-]+\.(png|jpg|jpeg|webp|bmp)$/i;
export const SAFE_THUMB_VIDEO_RE = /^[a-zA-Z0-9._-]+\.(mp4|webm)$/i;
const STRIP_TRAILING_THUMB_JPG_RE = /\.(png|jpg|jpeg|webp|bmp|mp4|webm)\.jpg$/i;

export interface ParsedThumbTarget {
  scope: "static" | "refs";
  filename: string;
  kind: "image" | "video";
}

export interface ResolvedThumbResult {
  filePath: string;
  contentType: string;
  cached: boolean;
  isFallback: boolean;
}

export function mimeForMediaFilename(filename: string): string {
  const lower = filename.toLowerCase();
  if (lower.endsWith(".png")) return "image/png";
  if (lower.endsWith(".webp")) return "image/webp";
  if (lower.endsWith(".bmp")) return "image/bmp";
  if (lower.endsWith(".jpg") || lower.endsWith(".jpeg")) return "image/jpeg";
  if (lower.endsWith(".mp4")) return "video/mp4";
  if (lower.endsWith(".webm")) return "video/webm";
  return "application/octet-stream";
}

/**
 * Parses `/files/thumb/<subpath>` into a validated source target.
 * Preserves real `.jpg` filenames while still supporting legacy `<file>.mp4.jpg` or `<file>.png.jpg` URLs.
 */
export function parseThumbTarget(rawSubpath: string): ParsedThumbTarget | null {
  let decoded: string;
  try {
    decoded = decodeURIComponent(rawSubpath).replace(/^\/+/, "");
  } catch {
    return null;
  }
  if (!decoded || decoded.includes("..") || decoded.includes("\\")) return null;

  let scope: "static" | "refs" = "static";
  let rawName = decoded;
  if (decoded.startsWith("refs/")) {
    scope = "refs";
    rawName = decoded.slice("refs/".length);
  }
  if (rawName.includes("/")) return null;

  const candidate = STRIP_TRAILING_THUMB_JPG_RE.test(rawName)
    ? rawName.slice(0, -4)
    : rawName;
  const filename = path.basename(candidate);
  if (filename !== candidate) return null;

  if (SAFE_THUMB_IMAGE_RE.test(filename)) {
    return { scope, filename, kind: "image" };
  }
  if (scope === "static" && SAFE_THUMB_VIDEO_RE.test(filename)) {
    return { scope, filename, kind: "video" };
  }
  return null;
}

export type ThumbGeneratorFn = (opts: {
  srcPath: string;
  tmpPath: string;
  kind: "image" | "video";
  maxWidth: number;
  timeoutMs: number;
}) => Promise<boolean>;

async function defaultFfmpegThumbGenerator(opts: {
  srcPath: string;
  tmpPath: string;
  kind: "image" | "video";
  maxWidth: number;
  timeoutMs: number;
}): Promise<boolean> {
  const args =
    opts.kind === "video"
      ? [
          "ffmpeg",
          "-hide_banner",
          "-loglevel",
          "error",
          "-threads",
          "1",
          "-y",
          "-ss",
          "0.1",
          "-i",
          opts.srcPath,
          "-frames:v",
          "1",
          "-vf",
          `scale='min(${opts.maxWidth},iw)':-2:flags=fast_bilinear`,
          "-q:v",
          "6",
          opts.tmpPath,
        ]
      : [
          "ffmpeg",
          "-hide_banner",
          "-loglevel",
          "error",
          "-threads",
          "1",
          "-y",
          "-i",
          opts.srcPath,
          "-frames:v",
          "1",
          "-vf",
          `scale='min(${opts.maxWidth},iw)':-2:flags=fast_bilinear`,
          "-q:v",
          "5",
          opts.tmpPath,
        ];

  let proc: ReturnType<typeof Bun.spawn> | null = null;
  let timer: ReturnType<typeof setTimeout> | null = null;
  try {
    proc = Bun.spawn(args, { stdout: "ignore", stderr: "ignore" });
    const exited = new Promise<number>((resolve) => {
      void proc!.exited.then(resolve).catch(() => resolve(1));
    });
    const timedOut = new Promise<number>((resolve) => {
      timer = setTimeout(() => {
        try {
          proc?.kill();
        } catch {
          // ignore kill failure if already exited
        }
        resolve(124);
      }, opts.timeoutMs);
    });
    const code = await Promise.race([exited, timedOut]);
    return code === 0 && fs.existsSync(opts.tmpPath) && fs.statSync(opts.tmpPath).size > 0;
  } catch {
    return false;
  } finally {
    if (timer) clearTimeout(timer);
  }
}

export interface ThumbnailEngineOptions {
  /** Max concurrent ffmpeg thumbnail jobs (protects small RAM/CPU servers from spikes). Default 2. */
  maxConcurrent?: number;
  /** Maximum thumbnail width in px. Default 480. */
  maxWidth?: number;
  /** Images smaller than this byte threshold are served directly without spawning ffmpeg. Default 120 KiB. */
  directPassBytes?: number;
  /** Per-job timeout in ms so corrupt files cannot wedge a worker slot. Default 12_000. */
  timeoutMs?: number;
  /** Injectable generator for deterministic unit testing. */
  generator?: ThumbGeneratorFn;
}

/**
 * Low-CPU / Low-RAM on-demand + background-warmed disk-cached thumbnail generator.
 * - Strictly caps concurrent thumbnail transcodes via an internal semaphore (`maxConcurrent = 2`)
 *   and deduplicates concurrent requests for the same file.
 * - Falls back seamlessly to the original image file when an image is already tiny or if ffmpeg
 *   is unavailable, preventing broken/black thumbnails in Queue and Gallery views.
 */
export class ThumbnailEngine {
  private readonly maxConcurrent: number;
  private readonly maxWidth: number;
  private readonly directPassBytes: number;
  private readonly timeoutMs: number;
  private readonly generator: ThumbGeneratorFn;

  private activeCount = 0;
  private readonly waiters: Array<() => void> = [];
  private readonly inflight = new Map<string, Promise<boolean>>();

  constructor(opts: ThumbnailEngineOptions = {}) {
    const envConc = Number(process.env.STUDIO_THUMB_CONCURRENCY ?? "");
    const rawConc = opts.maxConcurrent ?? (Number.isFinite(envConc) && envConc >= 1 ? envConc : 2);
    this.maxConcurrent = Math.max(1, Math.min(4, Math.floor(rawConc)));
    this.maxWidth = Math.max(160, Math.min(960, Math.floor(opts.maxWidth ?? 480)));
    this.directPassBytes = Math.max(0, Math.floor(opts.directPassBytes ?? 120 * 1024));
    this.timeoutMs = Math.max(1000, Math.floor(opts.timeoutMs ?? 12_000));
    this.generator = opts.generator ?? defaultFfmpegThumbGenerator;
  }

  private acquireSlot(): Promise<void> {
    if (this.activeCount < this.maxConcurrent) {
      this.activeCount += 1;
      return Promise.resolve();
    }
    return new Promise<void>((resolve) => {
      this.waiters.push(() => {
        this.activeCount += 1;
        resolve();
      });
    });
  }

  private releaseSlot(): void {
    this.activeCount = Math.max(0, this.activeCount - 1);
    const next = this.waiters.shift();
    if (next) next();
  }

  private resolvePaths(staticDir: string, target: ParsedThumbTarget): { srcPath: string; thumbDir: string; thumbPath: string } {
    const srcPath =
      target.scope === "refs"
        ? path.join(staticDir, "refs", target.filename)
        : path.join(staticDir, target.filename);
    const thumbDir = path.join(staticDir, "thumbs");
    const thumbName = target.scope === "refs" ? `refs_${target.filename}.jpg` : `${target.filename}.jpg`;
    return { srcPath, thumbDir, thumbPath: path.join(thumbDir, thumbName) };
  }

  async resolve(staticDir: string, target: ParsedThumbTarget): Promise<ResolvedThumbResult | null> {
    const { srcPath, thumbDir, thumbPath } = this.resolvePaths(staticDir, target);
    let srcStat: fs.Stats;
    try {
      srcStat = fs.statSync(srcPath);
      if (!srcStat.isFile() || srcStat.size === 0) return null;
    } catch {
      return null;
    }

    // Fast path 1: already tiny image -> zero CPU/RAM spawn, stream directly
    if (target.kind === "image" && srcStat.size <= this.directPassBytes) {
      return {
        filePath: srcPath,
        contentType: mimeForMediaFilename(target.filename),
        cached: false,
        isFallback: true,
      };
    }

    // Fast path 2: cached thumbnail already on disk and non-empty
    try {
      const thumbStat = fs.statSync(thumbPath);
      if (thumbStat.isFile() && thumbStat.size > 0 && thumbStat.mtimeMs >= srcStat.mtimeMs) {
        return {
          filePath: thumbPath,
          contentType: "image/jpeg",
          cached: true,
          isFallback: false,
        };
      }
    } catch {
      // cache miss
    }

    let task = this.inflight.get(thumbPath);
    if (!task) {
      task = (async () => {
        await this.acquireSlot();
        const tmpPath = `${thumbPath}.${crypto.randomBytes(4).toString("hex")}.tmp.jpg`;
        try {
          fs.mkdirSync(thumbDir, { recursive: true });
          const ok = await this.generator({
            srcPath,
            tmpPath,
            kind: target.kind,
            maxWidth: this.maxWidth,
            timeoutMs: this.timeoutMs,
          });
          if (ok && fs.existsSync(tmpPath)) {
            fs.renameSync(tmpPath, thumbPath);
            return true;
          }
          if (fs.existsSync(tmpPath)) {
            try {
              fs.unlinkSync(tmpPath);
            } catch {
              // ignore tmp cleanup failure
            }
          }
          return false;
        } catch {
          if (fs.existsSync(tmpPath)) {
            try {
              fs.unlinkSync(tmpPath);
            } catch {
              // ignore tmp cleanup failure
            }
          }
          return false;
        } finally {
          this.releaseSlot();
        }
      })().finally(() => {
        this.inflight.delete(thumbPath);
      });
      this.inflight.set(thumbPath, task);
    }

    const ok = await task;
    if (ok && fs.existsSync(thumbPath)) {
      return {
        filePath: thumbPath,
        contentType: "image/jpeg",
        cached: false,
        isFallback: false,
      };
    }

    // Never return a broken 404/black box for images when original file is valid
    if (target.kind === "image") {
      return {
        filePath: srcPath,
        contentType: mimeForMediaFilename(target.filename),
        cached: false,
        isFallback: true,
      };
    }
    return null;
  }

  /** Non-blocking background pre-warm after a generation finishes saving to disk. */
  warmFilesAsync(staticDir: string, filenames: string[], scope: "static" | "refs" = "static"): void {
    for (const raw of filenames) {
      const clean = path.basename(raw);
      const subpath = scope === "refs" ? `refs/${clean}` : clean;
      const target = parseThumbTarget(subpath);
      if (!target) continue;
      void this.resolve(staticDir, target).catch(() => {
        // background warm failure is harmless; on-demand request will retry or fallback
      });
    }
  }
}

export const sharedThumbnailEngine = new ThumbnailEngine();
