import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { FastResizeFilter, Transformer } from "@napi-rs/image";

export const SAFE_THUMB_IMAGE_RE = /^[a-zA-Z0-9._-]+\.(png|jpg|jpeg|webp|bmp)$/i;
export const SAFE_THUMB_VIDEO_RE = /^[a-zA-Z0-9._-]+\.(mp4|webm)$/i;
const STRIP_TRAILING_THUMB_EXT_RE = /\.(png|jpg|jpeg|webp|bmp|mp4|webm)\.(jpg|webp)$/i;

export type ThumbMime = "image/webp" | "image/jpeg";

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

export interface GeneratedThumbBuffer {
  data: Buffer;
  mime: ThumbMime;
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

export function extForThumbMime(mime: ThumbMime): "webp" | "jpg" {
  return mime === "image/jpeg" ? "jpg" : "webp";
}

/**
 * Parses `/files/thumb/<subpath>` into a validated source target.
 * Preserves real `.jpg`/`.webp` filenames while still supporting legacy `<file>.mp4.jpg` or `<file>.png.jpg` URLs.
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

  const candidate = STRIP_TRAILING_THUMB_EXT_RE.test(rawName)
    ? rawName.replace(/\.(jpg|webp)$/i, "")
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

/**
 * Generates a compact WebP thumbnail in-process using Rust native `@napi-rs/image`
 * (`fast_image_resize` SIMD + libwebp). Zero subprocess spawn, preserves alpha channel
 * for BiRefNet cutouts, and handles EXIF orientation cleanly.
 */
export async function generateImageThumbBuffer(
  input: Buffer | Uint8Array,
  opts?: { maxWidth?: number; quality?: number }
): Promise<GeneratedThumbBuffer | null> {
  if (!input || input.byteLength === 0) return null;
  const maxWidth = Math.max(160, Math.min(960, Math.floor(opts?.maxWidth ?? 480)));
  const quality = Math.max(40, Math.min(95, Math.floor(opts?.quality ?? 80)));

  try {
    const tr = Transformer.once(input);
    const meta = await tr.metadata();
    if (meta.orientation && meta.orientation > 1) {
      tr.rotate();
    }
    if (meta.width > maxWidth) {
      tr.fastResize({ width: maxWidth, filter: FastResizeFilter.Bilinear });
    }
    const webpBuf = await tr.webp(quality);
    if (!webpBuf || webpBuf.byteLength === 0) return null;
    return { data: Buffer.from(webpBuf), mime: "image/webp" };
  } catch {
    return null;
  }
}

export type ThumbGeneratorFn = (opts: {
  srcPath: string;
  tmpPath: string;
  kind: "image" | "video";
  maxWidth: number;
  timeoutMs: number;
}) => Promise<boolean>;

/**
 * Extracts a single video poster frame when no worker-precomputed poster exists.
 * Strictly capped to `-threads 1` + timeout; returns false cleanly if ffmpeg is absent.
 */
export async function extractVideoPosterThumbBuffer(
  srcPath: string,
  maxWidth = 480,
  timeoutMs = 12_000
): Promise<GeneratedThumbBuffer | null> {
  const tmpRaw = `${srcPath}.${crypto.randomBytes(4).toString("hex")}.poster.jpg`;
  const args = [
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
    srcPath,
    "-frames:v",
    "1",
    "-vf",
    `scale='min(${maxWidth},iw)':-2:flags=fast_bilinear`,
    "-q:v",
    "6",
    tmpRaw,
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
      }, timeoutMs);
    });
    const code = await Promise.race([exited, timedOut]);
    if (code !== 0 || !fs.existsSync(tmpRaw)) return null;
    const rawBuf = fs.readFileSync(tmpRaw);
    if (rawBuf.byteLength === 0) return null;
    // Re-encode to ultra-compact WebP via Rust native when possible, else keep JPEG
    const webp = await generateImageThumbBuffer(rawBuf, { maxWidth, quality: 80 });
    return webp ?? { data: rawBuf, mime: "image/jpeg" };
  } catch {
    return null;
  } finally {
    if (timer) clearTimeout(timer);
    if (fs.existsSync(tmpRaw)) {
      try {
        fs.unlinkSync(tmpRaw);
      } catch {
        // ignore temp cleanup failure
      }
    }
  }
}

async function defaultNativeThumbGenerator(opts: {
  srcPath: string;
  tmpPath: string;
  kind: "image" | "video";
  maxWidth: number;
  timeoutMs: number;
}): Promise<boolean> {
  if (opts.kind === "image") {
    try {
      const srcBuf = await fs.promises.readFile(opts.srcPath);
      const generated = await generateImageThumbBuffer(srcBuf, { maxWidth: opts.maxWidth, quality: 80 });
      if (!generated) return false;
      await fs.promises.writeFile(opts.tmpPath, generated.data);
      return true;
    } catch {
      return false;
    }
  }

  // Video poster fallback (only when worker did not attach a precomputed poster)
  const poster = await extractVideoPosterThumbBuffer(opts.srcPath, opts.maxWidth, opts.timeoutMs);
  if (!poster) return false;
  try {
    await fs.promises.writeFile(opts.tmpPath, poster.data);
    return true;
  } catch {
    return false;
  }
}

export interface ThumbnailEngineOptions {
  /** Max concurrent thumbnail jobs (protects small RAM/CPU servers from spikes). Default 2. */
  maxConcurrent?: number;
  /** Maximum thumbnail width in px. Default 480. */
  maxWidth?: number;
  /** Images smaller than this byte threshold are served directly without re-encoding. Default 80 KiB. */
  directPassBytes?: number;
  /** Per-job timeout in ms for video poster fallback. Default 12_000. */
  timeoutMs?: number;
  /** Injectable generator for deterministic unit testing. */
  generator?: ThumbGeneratorFn;
}

/**
 * Low-CPU / Low-RAM Rust-native disk-cached thumbnail engine:
 * - Zero ffmpeg for images: uses in-process Rust `@napi-rs/image` (`fast_image_resize` SIMD -> WebP).
 * - Zero gateway CPU for new cluster jobs: accepts worker-precomputed thumbnails via `savePrecomputedThumb`.
 * - Strictly caps concurrent on-demand work via semaphore (`maxConcurrent = 2`) and deduplicates inflight keys.
 * - Falls back seamlessly to the original image file when an image is already tiny or if decoding fails.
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
    this.directPassBytes = Math.max(0, Math.floor(opts.directPassBytes ?? 80 * 1024));
    this.timeoutMs = Math.max(1000, Math.floor(opts.timeoutMs ?? 12_000));
    this.generator = opts.generator ?? defaultNativeThumbGenerator;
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

  private resolvePaths(
    staticDir: string,
    target: ParsedThumbTarget
  ): { srcPath: string; thumbDir: string; webpPath: string; legacyJpgPath: string } {
    const srcPath =
      target.scope === "refs"
        ? path.join(staticDir, "refs", target.filename)
        : path.join(staticDir, target.filename);
    const thumbDir = path.join(staticDir, "thumbs");
    const baseName = target.scope === "refs" ? `refs_${target.filename}` : target.filename;
    return {
      srcPath,
      thumbDir,
      webpPath: path.join(thumbDir, `${baseName}.webp`),
      legacyJpgPath: path.join(thumbDir, `${baseName}.jpg`),
    };
  }

  /**
   * Writes a pre-generated thumbnail buffer (e.g. produced by a GPU Worker) directly into the
   * disk cache so the Gateway spends 0ms CPU decoding or resizing new outputs.
   */
  savePrecomputedThumb(
    staticDir: string,
    filename: string,
    data: Buffer | Uint8Array,
    mime: ThumbMime = "image/webp",
    scope: "static" | "refs" = "static"
  ): boolean {
    if (!data || data.byteLength === 0) return false;
    const clean = path.basename(filename);
    if (!clean) return false;
    const thumbDir = path.join(staticDir, "thumbs");
    const ext = extForThumbMime(mime);
    const baseName = scope === "refs" ? `refs_${clean}` : clean;
    const destPath = path.join(thumbDir, `${baseName}.${ext}`);
    const tmpPath = `${destPath}.${crypto.randomBytes(4).toString("hex")}.tmp`;
    try {
      fs.mkdirSync(thumbDir, { recursive: true });
      fs.writeFileSync(tmpPath, data);
      fs.renameSync(tmpPath, destPath);
      return true;
    } catch {
      if (fs.existsSync(tmpPath)) {
        try {
          fs.unlinkSync(tmpPath);
        } catch {
          // ignore cleanup failure
        }
      }
      return false;
    }
  }

  async resolve(staticDir: string, target: ParsedThumbTarget): Promise<ResolvedThumbResult | null> {
    const { srcPath, thumbDir, webpPath, legacyJpgPath } = this.resolvePaths(staticDir, target);
    let srcStat: fs.Stats;
    try {
      srcStat = fs.statSync(srcPath);
      if (!srcStat.isFile() || srcStat.size === 0) return null;
    } catch {
      return null;
    }

    // Fast path 1: already tiny image -> zero CPU/RAM work, stream directly
    if (target.kind === "image" && srcStat.size <= this.directPassBytes) {
      return {
        filePath: srcPath,
        contentType: mimeForMediaFilename(target.filename),
        cached: false,
        isFallback: true,
      };
    }

    // Fast path 2: cached WebP thumbnail (Rust native / Worker precomputed) on disk
    try {
      const thumbStat = fs.statSync(webpPath);
      if (thumbStat.isFile() && thumbStat.size > 0 && thumbStat.mtimeMs >= srcStat.mtimeMs) {
        return {
          filePath: webpPath,
          contentType: "image/webp",
          cached: true,
          isFallback: false,
        };
      }
    } catch {
      // cache miss
    }

    // Fast path 3: legacy JPEG thumbnail already on disk (zero redundant re-encoding)
    try {
      const legacyStat = fs.statSync(legacyJpgPath);
      if (legacyStat.isFile() && legacyStat.size > 0 && legacyStat.mtimeMs >= srcStat.mtimeMs) {
        return {
          filePath: legacyJpgPath,
          contentType: "image/jpeg",
          cached: true,
          isFallback: false,
        };
      }
    } catch {
      // cache miss
    }

    let task = this.inflight.get(webpPath);
    if (!task) {
      task = (async () => {
        await this.acquireSlot();
        const tmpPath = `${webpPath}.${crypto.randomBytes(4).toString("hex")}.tmp`;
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
            fs.renameSync(tmpPath, webpPath);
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
        this.inflight.delete(webpPath);
      });
      this.inflight.set(webpPath, task);
    }

    const ok = await task;
    if (ok && fs.existsSync(webpPath)) {
      const header = Buffer.alloc(4);
      let contentType: ThumbMime = "image/webp";
      try {
        const fd = fs.openSync(webpPath, "r");
        try {
          fs.readSync(fd, header, 0, 4, 0);
        } finally {
          fs.closeSync(fd);
        }
        if (header[0] === 0xff && header[1] === 0xd8) {
          contentType = "image/jpeg";
        }
      } catch {
        // default to image/webp
      }
      return {
        filePath: webpPath,
        contentType,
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
