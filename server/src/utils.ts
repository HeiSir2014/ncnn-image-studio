import fs from "node:fs";
import path from "node:path";
import crypto from "node:crypto";
import dns from "node:dns/promises";
import net from "node:net";
import { fetchCachedExternalAsset, loadAssetManifest } from "./assets_catalog";
import { embedPngMetadata, type PngGenerationMeta } from "./png_info";

let defaultCorsOrigin = "http://127.0.0.1:8787";

export function setDefaultCorsOrigin(origin: string): void {
  defaultCorsOrigin = origin;
}

export function getDefaultCorsOrigin(): string {
  return defaultCorsOrigin;
}

const VALID_OUTPUT_FORMATS = new Set(["png", "jpeg", "webp"]);
const VALID_RESPONSE_FORMATS = new Set(["b64_json", "url"]);
const MAX_REF_IMAGE_BYTES = 20 * 1024 * 1024;
const SAFE_STATIC_IMAGE_FILE_RE = /^[a-zA-Z0-9._-]+\.(png|jpg|jpeg|webp|bmp)$/i;
const SAFE_STATIC_AUDIO_FILE_RE = /^[a-zA-Z0-9._-]+\.(wav|mp3|webm|ogg|flac|m4a)$/i;

export interface DetectedMediaFormat {
  kind: "image" | "audio";
  ext: string;
  mime: string;
}

export function detectMediaFormat(buf: Buffer): DetectedMediaFormat | null {
  if (buf.length < 12) return null;
  // Images
  if (buf[0] === 0x89 && buf[1] === 0x50 && buf[2] === 0x4e && buf[3] === 0x47) {
    return { kind: "image", ext: "png", mime: "image/png" };
  }
  if (buf[0] === 0xff && buf[1] === 0xd8 && buf[2] === 0xff) {
    return { kind: "image", ext: "jpg", mime: "image/jpeg" };
  }
  if (buf.subarray(0, 4).toString("ascii") === "RIFF" && buf.subarray(8, 12).toString("ascii") === "WEBP") {
    return { kind: "image", ext: "webp", mime: "image/webp" };
  }
  if (buf[0] === 0x42 && buf[1] === 0x4d) {
    return { kind: "image", ext: "bmp", mime: "image/bmp" };
  }
  // Audio
  if (buf.subarray(0, 4).toString("ascii") === "RIFF" && buf.subarray(8, 12).toString("ascii") === "WAVE") {
    return { kind: "audio", ext: "wav", mime: "audio/wav" };
  }
  if (buf.subarray(0, 4).toString("ascii") === "fLaC") {
    return { kind: "audio", ext: "flac", mime: "audio/flac" };
  }
  if (buf.subarray(0, 4).toString("ascii") === "OggS") {
    return { kind: "audio", ext: "ogg", mime: "audio/ogg" };
  }
  if (buf[0] === 0x1a && buf[1] === 0x45 && buf[2] === 0xdf && buf[3] === 0xa3) {
    return { kind: "audio", ext: "webm", mime: "audio/webm" };
  }
  if (buf.subarray(0, 3).toString("ascii") === "ID3" || (buf[0] === 0xff && (buf[1] & 0xe0) === 0xe0)) {
    return { kind: "audio", ext: "mp3", mime: "audio/mpeg" };
  }
  if (buf.subarray(4, 8).toString("ascii") === "ftyp") {
    return { kind: "audio", ext: "m4a", mime: "audio/mp4" };
  }
  return null;
}

export function validateOutputFormat(val: unknown): "png" | "jpeg" | "webp" {
  if (val === undefined || val === null || val === "") return "png";
  const s = String(val).trim().toLowerCase();
  if (!VALID_OUTPUT_FORMATS.has(s)) {
    throw new Error("output_format must be one of 'png', 'jpeg', or 'webp'");
  }
  return s as "png" | "jpeg" | "webp";
}

export function validateResponseFormat(val: unknown): "b64_json" | "url" {
  if (val === undefined || val === null || val === "") return "b64_json";
  const s = String(val).trim().toLowerCase();
  if (!VALID_RESPONSE_FORMATS.has(s)) {
    throw new Error("response_format must be 'b64_json' or 'url'");
  }
  return s as "b64_json" | "url";
}

export function parseOptionalFiniteNumber(val: unknown, fieldName: string): number | undefined {
  if (val === undefined || val === null || val === "") return undefined;
  const n = Number(val);
  if (!Number.isFinite(n)) {
    throw new Error(`${fieldName} must be a finite number`);
  }
  return n;
}

function isPrivateOrReservedIp(ip: string): boolean {
  if (net.isIPv4(ip)) {
    const [a, b] = ip.split(".").map(Number);
    if (a === 0 || a === 10 || a === 127) return true;
    if (a === 100 && b >= 64 && b <= 127) return true; // CGNAT
    if (a === 169 && b === 254) return true; // link-local / cloud metadata
    if (a === 172 && b >= 16 && b <= 31) return true;
    if (a === 192 && b === 168) return true;
    if (a >= 224) return true; // multicast / reserved
    return false;
  }
  if (net.isIPv6(ip)) {
    const lower = ip.toLowerCase();
    if (lower === "::1" || lower === "::" || lower.startsWith("fe80:") || lower.startsWith("fc") || lower.startsWith("fd")) {
      return true;
    }
    if (lower.startsWith("::ffff:")) {
      const mapped = lower.slice(7);
      if (net.isIPv4(mapped)) return isPrivateOrReservedIp(mapped);
    }
    return false;
  }
  return true;
}

export function hasValidImageMagic(buf: Buffer): boolean {
  if (buf.length < 12) return false;
  // PNG
  if (buf[0] === 0x89 && buf[1] === 0x50 && buf[2] === 0x4e && buf[3] === 0x47) return true;
  // JPEG
  if (buf[0] === 0xff && buf[1] === 0xd8 && buf[2] === 0xff) return true;
  // WebP
  if (buf.subarray(0, 4).toString("ascii") === "RIFF" && buf.subarray(8, 12).toString("ascii") === "WEBP") return true;
  // BMP
  if (buf[0] === 0x42 && buf[1] === 0x4d) return true;
  return false;
}

export type ImageResolutionTier = "512" | "1K" | "2K";
export type VideoResolutionTier = "360P" | "480P" | "720P" | "1080P";
export type StandardAspectRatio = "16:9" | "4:3" | "1:1" | "3:4" | "9:16" | "21:9" | "3:2" | "2:3";

/** All dimensions are multiples of 32 (compatible with both T2I 16x and Multi-Ref Edit 32x alignment). */
export const IMAGE_RESOLUTION_PRESETS: Record<ImageResolutionTier, Record<StandardAspectRatio, [number, number]>> = {
  "512": {
    "1:1": [512, 512],
    "16:9": [768, 448],
    "9:16": [448, 768],
    "4:3": [640, 480],
    "3:4": [480, 640],
    "3:2": [704, 480],
    "2:3": [480, 704],
    "21:9": [896, 384],
  },
  "1K": {
    "1:1": [1024, 1024],
    "16:9": [1280, 736],
    "9:16": [736, 1280],
    "4:3": [1152, 864],
    "3:4": [864, 1152],
    "3:2": [1248, 832],
    "2:3": [832, 1248],
    "21:9": [1344, 576],
  },
  "2K": {
    "1:1": [1536, 1536],
    "16:9": [1920, 1088],
    "9:16": [1088, 1920],
    "4:3": [1664, 1248],
    "3:4": [1248, 1664],
    "3:2": [1728, 1152],
    "2:3": [1152, 1728],
    "21:9": [2048, 896],
  },
};

export const VIDEO_RESOLUTION_PRESETS: Record<
  VideoResolutionTier,
  { vsr2x: boolean; ratios: Record<StandardAspectRatio, [number, number]> }
> = {
  "360P": {
    vsr2x: false,
    ratios: {
      "16:9": [640, 352],
      "9:16": [352, 640],
      "4:3": [512, 384],
      "3:4": [384, 512],
      "1:1": [448, 448],
      "3:2": [576, 384],
      "2:3": [384, 576],
      "21:9": [672, 288],
    },
  },
  "480P": {
    vsr2x: false,
    ratios: {
      "16:9": [832, 480],
      "9:16": [480, 832],
      "4:3": [704, 512],
      "3:4": [512, 704],
      "1:1": [640, 640],
      "3:2": [768, 512],
      "2:3": [512, 768],
      "21:9": [896, 384],
    },
  },
  "720P": {
    vsr2x: true,
    ratios: {
      "16:9": [640, 352],
      "9:16": [352, 640],
      "4:3": [512, 384],
      "3:4": [384, 512],
      "1:1": [512, 512],
      "3:2": [576, 384],
      "2:3": [384, 576],
      "21:9": [672, 288],
    },
  },
  "1080P": {
    vsr2x: true,
    ratios: {
      "16:9": [896, 512],
      "9:16": [512, 896],
      "4:3": [704, 512],
      "3:4": [512, 704],
      "1:1": [640, 640],
      "3:2": [768, 512],
      "2:3": [512, 768],
      "21:9": [896, 384],
    },
  },
};

const ASPECT_RATIO_MAP: Record<string, [number, number]> = IMAGE_RESOLUTION_PRESETS["1K"];

export function normalizeImageResolutionTier(raw: string | undefined): ImageResolutionTier | undefined {
  if (!raw) return undefined;
  const s = raw.trim().toUpperCase();
  if (s === "512" || s === "512P" || s === "FAST" || s === "DRAFT") return "512";
  if (s === "1K" || s === "1024" || s === "HD" || s === "720P") return "1K";
  if (s === "2K" || s === "1080P" || s === "FHD" || s === "2048") return "2K";
  return undefined;
}

export function normalizeVideoResolutionTier(raw: string | undefined): VideoResolutionTier | undefined {
  if (!raw) return undefined;
  const s = raw.trim().toUpperCase();
  if (s === "360P" || s === "360" || s === "FAST" || s === "PREVIEW") return "360P";
  if (s === "480P" || s === "480" || s === "SD") return "480P";
  if (s === "720P" || s === "720" || s === "HD") return "720P";
  if (s === "1080P" || s === "1080" || s === "FHD" || s === "2K") return "1080P";
  return undefined;
}

export function mapVideoDurationToFrames(durationSec: number): number {
  if (!Number.isFinite(durationSec) || durationSec <= 0) {
    throw new Error(`Invalid duration '${durationSec}', expected a positive number of seconds (e.g. 2.3, 3.0, 3.7, 5.2, 6.6)`);
  }
  const choices: Array<[number, number]> = [
    [2.3, 56],
    [3.0, 73],
    [3.7, 88],
    [5.2, 124],
    [6.6, 158],
    [10.0, 240],
    [15.0, 360],
    [20.0, 480],
    [30.0, 720],
    [60.0, 1440],
    [120.0, 2880],
  ];
  let bestFrames = 73;
  let bestDiff = Infinity;
  for (const [sec, fr] of choices) {
    const diff = Math.abs(durationSec - sec);
    if (diff < bestDiff) {
      bestDiff = diff;
      bestFrames = fr;
    }
  }
  return bestFrames;
}

export function resolveVideoPreset(opts: {
  resolution?: string;
  aspectRatio?: string;
}): { width: number; height: number; vsr2x: boolean } | null {
  const cleanRes = typeof opts.resolution === "string" ? opts.resolution.trim() : "";
  const cleanRatio = typeof opts.aspectRatio === "string" ? opts.aspectRatio.trim() : "";
  if (!cleanRes && !cleanRatio) return null;
  const tier = cleanRes ? normalizeVideoResolutionTier(cleanRes) : "1080P";
  if (cleanRes && !tier) {
    throw new Error(`Invalid resolution '${opts.resolution}', expected '360P', '480P', '720P', or '1080P'`);
  }
  const effectiveTier: VideoResolutionTier = tier ?? "1080P";
  const preset = VIDEO_RESOLUTION_PRESETS[effectiveTier];
  if (cleanRatio && !preset.ratios[cleanRatio as StandardAspectRatio]) {
    throw new Error(
      `Invalid aspect_ratio '${opts.aspectRatio}', expected one of: ${Object.keys(preset.ratios).join(", ")}`
    );
  }
  const effectiveRatio: StandardAspectRatio = (cleanRatio || "16:9") as StandardAspectRatio;
  const [width, height] = preset.ratios[effectiveRatio];
  return { width, height, vsr2x: preset.vsr2x };
}

export function alignDimension(val: number, multiple: number): number {
  const clamped = Math.max(256, Math.min(2048, Math.round(val)));
  return Math.max(multiple, Math.round(clamped / multiple) * multiple);
}

export function parseSize(
  size: string | undefined,
  isEdit: boolean,
  aspectRatio?: string,
  resolution?: string
): { width: number; height: number } {
  const mult = isEdit ? 32 : 16;
  const trimmedSize = typeof size === "string" ? size.trim() : undefined;
  const cleanAspect = typeof aspectRatio === "string" ? aspectRatio.trim() || undefined : undefined;
  const cleanRes = typeof resolution === "string" ? resolution.trim() || undefined : undefined;
  if (aspectRatio !== undefined && typeof aspectRatio !== "string") {
    throw new Error("Invalid aspect_ratio: expected string");
  }
  if (resolution !== undefined && typeof resolution !== "string") {
    throw new Error("Invalid resolution: expected string");
  }
  const hasExplicitWxH = Boolean(trimmedSize && /^\d+\s*[xX,×]\s*\d+$/.test(trimmedSize));

  if (!hasExplicitWxH && (cleanAspect || cleanRes)) {
    const tier = normalizeImageResolutionTier(cleanRes) ?? "1K";
    if (cleanRes && !normalizeImageResolutionTier(cleanRes)) {
      throw new Error(`Invalid resolution '${resolution}', expected '512', '1K', or '2K'`);
    }
    const table = IMAGE_RESOLUTION_PRESETS[tier];
    const ratioRaw = (cleanAspect || (trimmedSize && trimmedSize !== "auto" ? trimmedSize : "1:1")) as StandardAspectRatio;
    const pair = table[ratioRaw];
    if (!pair) {
      throw new Error(`Invalid aspect_ratio '${ratioRaw}', expected one of: ${Object.keys(table).join(", ")}`);
    }
    return {
      width: alignDimension(pair[0], mult),
      height: alignDimension(pair[1], mult),
    };
  }

  if (!trimmedSize || trimmedSize === "auto") {
    return { width: 1024, height: 1024 };
  }
  if (ASPECT_RATIO_MAP[trimmedSize]) {
    const [w, h] = ASPECT_RATIO_MAP[trimmedSize];
    return {
      width: alignDimension(w, mult),
      height: alignDimension(h, mult),
    };
  }
  const match = trimmedSize.match(/^(\d+)\s*[xX,×]\s*(\d+)$/);
  if (!match) {
    throw new Error(`Invalid size '${size}', expected '1920x1080', '1024x1024', or ratio like '16:9', '4:3'`);
  }
  return {
    width: alignDimension(Number(match[1]), mult),
    height: alignDimension(Number(match[2]), mult),
  };
}

export function resolveAspectRatio(
  aspectRatio: string | undefined,
  width: number | undefined,
  height: number | undefined,
  isEdit: boolean
): { width: number; height: number } {
  const mult = isEdit ? 32 : 16;
  if (width && height) {
    return {
      width: alignDimension(width, mult),
      height: alignDimension(height, mult),
    };
  }
  if (aspectRatio && ASPECT_RATIO_MAP[aspectRatio]) {
    const [w, h] = ASPECT_RATIO_MAP[aspectRatio];
    return {
      width: alignDimension(w, mult),
      height: alignDimension(h, mult),
    };
  }
  return { width: 1024, height: 1024 };
}

export function resolveSafeLoraPath(
  requested: string | undefined,
  loraDir: string
): string | undefined {
  if (!requested || !requested.trim()) return undefined;
  const trimmed = requested.trim();
  if (!trimmed.toLowerCase().endsWith(".safetensors")) {
    throw new Error("LoRA file must have a .safetensors extension");
  }
  const allowedRoot = path.resolve(loraDir);
  const resolved = path.resolve(allowedRoot, trimmed);
  const rel = path.relative(allowedRoot, resolved);
  if (rel.startsWith("..") || path.isAbsolute(rel)) {
    throw new Error("LoRA path must reside inside the configured LoRA directory");
  }
  if (!fs.existsSync(resolved)) {
    throw new Error(`LoRA file not found: ${path.basename(trimmed)}`);
  }
  const realRoot = fs.realpathSync(allowedRoot);
  const realResolved = fs.realpathSync(resolved);
  const realRel = path.relative(realRoot, realResolved);
  if (realRel.startsWith("..") || path.isAbsolute(realRel)) {
    throw new Error("LoRA symlink escapes the configured LoRA directory");
  }
  return realResolved;
}

export function validateSteps(
  steps: number | undefined,
  isTurboModel: boolean,
  family?: string,
  defaultSteps?: number
): number | undefined {
  if (steps === undefined || steps === null || steps === 0) return undefined;
  const n = Math.trunc(Number(steps));
  if (!Number.isFinite(n) || n < 1 || n > 100) {
    throw new Error("steps must be an integer between 1 and 100");
  }
  const isFixedQwen8StepTurbo =
    isTurboModel && (!family || family === "qwen-image-2.1") && (defaultSteps === undefined || defaultSteps === 8);
  if (isFixedQwen8StepTurbo && n !== 8) {
    throw new Error("Qwen 8-Step Turbo requires steps=8 (or omit steps to use the default 8-step schedule)");
  }
  if (family === "ideogram" && n < 4) {
    throw new Error("Ideogram 4.6 requires steps >= 4 (or omit steps to use the default 12-step schedule)");
  }
  return n;
}

export function saveGeneratedImage(
  staticDir: string,
  publicBaseUrl: string,
  data: Buffer,
  ext: "png" | "jpeg" | "webp",
  pngMeta?: PngGenerationMeta
): string {
  fs.mkdirSync(staticDir, { recursive: true });
  const fileExt = ext === "jpeg" ? "jpg" : ext;
  const filename = `${Date.now()}-${crypto.randomUUID().slice(0, 8)}.${fileExt}`;
  const outBuf = ext === "png" && pngMeta ? embedPngMetadata(data, pngMeta) : data;
  fs.writeFileSync(path.join(staticDir, filename), outBuf);
  return `${publicBaseUrl.replace(/\/$/, "")}/files/${filename}`;
}

function stripServerStaticPrefix(trimmed: string, publicBaseUrl?: string): { bucket: "refs" | "static" | "bare"; filename: string } | null {
  let rel = trimmed;
  if (publicBaseUrl) {
    const base = publicBaseUrl.replace(/\/+$/, "");
    if (base && rel.startsWith(base + "/")) {
      rel = rel.slice(base.length);
    }
  }
  const cleanRel = rel.split("?")[0].split("#")[0];
  if (cleanRel.startsWith("/files/refs/") || cleanRel.startsWith("files/refs/")) {
    const tail = cleanRel.replace(/^\/?files\/refs\//, "");
    if (!tail || tail.includes("/") || tail.includes("\\") || tail.includes("..")) {
      throw new Error(`Invalid reference file path: ${cleanRel}`);
    }
    return { bucket: "refs", filename: tail };
  }
  if (cleanRel.startsWith("/files/") || cleanRel.startsWith("files/") || cleanRel.startsWith("/static/") || cleanRel.startsWith("static/")) {
    const tail = cleanRel.replace(/^\/?(files|static)\//, "");
    if (!tail || tail.includes("/") || tail.includes("\\") || tail.includes("..")) {
      throw new Error(`Invalid static file path: ${cleanRel}`);
    }
    return { bucket: "static", filename: tail };
  }
  if (!cleanRel.includes("/") && !cleanRel.includes("\\") && !cleanRel.includes("..") && !cleanRel.includes(":")) {
    return { bucket: "bare", filename: cleanRel };
  }
  return null;
}

export function resolveServerStaticFileBuffer(
  input: string,
  staticDir: string,
  kind: "image" | "audio",
  publicBaseUrl?: string,
  canAccessStaticFile?: (bucket: "static" | "refs", filename: string) => boolean
): Buffer | null {
  const trimmed = input.trim();
  const parsed = stripServerStaticPrefix(trimmed, publicBaseUrl);
  if (!parsed) return null;

  const re = kind === "image" ? SAFE_STATIC_IMAGE_FILE_RE : SAFE_STATIC_AUDIO_FILE_RE;
  if (!re.test(parsed.filename)) {
    if (parsed.bucket !== "bare") {
      throw new Error(`Invalid ${kind} filename: ${parsed.filename}`);
    }
    return null;
  }

  let resolvedBucket: "static" | "refs" | null = null;
  let fullPath: string | null = null;
  if (parsed.bucket === "refs") {
    const candidate = path.join(staticDir, "refs", parsed.filename);
    if (fs.existsSync(candidate)) {
      fullPath = candidate;
      resolvedBucket = "refs";
    }
  } else if (parsed.bucket === "static") {
    const candidate = path.join(staticDir, parsed.filename);
    if (fs.existsSync(candidate)) {
      fullPath = candidate;
      resolvedBucket = "static";
    }
  } else {
    const c1 = path.join(staticDir, parsed.filename);
    const c2 = path.join(staticDir, "refs", parsed.filename);
    if (fs.existsSync(c1)) {
      fullPath = c1;
      resolvedBucket = "static";
    } else if (fs.existsSync(c2)) {
      fullPath = c2;
      resolvedBucket = "refs";
    } else {
      return null; // bare string might be base64 or local path
    }
  }

  if (!fullPath || !resolvedBucket) {
    throw new Error(`Server ${kind} file not found: ${parsed.filename}`);
  }
  if (canAccessStaticFile && !canAccessStaticFile(resolvedBucket, parsed.filename)) {
    throw new Error(`Server ${kind} file not found: ${parsed.filename}`);
  }
  const buf = fs.readFileSync(fullPath);
  if (buf.length === 0 || buf.length > MAX_REF_IMAGE_BYTES) {
    throw new Error(`Server ${kind} file is empty or exceeds 20 MB limit: ${parsed.filename}`);
  }
  const fmt = detectMediaFormat(buf);
  if (!fmt || fmt.kind !== kind) {
    throw new Error(`Server file is not a valid ${kind}: ${parsed.filename}`);
  }
  return buf;
}

export async function resolveImageInputToBuffer(
  input: string,
  opts: {
    allowLocalFiles: boolean;
    localRefRoot?: string;
    allowRemoteUrls: boolean;
    staticDir?: string;
    dataDir?: string;
    publicBaseUrl?: string;
    canAccessStaticFile?: (bucket: "static" | "refs", filename: string) => boolean;
  }
): Promise<Buffer> {
  const trimmed = input.trim();
  // 1. Built-in / catalog asset reference: asset:<id> or asset://<id>
  if ((trimmed.startsWith("asset:") || trimmed.startsWith("asset://")) && opts.dataDir) {
    const assetId = trimmed.replace(/^asset:(\/\/)?/, "").trim();
    if (!assetId) throw new Error("Invalid asset reference: missing asset ID");
    const manifest = await loadAssetManifest(opts.dataDir);
    const item = manifest.items.find((it) => it.id === assetId);
    if (!item) {
      throw new Error(`Asset not found in manifest: ${assetId}`);
    }
    const candidateUrl =
      item.assetUrl && /\.(png|jpe?g|webp)(\?|$)/i.test(item.assetUrl)
        ? item.assetUrl
        : item.thumbnail;
    if (!candidateUrl) {
      throw new Error(`Asset '${assetId}' does not have an image or thumbnail for direct reuse`);
    }
    const fetched = await fetchCachedExternalAsset(candidateUrl, opts.dataDir);
    const buf = Buffer.from(fetched.data);
    if (buf.length === 0 || buf.length > MAX_REF_IMAGE_BYTES || !hasValidImageMagic(buf)) {
      throw new Error(`Asset '${assetId}' did not resolve to a valid PNG/JPEG/WebP image`);
    }
    return buf;
  }
  // 2. Cached asset proxy path: /api/assets/proxy?url=... (or same-origin full URL)
  const baseNoSlash = opts.publicBaseUrl?.replace(/\/+$/, "") ?? "";
  const proxyRel =
    baseNoSlash && trimmed.startsWith(`${baseNoSlash}/api/assets/proxy?`)
      ? trimmed.slice(baseNoSlash.length)
      : trimmed;
  if (proxyRel.startsWith("/api/assets/proxy?") && opts.dataDir) {
    const fakeUrl = new URL(proxyRel, "http://localhost");
    const targetUrl = fakeUrl.searchParams.get("url")?.trim() ?? "";
    if (!targetUrl) throw new Error("Missing url query parameter in /api/assets/proxy reference");
    const fetched = await fetchCachedExternalAsset(targetUrl, opts.dataDir);
    const buf = Buffer.from(fetched.data);
    if (buf.length === 0 || buf.length > MAX_REF_IMAGE_BYTES || !hasValidImageMagic(buf)) {
      throw new Error("Asset proxy URL did not resolve to a valid PNG/JPEG/WebP image");
    }
    return buf;
  }
  // 3. Server-hosted static / refs file zero-reupload reuse (/files/<name>, /files/refs/<name>, or same-origin URL)
  if (opts.staticDir) {
    const serverBuf = resolveServerStaticFileBuffer(
      trimmed,
      opts.staticDir,
      "image",
      opts.publicBaseUrl,
      opts.canAccessStaticFile
    );
    if (serverBuf) return serverBuf;
  }
  if (trimmed.startsWith("data:")) {
    const commaIdx = trimmed.indexOf(",");
    if (commaIdx < 0) throw new Error("Invalid data URL image");
    const buf = Buffer.from(trimmed.slice(commaIdx + 1), "base64");
    if (buf.length === 0 || buf.length > MAX_REF_IMAGE_BYTES || !hasValidImageMagic(buf)) {
      throw new Error("Invalid or oversized data URL reference image");
    }
    return buf;
  }
  if (trimmed.startsWith("http://") || trimmed.startsWith("https://")) {
    if (!opts.allowRemoteUrls) {
      throw new Error("Remote reference image URLs are disabled by server policy");
    }
    const parsed = new URL(trimmed);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
      throw new Error("Only http/https reference URLs are allowed");
    }
    const host = parsed.hostname;
    if (net.isIP(host)) {
      if (isPrivateOrReservedIp(host)) {
        throw new Error("Remote reference URL resolves to a blocked private/internal IP");
      }
    } else {
      const addrs = await dns.lookup(host, { all: true });
      if (addrs.length === 0 || addrs.some((a) => isPrivateOrReservedIp(a.address))) {
        throw new Error("Remote reference URL resolves to a blocked private/internal IP");
      }
    }
    const res = await fetch(trimmed, {
      redirect: "error",
      signal: AbortSignal.timeout(10_000),
    });
    if (!res.ok) {
      throw new Error(`Failed to fetch reference image URL (${res.status})`);
    }
    const contentLen = Number(res.headers.get("content-length") ?? 0);
    if (Number.isFinite(contentLen) && contentLen > MAX_REF_IMAGE_BYTES) {
      throw new Error("Remote reference image exceeds 20 MB limit");
    }
    const reader = res.body?.getReader();
    if (!reader) throw new Error("Empty remote reference image response");
    const chunks: Uint8Array[] = [];
    let total = 0;
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      total += value.byteLength;
      if (total > MAX_REF_IMAGE_BYTES) {
        await reader.cancel().catch(() => {});
        throw new Error("Remote reference image exceeds 20 MB limit");
      }
      chunks.push(value);
    }
    const buf = Buffer.concat(chunks, total);
    if (!hasValidImageMagic(buf)) {
      throw new Error("Remote URL did not return a valid PNG/JPEG/WebP/BMP image");
    }
    return buf;
  }
  if (opts.allowLocalFiles && opts.localRefRoot) {
    const allowedRoot = path.resolve(opts.localRefRoot);
    const resolved = path.resolve(allowedRoot, trimmed);
    const rel = path.relative(allowedRoot, resolved);
    if (!rel.startsWith("..") && !path.isAbsolute(rel) && fs.existsSync(resolved)) {
      const realRoot = fs.realpathSync(allowedRoot);
      const realResolved = fs.realpathSync(resolved);
      const realRel = path.relative(realRoot, realResolved);
      if (!realRel.startsWith("..") && !path.isAbsolute(realRel)) {
        const buf = fs.readFileSync(realResolved);
        if (buf.length > MAX_REF_IMAGE_BYTES || !hasValidImageMagic(buf)) {
          throw new Error("Invalid or oversized local reference image");
        }
        return buf;
      }
    }
  }
  // Treat as raw base64
  const buf = Buffer.from(trimmed, "base64");
  if (buf.length === 0 || buf.length > MAX_REF_IMAGE_BYTES || !hasValidImageMagic(buf)) {
    throw new Error("Empty, oversized, or invalid base64 reference image");
  }
  return buf;
}

export function resolveAudioInputToBuffer(
  input: string,
  opts: {
    staticDir: string;
    publicBaseUrl?: string;
    canAccessStaticFile?: (bucket: "static" | "refs", filename: string) => boolean;
  }
): Buffer {
  const trimmed = input.trim();
  if (!trimmed) {
    throw new Error("Empty reference audio input");
  }
  const serverBuf = resolveServerStaticFileBuffer(
    trimmed,
    opts.staticDir,
    "audio",
    opts.publicBaseUrl,
    opts.canAccessStaticFile
  );
  if (serverBuf) return serverBuf;
  if (trimmed.startsWith("data:")) {
    const commaIdx = trimmed.indexOf(",");
    if (commaIdx < 0) throw new Error("Invalid data URL audio");
    const buf = Buffer.from(trimmed.slice(commaIdx + 1), "base64");
    const fmt = detectMediaFormat(buf);
    if (buf.length === 0 || buf.length > MAX_REF_IMAGE_BYTES || !fmt || fmt.kind !== "audio") {
      throw new Error("Invalid or oversized data URL reference audio");
    }
    return buf;
  }
  throw new Error(
    "Unsupported ref_audio_url: pass a server /files/refs/<name> audio URL (uploaded via POST /v1/files) or data:audio/... base64 URL"
  );
}

export function jsonResponse(body: unknown, status = 200, extraHeaders?: Record<string, string>): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Access-Control-Allow-Origin": defaultCorsOrigin,
      ...extraHeaders,
    },
  });
}

export function errorResponse(message: string, status = 400, type = "invalid_request_error"): Response {
  return jsonResponse({ error: { message, type, code: status } }, status);
}
