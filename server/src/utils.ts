import fs from "node:fs";
import path from "node:path";
import crypto from "node:crypto";

const ASPECT_RATIO_MAP: Record<string, [number, number]> = {
  "1:1": [1024, 1024],
  "16:9": [1280, 736],
  "4:3": [1152, 864],
  "3:2": [1248, 832],
  "2:3": [832, 1248],
  "3:4": [864, 1152],
  "9:16": [736, 1280],
  "21:9": [1344, 576],
};

export function alignDimension(val: number, multiple: number): number {
  const clamped = Math.max(256, Math.min(2048, Math.round(val)));
  return Math.max(multiple, Math.round(clamped / multiple) * multiple);
}

export function parseSize(
  size: string | undefined,
  isEdit: boolean
): { width: number; height: number } {
  const mult = isEdit ? 32 : 16;
  if (!size || size === "auto") {
    return { width: 1024, height: 1024 };
  }
  const trimmed = size.trim();
  if (ASPECT_RATIO_MAP[trimmed]) {
    const [w, h] = ASPECT_RATIO_MAP[trimmed];
    return {
      width: alignDimension(w, mult),
      height: alignDimension(h, mult),
    };
  }
  const match = trimmed.match(/^(\d+)\s*[xX,×]\s*(\d+)$/);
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
    throw new Error(`LoRA path must reside inside configured QI_LORA_DIR (${allowedRoot})`);
  }
  if (!fs.existsSync(resolved)) {
    throw new Error(`LoRA file not found: ${trimmed}`);
  }
  return resolved;
}

export function validateSteps(steps: number | undefined, isTurboModel: boolean): number | undefined {
  if (steps === undefined || steps === null || steps === 0) return undefined;
  const n = Math.trunc(Number(steps));
  if (!Number.isFinite(n) || n < 1 || n > 100) {
    throw new Error("steps must be an integer between 1 and 100");
  }
  if (isTurboModel && n !== 8) {
    throw new Error("Turbo models require steps=8 (or omit steps to use the default 8-step schedule)");
  }
  return n;
}

export function saveGeneratedImage(
  staticDir: string,
  publicBaseUrl: string,
  data: Buffer,
  ext: "png" | "jpeg" | "webp"
): string {
  fs.mkdirSync(staticDir, { recursive: true });
  const fileExt = ext === "jpeg" ? "jpg" : ext;
  const filename = `${Date.now()}-${crypto.randomUUID().slice(0, 8)}.${fileExt}`;
  fs.writeFileSync(path.join(staticDir, filename), data);
  return `${publicBaseUrl.replace(/\/$/, "")}/files/${filename}`;
}

export async function resolveImageInputToBuffer(
  input: string,
  opts: { allowLocalFiles: boolean; allowRemoteUrls: boolean }
): Promise<Buffer> {
  const trimmed = input.trim();
  if (trimmed.startsWith("data:")) {
    const commaIdx = trimmed.indexOf(",");
    if (commaIdx < 0) throw new Error("Invalid data URL image");
    return Buffer.from(trimmed.slice(commaIdx + 1), "base64");
  }
  if (trimmed.startsWith("http://") || trimmed.startsWith("https://")) {
    if (!opts.allowRemoteUrls) {
      throw new Error("Remote reference image URLs are disabled by server policy");
    }
    const res = await fetch(trimmed);
    if (!res.ok) {
      throw new Error(`Failed to fetch reference image URL (${res.status})`);
    }
    return Buffer.from(await res.arrayBuffer());
  }
  if (opts.allowLocalFiles && fs.existsSync(trimmed)) {
    return fs.readFileSync(trimmed);
  }
  // Treat as raw base64
  const buf = Buffer.from(trimmed, "base64");
  if (buf.length === 0) {
    throw new Error("Empty or invalid base64 reference image");
  }
  return buf;
}

export function jsonResponse(body: unknown, status = 200, extraHeaders?: Record<string, string>): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Access-Control-Allow-Origin": "*",
      ...extraHeaders,
    },
  });
}

export function errorResponse(message: string, status = 400, type = "invalid_request_error"): Response {
  return jsonResponse({ error: { message, type, code: status } }, status);
}
