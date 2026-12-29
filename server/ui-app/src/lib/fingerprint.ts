/**
 * Lightweight, zero-dependency browser fingerprint for zero-login public trial binding.
 * Combined server-side with normalized IP subnet (/24 or /64) so clearing cookies cannot reset quota.
 */

function fallbackHashHex(input: string): string {
  let h1 = 0xdeadbeef ^ input.length;
  let h2 = 0x41c6ce57 ^ input.length;
  for (let i = 0; i < input.length; i++) {
    const ch = input.charCodeAt(i);
    h1 = Math.imul(h1 ^ ch, 2654435761);
    h2 = Math.imul(h2 ^ ch, 1597334677);
  }
  h1 = Math.imul(h1 ^ (h1 >>> 16), 2246822507) ^ Math.imul(h2 ^ (h2 >>> 13), 3266489909);
  h2 = Math.imul(h2 ^ (h2 >>> 16), 2246822507) ^ Math.imul(h1 ^ (h1 >>> 13), 3266489909);
  const part1 = (h2 >>> 0).toString(16).padStart(8, "0");
  const part2 = (h1 >>> 0).toString(16).padStart(8, "0");
  return `${part1}${part2}${part1}${part2}`;
}

async function sha256Hex(input: string): Promise<string> {
  try {
    if (typeof crypto !== "undefined" && crypto.subtle) {
      const data = new TextEncoder().encode(input);
      const digest = await crypto.subtle.digest("SHA-256", data);
      return Array.from(new Uint8Array(digest))
        .map((b) => b.toString(16).padStart(2, "0"))
        .join("");
    }
  } catch {
    // Non-secure HTTP context lacks crypto.subtle; fall back to deterministic hash
  }
  return fallbackHashHex(input);
}

function getCanvasSignature(): string {
  try {
    const canvas = document.createElement("canvas");
    canvas.width = 220;
    canvas.height = 40;
    const ctx = canvas.getContext("2d");
    if (!ctx) return "no-2d";
    ctx.textBaseline = "top";
    ctx.font = "14px 'Arial', sans-serif";
    ctx.fillStyle = "#f60";
    ctx.fillRect(10, 4, 80, 22);
    ctx.fillStyle = "#069";
    ctx.fillText("ncnn-studio-fp-2026", 4, 8);
    ctx.fillStyle = "rgba(102, 204, 0, 0.7)";
    ctx.fillText("ncnn-studio-fp-2026", 6, 12);
    return canvas.toDataURL().slice(-64);
  } catch {
    return "canvas-err";
  }
}

function getWebGlSignature(): string {
  try {
    const canvas = document.createElement("canvas");
    const gl = canvas.getContext("webgl") ?? canvas.getContext("experimental-webgl");
    if (!gl || !("getParameter" in gl)) return "no-gl";
    const webgl = gl as WebGLRenderingContext;
    const ext = webgl.getExtension("WEBGL_debug_renderer_info");
    const vendor = ext ? String(webgl.getParameter(ext.UNMASKED_VENDOR_WEBGL) ?? "") : String(webgl.getParameter(webgl.VENDOR) ?? "");
    const renderer = ext ? String(webgl.getParameter(ext.UNMASKED_RENDERER_WEBGL) ?? "") : String(webgl.getParameter(webgl.RENDERER) ?? "");
    return `${vendor}|${renderer}`;
  } catch {
    return "gl-err";
  }
}

export async function collectBrowserFingerprint(): Promise<string> {
  const nav = typeof navigator !== "undefined" ? navigator : null;
  const scr = typeof screen !== "undefined" ? screen : null;
  const tz = (() => {
    try {
      return Intl.DateTimeFormat().resolvedOptions().timeZone || "";
    } catch {
      return "";
    }
  })();

  const signals = [
    nav?.userAgent ?? "",
    nav?.language ?? "",
    Array.isArray(nav?.languages) ? nav.languages.join(",") : "",
    nav?.platform ?? "",
    String(nav?.hardwareConcurrency ?? ""),
    String((nav as Navigator & { deviceMemory?: number } | null)?.deviceMemory ?? ""),
    tz,
    String(new Date().getTimezoneOffset()),
    scr ? `${scr.width}x${scr.height}x${scr.colorDepth}` : "",
    typeof window !== "undefined" ? String(window.devicePixelRatio ?? 1) : "1",
    getCanvasSignature(),
    getWebGlSignature(),
  ].join("||");

  return sha256Hex(signals);
}
