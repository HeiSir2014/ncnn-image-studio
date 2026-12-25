import zlib from "node:zlib";

const PNG_SIGNATURE = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
const STUDIO_KEYWORD = "ncnn_studio_params";
const A1111_KEYWORD = "parameters";

export interface PngGenerationMeta {
  prompt: string;
  negativePrompt?: string;
  model?: string;
  width?: number;
  height?: number;
  steps?: number;
  seed?: number;
  cfg?: number;
  loraPath?: string;
  loraScale?: number;
  srScale?: number;
  srCreativity?: number;
  backend?: string;
}

export interface ParsedPngInfo {
  source: "ncnn-studio" | "a1111" | "unknown";
  prompt: string;
  negativePrompt?: string;
  model?: string;
  width?: number;
  height?: number;
  steps?: number;
  seed?: number;
  cfg?: number;
  loraPath?: string;
  loraScale?: number;
  srScale?: number;
  srCreativity?: number;
  rawText: string;
  chunks: Record<string, string>;
}

// Standard IEEE 802.3 CRC-32 lookup table for PNG chunk integrity
const CRC_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) {
      c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[i] = c >>> 0;
  }
  return table;
})();

function crc32(buffers: Buffer[]): number {
  let c = 0xffffffff;
  for (const buf of buffers) {
    for (let i = 0; i < buf.length; i++) {
      c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
    }
  }
  return (c ^ 0xffffffff) >>> 0;
}

function makeChunk(type: string, data: Buffer): Buffer {
  const typeBuf = Buffer.from(type, "ascii");
  const lenBuf = Buffer.allocUnsafe(4);
  lenBuf.writeUInt32BE(data.length, 0);
  const crcBuf = Buffer.allocUnsafe(4);
  crcBuf.writeUInt32BE(crc32([typeBuf, data]), 0);
  return Buffer.concat([lenBuf, typeBuf, data, crcBuf]);
}

function makeITXtChunk(keyword: string, text: string): Buffer {
  // iTXt layout: Keyword\0 + CompressionFlag(0) + CompressionMethod(0) + LanguageTag\0 + TranslatedKeyword\0 + UTF-8 Text
  const kwBuf = Buffer.from(keyword, "latin1");
  const textBuf = Buffer.from(text, "utf8");
  const data = Buffer.concat([kwBuf, Buffer.from([0, 0, 0, 0, 0]), textBuf]);
  return makeChunk("iTXt", data);
}

export function formatA1111Parameters(meta: PngGenerationMeta): string {
  const lines: string[] = [meta.prompt.trim()];
  if (meta.negativePrompt?.trim()) {
    lines.push(`Negative prompt: ${meta.negativePrompt.trim()}`);
  }
  const kv: string[] = [];
  if (meta.steps !== undefined && Number.isFinite(meta.steps)) kv.push(`Steps: ${Math.trunc(meta.steps)}`);
  if (meta.cfg !== undefined && Number.isFinite(meta.cfg)) kv.push(`CFG scale: ${meta.cfg}`);
  if (meta.seed !== undefined && Number.isFinite(meta.seed)) kv.push(`Seed: ${Math.trunc(meta.seed)}`);
  if (meta.width && meta.height) kv.push(`Size: ${Math.trunc(meta.width)}x${Math.trunc(meta.height)}`);
  if (meta.model) kv.push(`Model: ${meta.model}`);
  if (meta.loraPath) {
    const loraLabel = meta.loraScale !== undefined ? `${meta.loraPath}:${meta.loraScale}` : meta.loraPath;
    kv.push(`Lora: ${loraLabel}`);
  }
  if (meta.srScale) {
    kv.push(`SR Scale: ${meta.srScale}`);
    if (meta.srCreativity !== undefined) kv.push(`SR Creativity: ${meta.srCreativity}`);
  }
  kv.push("Generator: ncnn-image-studio");
  lines.push(kv.join(", "));
  return lines.join("\n");
}

export function isPngBuffer(buf: Buffer): boolean {
  return buf.length >= 16 && buf.subarray(0, 8).equals(PNG_SIGNATURE);
}

/**
 * Injects UTF-8 iTXt chunks (`ncnn_studio_params` JSON + A1111-compatible `parameters`)
 * directly before the PNG `IEND` chunk. Safe no-op for non-PNG buffers.
 */
export function embedPngMetadata(pngBuf: Buffer, meta: PngGenerationMeta): Buffer {
  if (!isPngBuffer(pngBuf)) return pngBuf;

  // Locate IEND chunk boundary
  let offset = 8;
  let iendOffset = -1;
  while (offset + 12 <= pngBuf.length) {
    const len = pngBuf.readUInt32BE(offset);
    const type = pngBuf.subarray(offset + 4, offset + 8).toString("ascii");
    const nextOffset = offset + 12 + len;
    if (nextOffset > pngBuf.length) break;
    if (type === "IEND") {
      iendOffset = offset;
      break;
    }
    offset = nextOffset;
  }
  if (iendOffset < 0) return pngBuf;

  const jsonChunk = makeITXtChunk(STUDIO_KEYWORD, JSON.stringify(meta));
  const a1111Chunk = makeITXtChunk(A1111_KEYWORD, formatA1111Parameters(meta));

  return Buffer.concat([
    pngBuf.subarray(0, iendOffset),
    jsonChunk,
    a1111Chunk,
    pngBuf.subarray(iendOffset),
  ]);
}

export function parseA1111ParametersText(raw: string): Partial<ParsedPngInfo> {
  const normalized = raw.replace(/\r\n/g, "\n").trim();
  if (!normalized) return {};

  const lines = normalized.split("\n");
  let paramLine = "";
  let bodyLines = lines;

  // A1111/Forge puts `Steps: ..., Sampler: ..., Seed: ..., Size: ...` on the last line
  const lastLine = lines[lines.length - 1] ?? "";
  if (/\b(Steps|Seed|Size|Model|CFG scale|Sampler)\s*:/i.test(lastLine)) {
    paramLine = lastLine;
    bodyLines = lines.slice(0, -1);
  }

  const body = bodyLines.join("\n");
  const negIdx = body.search(/(?:^|\n)Negative prompt:\s*/i);
  let prompt = body.trim();
  let negativePrompt: string | undefined;
  if (negIdx >= 0) {
    prompt = body.slice(0, negIdx).trim();
    negativePrompt = body
      .slice(negIdx)
      .replace(/^(?:\n)?Negative prompt:\s*/i, "")
      .trim();
  }

  const out: Partial<ParsedPngInfo> = {
    prompt,
    negativePrompt: negativePrompt || undefined,
  };

  if (paramLine) {
    const matchNum = (re: RegExp): number | undefined => {
      const m = paramLine.match(re);
      if (!m) return undefined;
      const n = Number(m[1]);
      return Number.isFinite(n) ? n : undefined;
    };
    out.steps = matchNum(/\bSteps:\s*(\d+)/i);
    out.cfg = matchNum(/\bCFG scale:\s*([0-9.]+)/i);
    out.seed = matchNum(/\bSeed:\s*(-?\d+)/i);
    out.srScale = matchNum(/\bSR Scale:\s*(\d+)/i);
    out.srCreativity = matchNum(/\bSR Creativity:\s*(\d+)/i);

    const sizeMatch = paramLine.match(/\bSize:\s*(\d+)\s*x\s*(\d+)/i);
    if (sizeMatch) {
      out.width = Number(sizeMatch[1]);
      out.height = Number(sizeMatch[2]);
    }
    const modelMatch = paramLine.match(/\bModel:\s*([^,]+)/i);
    if (modelMatch) {
      out.model = modelMatch[1].trim();
    }
    const loraMatch = paramLine.match(/\bLora:\s*([^,:]+)(?::([0-9.]+))?/i);
    if (loraMatch) {
      out.loraPath = loraMatch[1].trim();
      if (loraMatch[2]) {
        const s = Number(loraMatch[2]);
        if (Number.isFinite(s)) out.loraScale = s;
      }
    } else {
      // Also detect inline `<lora:name:weight>` syntax from A1111/Forge prompts
      const inlineLora = prompt.match(/<lora:([^:>]+):([0-9.]+)>/i);
      if (inlineLora) {
        out.loraPath = inlineLora[1].trim();
        const s = Number(inlineLora[2]);
        if (Number.isFinite(s)) out.loraScale = s;
      }
    }
  }

  return out;
}

export function parsePngMetadata(buf: Buffer): ParsedPngInfo {
  const chunks: Record<string, string> = {};
  let ihdrWidth: number | undefined;
  let ihdrHeight: number | undefined;

  if (isPngBuffer(buf)) {
    let offset = 8;
    while (offset + 12 <= buf.length) {
      const len = buf.readUInt32BE(offset);
      const type = buf.subarray(offset + 4, offset + 8).toString("ascii");
      const dataStart = offset + 8;
      const dataEnd = dataStart + len;
      if (dataEnd + 4 > buf.length) break;
      const data = buf.subarray(dataStart, dataEnd);

      if (type === "IHDR" && len >= 8) {
        ihdrWidth = data.readUInt32BE(0);
        ihdrHeight = data.readUInt32BE(4);
      } else if (type === "tEXt") {
        const nul = data.indexOf(0);
        if (nul > 0) {
          const kw = data.subarray(0, nul).toString("latin1");
          const val = data.subarray(nul + 1).toString("latin1");
          chunks[kw] = val;
        }
      } else if (type === "zTXt") {
        const nul = data.indexOf(0);
        if (nul > 0 && nul + 2 <= data.length) {
          const kw = data.subarray(0, nul).toString("latin1");
          try {
            const val = zlib.inflateSync(data.subarray(nul + 2)).toString("latin1");
            chunks[kw] = val;
          } catch {
            // Skip malformed compressed chunk
          }
        }
      } else if (type === "iTXt") {
        const nul1 = data.indexOf(0);
        if (nul1 > 0 && nul1 + 3 <= data.length) {
          const kw = data.subarray(0, nul1).toString("latin1");
          const compressionFlag = data[nul1 + 1];
          const nul2 = data.indexOf(0, nul1 + 3);
          const nul3 = nul2 >= 0 ? data.indexOf(0, nul2 + 1) : -1;
          if (nul3 >= 0) {
            const payload = data.subarray(nul3 + 1);
            try {
              const text =
                compressionFlag === 1
                  ? zlib.inflateSync(payload).toString("utf8")
                  : payload.toString("utf8");
              chunks[kw] = text;
            } catch {
              // Skip malformed compressed iTXt chunk
            }
          }
        }
      } else if (type === "IEND") {
        break;
      }

      offset = dataEnd + 4;
    }
  }

  // 1. Prefer rich native ncnn-image-studio JSON metadata
  if (chunks[STUDIO_KEYWORD]) {
    try {
      const parsed = JSON.parse(chunks[STUDIO_KEYWORD]) as Partial<PngGenerationMeta>;
      return {
        source: "ncnn-studio",
        prompt: typeof parsed.prompt === "string" ? parsed.prompt : "",
        negativePrompt: typeof parsed.negativePrompt === "string" ? parsed.negativePrompt : undefined,
        model: typeof parsed.model === "string" ? parsed.model : undefined,
        width: typeof parsed.width === "number" ? parsed.width : ihdrWidth,
        height: typeof parsed.height === "number" ? parsed.height : ihdrHeight,
        steps: typeof parsed.steps === "number" ? parsed.steps : undefined,
        seed: typeof parsed.seed === "number" ? parsed.seed : undefined,
        cfg: typeof parsed.cfg === "number" ? parsed.cfg : undefined,
        loraPath: typeof parsed.loraPath === "string" ? parsed.loraPath : undefined,
        loraScale: typeof parsed.loraScale === "number" ? parsed.loraScale : undefined,
        srScale: typeof parsed.srScale === "number" ? parsed.srScale : undefined,
        srCreativity: typeof parsed.srCreativity === "number" ? parsed.srCreativity : undefined,
        rawText: chunks[A1111_KEYWORD] || chunks[STUDIO_KEYWORD],
        chunks,
      };
    } catch {
      // Fall through to A1111 text parsing
    }
  }

  // 2. A1111 / Forge / SD-WebUI `parameters` chunk
  if (chunks[A1111_KEYWORD]) {
    const parsed = parseA1111ParametersText(chunks[A1111_KEYWORD]);
    return {
      source: "a1111",
      prompt: parsed.prompt ?? "",
      negativePrompt: parsed.negativePrompt,
      model: parsed.model,
      width: parsed.width ?? ihdrWidth,
      height: parsed.height ?? ihdrHeight,
      steps: parsed.steps,
      seed: parsed.seed,
      cfg: parsed.cfg,
      loraPath: parsed.loraPath,
      loraScale: parsed.loraScale,
      srScale: parsed.srScale,
      srCreativity: parsed.srCreativity,
      rawText: chunks[A1111_KEYWORD],
      chunks,
    };
  }

  // 3. Fallback: return raw chunk text (e.g. ComfyUI `prompt`/`workflow` or generic comment)
  const fallbackRaw = chunks.prompt || chunks.Description || chunks.Comment || "";
  return {
    source: "unknown",
    prompt: "",
    width: ihdrWidth,
    height: ihdrHeight,
    rawText: fallbackRaw,
    chunks,
  };
}
