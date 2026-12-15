import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { decodeOpusToWav, encodePcm16ToMp3, encodePcm16ToOpus } from "../native";

export type TtsAction = "speech" | "voice_design" | "voice_clone" | "extract_embedding" | "speakers";
export type TtsAudioFormat = "opus" | "mp3" | "wav" | "pcm";
export type TtsModelSize = "0.6b" | "1.7b";

export interface TtsSpeakerInfo {
  name: string;
  language?: string;
  description?: string;
}

export interface TtsCapabilities {
  customVoice: boolean;
  customVoiceInstruct: boolean;
  voiceDesign: boolean;
  voiceClone: boolean;
  speakers: string[];
  availableSizes: TtsModelSize[];
  backend?: string;
}

export interface TtsRequestOptions {
  action: TtsAction;
  modelSize?: TtsModelSize;
  text?: string;
  voice?: string;
  instruct?: string;
  language?: string;
  seed?: number;
  chunkFrames?: number;
  pronunciations?: Record<string, string>;
  refAudioBuffer?: Buffer;
  refAudioExt?: string;
  refText?: string;
  embeddingBuffer?: Buffer;
  responseFormat?: TtsAudioFormat;
  signal?: AbortSignal;
}

export interface TtsResult {
  action: TtsAction;
  data: Buffer;
  contentType: string;
  sampleRate: number;
  durationMs: number;
  inferMs: number;
  backend: string;
  speakers?: TtsSpeakerInfo[];
  customVoiceInstruct?: boolean;
  workerId?: string;
}

export interface TtsRunner {
  readonly available: boolean;
  readonly capabilities: TtsCapabilities;
  run(options: TtsRequestOptions): Promise<TtsResult>;
  unload(): void;
}

const DEFAULT_CUSTOM_SPEAKERS = [
  "serena",
  "vivian",
  "uncle_fu",
  "ryan",
  "aiden",
  "ono_anna",
  "sohee",
  "eric",
  "dylan",
];

/**
 * Decode qwen3-tts-candle 16-byte big-endian binary streaming frame protocol:
 *   [w0:u32][w1:u32][w2:u32][w3:u32]
 *   - Audio frame: w1 == 0xFFFFFFFE => w2 = sampleRate, w3 = dataLen, followed by 16-bit LE mono PCM
 *   - End frame:   w0 == 0xFFFFFFFD => stop
 *   - Error frame: w0 == 0xFFFFFFFF => w3 = msgLen UTF-8 error message
 */
export function decodeTtsStreamFrames(raw: Buffer): { pcm: Buffer; sampleRate: number } {
  const chunks: Buffer[] = [];
  let sampleRate = 24000;
  let offset = 0;

  while (offset + 16 <= raw.length) {
    const w0 = raw.readUInt32BE(offset);
    const w1 = raw.readUInt32BE(offset + 4);
    const w2 = raw.readUInt32BE(offset + 8);
    const w3 = raw.readUInt32BE(offset + 12);
    offset += 16;

    if (w0 === 0xfffffffd) {
      break;
    }
    if (w0 === 0xffffffff) {
      const msgLen = Math.min(w3, Math.max(0, raw.length - offset));
      const msg = raw.subarray(offset, offset + msgLen).toString("utf8");
      throw new Error(`qwen3-tts stream error: ${msg || "unknown error"}`);
    }
    if (w1 === 0xfffffffe) {
      if (w2 > 0) sampleRate = w2;
      if (offset + w3 > raw.length) {
        throw new Error(`Truncated qwen3-tts audio frame (need ${w3} bytes, have ${raw.length - offset})`);
      }
      if (w3 > 0) {
        chunks.push(raw.subarray(offset, offset + w3));
      }
      offset += w3;
    } else {
      throw new Error(`Invalid qwen3-tts stream frame header: 0x${w0.toString(16)} 0x${w1.toString(16)}`);
    }
  }

  return { pcm: Buffer.concat(chunks), sampleRate };
}

/** Wrap 16-bit little-endian mono PCM into a standard 44-byte RIFF/WAVE buffer. */
export function pcm16ToWav(pcm: Buffer, sampleRate = 24000): Buffer {
  const header = Buffer.alloc(44);
  const byteRate = sampleRate * 2;
  header.write("RIFF", 0, 4, "ascii");
  header.writeUInt32LE(36 + pcm.length, 4);
  header.write("WAVE", 8, 4, "ascii");
  header.write("fmt ", 12, 4, "ascii");
  header.writeUInt32LE(16, 16); // PCM chunk size
  header.writeUInt16LE(1, 20); // PCM format
  header.writeUInt16LE(1, 22); // mono
  header.writeUInt32LE(sampleRate, 24);
  header.writeUInt32LE(byteRate, 28);
  header.writeUInt16LE(2, 32); // block align
  header.writeUInt16LE(16, 34); // bits per sample
  header.write("data", 36, 4, "ascii");
  header.writeUInt32LE(pcm.length, 40);
  return Buffer.concat([header, pcm]);
}

function extractWavPcm16(wav: Buffer): { pcm: Buffer; sampleRate: number; durationMs: number } {
  if (wav.length >= 44 && wav.subarray(0, 4).toString("ascii") === "RIFF") {
    const sampleRate = wav.readUInt32LE(24) || 24000;
    const byteRate = wav.readUInt32LE(28) || sampleRate * 2;
    let off = 12;
    while (off + 8 <= wav.length) {
      const id = wav.subarray(off, off + 4).toString("ascii");
      const size = wav.readUInt32LE(off + 4);
      if (id === "data") {
        const dataStart = off + 8;
        const dataEnd = Math.min(wav.length, dataStart + size);
        const pcm = wav.subarray(dataStart, dataEnd);
        return {
          pcm,
          sampleRate,
          durationMs: Math.round((pcm.length / Math.max(1, byteRate)) * 1000),
        };
      }
      off += 8 + size + (size % 2);
    }
    const pcm = wav.subarray(44);
    return {
      pcm,
      sampleRate,
      durationMs: Math.round((pcm.length / Math.max(1, byteRate)) * 1000),
    };
  }
  return { pcm: wav, sampleRate: 24000, durationMs: Math.round((wav.length / 48000) * 1000) };
}

/**
 * Pure-Rust Qwen3-TTS (`tts-server`) managed subprocess runner.
 *
 * Owned by the Worker's `GpuScheduler` so GPU VRAM is cleanly arbitrated
 * across Image / Cutout / H3-Video / Qwen3-TTS with zero manual lifecycle management.
 */
export class Qwen3TtsRunner implements TtsRunner {
  private readonly binPath: string;
  private readonly baseModelDir?: string;
  private readonly base06bDir?: string;
  private readonly base17bDir?: string;
  private readonly customVoiceModelDir?: string;
  private readonly customVoice06bDir?: string;
  private readonly customVoice17bDir?: string;
  private readonly voiceDesignModelDir?: string;
  private readonly pronunciationsFile?: string;
  private readonly device: string;
  private readonly port: number;
  private readonly idleUnloadSec: number;
  private readonly externalUrl?: string;
  private readonly onLog?: (level: "info" | "warn" | "error", msg: string) => void;

  private proc: ReturnType<typeof Bun.spawn> | null = null;
  private activeSize: TtsModelSize | null = null;
  private startPromise: Promise<string> | null = null;
  private idleTimer: ReturnType<typeof setTimeout> | null = null;
  private activeCount = 0;
  private lastBackend = "qwen3-tts-candle";

  constructor(opts: {
    binPath: string;
    baseModelDir?: string;
    base06bDir?: string;
    base17bDir?: string;
    customVoiceModelDir?: string;
    customVoice06bDir?: string;
    customVoice17bDir?: string;
    voiceDesignModelDir?: string;
    pronunciationsFile?: string;
    device: string;
    port: number;
    idleUnloadSec?: number;
    externalUrl?: string;
    onLog?: (level: "info" | "warn" | "error", msg: string) => void;
  }) {
    this.binPath = opts.binPath;
    this.baseModelDir = opts.baseModelDir;
    this.base06bDir = opts.base06bDir;
    this.base17bDir = opts.base17bDir;
    this.customVoiceModelDir = opts.customVoiceModelDir;
    this.customVoice06bDir = opts.customVoice06bDir;
    this.customVoice17bDir = opts.customVoice17bDir;
    this.voiceDesignModelDir = opts.voiceDesignModelDir;
    this.pronunciationsFile = opts.pronunciationsFile;
    this.device = opts.device || "auto";
    this.port = opts.port || 5001;
    this.idleUnloadSec = Math.max(0, opts.idleUnloadSec ?? 180);
    this.externalUrl = opts.externalUrl?.replace(/\/+$/, "");
    this.onLog = opts.onLog;
  }

  get available(): boolean {
    if (this.externalUrl) return true;
    return fs.existsSync(this.binPath) && Boolean(this.baseModelDir || this.base06bDir || this.base17bDir);
  }

  get capabilities(): TtsCapabilities {
    const customVoice = Boolean(this.externalUrl || this.customVoiceModelDir || this.customVoice06bDir || this.customVoice17bDir);
    const customVoiceInstruct = Boolean(
      this.externalUrl || this.customVoice17bDir || (this.customVoiceModelDir && this.customVoiceModelDir.toLowerCase().includes("1.7b"))
    );
    const voiceDesign = Boolean(this.externalUrl || this.voiceDesignModelDir);
    const voiceClone = Boolean(this.externalUrl || this.baseModelDir || this.base06bDir || this.base17bDir);
    const availableSizes: TtsModelSize[] = [];
    if (this.base06bDir || this.customVoice06bDir) availableSizes.push("0.6b");
    if (this.base17bDir || this.customVoice17bDir || this.voiceDesignModelDir) availableSizes.push("1.7b");
    if (availableSizes.length === 0 && this.available) availableSizes.push("1.7b");
    return {
      customVoice,
      customVoiceInstruct,
      voiceDesign,
      voiceClone,
      speakers: customVoice ? [...DEFAULT_CUSTOM_SPEAKERS] : [],
      availableSizes,
      backend: this.lastBackend,
    };
  }

  get running(): boolean {
    return Boolean(this.proc && this.proc.exitCode === null);
  }

  private clearIdleTimer(): void {
    if (this.idleTimer) {
      clearTimeout(this.idleTimer);
      this.idleTimer = null;
    }
  }

  private scheduleIdleUnload(): void {
    this.clearIdleTimer();
    if (this.externalUrl || this.idleUnloadSec <= 0 || !this.proc) return;
    this.idleTimer = setTimeout(() => {
      if (this.activeCount === 0 && this.proc) {
        this.onLog?.("info", `Qwen3-TTS idle for ${this.idleUnloadSec}s; unloading tts-server to free GPU VRAM`);
        this.unload();
      }
    }, this.idleUnloadSec * 1000);
  }

  /** Terminate managed `tts-server` subprocess immediately so 100% of GPU VRAM is freed. */
  unload(): void {
    this.clearIdleTimer();
    this.startPromise = null;
    this.activeSize = null;
    if (!this.proc) return;
    const p = this.proc;
    this.proc = null;
    try {
      p.kill();
    } catch {
      // already exited
    }
    this.onLog?.("info", "Qwen3-TTS subprocess unloaded (GPU VRAM released)");
  }

  private resolveModelsForSize(desiredSize?: TtsModelSize): {
    size: TtsModelSize;
    baseDir: string;
    customDir?: string;
    designDir?: string;
  } {
    const size: TtsModelSize = desiredSize ?? this.activeSize ?? (this.base06bDir ? "0.6b" : "1.7b");
    if (size === "1.7b") {
      return {
        size: "1.7b",
        baseDir: this.base17bDir ?? this.baseModelDir ?? this.base06bDir!,
        customDir: this.customVoice17bDir ?? this.customVoiceModelDir ?? this.customVoice06bDir,
        designDir: this.voiceDesignModelDir,
      };
    }
    return {
      size: "0.6b",
      baseDir: this.base06bDir ?? this.baseModelDir ?? this.base17bDir!,
      customDir: this.customVoice06bDir ?? this.customVoiceModelDir ?? this.customVoice17bDir,
      designDir: this.voiceDesignModelDir,
    };
  }

  private async ensureBaseUrl(desiredSize?: TtsModelSize, signal?: AbortSignal): Promise<string> {
    if (this.externalUrl) return this.externalUrl;
    if (!this.available) {
      throw new Error("Qwen3-TTS is unavailable on this node (missing tts-server binary or Base model)");
    }

    const profile = this.resolveModelsForSize(desiredSize);
    const baseUrl = `http://127.0.0.1:${this.port}`;

    // Already running with matching size profile & healthy
    if (this.proc && this.proc.exitCode === null && this.activeSize === profile.size) {
      try {
        const res = await fetch(`${baseUrl}/health`, { signal: AbortSignal.timeout(2000) });
        if (res.ok) {
          const data = (await res.json()) as { backend?: string };
          if (data.backend) this.lastBackend = `qwen3-tts-candle (${data.backend}, ${profile.size})`;
          return baseUrl;
        }
      } catch {
        // fall through to restart
      }
    }

    if (this.proc && this.activeSize !== profile.size) {
      this.onLog?.("info", `Switching managed tts-server model size ${this.activeSize} -> ${profile.size}`);
      this.unload();
      await Bun.sleep(400);
    }

    if (this.startPromise) {
      return await this.startPromise;
    }

    this.startPromise = (async () => {
      this.unload();

      // Check if an unmanaged instance is already listening on this port (avoid port conflict)
      try {
        const existing = await fetch(`${baseUrl}/health`, { signal: AbortSignal.timeout(800) });
        if (existing.ok) {
          const data = (await existing.json()) as { backend?: string };
          if (data.backend) this.lastBackend = `qwen3-tts-candle (${data.backend})`;
          this.onLog?.("info", `Attached to existing tts-server on ${baseUrl} (${this.lastBackend})`);
          return baseUrl;
        }
      } catch {
        // port is free, spawn our managed instance
      }

      const args = [
        "--port",
        String(this.port),
        "--device",
        this.device,
        "--model-path",
        profile.baseDir,
      ];
      if (profile.customDir) {
        args.push("--custom-voice-model", profile.customDir);
      } else {
        args.push("--custom-voice-model=");
      }
      if (profile.designDir) {
        args.push("--voice-design-model", profile.designDir);
      }
      if (this.pronunciationsFile && fs.existsSync(this.pronunciationsFile)) {
        args.push("--pronunciations-file", this.pronunciationsFile);
      }

      this.onLog?.(
        "info",
        `Starting managed tts-server (${profile.size}) on ${baseUrl} (device=${this.device}, customVoice=${Boolean(profile.customDir)}, voiceDesign=${Boolean(profile.designDir)})`
      );

      const child = Bun.spawn([this.binPath, ...args], {
        stdout: "pipe",
        stderr: "pipe",
      });
      this.proc = child;
      this.activeSize = profile.size;

      // Capture stderr tail for actionable startup errors
      let stderrTail = "";
      void (async () => {
        try {
          const reader = child.stderr.getReader();
          const dec = new TextDecoder();
          while (true) {
            const { value, done } = await reader.read();
            if (done) break;
            stderrTail = (stderrTail + dec.decode(value, { stream: true })).slice(-2000);
          }
        } catch {
          // ignore
        }
      })();

      const deadline = Date.now() + 90_000;
      while (Date.now() < deadline) {
        if (signal?.aborted) {
          this.unload();
          throw new Error("cancelled");
        }
        if (child.exitCode !== null) {
          this.proc = null;
          throw new Error(`tts-server exited during startup (code=${child.exitCode}): ${stderrTail.trim()}`);
        }
        try {
          const res = await fetch(`${baseUrl}/health`, { signal: AbortSignal.timeout(1500) });
          if (res.ok) {
            const data = (await res.json()) as { backend?: string };
            if (data.backend) this.lastBackend = `qwen3-tts-candle (${data.backend})`;
            this.onLog?.("info", `Managed tts-server ready on ${baseUrl} (${this.lastBackend})`);
            return baseUrl;
          }
        } catch {
          // still loading models
        }
        await Bun.sleep(300);
      }

      this.unload();
      throw new Error(`tts-server startup timed out (>90s): ${stderrTail.trim()}`);
    })();

    try {
      return await this.startPromise;
    } finally {
      this.startPromise = null;
    }
  }

  async run(options: TtsRequestOptions): Promise<TtsResult> {
    this.clearIdleTimer();
    this.activeCount++;
    const t0 = performance.now();

    try {
      // Fast metadata query without spinning up GPU if not needed
      if (options.action === "speakers" && !this.running && !this.externalUrl) {
        const cap = this.capabilities;
        const speakers: TtsSpeakerInfo[] = cap.speakers.map((name) => ({ name }));
        return {
          action: "speakers",
          data: Buffer.from(JSON.stringify({ speakers, instruct: cap.customVoiceInstruct }), "utf8"),
          contentType: "application/json",
          sampleRate: 24000,
          durationMs: 0,
          inferMs: Math.round(performance.now() - t0),
          backend: this.lastBackend,
          speakers,
          customVoiceInstruct: cap.customVoiceInstruct,
        };
      }

      // VoiceDesign & CustomVoice with instruct require 1.7B; otherwise honor caller's modelSize
      let desiredSize: TtsModelSize | undefined = options.modelSize;
      if (!desiredSize && options.action === "speech" && options.instruct?.trim() && this.customVoice17bDir) {
        desiredSize = "1.7b";
      }
      const baseUrl = await this.ensureBaseUrl(desiredSize, options.signal);
      const format: TtsAudioFormat = options.responseFormat ?? "wav";

      if (options.action === "speakers") {
        const res = await fetch(`${baseUrl}/speakers`, { signal: options.signal });
        if (!res.ok) {
          throw new Error(`tts-server /speakers failed (${res.status}): ${await res.text()}`);
        }
        const raw = (await res.json()) as { speakers?: unknown[]; instruct?: boolean };
        const speakers: TtsSpeakerInfo[] = (raw.speakers ?? []).map((s) =>
          typeof s === "string" ? { name: s } : (s as TtsSpeakerInfo)
        );
        return {
          action: "speakers",
          data: Buffer.from(JSON.stringify(raw), "utf8"),
          contentType: "application/json",
          sampleRate: 24000,
          durationMs: 0,
          inferMs: Math.round(performance.now() - t0),
          backend: this.lastBackend,
          speakers,
          customVoiceInstruct: Boolean(raw.instruct),
        };
      }

      if (options.action === "voice_design") {
        const payload: Record<string, unknown> = {
          text: options.text ?? "",
          instruct: options.instruct ?? "",
          language: options.language || "zh",
        };
        if (options.seed !== undefined && Number.isFinite(options.seed)) payload.seed = Math.floor(options.seed);
        if (options.pronunciations && Object.keys(options.pronunciations).length > 0) {
          payload.pronunciations = options.pronunciations;
        }
        const res = await fetch(`${baseUrl}/voice-design`, {
          method: "POST",
          headers: { "Content-Type": "application/json; charset=utf-8" },
          body: JSON.stringify(payload),
          signal: options.signal,
        });
        if (!res.ok) {
          throw new Error(`tts-server /voice-design failed (${res.status}): ${await res.text()}`);
        }
        const wav = Buffer.from(await res.arrayBuffer());
        const { pcm, sampleRate, durationMs } = extractWavPcm16(wav);
        return this.finalizePcm("voice_design", pcm, sampleRate, durationMs, format, t0, wav);
      }

      if (options.action === "speech") {
        const payload: Record<string, unknown> = {
          voice: options.voice || "serena",
          text: options.text ?? "",
          language: options.language || "zh",
        };
        if (options.instruct?.trim()) payload.instruct = options.instruct.trim();
        if (options.chunkFrames) payload.chunk_frames = options.chunkFrames;
        if (options.pronunciations && Object.keys(options.pronunciations).length > 0) {
          payload.pronunciations = options.pronunciations;
        }
        const res = await fetch(`${baseUrl}/tts-stream`, {
          method: "POST",
          headers: { "Content-Type": "application/json; charset=utf-8" },
          body: JSON.stringify(payload),
          signal: options.signal,
        });
        if (!res.ok) {
          throw new Error(`tts-server /tts-stream failed (${res.status}): ${await res.text()}`);
        }
        const raw = Buffer.from(await res.arrayBuffer());
        const { pcm, sampleRate } = decodeTtsStreamFrames(raw);
        const durationMs = Math.round((pcm.length / (sampleRate * 2)) * 1000);
        return this.finalizePcm("speech", pcm, sampleRate, durationMs, format, t0);
      }

      // Voice clone & extract_embedding use a short-lived temp directory for ref audio / .bin
      const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "qwen3-tts-"));
      try {
        let refAudioPath: string | undefined;
        let embeddingPath: string | undefined;

        if (options.refAudioBuffer && options.refAudioBuffer.length > 0) {
          let audioData = options.refAudioBuffer;
          let ext = (options.refAudioExt || "wav").replace(/[^a-z0-9]/gi, "") || "wav";
          // qwen3-tts-candle's AudioBuffer::load expects WAV; decode Ogg Opus natively (zero FFmpeg)
          if (audioData.length >= 4 && audioData.subarray(0, 4).toString("ascii") === "OggS") {
            audioData = decodeOpusToWav(audioData);
            ext = "wav";
          }
          refAudioPath = path.join(tmpDir, `ref_${crypto.randomBytes(4).toString("hex")}.${ext}`);
          fs.writeFileSync(refAudioPath, audioData);
        }
        if (options.embeddingBuffer && options.embeddingBuffer.length > 0) {
          embeddingPath = path.join(tmpDir, `emb_${crypto.randomBytes(4).toString("hex")}.bin`);
          fs.writeFileSync(embeddingPath, options.embeddingBuffer);
        }

        if (options.action === "extract_embedding") {
          if (!refAudioPath) {
            throw new Error("extract_embedding requires refAudioBuffer");
          }
          const outPath = path.join(tmpDir, "out_embedding.bin");
          const payload: Record<string, unknown> = {
            ref_audio_path: refAudioPath,
            output_path: outPath,
          };
          if (options.refText?.trim()) payload.ref_text = options.refText.trim();
          const res = await fetch(`${baseUrl}/extract-embedding`, {
            method: "POST",
            headers: { "Content-Type": "application/json; charset=utf-8" },
            body: JSON.stringify(payload),
            signal: options.signal,
          });
          if (!res.ok) {
            throw new Error(`tts-server /extract-embedding failed (${res.status}): ${await res.text()}`);
          }
          if (!fs.existsSync(outPath)) {
            throw new Error("tts-server /extract-embedding succeeded but output .bin file was not created");
          }
          const embBuf = fs.readFileSync(outPath);
          return {
            action: "extract_embedding",
            data: embBuf,
            contentType: "application/octet-stream",
            sampleRate: 24000,
            durationMs: 0,
            inferMs: Math.round(performance.now() - t0),
            backend: this.lastBackend,
          };
        }

        // voice_clone
        if (!embeddingPath && !refAudioPath) {
          throw new Error("voice_clone requires either embeddingBuffer or refAudioBuffer");
        }
        const payload: Record<string, unknown> = {
          text: options.text ?? "",
          language: options.language || "zh",
        };
        if (refAudioPath) payload.ref_audio_path = refAudioPath;
        if (options.refText?.trim()) payload.ref_text = options.refText.trim();
        if (embeddingPath) payload.embedding_path = embeddingPath;
        if (options.chunkFrames) payload.chunk_frames = options.chunkFrames;
        if (options.pronunciations && Object.keys(options.pronunciations).length > 0) {
          payload.pronunciations = options.pronunciations;
        }
        const res = await fetch(`${baseUrl}/clone-stream`, {
          method: "POST",
          headers: { "Content-Type": "application/json; charset=utf-8" },
          body: JSON.stringify(payload),
          signal: options.signal,
        });
        if (!res.ok) {
          throw new Error(`tts-server /clone-stream failed (${res.status}): ${await res.text()}`);
        }
        const raw = Buffer.from(await res.arrayBuffer());
        const { pcm, sampleRate } = decodeTtsStreamFrames(raw);
        const durationMs = Math.round((pcm.length / (sampleRate * 2)) * 1000);
        return this.finalizePcm("voice_clone", pcm, sampleRate, durationMs, format, t0);
      } finally {
        try {
          fs.rmSync(tmpDir, { recursive: true, force: true });
        } catch {
          // ignore cleanup errors
        }
      }
    } finally {
      this.activeCount = Math.max(0, this.activeCount - 1);
      if (this.activeCount === 0) {
        this.scheduleIdleUnload();
      }
    }
  }

  private finalizePcm(
    action: TtsAction,
    pcm: Buffer,
    sampleRate: number,
    durationMs: number,
    format: TtsAudioFormat,
    t0: number,
    existingWav?: Buffer
  ): TtsResult {
    if (format === "opus") {
      const opus = encodePcm16ToOpus(pcm, sampleRate, 32000);
      return {
        action,
        data: opus,
        contentType: "audio/ogg; codecs=opus",
        sampleRate,
        durationMs,
        inferMs: Math.round(performance.now() - t0),
        backend: this.lastBackend,
      };
    }
    if (format === "mp3") {
      const mp3 = encodePcm16ToMp3(pcm, sampleRate, 64);
      return {
        action,
        data: mp3,
        contentType: "audio/mpeg",
        sampleRate,
        durationMs,
        inferMs: Math.round(performance.now() - t0),
        backend: this.lastBackend,
      };
    }
    if (format === "pcm") {
      return {
        action,
        data: Buffer.from(pcm),
        contentType: "audio/pcm",
        sampleRate,
        durationMs,
        inferMs: Math.round(performance.now() - t0),
        backend: this.lastBackend,
      };
    }
    const wav = existingWav ?? pcm16ToWav(pcm, sampleRate);
    return {
      action,
      data: wav,
      contentType: "audio/wav",
      sampleRate,
      durationMs,
      inferMs: Math.round(performance.now() - t0),
      backend: this.lastBackend,
    };
  }
}
