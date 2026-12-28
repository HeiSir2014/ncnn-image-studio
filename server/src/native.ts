import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { isCompiledBinary, resolveAppRootDir } from "./config";
import type {
  CutoutEngineConfig,
  EngineConfig,
  FaceEngineConfig,
  NativeCutoutEngine,
  NativeFaceEngine,
  NativeLogEntry,
  NativeQwenEngine,
} from "./types";

const require = createRequire(import.meta.url);

interface NativeAddonModule {
  QwenEngine: new (config: EngineConfig) => NativeQwenEngine;
  CutoutEngine?: new (config: CutoutEngineConfig) => NativeCutoutEngine;
  FaceEngine?: new (config: FaceEngineConfig) => NativeFaceEngine;
  setLogHandler?: (cb: ((entry: NativeLogEntry) => void) | null) => void;
  encodePcm16ToOpus?: (pcm: Buffer, sampleRate: number, bitrateBps?: number) => Buffer;
  encodePcm16ToMp3?: (pcm: Buffer, sampleRate: number, bitrateKbps?: number) => Buffer;
  decodeOpusToWav?: (oggOpus: Buffer) => Buffer;
  trimProcessMemory?: () => boolean;
}

let cachedAddon: NativeAddonModule | null = null;

function resolveAddonPath(): string {
  const filename = "qwenimage_native.node";
  const candidates: string[] = [];
  if (process.env.QI_NATIVE_ADDON_PATH?.trim()) {
    candidates.push(path.resolve(process.env.QI_NATIVE_ADDON_PATH.trim()));
  }
  if (process.env.QI_RESOURCE_DIR?.trim()) {
    const resDir = path.resolve(process.env.QI_RESOURCE_DIR.trim());
    candidates.push(path.join(resDir, "native", filename));
    candidates.push(path.join(resDir, "bin", filename));
  }
  const appRoot = resolveAppRootDir();
  const exeDir = path.dirname(path.resolve(process.execPath));
  candidates.push(
    path.join(appRoot, "server", "native", filename),
    path.join(appRoot, "native", filename),
    path.join(exeDir, filename),
    path.join(appRoot, "bin", filename)
  );
  if (!isCompiledBinary()) {
    candidates.push(path.resolve(import.meta.dir, "..", "native", filename));
  }

  for (const candidate of candidates) {
    if (fs.existsSync(candidate)) {
      return candidate;
    }
  }
  return candidates[0];
}

function loadAddon(): NativeAddonModule {
  if (cachedAddon) return cachedAddon;
  // Resolve path dynamically at runtime so `bun build --compile` loads external .node from disk.
  const addonPath = resolveAddonPath();
  cachedAddon = require(addonPath) as NativeAddonModule;
  return cachedAddon;
}

export function setNativeLogHandler(handler: ((entry: NativeLogEntry) => void) | null): void {
  const addon = loadAddon();
  if (typeof addon.setLogHandler === "function") {
    addon.setLogHandler(handler);
  }
}

export function createNativeEngine(config: EngineConfig): NativeQwenEngine {
  const addon = loadAddon();
  return new addon.QwenEngine(config);
}

export function createNativeCutoutEngine(config: CutoutEngineConfig): NativeCutoutEngine {
  const addon = loadAddon();
  if (typeof addon.CutoutEngine !== "function") {
    throw new Error("Native addon does not export CutoutEngine (rebuild server/native)");
  }
  return new addon.CutoutEngine(config);
}

export function createNativeFaceEngine(config: FaceEngineConfig): NativeFaceEngine {
  const addon = loadAddon();
  if (typeof addon.FaceEngine !== "function") {
    throw new Error("Native addon does not export FaceEngine (rebuild server/native)");
  }
  return new addon.FaceEngine(config);
}

export function encodePcm16ToOpus(pcm: Buffer, sampleRate = 24000, bitrateBps = 32000): Buffer {
  const addon = loadAddon();
  if (typeof addon.encodePcm16ToOpus !== "function") {
    throw new Error("Native addon does not export encodePcm16ToOpus (rebuild server/native)");
  }
  return addon.encodePcm16ToOpus(pcm, sampleRate, bitrateBps);
}

export function encodePcm16ToMp3(pcm: Buffer, sampleRate = 24000, bitrateKbps = 64): Buffer {
  const addon = loadAddon();
  if (typeof addon.encodePcm16ToMp3 !== "function") {
    throw new Error("Native addon does not export encodePcm16ToMp3 (rebuild server/native)");
  }
  return addon.encodePcm16ToMp3(pcm, sampleRate, bitrateKbps);
}

export function decodeOpusToWav(oggOpus: Buffer): Buffer {
  const addon = loadAddon();
  if (typeof addon.decodeOpusToWav !== "function") {
    throw new Error("Native addon does not export decodeOpusToWav (rebuild server/native)");
  }
  return addon.decodeOpusToWav(oggOpus);
}

export function trimProcessMemory(): void {
  try {
    const addon = loadAddon();
    if (typeof addon.trimProcessMemory === "function") {
      addon.trimProcessMemory();
    }
  } catch {
    // non-fatal best-effort OS working-set trim
  }
}
