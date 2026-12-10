import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import type {
  CutoutEngineConfig,
  EngineConfig,
  NativeCutoutEngine,
  NativeLogEntry,
  NativeQwenEngine,
} from "./types";

const require = createRequire(import.meta.url);

interface NativeAddonModule {
  QwenEngine: new (config: EngineConfig) => NativeQwenEngine;
  CutoutEngine?: new (config: CutoutEngineConfig) => NativeCutoutEngine;
  setLogHandler?: (cb: ((entry: NativeLogEntry) => void) | null) => void;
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
  candidates.push(path.resolve(import.meta.dir, "..", "native", filename));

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
