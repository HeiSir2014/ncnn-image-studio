import path from "node:path";
import { createRequire } from "node:module";
import type { EngineConfig, NativeLogEntry, NativeQwenEngine } from "./types";

const require = createRequire(import.meta.url);

interface NativeAddonModule {
  QwenEngine: new (config: EngineConfig) => NativeQwenEngine;
  setLogHandler?: (cb: ((entry: NativeLogEntry) => void) | null) => void;
}

function loadAddon(): NativeAddonModule {
  const addonPath = path.resolve(import.meta.dir, "..", "native", "qwenimage_native.node");
  return require(addonPath) as NativeAddonModule;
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
