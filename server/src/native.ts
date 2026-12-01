import path from "node:path";
import { createRequire } from "node:module";
import type { EngineConfig, NativeQwenEngine } from "./types";

const require = createRequire(import.meta.url);

interface NativeAddonModule {
  QwenEngine: new (config: EngineConfig) => NativeQwenEngine;
}

export function createNativeEngine(config: EngineConfig): NativeQwenEngine {
  const addonPath = path.resolve(import.meta.dir, "..", "native", "qwenimage_native.node");
  const addon = require(addonPath) as NativeAddonModule;
  return new addon.QwenEngine(config);
}
