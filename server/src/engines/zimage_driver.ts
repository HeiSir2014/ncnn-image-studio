import path from "node:path";
import { createNativeEngine } from "../native";
import type { EngineConfig } from "../types";
import type { EngineCapabilities, EngineDescriptor, EngineDriver, EngineDriverFactory } from "./driver";

const ZIMAGE_CAPABILITIES: EngineCapabilities = {
  family: "zimage",
  maxRefImages: 0,
  supportsNegativePrompt: false,
};

function resolveZImageDllPath(baseDllPath?: string): string {
  const filename =
    process.platform === "win32"
      ? "zimage_c.dll"
      : process.platform === "darwin"
        ? "libzimage_c.dylib"
        : "libzimage_c.so";
  if (process.env.ZIMAGE_C_DLL_PATH) {
    return process.env.ZIMAGE_C_DLL_PATH;
  }
  if (baseDllPath) {
    return path.join(path.dirname(baseDllPath), filename);
  }
  return filename;
}

/**
 * Driver factory for `zimage-ncnn-vulkan` (`qwenimage_native.node` -> `zimage_c.dll`).
 */
export function createZImageDriverFactory(baseConfig: Omit<EngineConfig, "modelDir">): EngineDriverFactory {
  const zimageDllPath = resolveZImageDllPath(baseConfig.dllPath);
  return (descriptor: EngineDescriptor): EngineDriver => {
    const native = createNativeEngine({
      ...baseConfig,
      dllPath: zimageDllPath,
      modelDir: descriptor.modelDir,
    });
    return {
      capabilities: ZIMAGE_CAPABILITIES,
      status: () => native.status(),
      unload: () => native.unload(),
      cancelCurrent: () => native.cancelCurrent?.(),
      generate: (opts) => native.generate(opts),
    };
  };
}
