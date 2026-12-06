import path from "node:path";
import { createNativeEngine } from "../native";
import type { EngineConfig } from "../types";
import type { EngineCapabilities, EngineDescriptor, EngineDriver, EngineDriverFactory } from "./driver";

const H3IMAGE_CAPABILITIES: EngineCapabilities = {
  family: "h3image",
  maxRefImages: 10,
  supportsNegativePrompt: false,
  refTagFormat: "<Picture {n}>",
};

function resolveH3ImageDllPath(baseDllPath?: string): string {
  const filename =
    process.platform === "win32"
      ? "h3image_c.dll"
      : process.platform === "darwin"
        ? "libh3image_c.dylib"
        : "libh3image_c.so";
  if (process.env.H3IMAGE_C_DLL_PATH) {
    return process.env.H3IMAGE_C_DLL_PATH;
  }
  if (baseDllPath) {
    return path.join(path.dirname(baseDllPath), filename);
  }
  return filename;
}

/**
 * Driver factory for `h3image-ncnn-vulkan` (`qwenimage_native.node` -> `h3image_c.dll`).
 */
export function createH3ImageDriverFactory(baseConfig: Omit<EngineConfig, "modelDir">): EngineDriverFactory {
  const h3imageDllPath = resolveH3ImageDllPath(baseConfig.dllPath);
  return (descriptor: EngineDescriptor): EngineDriver => {
    const safeGpuId =
      baseConfig.gpuId === undefined || baseConfig.gpuId === 233 ? 0 : baseConfig.gpuId;
    const native = createNativeEngine({
      ...baseConfig,
      gpuId: safeGpuId,
      dllPath: h3imageDllPath,
      modelDir: descriptor.modelDir,
    });
    return {
      capabilities: H3IMAGE_CAPABILITIES,
      status: () => native.status(),
      unload: () => native.unload(),
      cancelCurrent: () => native.cancelCurrent?.(),
      generate: (opts) => native.generate(opts),
    };
  };
}
