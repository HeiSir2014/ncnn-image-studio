import fs from "node:fs";
import path from "node:path";
import { resolveAppRootDir } from "../config";
import { createNativeEngine } from "../native";
import type { EngineConfig } from "../types";
import type { EngineCapabilities, EngineDescriptor, EngineDriver, EngineDriverFactory } from "./driver";

const IDEOGRAM_CAPABILITIES: EngineCapabilities = {
  family: "ideogram",
  maxRefImages: 10,
  supportsNegativePrompt: false,
  refTagFormat: "image {n}",
};

function resolveIdeogramDllPath(baseDllPath?: string): string {
  const filename =
    process.platform === "win32"
      ? "ideogram_c.dll"
      : process.platform === "darwin"
        ? "libideogram_c.dylib"
        : "libideogram_c.so";
  if (process.env.IDEOGRAM_C_DLL_PATH) {
    return process.env.IDEOGRAM_C_DLL_PATH;
  }
  const candidates: string[] = [];
  if (baseDllPath) {
    candidates.push(path.join(path.dirname(baseDllPath), filename));
  }
  const repoRoot = resolveAppRootDir();
  const exeDir = path.dirname(path.resolve(process.execPath));
  candidates.push(
    path.join(exeDir, filename),
    path.join(repoRoot, "bin", filename),
    path.join(repoRoot, "ideogram-ncnn-vulkan", "build", "Release", filename),
    path.join(repoRoot, "ideogram-ncnn-vulkan", "build", filename)
  );
  return candidates.find((p) => fs.existsSync(p)) ?? candidates[0] ?? filename;
}

/**
 * Driver factory for `ideogram-ncnn-vulkan` (`qwenimage_native.node` -> `ideogram_c.dll`).
 */
export function createIdeogramDriverFactory(baseConfig: Omit<EngineConfig, "modelDir">): EngineDriverFactory {
  const ideogramDllPath = resolveIdeogramDllPath(baseConfig.dllPath);
  return (descriptor: EngineDescriptor): EngineDriver => {
    const safeGpuId =
      baseConfig.gpuId === undefined || baseConfig.gpuId === 233 ? 0 : baseConfig.gpuId;
    const native = createNativeEngine({
      ...baseConfig,
      gpuId: safeGpuId,
      dllPath: ideogramDllPath,
      modelDir: descriptor.modelDir,
    });
    return {
      capabilities: IDEOGRAM_CAPABILITIES,
      status: () => native.status(),
      unload: () => native.unload(),
      cancelCurrent: () => native.cancelCurrent?.(),
      generate: (opts) => native.generate(opts),
    };
  };
}
