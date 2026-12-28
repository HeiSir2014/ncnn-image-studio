import fs from "node:fs";
import path from "node:path";
import { resolveAppRootDir } from "../config";
import { createNativeEngine } from "../native";
import type { EngineConfig } from "../types";
import type { EngineCapabilities, EngineDescriptor, EngineDriver, EngineDriverFactory } from "./driver";

const FLUX3_CAPABILITIES: EngineCapabilities = {
  family: "flux3",
  maxRefImages: 10,
  supportsNegativePrompt: false,
  refTagFormat: "<ref_image_{n0}>",
};

function resolveFlux3DllPath(baseDllPath?: string): string {
  const filename =
    process.platform === "win32"
      ? "flux3_c.dll"
      : process.platform === "darwin"
        ? "libflux3_c.dylib"
        : "libflux3_c.so";
  if (process.env.FLUX3_C_DLL_PATH) {
    return process.env.FLUX3_C_DLL_PATH;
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
    path.join(repoRoot, "flux3-ncnn-vulkan", "build", "Release", filename),
    path.join(repoRoot, "flux3-ncnn-vulkan", "build", filename)
  );
  return candidates.find((p) => fs.existsSync(p)) ?? candidates[0] ?? filename;
}

/**
 * Driver factory for `flux3-ncnn-vulkan` (`qwenimage_native.node` -> `flux3_c.dll`).
 */
export function createFlux3DriverFactory(baseConfig: Omit<EngineConfig, "modelDir">): EngineDriverFactory {
  const flux3DllPath = resolveFlux3DllPath(baseConfig.dllPath);
  return (descriptor: EngineDescriptor): EngineDriver => {
    const safeGpuId =
      baseConfig.gpuId === undefined || baseConfig.gpuId === 233 ? 0 : baseConfig.gpuId;
    const native = createNativeEngine({
      ...baseConfig,
      gpuId: safeGpuId,
      dllPath: flux3DllPath,
      modelDir: descriptor.modelDir,
    });
    return {
      capabilities: FLUX3_CAPABILITIES,
      status: () => native.status(),
      unload: () => native.unload(),
      cancelCurrent: () => native.cancelCurrent?.(),
      generate: (opts) => native.generate(opts),
      encodeCondition: native.encodeCondition ? (opts) => native.encodeCondition!(opts) : undefined,
      hasCondition: native.hasCondition ? (key, isEdit) => native.hasCondition!(key, isEdit) : undefined,
    };
  };
}
