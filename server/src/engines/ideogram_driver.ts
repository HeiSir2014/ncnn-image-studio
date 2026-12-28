import fs from "node:fs";
import path from "node:path";
import { resolveAppRootDir } from "../config";
import { createNativeEngine } from "../native";
import type { EngineConfig, GenerateOptions } from "../types";
import type { EngineCapabilities, EngineDescriptor, EngineDriver, EngineDriverFactory } from "./driver";

const IDEOGRAM_CAPABILITIES: EngineCapabilities = {
  family: "ideogram",
  maxRefImages: 10,
  supportsNegativePrompt: false,
  refTagFormat: "image {n}",
};

/**
 * Defensive normalization for Ideogram 4.6 generation requests:
 * 1. Guards against accidental low step counts (e.g. stale steps=1 carried over from 1-step SR records
 *    or an older Gateway) by falling back to the model's default 12-step schedule.
 * 2. Translates Qwen/H3/FLUX reference tags (`<image1>`, `<Picture 1>`, `<ref_image_0>`) into
 *    Ideogram's native `image 1`, `image 2`, ... syntax when users reuse cross-model prompts.
 */
export function normalizeIdeogramOptions(opts: GenerateOptions, defaultSteps = 12): GenerateOptions {
  const safeDefault = defaultSteps >= 4 ? defaultSteps : 12;
  const normalizedSteps = opts.steps !== undefined && opts.steps < 4 ? safeDefault : opts.steps;
  const normalizedPrompt = opts.prompt
    .replace(/<image\s*(\d+)>/gi, "image $1")
    .replace(/<Picture\s*(\d+)>/gi, "image $1")
    .replace(/<ref_image_(\d+)>/gi, (_m, n) => `image ${Number(n) + 1}`);
  if (normalizedSteps === opts.steps && normalizedPrompt === opts.prompt) {
    return opts;
  }
  return {
    ...opts,
    steps: normalizedSteps,
    prompt: normalizedPrompt,
  };
}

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
      generate: (opts) => native.generate(normalizeIdeogramOptions(opts, descriptor.defaultSteps)),
    };
  };
}
