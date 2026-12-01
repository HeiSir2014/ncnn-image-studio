import fs from "node:fs";
import path from "node:path";
import type { EngineDescriptor } from "./engines/driver";

export type ModelPreset = EngineDescriptor;

export interface ServerConfig {
  port: number;
  host: string;
  backend: "cli" | "c_api";
  modelDir: string;
  isTurboModel: boolean;
  binPath: string;
  dllPath: string;
  gpuId?: number;
  loraDir: string;
  allowLocalRefFiles: boolean;
  allowRemoteRefUrls: boolean;
  maxQueueDepth: number;
  idleUnloadSec: number;
  defaultModelName: string;
  presets: ModelPreset[];
  publicBaseUrl: string;
  staticDir: string;
}

const ROOT_DIR = path.resolve(import.meta.dir, "..", "..");

export function resolveModelPreset(cfg: ServerConfig, requestedModel?: string): ModelPreset {
  if (requestedModel) {
    const key = requestedModel.trim().toLowerCase();
    const matched = cfg.presets.find((p) => p.id.toLowerCase() === key);
    if (matched) return matched;
  }
  return cfg.presets[0];
}

export function loadConfig(): ServerConfig {
  const port = Number(process.env.PORT ?? 8787);
  const host = process.env.HOST ?? "127.0.0.1";
  const backend = (process.env.QI_BACKEND === "cli" ? "cli" : "c_api") as "cli" | "c_api";
  const loraDir = process.env.QI_LORA_DIR ?? path.join(ROOT_DIR, "models", "loras");
  const fun4StepLora = path.join(loraDir, "Qwen-Image-2.1-Fun-Acc-4Step.safetensors");
  const has4StepLora = fs.existsSync(fun4StepLora);

  const candidates: ModelPreset[] = [];

  const base4StepDir = path.join(ROOT_DIR, "models", "qwenimage21-q4-base-4step");
  if (has4StepLora && fs.existsSync(path.join(base4StepDir, "transformer", "blocks.ncnn.bin"))) {
    candidates.push({
      id: "qwen-image-2.1-4step",
      label: "4-Step Base Q4（默认·官方极速）",
      family: "qwen-image-2.1",
      modelDir: base4StepDir,
      isTurboModel: false,
      defaultSteps: 4,
      defaultLoraPath: fun4StepLora,
      defaultLoraScale: 1.0,
    });
  }

  const turboQ4Dir = path.join(ROOT_DIR, "models", "qwenimage21-q4-turbo");
  if (fs.existsSync(path.join(turboQ4Dir, "transformer", "blocks.ncnn.bin"))) {
    candidates.push({
      id: "qwen-image-2.1-turbo",
      label: "8-Step Turbo Q4（标准 8 步）",
      family: "qwen-image-2.1",
      modelDir: turboQ4Dir,
      isTurboModel: true,
      defaultSteps: 8,
    });
  }

  const turbo4StepDir = path.join(ROOT_DIR, "models", "qwenimage21-q4-turbo-4step");
  if (has4StepLora && fs.existsSync(path.join(turbo4StepDir, "transformer", "blocks.ncnn.bin"))) {
    candidates.push({
      id: "qwen-image-2.1-turbo-4step",
      label: "4-Step Turbo Q4（混血 0.5）",
      family: "qwen-image-2.1",
      modelDir: turbo4StepDir,
      isTurboModel: false,
      defaultSteps: 4,
      defaultLoraPath: fun4StepLora,
      defaultLoraScale: 0.5,
    });
  }

  // Respect explicit QI_MODEL_DIR override if provided
  if (process.env.QI_MODEL_DIR) {
    const customDir = process.env.QI_MODEL_DIR;
    const norm = path.basename(customDir.replace(/[\\/]+$/, "")).toLowerCase();
    const isTurbo = norm.endsWith("-turbo");
    const customPreset: ModelPreset = {
      id: process.env.QI_MODEL_NAME ?? (isTurbo ? "qwen-image-2.1-turbo" : "qwen-image-2.1-custom"),
      label: `Custom (${path.basename(customDir)})`,
      family: "qwen-image-2.1",
      modelDir: customDir,
      isTurboModel: isTurbo,
      defaultSteps: isTurbo ? 8 : 4,
      defaultLoraPath: !isTurbo && has4StepLora ? fun4StepLora : undefined,
      defaultLoraScale: 1.0,
    };
    candidates.unshift(customPreset);
  }

  if (candidates.length === 0) {
    candidates.push({
      id: "qwen-image-2.1-turbo",
      label: "8-Step Turbo Q4",
      family: "qwen-image-2.1",
      modelDir: turboQ4Dir,
      isTurboModel: true,
      defaultSteps: 8,
    });
  }

  const primary = candidates[0];

  return {
    port,
    host,
    backend,
    modelDir: primary.modelDir,
    isTurboModel: primary.isTurboModel,
    binPath:
      process.env.QI_BIN_PATH ??
      path.join(
        ROOT_DIR,
        "qwenimage-ncnn-vulkan",
        "build",
        "Release",
        "qwenimage-ncnn-vulkan.exe"
      ),
    dllPath:
      process.env.QI_DLL_PATH ??
      path.join(ROOT_DIR, "qwenimage-ncnn-vulkan", "build", "Release", "qwenimage_c.dll"),
    gpuId: process.env.QI_GPU_ID !== undefined ? Number(process.env.QI_GPU_ID) : undefined,
    loraDir,
    allowLocalRefFiles: process.env.QI_ALLOW_LOCAL_REF_FILES === "1",
    allowRemoteRefUrls: process.env.QI_ALLOW_REMOTE_REF_URLS !== "0",
    maxQueueDepth: Math.max(1, Number(process.env.QI_MAX_QUEUE_DEPTH ?? 4)),
    idleUnloadSec: Math.max(0, Number(process.env.QI_IDLE_UNLOAD_SEC ?? 300)),
    defaultModelName: process.env.QI_MODEL_NAME ?? primary.id,
    presets: candidates,
    publicBaseUrl: process.env.QI_PUBLIC_BASE_URL ?? `http://${host}:${port}`,
    staticDir: process.env.QI_STATIC_DIR ?? path.join(ROOT_DIR, "outputs", "api"),
  };
}
