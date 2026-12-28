import type { EncodeConditionResult, EngineStatus, GenerateOptions, GenerateResult } from "../types";

/**
 * Pluggable native inference driver contract (Google-style modular interface).
 *
 * Implement this interface to onboard any new ncnn-vulkan model family
 * (e.g. `qwenimage-ncnn-vulkan`, `h3image-ncnn-vulkan`, `flux3-ncnn-vulkan`, `ideogram-ncnn-vulkan`, `zimage-ncnn-vulkan`)
 * without touching HTTP routes, SQLite history, DeepSeek optimizer, or Studio UI.
 */
export interface EngineCapabilities {
  /** Driver family identifier, e.g. "qwen-image-2.1", "h3image", "flux3", "ideogram", "zimage" */
  family: string;
  /** Maximum reference images supported for editing (0 = T2I only) */
  maxRefImages: number;
  /** Whether negative_prompt + CFG is supported */
  supportsNegativePrompt: boolean;
  /** Reference image tag format used in prompts (e.g. "<image{n}>", "<Picture {n}>") */
  refTagFormat?: string;
}

export interface EngineDriver {
  readonly capabilities: EngineCapabilities;
  status(): EngineStatus;
  unload(): void;
  cancelCurrent?(): void;
  generate(options: GenerateOptions): Promise<GenerateResult>;
  encodeCondition?(options: GenerateOptions): Promise<EncodeConditionResult>;
  hasCondition?(conditionKey: string, isEdit: boolean): boolean;
}

export interface EngineDescriptor {
  id: string;
  label: string;
  family: "qwen-image-2.1" | "h3image" | "flux3" | "ideogram" | "zimage" | string;
  modelDir: string;
  isTurboModel: boolean;
  defaultSteps: number;
  defaultLoraPath?: string;
  defaultLoraScale?: number;
  addonPath?: string;
}

export type EngineDriverFactory = (descriptor: EngineDescriptor) => EngineDriver;
