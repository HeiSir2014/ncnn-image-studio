import { createNativeEngine } from "../native";
import type { EngineConfig } from "../types";
import type { EngineCapabilities, EngineDescriptor, EngineDriver, EngineDriverFactory } from "./driver";

const QWEN_CAPABILITIES: EngineCapabilities = {
  family: "qwen-image-2.1",
  maxRefImages: 10,
  supportsNegativePrompt: true,
  refTagFormat: "<image{n}>",
};

/**
 * Driver factory for `qwenimage-ncnn-vulkan` (`qwenimage_native.node` -> `qwenimage_c.dll`).
 */
export function createQwenDriverFactory(baseConfig: Omit<EngineConfig, "modelDir">): EngineDriverFactory {
  return (descriptor: EngineDescriptor): EngineDriver => {
    const native = createNativeEngine({
      ...baseConfig,
      modelDir: descriptor.modelDir,
    });
    return {
      capabilities: QWEN_CAPABILITIES,
      status: () => native.status(),
      unload: () => native.unload(),
      cancelCurrent: () => native.cancelCurrent?.(),
      generate: (opts) => native.generate(opts),
      encodeCondition: native.encodeCondition ? (opts) => native.encodeCondition!(opts) : undefined,
      hasCondition: native.hasCondition ? (key, isEdit) => native.hasCondition!(key, isEdit) : undefined,
    };
  };
}
