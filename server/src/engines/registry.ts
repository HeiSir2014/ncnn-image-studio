import { trimProcessMemory } from "../native";
import type { EngineDescriptor, EngineDriver, EngineDriverFactory } from "./driver";

function createUninstalledDriver(descriptor: EngineDescriptor, reason?: string): EngineDriver {
  const errMsg =
    reason || "尚未下载本地模型权重，请先在客户端左侧「📦 模型」中一键下载后再开始创作。";
  return {
    capabilities: {
      family: descriptor.family,
      maxRefImages: 0,
      supportsNegativePrompt: false,
    },
    status() {
      return {
        backend: "none",
        modelDir: descriptor.modelDir,
        queuedJobs: 0,
        ready: false,
        modelsLoaded: false,
        idleUnloadSec: 0,
      };
    },
    unload() {
      // No-op when no native model is loaded
    },
    async generate() {
      throw new Error(errMsg);
    },
  };
}

/**
 * Single-GPU resident EngineRegistry.
 *
 * Manages multiple pluggable ncnn-vulkan model families & presets while ensuring
 * at most ONE heavy model stays resident in VRAM at a time: switching presets or
 * engine families cleanly unloads the previous driver before mounting the next.
 */
export class EngineRegistry {
  private factories = new Map<string, EngineDriverFactory>();
  private descriptors: EngineDescriptor[];
  private activeDescriptor: EngineDescriptor;
  private activeDriver: EngineDriver;
  private modelsInstalled: boolean;

  constructor(
    descriptors: EngineDescriptor[],
    factories: Record<string, EngineDriverFactory>,
    modelsInstalled = true
  ) {
    if (descriptors.length === 0) {
      throw new Error("EngineRegistry requires at least one EngineDescriptor");
    }
    for (const [family, factory] of Object.entries(factories)) {
      this.factories.set(family, factory);
    }
    this.descriptors = descriptors;
    this.activeDescriptor = descriptors[0];
    this.modelsInstalled = modelsInstalled;
    this.activeDriver = this.instantiate(this.activeDescriptor);
  }

  registerDriver(family: string, factory: EngineDriverFactory): void {
    this.factories.set(family, factory);
  }

  listPresets(): EngineDescriptor[] {
    return this.descriptors;
  }

  getActiveDescriptor(): EngineDescriptor {
    return this.activeDescriptor;
  }

  getActiveDriver(): EngineDriver {
    return this.activeDriver;
  }

  resolveDescriptor(requestedModel?: string): EngineDescriptor {
    if (requestedModel) {
      const key = requestedModel.trim().toLowerCase();
      const found = this.descriptors.find((d) => d.id.toLowerCase() === key);
      if (found) return found;
    }
    return this.descriptors[0];
  }

  acquire(descriptor: EngineDescriptor): EngineDriver {
    if (
      descriptor.modelDir !== this.activeDescriptor.modelDir ||
      descriptor.family !== this.activeDescriptor.family
    ) {
      console.log(
        `[engine-registry] Switching active engine: ${this.activeDescriptor.id} (${this.activeDescriptor.family}) -> ${descriptor.id} (${descriptor.family})`
      );
      this.activeDriver.unload();
      // Detach old driver and force full GC BEFORE instantiating the new engine family
      // so native Drop -> qi_engine_destroy() -> VulkanDevice slab release completes first.
      this.activeDescriptor = descriptor;
      this.activeDriver = createUninstalledDriver(descriptor, "正在切换推理引擎...");
      Bun.gc(true);
      trimProcessMemory();
      this.activeDriver = this.instantiate(descriptor);
    }
    return this.activeDriver;
  }

  unloadActive(): void {
    this.activeDriver.unload();
    Bun.gc(false);
    trimProcessMemory();
  }

  reloadPresets(descriptors: EngineDescriptor[], modelsInstalled = true): void {
    if (descriptors.length === 0) {
      throw new Error("EngineRegistry.reloadPresets requires at least one EngineDescriptor");
    }
    this.activeDriver.unload();
    this.descriptors = descriptors;
    this.activeDescriptor = descriptors[0];
    this.modelsInstalled = modelsInstalled;
    this.activeDriver = this.instantiate(this.activeDescriptor);
  }

  private instantiate(descriptor: EngineDescriptor): EngineDriver {
    if (!this.modelsInstalled) {
      return createUninstalledDriver(descriptor);
    }
    const factory = this.factories.get(descriptor.family);
    if (!factory) {
      throw new Error(
        `No EngineDriverFactory registered for family '${descriptor.family}'. Register it via EngineRegistry.registerDriver().`
      );
    }
    try {
      return factory(descriptor);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      console.warn(`[engine-registry] Failed to initialize ${descriptor.id} (${descriptor.modelDir}): ${msg}`);
      return createUninstalledDriver(descriptor, `模型加载失败 (${descriptor.id}): ${msg}`);
    }
  }
}
