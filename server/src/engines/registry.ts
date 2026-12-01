import type { EngineDescriptor, EngineDriver, EngineDriverFactory } from "./driver";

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

  constructor(descriptors: EngineDescriptor[], factories: Record<string, EngineDriverFactory>) {
    if (descriptors.length === 0) {
      throw new Error("EngineRegistry requires at least one EngineDescriptor");
    }
    for (const [family, factory] of Object.entries(factories)) {
      this.factories.set(family, factory);
    }
    this.descriptors = descriptors;
    this.activeDescriptor = descriptors[0];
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
      this.activeDescriptor = descriptor;
      this.activeDriver = this.instantiate(descriptor);
    }
    return this.activeDriver;
  }

  unloadActive(): void {
    this.activeDriver.unload();
  }

  private instantiate(descriptor: EngineDescriptor): EngineDriver {
    const factory = this.factories.get(descriptor.family);
    if (!factory) {
      throw new Error(
        `No EngineDriverFactory registered for family '${descriptor.family}'. Register it via EngineRegistry.registerDriver().`
      );
    }
    return factory(descriptor);
  }
}
