/**
 * Single-GPU Cooperative Task Scheduler & VRAM Handoff Arbiter.
 *
 * Guarantees that at most ONE GPU-bound workload (image generation/edit,
 * condition encoding, BiRefNet cutout, or H3-Video generation) executes on
 * a GPU at any instant, preventing Vulkan OOM / WDDM silent spill to system RAM.
 *
 * Scheduling policy:
 *  - Strict concurrency = 1 (FIFO within same priority).
 *  - Short interactive workloads (`cutout`, `encode`) use priority = 10 so a
 *    0.3s cutout or 1.5s encode doesn't wait behind newly queued 2-minute video
 *    renders, with a 60s anti-starvation guard so old normal tasks are never starved.
 *  - Automatic VRAM Handoff: when switching between mutually heavy workload
 *    families (e.g. `image` <-> `video`, `cutout` <-> `video`), calls the
 *    registered handoff hook BEFORE starting the next workload while keeping
 *    consecutive same-family runs 100% hot-resident.
 *  - Queued tasks can be cancelled instantaneously (via `cancel(id)` or `AbortSignal`).
 */

export type GpuWorkloadKind = "image" | "encode" | "cutout" | "upscale" | "video" | "tts";

export interface GpuTaskOptions {
  id: string;
  kind: GpuWorkloadKind;
  /** Higher runs earlier among queued tasks (default: cutout/encode = 10, image/video = 0). */
  priority?: number;
  signal?: AbortSignal;
  /** Invoked if the task is evicted while still queued (before `run()` starts). */
  onCancelQueued?: () => void;
}

export interface GpuSchedulerHooks {
  /**
   * Called strictly sequentially right before a task of `nextKind` starts when
   * `prevKind !== nextKind` (or on first run). Use this to unload heavy resident
   * engines from the previous workload family so the GPU has full VRAM headroom.
   */
  onBeforeWorkloadSwitch?: (prevKind: GpuWorkloadKind | null, nextKind: GpuWorkloadKind) => void | Promise<void>;
  onLog?: (level: "info" | "warn" | "error", msg: string, meta?: Record<string, unknown>) => void;
}

interface QueuedGpuTask<T = unknown> {
  id: string;
  kind: GpuWorkloadKind;
  priority: number;
  enqueuedAt: number;
  run: () => Promise<T>;
  resolve: (value: T) => void;
  reject: (err: Error) => void;
  signal?: AbortSignal;
  onAbort?: () => void;
  onCancelQueued?: () => void;
}

const ANTI_STARVATION_MS = 60_000;

export class GpuScheduler {
  private readonly queue: QueuedGpuTask<any>[] = [];
  private readonly hooks: GpuSchedulerHooks;
  private running = false;
  private activeTask: { id: string; kind: GpuWorkloadKind; startedAt: number } | null = null;
  private lastWorkloadKind: GpuWorkloadKind | null = null;

  constructor(hooks: GpuSchedulerHooks = {}) {
    this.hooks = hooks;
  }

  get activeJobId(): string | null {
    return this.activeTask?.id ?? null;
  }

  get activeKind(): GpuWorkloadKind | null {
    return this.activeTask?.kind ?? null;
  }

  /** Total active + queued GPU tasks across all workload kinds. */
  get depth(): number {
    return this.queue.length + (this.activeTask ? 1 : 0);
  }

  /** Number of tasks waiting in queue (excluding the currently executing task). */
  get queuedCount(): number {
    return this.queue.length;
  }

  status(): {
    activeJobId: string | null;
    activeKind: GpuWorkloadKind | null;
    queuedCount: number;
    totalDepth: number;
    lastWorkloadKind: GpuWorkloadKind | null;
  } {
    return {
      activeJobId: this.activeTask?.id ?? null,
      activeKind: this.activeTask?.kind ?? null,
      queuedCount: this.queue.length,
      totalDepth: this.depth,
      lastWorkloadKind: this.lastWorkloadKind,
    };
  }

  /** Reset tracked resident workload (e.g. after explicit `worker.unload`). */
  markUnloaded(): void {
    this.lastWorkloadKind = null;
  }

  schedule<T>(opts: GpuTaskOptions, run: () => Promise<T>): Promise<T> {
    if (opts.signal?.aborted) {
      opts.onCancelQueued?.();
      return Promise.reject(new Error("cancelled"));
    }

    const defaultPriority = opts.kind === "cutout" || opts.kind === "encode" || opts.kind === "tts" ? 10 : 0;
    const priority = opts.priority ?? defaultPriority;

    return new Promise<T>((resolve, reject) => {
      const task: QueuedGpuTask<T> = {
        id: opts.id,
        kind: opts.kind,
        priority,
        enqueuedAt: Date.now(),
        run,
        resolve,
        reject,
        signal: opts.signal,
        onCancelQueued: opts.onCancelQueued,
      };

      if (opts.signal) {
        const onAbort = () => {
          this.cancelQueued(opts.id);
        };
        task.onAbort = onAbort;
        opts.signal.addEventListener("abort", onAbort, { once: true });
      }

      this.queue.push(task);
      if (this.running) {
        this.hooks.onLog?.("info", "GPU busy: queued task behind active workload", {
          jobId: opts.id,
          kind: opts.kind,
          activeJobId: this.activeTask?.id,
          activeKind: this.activeTask?.kind,
          queuedAhead: this.queue.length,
        });
      }
      void this.drain();
    });
  }

  /**
   * Immediately evict a task if it is still waiting in the queue.
   * Returns true if evicted from queue, false if not queued (e.g. already running or unknown).
   */
  cancelQueued(id: string): boolean {
    const idx = this.queue.findIndex((t) => t.id === id);
    if (idx < 0) return false;
    const [evicted] = this.queue.splice(idx, 1);
    if (evicted.signal && evicted.onAbort) {
      evicted.signal.removeEventListener("abort", evicted.onAbort);
    }
    try {
      evicted.onCancelQueued?.();
    } catch {
      // isolate callback error
    }
    evicted.reject(new Error("cancelled"));
    return true;
  }

  /** Evict all currently queued tasks (e.g. when gateway session resets). */
  clearQueued(reason = "cancelled", silent = false): number {
    let count = 0;
    while (this.queue.length > 0) {
      const evicted = this.queue.shift()!;
      if (evicted.signal && evicted.onAbort) {
        evicted.signal.removeEventListener("abort", evicted.onAbort);
      }
      if (!silent) {
        try {
          evicted.onCancelQueued?.();
        } catch {
          // isolate
        }
      }
      evicted.reject(new Error(reason));
      count++;
    }
    return count;
  }

  private pickNextIndex(): number {
    if (this.queue.length <= 1) return 0;
    const now = Date.now();
    // Anti-starvation: if the oldest queued task has waited >= 60s, honor strict FIFO
    if (now - this.queue[0].enqueuedAt >= ANTI_STARVATION_MS) {
      return 0;
    }
    let bestIdx = 0;
    for (let i = 1; i < this.queue.length; i++) {
      if (this.queue[i].priority > this.queue[bestIdx].priority) {
        bestIdx = i;
      }
    }
    return bestIdx;
  }

  private async drain(): Promise<void> {
    if (this.running) return;
    this.running = true;
    try {
      while (this.queue.length > 0) {
        const idx = this.pickNextIndex();
        const task = this.queue.splice(idx, 1)[0];
        if (task.signal && task.onAbort) {
          task.signal.removeEventListener("abort", task.onAbort);
        }
        if (task.signal?.aborted) {
          try {
            task.onCancelQueued?.();
          } catch {
            // ignore
          }
          task.reject(new Error("cancelled"));
          continue;
        }

        this.activeTask = { id: task.id, kind: task.kind, startedAt: Date.now() };
        try {
          if (this.lastWorkloadKind !== task.kind && this.hooks.onBeforeWorkloadSwitch) {
            await this.hooks.onBeforeWorkloadSwitch(this.lastWorkloadKind, task.kind);
          }
          this.lastWorkloadKind = task.kind;
          const result = await task.run();
          task.resolve(result);
        } catch (err) {
          task.reject(err instanceof Error ? err : new Error(String(err)));
        } finally {
          this.activeTask = null;
        }
      }
    } finally {
      this.running = false;
    }
  }
}
