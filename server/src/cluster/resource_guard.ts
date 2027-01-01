export type ResourceWorkloadKind =
  | "image"
  | "encode"
  | "denoise"
  | "video"
  | "upscale"
  | "cutout"
  | "tts"
  | "face";

export interface ResourceSnapshot {
  ramTotalMb?: number;
  ramUsedMb?: number;
  processRssMb?: number;
  vramTotalMb?: number;
  vramUsedMb?: number;
  selfVramUsedMb?: number;
  gpuName?: string;
  platform?: string;
  modelsLoaded: boolean;
  activeModelId?: string;
}

export interface ResourceAdmissionRequest {
  kind: ResourceWorkloadKind;
  modelId?: string;
  modelFamily?: string;
  requiresControlNet?: boolean;
}

export interface WorkloadResourceRequirement {
  /** Minimum free VRAM (MiB) required for a cold load / model switch on a large-enough GPU. */
  minFreeVramMb: number;
  /** Minimum free physical RAM (MiB) required for a cold load / model switch. */
  minFreeRamMb: number;
  /** Minimum immediate free VRAM (MiB) headroom required even when the target model is already hot-loaded. */
  minHotFreeVramMb: number;
  /** Minimum immediate free physical RAM (MiB) required even when the target model is already hot-loaded. */
  minHotFreeRamMb: number;
}

export interface ResourceAdmissionResult {
  allowed: boolean;
  code?: "insufficient_ram" | "insufficient_vram";
  reason?: string;
  isHotModel: boolean;
  rawFreeRamMb?: number;
  effectiveFreeRamMb?: number;
  requiredRamMb?: number;
  rawFreeVramMb?: number;
  effectiveFreeVramMb?: number;
  requiredVramMb?: number;
  /** Soft ETA penalty (ms) when a worker passes hard admission but runs close to the resource edge. */
  pressurePenaltyMs: number;
}

const HARD_RAM_FLOOR_MB = 1_536;
const HARD_HOT_RAM_FLOOR_MB = 768;
const PROCESS_BASE_RSS_MB = 512;

export function isResourceGuardEnabled(): boolean {
  const raw = process.env.QI_RESOURCE_GUARD?.trim().toLowerCase();
  if (!raw) return true;
  return raw !== "0" && raw !== "false" && raw !== "off" && raw !== "no";
}

export function getWorkloadResourceRequirement(req: ResourceAdmissionRequest): WorkloadResourceRequirement {
  if (req.kind === "face") {
    return { minFreeVramMb: 0, minFreeRamMb: 1_024, minHotFreeVramMb: 0, minHotFreeRamMb: 768 };
  }
  if (req.kind === "cutout") {
    return { minFreeVramMb: 1_500, minFreeRamMb: 1_536, minHotFreeVramMb: 512, minHotFreeRamMb: 1_024 };
  }
  if (req.kind === "tts") {
    return { minFreeVramMb: 2_500, minFreeRamMb: 2_048, minHotFreeVramMb: 768, minHotFreeRamMb: 1_536 };
  }
  if (req.kind === "upscale") {
    return { minFreeVramMb: 5_500, minFreeRamMb: 3_072, minHotFreeVramMb: 1_024, minHotFreeRamMb: 1_536 };
  }
  if (req.kind === "video") {
    return { minFreeVramMb: 10_500, minFreeRamMb: 5_120, minHotFreeVramMb: 1_536, minHotFreeRamMb: 2_048 };
  }
  if (req.kind === "encode" || req.kind === "denoise") {
    return { minFreeVramMb: 4_500, minFreeRamMb: 3_072, minHotFreeVramMb: 1_024, minHotFreeRamMb: 1_536 };
  }

  // Full image generation / editing: tune thresholds by model family
  const fam = (req.modelFamily || "").trim().toLowerCase();
  const mid = (req.modelId || "").trim().toLowerCase();

  let base: WorkloadResourceRequirement;
  if (fam === "ideogram" || mid.includes("ideogram")) {
    base = { minFreeVramMb: 11_500, minFreeRamMb: 5_120, minHotFreeVramMb: 1_200, minHotFreeRamMb: 2_048 };
  } else if (fam === "h3image" || mid.includes("h3-image") || mid.includes("h3image")) {
    base = { minFreeVramMb: 9_500, minFreeRamMb: 4_096, minHotFreeVramMb: 1_200, minHotFreeRamMb: 2_048 };
  } else if (fam === "flux3" || mid.includes("flux3") || mid.includes("flux-3")) {
    base = { minFreeVramMb: 6_000, minFreeRamMb: 3_072, minHotFreeVramMb: 1_024, minHotFreeRamMb: 1_536 };
  } else if (fam === "zimage" || mid.includes("z-image") || mid.includes("zimage")) {
    base = { minFreeVramMb: 5_500, minFreeRamMb: 3_072, minHotFreeVramMb: 1_024, minHotFreeRamMb: 1_536 };
  } else {
    // qwen-image-2.1 and default image models
    base = { minFreeVramMb: 6_500, minFreeRamMb: 3_584, minHotFreeVramMb: 1_024, minHotFreeRamMb: 1_536 };
  }

  if (req.requiresControlNet) {
    return {
      minFreeVramMb: Math.max(base.minFreeVramMb, 11_000),
      minFreeRamMb: Math.max(base.minFreeRamMb, 4_608),
      minHotFreeVramMb: Math.max(base.minHotFreeVramMb, 1_536),
      minHotFreeRamMb: Math.max(base.minHotFreeRamMb, 2_048),
    };
  }
  return base;
}

function fmtGb(mb: number): string {
  return `${(mb / 1024).toFixed(1)} GB`;
}

/**
 * Evaluates whether a worker has enough free physical RAM and GPU VRAM to safely accept a task
 * without being pushed into OS pagefile thrashing or WDDM shared-memory spill.
 *
 * Design invariants:
 * - Fail-open when telemetry fields are absent (preserves compatibility with legacy workers & mocks).
 * - Accounts for self-held RAM/VRAM that will be released on cross-model switch or kept on hot reuse.
 * - Caps thresholds proportionally on smaller GPUs/hosts so an idle 8GB/12GB card is never falsely blocked.
 */
export function evaluateResourceAdmission(
  snapshot: ResourceSnapshot,
  req: ResourceAdmissionRequest
): ResourceAdmissionResult {
  const isHotModel = Boolean(
    snapshot.modelsLoaded &&
      req.modelId &&
      snapshot.activeModelId &&
      snapshot.activeModelId.toLowerCase() === req.modelId.toLowerCase() &&
      (req.kind === "image" || req.kind === "encode" || req.kind === "denoise")
  );

  if (!isResourceGuardEnabled()) {
    return { allowed: true, isHotModel, pressurePenaltyMs: 0 };
  }

  const spec = getWorkloadResourceRequirement(req);
  // Legacy pre-vm_stat macOS workers report raw os.freemem(), which excludes inactive/purgeable
  // file cache and chronically reads ~0.1-2 GB free on healthy Apple Silicon hosts.
  // Only enforce RAM admission on darwin when vm_stat unified-memory telemetry is present.
  const isLegacyDarwinFreemem =
    snapshot.platform === "darwin" &&
    (typeof snapshot.vramTotalMb !== "number" || snapshot.vramTotalMb <= 0);
  const hasRam =
    !isLegacyDarwinFreemem &&
    typeof snapshot.ramTotalMb === "number" &&
    snapshot.ramTotalMb > 0 &&
    typeof snapshot.ramUsedMb === "number" &&
    snapshot.ramUsedMb >= 0;
  const hasVram =
    typeof snapshot.vramTotalMb === "number" &&
    snapshot.vramTotalMb > 0 &&
    typeof snapshot.vramUsedMb === "number" &&
    snapshot.vramUsedMb >= 0;

  let rawFreeRamMb: number | undefined;
  let effectiveFreeRamMb: number | undefined;
  let requiredRamMb: number | undefined;

  if (hasRam) {
    const ramTotal = snapshot.ramTotalMb!;
    const ramUsed = snapshot.ramUsedMb!;
    rawFreeRamMb = Math.max(0, ramTotal - ramUsed);
    const releasableSelfRamMb =
      !isHotModel && snapshot.modelsLoaded && typeof snapshot.processRssMb === "number"
        ? Math.max(0, snapshot.processRssMb - PROCESS_BASE_RSS_MB)
        : 0;
    effectiveFreeRamMb = Math.min(ramTotal, rawFreeRamMb + releasableSelfRamMb);

    const floorMb = Math.min(HARD_RAM_FLOOR_MB, Math.round(ramTotal * 0.12));
    if (isHotModel) {
      // When the requested model is already hot-loaded in this worker (e.g. a 14 GB resident
      // qwen engine on a 24 GB host), subsequent inferences only need working headroom rather
      // than a full cold-load buffer. Use a lower hot safety floor (768 MB) when our own
      // process already holds substantial resident RSS so a hot model never locks itself out.
      const ownResidentRssMb =
        typeof snapshot.processRssMb === "number"
          ? Math.max(0, snapshot.processRssMb - PROCESS_BASE_RSS_MB)
          : 0;
      const hotFloorMb =
        ownResidentRssMb >= 4_096
          ? Math.min(HARD_HOT_RAM_FLOOR_MB, Math.round(ramTotal * 0.06))
          : floorMb;
      requiredRamMb =
        ownResidentRssMb >= 4_096
          ? Math.max(hotFloorMb, Math.min(Math.round(spec.minHotFreeRamMb * 0.6), Math.round(ramTotal * 0.12)))
          : Math.max(hotFloorMb, Math.min(spec.minHotFreeRamMb, Math.round(ramTotal * 0.25)));
      if (rawFreeRamMb < requiredRamMb) {
        return {
          allowed: false,
          code: "insufficient_ram",
          reason: `insufficient free RAM for hot ${req.modelId || req.kind} (${fmtGb(rawFreeRamMb)} free < ${fmtGb(requiredRamMb)} required)`,
          isHotModel,
          rawFreeRamMb,
          effectiveFreeRamMb,
          requiredRamMb,
          pressurePenaltyMs: 0,
        };
      }
    } else {
      requiredRamMb = Math.max(floorMb, Math.min(spec.minFreeRamMb, Math.round(ramTotal * 0.45)));
      // Evaluate against effective free RAM: on a cross-model switch the active engine is
      // unloaded first and its host RSS returns to the OS, so raw free RAM alone must not
      // misclassify our own resident engine as external pressure.
      if (effectiveFreeRamMb < requiredRamMb) {
        const isCritical = effectiveFreeRamMb < floorMb;
        return {
          allowed: false,
          code: "insufficient_ram",
          reason: isCritical
            ? `host physical RAM critically low (${fmtGb(effectiveFreeRamMb)} available < ${fmtGb(floorMb)} safety floor)`
            : `insufficient available RAM for ${req.modelId || req.kind} (${fmtGb(effectiveFreeRamMb)} available < ${fmtGb(requiredRamMb)} required)`,
          isHotModel,
          rawFreeRamMb,
          effectiveFreeRamMb,
          requiredRamMb: isCritical ? floorMb : requiredRamMb,
          pressurePenaltyMs: 0,
        };
      }
    }
  }

  let rawFreeVramMb: number | undefined;
  let effectiveFreeVramMb: number | undefined;
  let requiredVramMb: number | undefined;

  if (hasVram && spec.minFreeVramMb > 0) {
    const vramTotal = snapshot.vramTotalMb!;
    const vramUsed = snapshot.vramUsedMb!;
    rawFreeVramMb = Math.max(0, vramTotal - vramUsed);

    if (isHotModel) {
      requiredVramMb = Math.min(spec.minHotFreeVramMb, Math.round(vramTotal * 0.12));
      effectiveFreeVramMb = rawFreeVramMb;
      if (rawFreeVramMb < requiredVramMb) {
        return {
          allowed: false,
          code: "insufficient_vram",
          reason: `insufficient free VRAM headroom for hot ${req.modelId || req.kind} (${fmtGb(rawFreeVramMb)} free < ${fmtGb(requiredVramMb)} required)`,
          isHotModel,
          rawFreeRamMb,
          effectiveFreeRamMb,
          requiredRamMb,
          rawFreeVramMb,
          effectiveFreeVramMb,
          requiredVramMb,
          pressurePenaltyMs: 0,
        };
      }
    } else {
      // When no model is loaded, all used VRAM belongs to external processes / DWM.
      // When another model is currently loaded, only enforce hard VRAM admission if the worker
      // reports a positive selfVramUsedMb (a loaded diffusion model cannot occupy 0 MB; legacy
      // workers or unmeasured deltas would otherwise misclassify our own resident weights as
      // external VRAM pressure).
      const knowsReleasableVram =
        !snapshot.modelsLoaded ||
        (typeof snapshot.selfVramUsedMb === "number" && snapshot.selfVramUsedMb > 0);
      if (knowsReleasableVram) {
        const releasableSelfVramMb =
          snapshot.modelsLoaded && typeof snapshot.selfVramUsedMb === "number"
            ? Math.max(0, snapshot.selfVramUsedMb)
            : 0;
        effectiveFreeVramMb = Math.min(vramTotal, rawFreeVramMb + releasableSelfVramMb);
        requiredVramMb = Math.min(spec.minFreeVramMb, Math.round(vramTotal * 0.72));
        if (effectiveFreeVramMb < requiredVramMb) {
          return {
            allowed: false,
            code: "insufficient_vram",
            reason: `insufficient free VRAM for ${req.modelId || req.kind} (${fmtGb(effectiveFreeVramMb)} available < ${fmtGb(requiredVramMb)} required)`,
            isHotModel,
            rawFreeRamMb,
            effectiveFreeRamMb,
            requiredRamMb,
            rawFreeVramMb,
            effectiveFreeVramMb,
            requiredVramMb,
            pressurePenaltyMs: 0,
          };
        }
      }
    }
  }

  // Soft ETA steering penalty when passing admission with tight headroom (<2 GB above threshold)
  let pressurePenaltyMs = 0;
  if (
    effectiveFreeVramMb !== undefined &&
    requiredVramMb !== undefined &&
    effectiveFreeVramMb < requiredVramMb + 2_048
  ) {
    pressurePenaltyMs += 25_000;
  }
  if (
    effectiveFreeRamMb !== undefined &&
    requiredRamMb !== undefined &&
    effectiveFreeRamMb < requiredRamMb + 2_048
  ) {
    pressurePenaltyMs += 20_000;
  }

  return {
    allowed: true,
    isHotModel,
    rawFreeRamMb,
    effectiveFreeRamMb,
    requiredRamMb,
    rawFreeVramMb,
    effectiveFreeVramMb,
    requiredVramMb,
    pressurePenaltyMs,
  };
}

export interface SelfVramAccounting {
  selfVramUsedMb: number;
  externalVramBaseMb?: number;
}

/**
 * Derives the worker's own VRAM footprint from global GPU memory usage minus the external
 * baseline captured while NO worker GPU engine is loaded (desktop/DWM/other processes).
 *
 * Safeguards:
 * - Only refreshes `externalVramBaseMb` when `modelsLoaded === false` AND `allowBaselineRefresh`
 *   (caller guarantees no image/cutout/video/tts engine or active GPU job is holding VRAM).
 * - When `maxSelfVramMb` is provided (e.g. the anchored post-load footprint of the resident
 *   model + modest headroom), caps derived `selfVramUsedMb` so a newly launched external GPU
 *   process (game / Blender / training job) is NOT misattributed as releasable worker VRAM.
 */
export function reconcileSelfVramAccounting(args: {
  modelsLoaded: boolean;
  vramUsedMb?: number;
  externalVramBaseMb?: number;
  previousSelfVramMb: number;
  allowBaselineRefresh: boolean;
  maxSelfVramMb?: number;
}): SelfVramAccounting {
  if (!args.modelsLoaded) {
    return {
      selfVramUsedMb: 0,
      externalVramBaseMb:
        args.allowBaselineRefresh && typeof args.vramUsedMb === "number"
          ? args.vramUsedMb
          : args.externalVramBaseMb,
    };
  }
  let selfVramUsedMb = args.previousSelfVramMb;
  if (typeof args.vramUsedMb === "number") {
    if (typeof args.externalVramBaseMb === "number") {
      selfVramUsedMb = Math.max(0, args.vramUsedMb - args.externalVramBaseMb);
    } else if (selfVramUsedMb > args.vramUsedMb) {
      selfVramUsedMb = args.vramUsedMb;
    }
    if (typeof args.maxSelfVramMb === "number" && args.maxSelfVramMb > 0) {
      selfVramUsedMb = Math.min(selfVramUsedMb, args.maxSelfVramMb);
    }
    if (selfVramUsedMb > args.vramUsedMb) {
      selfVramUsedMb = args.vramUsedMb;
    }
  }
  return { selfVramUsedMb, externalVramBaseMb: args.externalVramBaseMb };
}

/**
 * Custom error thrown inside WorkerHub when a worker cleanly rejects a dispatched job
 * because local free RAM/VRAM dropped below safe thresholds right before execution.
 */
export class WorkerResourceRejectedError extends Error {
  readonly workerId: string;
  readonly retryable = true;

  constructor(workerId: string, message: string) {
    super(message);
    this.name = "WorkerResourceRejectedError";
    this.workerId = workerId;
  }
}
