import { create } from "zustand";
import type { TrialQuotaSnapshot } from "../api/types";

export type ImageResolutionTier = "512" | "1K" | "2K";
export type VideoResolutionTier = "360P" | "480P" | "720P" | "1080P";

/** Matches server/src/utils.ts IMAGE_RESOLUTION_PRESETS exactly (all multiples of 32). */
export const IMAGE_RESOLUTION_TABLE: Record<string, Record<ImageResolutionTier, [number, number]>> = {
  "1:1": { "512": [512, 512], "1K": [1024, 1024], "2K": [1536, 1536] },
  "3:4": { "512": [480, 640], "1K": [864, 1152], "2K": [1248, 1664] },
  "4:3": { "512": [640, 480], "1K": [1152, 864], "2K": [1664, 1248] },
  "2:3": { "512": [480, 704], "1K": [832, 1248], "2K": [1152, 1728] },
  "3:2": { "512": [704, 480], "1K": [1248, 832], "2K": [1728, 1152] },
  "9:16": { "512": [448, 768], "1K": [736, 1280], "2K": [1088, 1920] },
  "16:9": { "512": [768, 448], "1K": [1280, 736], "2K": [1920, 1088] },
  "21:9": { "512": [896, 384], "1K": [1344, 576], "2K": [2048, 896] },
};

export const VALID_ASPECT_RATIOS = ["16:9", "4:3", "1:1", "3:4", "9:16", "21:9", "3:2", "2:3"] as const;

const ASPECT_RATIO_NUMERIC: Array<{ ratio: (typeof VALID_ASPECT_RATIOS)[number]; val: number }> = [
  { ratio: "1:1", val: 1 },
  { ratio: "3:4", val: 3 / 4 },
  { ratio: "4:3", val: 4 / 3 },
  { ratio: "2:3", val: 2 / 3 },
  { ratio: "3:2", val: 3 / 2 },
  { ratio: "9:16", val: 9 / 16 },
  { ratio: "16:9", val: 16 / 9 },
  { ratio: "21:9", val: 21 / 9 },
];

const VIDEO_RES_PIXELS: Record<"360P" | "480P" | "720P", number> = {
  "360P": 640 * 384,
  "480P": 896 * 512,
  "720P": 1280 * 736,
};

interface TrialPolicyStoreState {
  policy: TrialQuotaSnapshot | null;
  setPolicy: (policy: TrialQuotaSnapshot | null) => void;
}

export const useTrialPolicyStore = create<TrialPolicyStoreState>()((set) => ({
  policy: null,
  setPolicy: (policy) => set({ policy }),
}));

export function inferAspectRatioFromSize(width: number, height: number): (typeof VALID_ASPECT_RATIOS)[number] {
  if (!Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) return "3:4";
  const target = width / height;
  let best = ASPECT_RATIO_NUMERIC[0];
  let bestDiff = Math.abs(target - best.val);
  for (let i = 1; i < ASPECT_RATIO_NUMERIC.length; i++) {
    const diff = Math.abs(target - ASPECT_RATIO_NUMERIC[i].val);
    if (diff < bestDiff) {
      bestDiff = diff;
      best = ASPECT_RATIO_NUMERIC[i];
    }
  }
  return best.ratio;
}

/**
 * Scales (width, height) proportionally down to fit within maxPixels while aligning
 * both dimensions to multiples of `align` (32 for image DiT/Edit, 16 for H3 video).
 */
export function clampDimensionsToPixelBudget(
  width: number,
  height: number,
  maxPixels: number,
  align = 32,
  minDim = 256
): [number, number] {
  const safeW = Math.max(minDim, Math.round((Number.isFinite(width) && width > 0 ? width : 1024) / align) * align);
  const safeH = Math.max(minDim, Math.round((Number.isFinite(height) && height > 0 ? height : 1024) / align) * align);
  if (safeW * safeH <= maxPixels) {
    return [safeW, safeH];
  }
  const scale = Math.sqrt(maxPixels / (safeW * safeH));
  let w = Math.max(minDim, Math.floor((safeW * scale) / align) * align);
  let h = Math.max(minDim, Math.floor((safeH * scale) / align) * align);
  while (w * h > maxPixels && (w > minDim || h > minDim)) {
    if (w >= h && w > minDim) w -= align;
    else if (h > minDim) h -= align;
    else break;
  }
  return [w, h];
}

export function isImageTierAllowed(
  tier: ImageResolutionTier,
  aspectRatio: string,
  policy: TrialQuotaSnapshot | null
): boolean {
  if (!policy) return true;
  const [w, h] = IMAGE_RESOLUTION_TABLE[aspectRatio]?.[tier] ?? IMAGE_RESOLUTION_TABLE["1:1"][tier];
  return w * h <= policy.maxImagePixels;
}

export function getMaxAllowedImageTier(
  aspectRatio: string,
  policy: TrialQuotaSnapshot | null
): ImageResolutionTier {
  if (!policy) return "2K";
  if (isImageTierAllowed("2K", aspectRatio, policy)) return "2K";
  if (isImageTierAllowed("1K", aspectRatio, policy)) return "1K";
  return "512";
}

export function isModelAllowedForTrial(modelId: string, policy: TrialQuotaSnapshot | null): boolean {
  if (!policy || policy.allowedModels.length === 0) return true;
  const needle = modelId.trim().toLowerCase();
  return policy.allowedModels.some((m) => m.trim().toLowerCase() === needle);
}

export function getTrialMaxVideoPixels(policy: TrialQuotaSnapshot | null): number {
  if (!policy) return 1920 * 1088;
  return VIDEO_RES_PIXELS[policy.maxVideoRes] ?? VIDEO_RES_PIXELS["480P"];
}

export function isVideoResolutionAllowed(
  res: VideoResolutionTier,
  policy: TrialQuotaSnapshot | null
): boolean {
  if (!policy) return true;
  // Server disables RelayVSR 2x in public trial, so 720P and 1080P are never allowed for trial users.
  if (res === "720P" || res === "1080P") return false;
  if (policy.maxVideoRes === "360P") return res === "360P";
  return res === "360P" || res === "480P";
}

export function getTrialDefaultVideoRes(policy: TrialQuotaSnapshot | null): VideoResolutionTier {
  if (!policy) return "720P";
  return policy.maxVideoRes === "360P" ? "360P" : "480P";
}

export function estimateVideoFrames(durationSec: number): number {
  return Math.max(17, Math.round(durationSec * 24));
}

export function isVideoDurationAllowed(durationSec: number, policy: TrialQuotaSnapshot | null): boolean {
  if (!policy) return true;
  return estimateVideoFrames(durationSec) <= policy.maxVideoFrames;
}

export function getMaxAllowedVideoDuration(
  candidates: ReadonlyArray<{ sec: number }>,
  policy: TrialQuotaSnapshot | null
): number {
  if (!policy) return 5.2;
  let best = candidates[0]?.sec ?? 2.3;
  for (const c of candidates) {
    if (isVideoDurationAllowed(c.sec, policy)) {
      best = c.sec;
    }
  }
  return best;
}

export interface WorkbenchTrialClampInput {
  aspectRatio: string;
  resolution: ImageResolutionTier;
  useCustomSize: boolean;
  customWidth: number;
  customHeight: number;
  batch: number;
  srScale: 0 | 1 | 2 | 4;
  steps: number | null;
  refImagesCount: number;
}

export interface WorkbenchTrialClampResult {
  patch: Partial<{
    resolution: ImageResolutionTier;
    customWidth: number;
    customHeight: number;
    batch: number;
    srScale: 0 | 1 | 2 | 4;
    steps: number | null;
  }>;
  trimRefsTo?: number;
  reasons: string[];
}

export function computeWorkbenchTrialClamp(
  state: WorkbenchTrialClampInput,
  policy: TrialQuotaSnapshot | null,
  presetDefaultSteps?: number
): WorkbenchTrialClampResult | null {
  if (!policy) return null;
  const patch: WorkbenchTrialClampResult["patch"] = {};
  const reasons: string[] = [];
  let trimRefsTo: number | undefined;

  if (state.useCustomSize) {
    if (state.customWidth * state.customHeight > policy.maxImagePixels) {
      const [cw, ch] = clampDimensionsToPixelBudget(state.customWidth, state.customHeight, policy.maxImagePixels, 32);
      patch.customWidth = cw;
      patch.customHeight = ch;
      reasons.push(`分辨率自动适配为 ${cw}×${ch}（试用上限 1K）`);
    }
  } else if (!isImageTierAllowed(state.resolution, state.aspectRatio, policy)) {
    const fallbackTier = getMaxAllowedImageTier(state.aspectRatio, policy);
    patch.resolution = fallbackTier;
    reasons.push(`分辨率已自动切换为 ${fallbackTier}（试用上限）`);
  }

  if (state.batch > 1) {
    patch.batch = 1;
    reasons.push("单次张数已设为 1 张");
  }

  if (state.srScale > 2) {
    patch.srScale = 2;
    reasons.push("超分倍率已调整为 ×2");
  }

  if (presetDefaultSteps && state.steps !== null && state.steps > presetDefaultSteps) {
    patch.steps = null;
    reasons.push(`步数已恢复默认 ${presetDefaultSteps} 步`);
  }

  if (state.refImagesCount > policy.maxRefImages) {
    trimRefsTo = policy.maxRefImages;
    reasons.push(`参考图已保留前 ${policy.maxRefImages} 张`);
  }

  if (reasons.length === 0) return null;
  return { patch, trimRefsTo, reasons };
}

export interface VideoTrialClampInput {
  resolution: VideoResolutionTier;
  useCustomSize: boolean;
  customWidth: number;
  customHeight: number;
  durationSec: number;
}

export function computeVideoTrialClamp(
  state: VideoTrialClampInput,
  policy: TrialQuotaSnapshot | null,
  durationCandidates: ReadonlyArray<{ sec: number }>
): { patch: Partial<VideoTrialClampInput>; reasons: string[] } | null {
  if (!policy) return null;
  const patch: Partial<VideoTrialClampInput> = {};
  const reasons: string[] = [];

  if (!isVideoResolutionAllowed(state.resolution, policy)) {
    const fallback = getTrialDefaultVideoRes(policy);
    patch.resolution = fallback;
    reasons.push(`视频清晰度已适配为 ${fallback}`);
  }

  if (state.useCustomSize) {
    const maxPx = getTrialMaxVideoPixels(policy);
    if (state.customWidth * state.customHeight > maxPx) {
      const [cw, ch] = clampDimensionsToPixelBudget(state.customWidth, state.customHeight, maxPx, 16);
      patch.customWidth = cw;
      patch.customHeight = ch;
      reasons.push(`自定义视频尺寸已适配为 ${cw}×${ch}`);
    }
  }

  if (!isVideoDurationAllowed(state.durationSec, policy)) {
    const maxDur = getMaxAllowedVideoDuration(durationCandidates, policy);
    patch.durationSec = maxDur;
    reasons.push(`视频时长已适配为 ${maxDur}s（≤ ${policy.maxVideoFrames} 帧）`);
  }

  if (reasons.length === 0) return null;
  return { patch, reasons };
}
