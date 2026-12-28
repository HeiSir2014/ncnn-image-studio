import type { ProjectRecord, StoryboardShot } from "../api/types";

export interface VideoGenerationSignatureInput {
  model: string;
  mode: "t2va" | "fl2va" | "ref2va";
  prompt: string;
  resolution: "360P" | "480P" | "720P" | "1080P";
  aspectRatio: string;
  useCustomSize: boolean;
  customWidth: number;
  customHeight: number;
  durationSec: number;
  seed: string;
  firstFrameUrl: string | null;
  lastFrameUrl: string | null;
  refImages: string[];
  refAudioUrl: string | null;
}

export function computeVideoRequestSignature(input: VideoGenerationSignatureInput): string {
  return JSON.stringify({
    model: input.model,
    mode: input.mode,
    prompt: input.prompt.trim(),
    resolution: input.useCustomSize ? `${input.customWidth}x${input.customHeight}` : input.resolution,
    aspectRatio: input.useCustomSize ? "custom" : input.aspectRatio,
    durationSec: Number(input.durationSec) || 5.2,
    seed: input.seed.trim(),
    firstFrameUrl: input.mode === "fl2va" ? input.firstFrameUrl || "" : "",
    lastFrameUrl: input.mode === "fl2va" ? input.lastFrameUrl || "" : "",
    refImages: input.mode === "ref2va" ? input.refImages : [],
    refAudioUrl: input.mode === "ref2va" ? input.refAudioUrl || "" : "",
  });
}

export function computeShotKeyframeSignature(
  project: Pick<ProjectRecord, "defaultModel" | "aspectRatio">,
  shot: StoryboardShot,
  defaultImageResolution: "512" | "1K" | "2K" = "1K"
): string {
  return JSON.stringify({
    model: shot.imageModel || project.defaultModel || "qwen-image-2.1-turbo",
    prompt: shot.prompt.trim(),
    aspectRatio: shot.aspectRatio || project.aspectRatio || "16:9",
    resolution: shot.imageResolution || defaultImageResolution,
    seed: (shot.seed || "").trim(),
    assetIds: [...shot.assetIds].sort(),
  });
}

export function computeShotVideoSignature(
  project: Pick<ProjectRecord, "aspectRatio">,
  shot: StoryboardShot,
  defaults?: { videoModel?: string; videoResolution?: "360P" | "480P" | "720P" | "1080P" }
): string {
  return JSON.stringify({
    model: shot.videoModel || defaults?.videoModel || "minimax-h3-video",
    mode: shot.firstFrameUrl ? "fl2va" : "t2va",
    prompt: shot.prompt.trim(),
    aspectRatio: shot.aspectRatio || project.aspectRatio || "16:9",
    resolution: shot.videoResolution || defaults?.videoResolution || "720P",
    durationSec: Number(shot.durationSec) || 5.2,
    firstFrameUrl: shot.firstFrameUrl || "",
    seed: (shot.seed || "").trim(),
  });
}

export function computeShotAudioSignature(shot: StoryboardShot): string {
  return JSON.stringify({
    dialogue: (shot.dialogue || "").trim(),
    voiceId: shot.voiceId || "",
    assetIds: [...shot.assetIds].sort(),
  });
}

/**
 * Computes approximate H3 output pixel dimensions for previewing resolution + aspect ratio.
 */
export function estimateVideoOutputDimensions(
  resolution: "360P" | "480P" | "720P" | "1080P",
  aspectRatio: string
): { width: number; height: number } {
  const shortEdge =
    resolution === "360P" ? 360 : resolution === "480P" ? 480 : resolution === "720P" ? 720 : 1080;
  const parts = aspectRatio.split(":").map(Number);
  const aw = parts[0] && parts[0] > 0 ? parts[0] : 16;
  const ah = parts[1] && parts[1] > 0 ? parts[1] : 9;
  const round16 = (n: number) => Math.max(256, Math.round(n / 16) * 16);
  if (aw >= ah) {
    const height = round16(shortEdge);
    const width = round16((shortEdge * aw) / ah);
    return { width, height };
  }
  const width = round16(shortEdge);
  const height = round16((shortEdge * ah) / aw);
  return { width, height };
}

/**
 * Infers closest standard video resolution + aspect ratio when loading an existing HistoryRecord.
 */
export function inferVideoSpecFromDimensions(
  width: number,
  height: number
): {
  resolution: "360P" | "480P" | "720P" | "1080P";
  aspectRatio: string;
} {
  if (!Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) {
    return { resolution: "720P", aspectRatio: "16:9" };
  }
  const shortEdge = Math.min(width, height);
  const resolution: "360P" | "480P" | "720P" | "1080P" =
    shortEdge >= 900 ? "1080P" : shortEdge >= 600 ? "720P" : shortEdge >= 420 ? "480P" : "360P";

  const ratio = width / height;
  const candidates: Array<{ label: string; r: number }> = [
    { label: "16:9", r: 16 / 9 },
    { label: "9:16", r: 9 / 16 },
    { label: "4:3", r: 4 / 3 },
    { label: "3:4", r: 3 / 4 },
    { label: "1:1", r: 1 },
  ];
  let best = candidates[0];
  let bestDiff = Math.abs(ratio - best.r);
  for (const c of candidates.slice(1)) {
    const d = Math.abs(ratio - c.r);
    if (d < bestDiff) {
      best = c;
      bestDiff = d;
    }
  }
  return { resolution, aspectRatio: best.label };
}
