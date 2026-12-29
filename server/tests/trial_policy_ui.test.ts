import { describe, expect, test } from "bun:test";
import { IMAGE_RESOLUTION_PRESETS } from "../src/utils";
import type { TrialQuotaSnapshot } from "../ui-app/src/api/types";
import {
  clampDimensionsToPixelBudget,
  computeVideoTrialClamp,
  computeWorkbenchTrialClamp,
  IMAGE_RESOLUTION_TABLE,
  inferAspectRatioFromSize,
  isImageTierAllowed,
  isModelAllowedForTrial,
  isVideoDurationAllowed,
  isVideoResolutionAllowed,
} from "../ui-app/src/lib/trialPolicy";

const SAMPLE_TRIAL: TrialQuotaSnapshot = {
  trialId: "tr_test_01",
  keyPrefix: "sk-trial-abcd",
  channel: "web",
  pointsTotal: 30,
  pointsUsed: 0,
  pointsRemaining: 30,
  videoCostPoints: 5,
  llmTotal: 300,
  llmUsed: 0,
  llmRemaining: 300,
  maxConcurrency: 1,
  maxImagePixels: 1024 * 1280, // 1,310,720 (up to 1K)
  maxRefImages: 4,
  maxVideoRes: "480P",
  maxVideoFrames: 81,
  allowedModels: [],
  expiresAt: Date.now() + 86_400_000,
  createdAt: Date.now(),
};

describe("Frontend Trial Policy Preventive Guard & Auto-Clamp", () => {
  test("frontend IMAGE_RESOLUTION_TABLE stays 100% in sync with backend IMAGE_RESOLUTION_PRESETS", () => {
    for (const tier of ["512", "1K", "2K"] as const) {
      for (const [aspect, [bw, bh]] of Object.entries(IMAGE_RESOLUTION_PRESETS[tier])) {
        expect(IMAGE_RESOLUTION_TABLE[aspect]?.[tier]).toEqual([bw, bh]);
      }
    }
  });

  test("all 1K presets fit within default trial maxImagePixels while all 2K presets are blocked upfront", () => {
    for (const aspect of Object.keys(IMAGE_RESOLUTION_TABLE)) {
      expect(isImageTierAllowed("512", aspect, SAMPLE_TRIAL)).toBe(true);
      expect(isImageTierAllowed("1K", aspect, SAMPLE_TRIAL)).toBe(true);
      expect(isImageTierAllowed("2K", aspect, SAMPLE_TRIAL)).toBe(false);
      // Admin / non-trial (policy === null) has full access to 2K
      expect(isImageTierAllowed("2K", aspect, null)).toBe(true);
    }
  });

  test("clampDimensionsToPixelBudget proportionally fits 1152x1728 (2K 2:3) into 1K budget aligned to 32", () => {
    const [w, h] = clampDimensionsToPixelBudget(1152, 1728, SAMPLE_TRIAL.maxImagePixels, 32);
    expect(w % 32).toBe(0);
    expect(h % 32).toBe(0);
    expect(w * h).toBeLessThanOrEqual(SAMPLE_TRIAL.maxImagePixels);
    expect(w).toBeGreaterThanOrEqual(800);
    expect(h).toBeGreaterThanOrEqual(1200);
    // Preserves 2:3 portrait ratio accurately
    expect(Math.abs(w / h - 1152 / 1728)).toBeLessThan(0.05);
  });

  test("computeWorkbenchTrialClamp proactively clamps stale 2K, batch>1, srScale=4, excess steps & refs", () => {
    const clamped = computeWorkbenchTrialClamp(
      {
        aspectRatio: "2:3",
        resolution: "2K",
        useCustomSize: false,
        customWidth: 1152,
        customHeight: 1728,
        batch: 4,
        srScale: 4,
        steps: 28,
        refImagesCount: 7,
      },
      SAMPLE_TRIAL,
      12
    );
    expect(clamped).not.toBeNull();
    expect(clamped?.patch.resolution).toBe("1K");
    expect(clamped?.patch.batch).toBe(1);
    expect(clamped?.patch.srScale).toBe(2);
    expect(clamped?.patch.steps).toBeNull();
    expect(clamped?.trimRefsTo).toBe(4);
    expect(clamped?.reasons.length).toBeGreaterThanOrEqual(4);

    // Custom 1152x1728 is also clamped proportionally
    const customClamped = computeWorkbenchTrialClamp(
      {
        aspectRatio: "2:3",
        resolution: "1K",
        useCustomSize: true,
        customWidth: 1152,
        customHeight: 1728,
        batch: 1,
        srScale: 0,
        steps: null,
        refImagesCount: 0,
      },
      SAMPLE_TRIAL,
      12
    );
    expect(customClamped).not.toBeNull();
    expect((customClamped?.patch.customWidth ?? 0) * (customClamped?.patch.customHeight ?? 0)).toBeLessThanOrEqual(
      SAMPLE_TRIAL.maxImagePixels
    );
  });

  test("computeVideoTrialClamp automatically downgrades default 720P + 5.2s to trial-safe 480P + 3.0s", () => {
    const durations = [{ sec: 2.3 }, { sec: 3.0 }, { sec: 3.7 }, { sec: 5.2 }];
    expect(isVideoResolutionAllowed("360P", SAMPLE_TRIAL)).toBe(true);
    expect(isVideoResolutionAllowed("480P", SAMPLE_TRIAL)).toBe(true);
    expect(isVideoResolutionAllowed("720P", SAMPLE_TRIAL)).toBe(false);
    expect(isVideoResolutionAllowed("1080P", SAMPLE_TRIAL)).toBe(false);
    expect(isVideoDurationAllowed(3.0, SAMPLE_TRIAL)).toBe(true);
    expect(isVideoDurationAllowed(3.7, SAMPLE_TRIAL)).toBe(false);

    const clamped = computeVideoTrialClamp(
      {
        resolution: "720P",
        useCustomSize: false,
        customWidth: 1280,
        customHeight: 720,
        durationSec: 5.2,
      },
      SAMPLE_TRIAL,
      durations
    );
    expect(clamped).not.toBeNull();
    expect(clamped?.patch.resolution).toBe("480P");
    expect(clamped?.patch.durationSec).toBe(3.0);
  });

  test("inferAspectRatioFromSize maps landing showcase dimensions cleanly", () => {
    expect(inferAspectRatioFromSize(896, 1152)).toBe("3:4");
    expect(inferAspectRatioFromSize(1344, 768)).toBe("16:9");
    expect(inferAspectRatioFromSize(1024, 1024)).toBe("1:1");
    expect(inferAspectRatioFromSize(1152, 1728)).toBe("2:3");
  });

  test("isModelAllowedForTrial enforces allowlist when configured and permits all when empty", () => {
    expect(isModelAllowedForTrial("ideogram-4.6", SAMPLE_TRIAL)).toBe(true);
    const restricted: TrialQuotaSnapshot = {
      ...SAMPLE_TRIAL,
      allowedModels: ["qwen-image-2.1-turbo", "z-image-turbo"],
    };
    expect(isModelAllowedForTrial("qwen-image-2.1-turbo", restricted)).toBe(true);
    expect(isModelAllowedForTrial("ideogram-4.6", restricted)).toBe(false);
  });
});
