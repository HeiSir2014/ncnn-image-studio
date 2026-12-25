import { describe, expect, test } from "bun:test";
import { clampCropRect, computeSafeFaceCropRect, type FaceBox } from "../ui-app/src/lib/faceCropMath";

describe("MediaPipe FaceLandmarker v2 safe-margin crop math", () => {
  const centerFace: FaceBox = {
    x: 400,
    y: 350,
    width: 200,
    height: 240,
    landmarkCount: 478,
  };

  test("adds asymmetric portrait headroom (top > bottom) and expands with marginPct", () => {
    const tight = computeSafeFaceCropRect(centerFace, 1000, 1200, { marginPct: 30, aspectRatio: null });
    const std = computeSafeFaceCropRect(centerFace, 1000, 1200, { marginPct: 55, aspectRatio: null });
    const loose = computeSafeFaceCropRect(centerFace, 1000, 1200, { marginPct: 90, aspectRatio: null });

    expect(std.width).toBeGreaterThan(tight.width);
    expect(loose.width).toBeGreaterThan(std.width);
    expect(std.height).toBeGreaterThan(tight.height);

    const topPadding = centerFace.y - std.y;
    const bottomPadding = std.y + std.height - (centerFace.y + centerFace.height);
    expect(topPadding).toBeGreaterThan(bottomPadding);
  });

  test("locks 1:1 and 3:4 aspect ratios cleanly without clipping face", () => {
    const sq = computeSafeFaceCropRect(centerFace, 1000, 1200, { marginPct: 55, aspectRatio: 1 });
    expect(Math.abs(sq.width / sq.height - 1)).toBeLessThan(0.02);
    expect(sq.x).toBeLessThanOrEqual(centerFace.x);
    expect(sq.y).toBeLessThanOrEqual(centerFace.y);
    expect(sq.x + sq.width).toBeGreaterThanOrEqual(centerFace.x + centerFace.width);
    expect(sq.y + sq.height).toBeGreaterThanOrEqual(centerFace.y + centerFace.height);

    const portrait = computeSafeFaceCropRect(centerFace, 1000, 1200, { marginPct: 55, aspectRatio: 3 / 4 });
    expect(Math.abs(portrait.width / portrait.height - 0.75)).toBeLessThan(0.02);
  });

  test("clamps faces near image corner strictly within image bounds", () => {
    const cornerFace: FaceBox = { x: 20, y: 15, width: 180, height: 220, landmarkCount: 478 };
    const crop = computeSafeFaceCropRect(cornerFace, 800, 600, { marginPct: 80, aspectRatio: 1 });
    expect(crop.x).toBeGreaterThanOrEqual(0);
    expect(crop.y).toBeGreaterThanOrEqual(0);
    expect(crop.x + crop.width).toBeLessThanOrEqual(800);
    expect(crop.y + crop.height).toBeLessThanOrEqual(600);
  });

  test("clampCropRect enforces minimum dimensions and bounds", () => {
    const c = clampCropRect({ x: -50, y: 900, width: 10, height: 2000 }, 500, 600, 32);
    expect(c.x).toBe(0);
    expect(c.width).toBe(32);
    expect(c.height).toBe(600);
    expect(c.y).toBe(0);
  });
});
