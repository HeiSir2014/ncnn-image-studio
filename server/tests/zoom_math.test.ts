import { describe, expect, test } from "bun:test";
import {
  clampPan,
  computeDoubleTapZoom,
  computeFittedRect,
  computeFocalZoom,
  computeWheelNextZoom,
  DOUBLE_TAP_ZOOM,
  MAX_ZOOM,
} from "../ui-app/src/lib/zoomMath";

describe("zoomMath focal zoom & pan clamping", () => {
  const viewport = { width: 1000, height: 800 };
  const content = { width: 1000, height: 800 };

  test("computeFocalZoom keeps the pointer pixel stationary when zooming in", () => {
    const pointerOffset = { x: 180, y: -120 };
    const { zoom, pan } = computeFocalZoom({
      currentZoom: 1,
      targetZoom: 2.5,
      pan: { x: 0, y: 0 },
      pointerOffset,
      viewport,
      content,
    });
    expect(zoom).toBe(2.5);
    // Point on image under pointer before zoom was (180, -120); after zoom: pt * zoom + pan === pointerOffset
    const mappedX = pointerOffset.x * zoom + pan.x;
    const mappedY = pointerOffset.y * zoom + pan.y;
    expect(mappedX).toBeCloseTo(pointerOffset.x, 4);
    expect(mappedY).toBeCloseTo(pointerOffset.y, 4);
  });

  test("computeFocalZoom clamps pan when zooming near outer image corner", () => {
    const pointerOffset = { x: 490, y: 390 };
    const { zoom, pan } = computeFocalZoom({
      currentZoom: 1,
      targetZoom: 2,
      pan: { x: 0, y: 0 },
      pointerOffset,
      viewport,
      content,
    });
    expect(zoom).toBe(2);
    // Max pan at 2x on 1000x800 is (500, 400)
    expect(Math.abs(pan.x)).toBeLessThanOrEqual(500);
    expect(Math.abs(pan.y)).toBeLessThanOrEqual(400);
  });

  test("computeDoubleTapZoom zooms into tapped detail from 1x and resets to 1x on second double-tap", () => {
    const tapOffset = { x: -160, y: 90 };
    const zoomed = computeDoubleTapZoom({
      currentZoom: 1,
      pan: { x: 0, y: 0 },
      pointerOffset: tapOffset,
      viewport,
      content,
    });
    expect(zoomed.zoom).toBe(DOUBLE_TAP_ZOOM);
    expect(zoomed.pan.x).toBeCloseTo(tapOffset.x - tapOffset.x * DOUBLE_TAP_ZOOM, 4);
    expect(zoomed.pan.y).toBeCloseTo(tapOffset.y - tapOffset.y * DOUBLE_TAP_ZOOM, 4);

    // Second double-tap while zoomed smoothly resets to 1x centered fit
    const reset = computeDoubleTapZoom({
      currentZoom: zoomed.zoom,
      pan: zoomed.pan,
      pointerOffset: { x: 50, y: -40 },
      viewport,
      content,
    });
    expect(reset).toEqual({ zoom: 1, pan: { x: 0, y: 0 } });
  });

  test("computeFittedRect and clampPan respect portrait letterbox margins", () => {
    // 500x1000 portrait image inside 1000x800 landscape viewport -> fits to 400x800
    const fitted = computeFittedRect(viewport, { width: 500, height: 1000 });
    expect(fitted.width).toBeCloseTo(400, 4);
    expect(fitted.height).toBeCloseTo(800, 4);

    // At 2x zoom, image width is 800 <= viewport 1000 -> horizontal pan stays 0, vertical pan allows up to 400
    const clamped = clampPan({ x: 300, y: 600 }, 2, viewport, fitted);
    expect(clamped.x).toBe(0);
    expect(clamped.y).toBe(400);
  });

  test("computeWheelNextZoom zooms in/out smoothly and snaps cleanly to 1x and MAX_ZOOM", () => {
    const up = computeWheelNextZoom(1, -120, false);
    expect(up).toBeGreaterThan(1.15);
    expect(up).toBeLessThan(1.35);

    const backToFit = computeWheelNextZoom(1.12, 120, false);
    expect(backToFit).toBe(1);

    const capped = computeWheelNextZoom(MAX_ZOOM, -120, false);
    expect(capped).toBe(MAX_ZOOM);
  });
});
