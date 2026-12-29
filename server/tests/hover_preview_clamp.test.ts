import { describe, expect, test } from "bun:test";
import { computeClampedHoverRect } from "../ui-app/src/components/ThumbnailHoverZoom";

describe("computeClampedHoverRect viewport boundary safety", () => {
  const cases = [
    {
      name: "bottom-right corner thumbnail on 1440x900",
      anchor: { left: 1340, right: 1420, top: 800, bottom: 880, width: 80, height: 80 },
      vw: 1440,
      vh: 900,
      measured: { width: 480, height: 560 },
    },
    {
      name: "bottom-left corner thumbnail on 1280x720 laptop",
      anchor: { left: 12, right: 92, top: 640, bottom: 710, width: 80, height: 70 },
      vw: 1280,
      vh: 720,
      measured: { width: 480, height: 540 },
    },
    {
      name: "top-right corner thumbnail on 1024x640 compact window",
      anchor: { left: 940, right: 1010, top: 8, bottom: 88, width: 70, height: 80 },
      vw: 1024,
      vh: 640,
      measured: { width: 470, height: 480 },
    },
    {
      name: "center thumbnail with tall portrait HD decode on short 580px window",
      anchor: { left: 400, right: 560, top: 240, bottom: 380, width: 160, height: 140 },
      vw: 900,
      vh: 580,
      measured: { width: 414, height: 560 },
    },
    {
      name: "narrow 600x500 window before image measures",
      anchor: { left: 260, right: 340, top: 420, bottom: 490, width: 80, height: 70 },
      vw: 600,
      vh: 500,
      measured: null,
    },
  ];

  for (const c of cases) {
    test(`keeps preview strictly inside viewport for ${c.name}`, () => {
      const g = computeClampedHoverRect(c.anchor, c.vw, c.vh, c.measured);
      const effectiveW = Math.min(g.maxWidth, c.measured?.width ?? g.maxWidth);
      const effectiveH = Math.min(g.maxHeight, c.measured?.height ?? g.maxHeight);

      expect(g.left).toBeGreaterThanOrEqual(12);
      expect(g.top).toBeGreaterThanOrEqual(12);
      expect(g.left + effectiveW).toBeLessThanOrEqual(c.vw - 12);
      expect(g.top + effectiveH).toBeLessThanOrEqual(c.vh - 12);
      expect(g.maxWidth).toBeLessThanOrEqual(c.vw - 24);
      expect(g.maxHeight).toBeLessThanOrEqual(c.vh - 24);
      expect(g.imageMaxHeight).toBeLessThan(g.maxHeight);
    });
  }
});
