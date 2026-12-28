import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { describe, expect, test } from "bun:test";
import { ThumbnailEngine, parseThumbTarget } from "../src/thumb";

describe("ThumbnailEngine & route target parser", () => {
  test("parses static images, legacy .jpg suffix, videos, and refs safely while rejecting traversal", () => {
    expect(parseThumbTarget("gen-123.png")).toEqual({
      scope: "static",
      filename: "gen-123.png",
      kind: "image",
    });
    expect(parseThumbTarget("photo.jpg")).toEqual({
      scope: "static",
      filename: "photo.jpg",
      kind: "image",
    });
    expect(parseThumbTarget("clip-01.mp4.jpg")).toEqual({
      scope: "static",
      filename: "clip-01.mp4",
      kind: "video",
    });
    expect(parseThumbTarget("refs/ref-abc123.webp")).toEqual({
      scope: "refs",
      filename: "ref-abc123.webp",
      kind: "image",
    });
    expect(parseThumbTarget("../secret.png")).toBeNull();
    expect(parseThumbTarget("refs/sub/a.png")).toBeNull();
    expect(parseThumbTarget("refs/clip.mp4")).toBeNull();
    expect(parseThumbTarget("notes.txt")).toBeNull();
  });

  test("caps concurrent transcodes via semaphore, deduplicates inflight keys, and serves disk cache on repeat", async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "ncnn-thumb-test-"));
    try {
      const payload = Buffer.alloc(160 * 1024, 0xab);
      const files = ["a.png", "b.png", "c.png", "d.png", "e.png"];
      for (const f of files) {
        fs.writeFileSync(path.join(tmpDir, f), payload);
      }

      let inFlightNow = 0;
      let peakInFlight = 0;
      let calls = 0;

      const engine = new ThumbnailEngine({
        maxConcurrent: 2,
        directPassBytes: 1024,
        generator: async ({ tmpPath }) => {
          inFlightNow += 1;
          peakInFlight = Math.max(peakInFlight, inFlightNow);
          calls += 1;
          await new Promise((r) => setTimeout(r, 20));
          fs.writeFileSync(tmpPath, Buffer.from([0xff, 0xd8, 0xff, 0xd9]));
          inFlightNow -= 1;
          return true;
        },
      });

      // Fire 2 duplicate requests for a.png + 4 distinct files simultaneously
      const targets = ["a.png", "a.png", "b.png", "c.png", "d.png", "e.png"].map((f) => parseThumbTarget(f)!);
      const results = await Promise.all(targets.map((t) => engine.resolve(tmpDir, t)));

      expect(results.every((r) => r !== null && r.contentType === "image/jpeg" && !r.isFallback)).toBe(true);
      expect(peakInFlight).toBeLessThanOrEqual(2);
      expect(calls).toBe(5);

      // Repeat call must hit disk cache with zero generator invocations
      const cached = await engine.resolve(tmpDir, parseThumbTarget("a.png")!);
      expect(cached?.cached).toBe(true);
      expect(calls).toBe(5);
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  test("direct-passes small images without spawning ffmpeg and falls back to original image on generator failure", async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "ncnn-thumb-fb-"));
    try {
      const tinyPath = path.join(tmpDir, "tiny.png");
      const largePath = path.join(tmpDir, "large.png");
      fs.writeFileSync(tinyPath, Buffer.alloc(10 * 1024, 1));
      fs.writeFileSync(largePath, Buffer.alloc(200 * 1024, 2));

      let calls = 0;
      const engine = new ThumbnailEngine({
        directPassBytes: 64 * 1024,
        generator: async () => {
          calls += 1;
          return false;
        },
      });

      const tinyRes = await engine.resolve(tmpDir, parseThumbTarget("tiny.png")!);
      expect(tinyRes?.filePath).toBe(tinyPath);
      expect(tinyRes?.contentType).toBe("image/png");
      expect(tinyRes?.isFallback).toBe(true);
      expect(calls).toBe(0);

      // Large image whose generator fails must gracefully fall back to original image (never 404/black box)
      const largeRes = await engine.resolve(tmpDir, parseThumbTarget("large.png")!);
      expect(largeRes?.filePath).toBe(largePath);
      expect(largeRes?.contentType).toBe("image/png");
      expect(largeRes?.isFallback).toBe(true);
      expect(calls).toBe(1);
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });
});
