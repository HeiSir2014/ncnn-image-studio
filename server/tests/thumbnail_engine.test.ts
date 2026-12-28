import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { Transformer } from "@napi-rs/image";
import { describe, expect, test } from "bun:test";
import { ThumbnailEngine, generateImageThumbBuffer, parseThumbTarget } from "../src/thumb";

describe("ThumbnailEngine (Rust native @napi-rs/image + Worker precomputed cache)", () => {
  test("parses static images, legacy .jpg/.webp suffix, videos, and refs safely while rejecting traversal", () => {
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
    expect(parseThumbTarget("gen-123.png.webp")).toEqual({
      scope: "static",
      filename: "gen-123.png",
      kind: "image",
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

  test("generateImageThumbBuffer produces real compact WebP via Rust native without ffmpeg and never upscales small inputs", async () => {
    // Build a synthetic 960x640 RGBA PNG directly in memory using @napi-rs/image
    const rgba = Buffer.alloc(960 * 640 * 4);
    for (let i = 0; i < rgba.length; i += 4) {
      rgba[i] = (i / 4) & 255;
      rgba[i + 1] = 128;
      rgba[i + 2] = 200;
      rgba[i + 3] = 255;
    }
    const bigPng = await Transformer.fromRgbaPixels(rgba, 960, 640).png();

    const thumb = await generateImageThumbBuffer(bigPng, { maxWidth: 480, quality: 80 });
    expect(thumb).not.toBeNull();
    expect(thumb!.mime).toBe("image/webp");
    // Verify RIFF....WEBP magic bytes
    expect(thumb!.data.subarray(0, 4).toString("ascii")).toBe("RIFF");
    expect(thumb!.data.subarray(8, 12).toString("ascii")).toBe("WEBP");
    const thumbMeta = await Transformer.once(thumb!.data).metadata();
    expect(thumbMeta.width).toBe(480);
    expect(thumbMeta.height).toBe(320);

    // Small 200x150 image must not be upscaled beyond 200px
    const smallRgba = Buffer.alloc(200 * 150 * 4, 0x80);
    const smallPng = await Transformer.fromRgbaPixels(smallRgba, 200, 150).png();
    const smallThumb = await generateImageThumbBuffer(smallPng, { maxWidth: 480, quality: 80 });
    expect(smallThumb).not.toBeNull();
    const smallMeta = await Transformer.once(smallThumb!.data).metadata();
    expect(smallMeta.width).toBe(200);
    expect(smallMeta.height).toBe(150);
  });

  test("savePrecomputedThumb serves worker-generated WebP directly with zero gateway CPU calls", async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "ncnn-thumb-pre-"));
    try {
      const srcPath = path.join(tmpDir, "worker_out.png");
      fs.writeFileSync(srcPath, Buffer.alloc(250 * 1024, 0x55));

      let generatorCalls = 0;
      const engine = new ThumbnailEngine({
        directPassBytes: 1024,
        generator: async () => {
          generatorCalls += 1;
          return false;
        },
      });

      const fakeWebp = Buffer.from("RIFFxxxxWEBPfake");
      const saved = engine.savePrecomputedThumb(tmpDir, "worker_out.png", fakeWebp, "image/webp", "static");
      expect(saved).toBe(true);

      const res = await engine.resolve(tmpDir, parseThumbTarget("worker_out.png")!);
      expect(res).not.toBeNull();
      expect(res!.cached).toBe(true);
      expect(res!.isFallback).toBe(false);
      expect(res!.contentType).toBe("image/webp");
      expect(generatorCalls).toBe(0);
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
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
          fs.writeFileSync(tmpPath, Buffer.from("RIFFxxxxWEBPtest"));
          inFlightNow -= 1;
          return true;
        },
      });

      // Fire 2 duplicate requests for a.png + 4 distinct files simultaneously
      const targets = ["a.png", "a.png", "b.png", "c.png", "d.png", "e.png"].map((f) => parseThumbTarget(f)!);
      const results = await Promise.all(targets.map((t) => engine.resolve(tmpDir, t)));

      expect(results.every((r) => r !== null && r.contentType === "image/webp" && !r.isFallback)).toBe(true);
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

  test("direct-passes small images without transcoding and falls back to original image on generator failure", async () => {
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
