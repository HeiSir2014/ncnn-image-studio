import { describe, expect, test } from "bun:test";
import { parseKsrProgressLine, parseKsrSummaryLine } from "./engines/kandinsky_sr_driver";
import { parseUpscaleCreativity, parseUpscaleScale } from "./routes/upscale";

describe("Kandinsky-SR driver parsers & validation", () => {
  test("parseKsrProgressLine extracts stage and pct", () => {
    expect(parseKsrProgressLine("[ksr-progress] stage=vae_enc pct=10")).toEqual({
      stage: "vae_enc",
      pct: 10,
      message: "VAE 潜空间编码中…",
    });
    expect(parseKsrProgressLine("[ksr-progress] stage=dit_2 pct=55")).toEqual({
      stage: "dit",
      pct: 55,
      message: "DiT 47层细节精修 (3/4)…",
    });
    expect(parseKsrProgressLine("[ksr-progress] stage=vae_dec pct=80")).toEqual({
      stage: "vae_dec",
      pct: 80,
      message: "VAE 高清解码重建中…",
    });
    expect(parseKsrProgressLine("[ksr-progress] stage=wavelet pct=96")).toEqual({
      stage: "wavelet",
      pct: 96,
      message: "5 层小波色彩校正中…",
    });
    expect(parseKsrProgressLine("random log line")).toBeNull();
  });

  test("parseKsrSummaryLine extracts exact resolution and timings", () => {
    const line =
      "[Kandinsky-SR-2B] 896x1184 -> 1792x2368 (x2, creativity=4) | pre=15ms vae_enc=14935ms dit_load=284ms dit=43535ms vae_dec=26625ms wav=59ms total=85463ms";
    expect(parseKsrSummaryLine(line)).toEqual({
      sourceWidth: 896,
      sourceHeight: 1184,
      width: 1792,
      height: 2368,
      timings: {
        preprocessMs: 15,
        vaeEncodeMs: 14935,
        ditLoadMs: 284,
        ditMs: 43535,
        vaeDecodeMs: 26625,
        waveletMs: 59,
        totalMs: 85463,
      },
    });
  });

  test("parseUpscaleScale accepts 1, 2, 4 and rejects invalid values", () => {
    expect(parseUpscaleScale(undefined)).toBe(2);
    expect(parseUpscaleScale(1)).toBe(1);
    expect(parseUpscaleScale("2")).toBe(2);
    expect(parseUpscaleScale(4)).toBe(4);
    expect(() => parseUpscaleScale(3)).toThrow("Invalid 'scale'");
    expect(() => parseUpscaleScale(0)).toThrow("Invalid 'scale'");
    expect(() => parseUpscaleScale("abc")).toThrow("Invalid 'scale'");
  });

  test("parseUpscaleCreativity clamps/validates 0..8", () => {
    expect(parseUpscaleCreativity(undefined)).toBe(4);
    expect(parseUpscaleCreativity(0)).toBe(0);
    expect(parseUpscaleCreativity("8")).toBe(8);
    expect(parseUpscaleCreativity(3.6)).toBe(4);
    expect(() => parseUpscaleCreativity(-1)).toThrow("Invalid 'creativity'");
    expect(() => parseUpscaleCreativity(9)).toThrow("Invalid 'creativity'");
    expect(() => parseUpscaleCreativity("nan")).toThrow("Invalid 'creativity'");
  });
});
