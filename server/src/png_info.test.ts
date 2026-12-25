import { describe, expect, test } from "bun:test";
import { embedPngMetadata, parseA1111ParametersText, parsePngMetadata } from "./png_info";

// Minimal valid 1x1 transparent PNG
const MINIMAL_PNG = Buffer.from(
  "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489" +
    "0000000a49444154789c63000100000500010d0a2db40000000049454e44ae426082",
  "hex"
);

describe("png_info", () => {
  test("embeds and round-trips ncnn-image-studio UTF-8 metadata + A1111 text", () => {
    const out = embedPngMetadata(MINIMAL_PNG, {
      prompt: "清晨阳光下的汉服少女，电影胶片质感",
      negativePrompt: "lowres, blurry",
      model: "qwen-image-2.1-turbo",
      width: 1024,
      height: 1280,
      steps: 8,
      seed: 12345678,
      cfg: 1,
      loraPath: "lenovo.safetensors",
      loraScale: 0.85,
      srScale: 2,
      srCreativity: 4,
    });

    expect(out.length).toBeGreaterThan(MINIMAL_PNG.length);
    const parsed = parsePngMetadata(out);
    expect(parsed.source).toBe("ncnn-studio");
    expect(parsed.prompt).toBe("清晨阳光下的汉服少女，电影胶片质感");
    expect(parsed.negativePrompt).toBe("lowres, blurry");
    expect(parsed.model).toBe("qwen-image-2.1-turbo");
    expect(parsed.width).toBe(1024);
    expect(parsed.height).toBe(1280);
    expect(parsed.steps).toBe(8);
    expect(parsed.seed).toBe(12345678);
    expect(parsed.loraPath).toBe("lenovo.safetensors");
    expect(parsed.loraScale).toBe(0.85);
    expect(parsed.srScale).toBe(2);
    expect(parsed.srCreativity).toBe(4);
    expect(parsed.rawText).toContain("Model: qwen-image-2.1-turbo");
    expect(parsed.rawText).toContain("Lora: lenovo.safetensors:0.85");
  });

  test("parses standard A1111/Forge parameters string with inline LoRA", () => {
    const raw =
      "masterpiece, portrait of a woman <lora:film_grain:0.7>\n" +
      "Negative prompt: worst quality, ugly\n" +
      "Steps: 28, Sampler: DPM++ 2M, CFG scale: 5.5, Seed: 998877, Size: 832x1216, Model: flux3-klein";
    const parsed = parseA1111ParametersText(raw);
    expect(parsed.prompt).toBe("masterpiece, portrait of a woman <lora:film_grain:0.7>");
    expect(parsed.negativePrompt).toBe("worst quality, ugly");
    expect(parsed.steps).toBe(28);
    expect(parsed.cfg).toBe(5.5);
    expect(parsed.seed).toBe(998877);
    expect(parsed.width).toBe(832);
    expect(parsed.height).toBe(1216);
    expect(parsed.model).toBe("flux3-klein");
    expect(parsed.loraPath).toBe("film_grain");
    expect(parsed.loraScale).toBe(0.7);
  });

  test("gracefully handles non-PNG buffers", () => {
    const jpeg = Buffer.from([0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10]);
    expect(embedPngMetadata(jpeg, { prompt: "test" })).toBe(jpeg);
    const parsed = parsePngMetadata(jpeg);
    expect(parsed.source).toBe("unknown");
    expect(parsed.prompt).toBe("");
  });
});
