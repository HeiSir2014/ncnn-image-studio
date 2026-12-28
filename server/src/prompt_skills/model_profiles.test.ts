import { describe, expect, test } from "bun:test";
import { autoFormatIdeogramPromptIfNeeded, isIdeogramJsonPrompt } from "../optimizer";
import { AESTHETICS_DESIGN_SKILL } from "./aesthetics_skill";
import { isDistilledModelPreset, resolveImageModelProfile } from "./model_profiles";

describe("model_profiles & aesthetics_skill", () => {
  test("distilled Qwen presets disable negative_prompt while non-distilled Base keeps it", () => {
    expect(isDistilledModelPreset("qwen-image-2.1-turbo")).toBe(true);
    expect(isDistilledModelPreset("qwen-image-2.1-4step")).toBe(true);
    expect(isDistilledModelPreset("qwen-image-2.1-base")).toBe(false);

    const turbo = resolveImageModelProfile({
      modelFamily: "qwen-image-2.1",
      modelId: "qwen-image-2.1-turbo",
      modelLabel: "Qwen-Image-2.1 8-Step Turbo Q8_SQ",
    });
    expect(turbo.supportsNegativePrompt).toBe(false);
    expect(turbo.defaultNegativeHint).toBe("");
    expect(turbo.systemGuide).toContain("CFG=1.0");

    const fourStep = resolveImageModelProfile({
      modelFamily: "qwen-image-2.1",
      modelId: "qwen-image-2.1-4step",
    });
    expect(fourStep.supportsNegativePrompt).toBe(false);

    const base = resolveImageModelProfile({
      modelFamily: "qwen-image-2.1",
      modelId: "qwen-image-2.1-base",
    });
    expect(base.supportsNegativePrompt).toBe(true);
  });

  test("aesthetics skill enforces medium lock, framing preservation, and anti-plastic rules", () => {
    expect(AESTHETICS_DESIGN_SKILL).toContain("媒介锁定与景别保护铁律");
    expect(AESTHETICS_DESIGN_SKILL).toContain("景别保护（防 Framing Drift）");
    expect(AESTHETICS_DESIGN_SKILL).toContain("未修图自然实拍");
    expect(AESTHETICS_DESIGN_SKILL).toContain("次表面散射微光");
    expect(AESTHETICS_DESIGN_SKILL).toContain("严禁堆砌");
    expect(AESTHETICS_DESIGN_SKILL).toContain("一律以目标模型 Profile 为准");
  });

  test("FLUX.3 profile guards non-photo media against cosplay hijack while keeping East-Asian portrait rules", () => {
    const flux3 = resolveImageModelProfile({
      modelFamily: "flux3",
      modelId: "flux3-klein",
      modelLabel: "FLUX.3 Klein 16-Step（Q8_SQ）",
    });
    expect(flux3.supportsNegativePrompt).toBe(false);
    expect(flux3.defaultNegativeHint).toBe("");
    expect(flux3.formatRefTag(1)).toBe("<ref_image_0>");
    expect(flux3.systemGuide).toContain("非摄影媒介守卫");
    expect(flux3.systemGuide).toContain("保东亚高级颜值红线");
    expect(flux3.systemGuide).toContain("清透自然光胶片人像写真实拍");
    expect(flux3.systemGuide).toContain("严禁在 FLUX.3 年轻人像中堆砌致丑/显老的瑕疵词");
    expect(flux3.systemGuide).toContain("中国/东亚人物颜值与防欧化漂移铁律");
    expect(flux3.systemGuide).toContain("纯黑/乌黑柔顺发色");
  });

  test("Ideogram 4.6 profile enforces native minified JSON schema and image N ref tags", () => {
    const ideo = resolveImageModelProfile({
      modelFamily: "ideogram",
      modelId: "ideogram-4.6",
      modelLabel: "Ideogram 4.6（Q8_SQ · 12-Step）",
    });
    expect(ideo.supportsNegativePrompt).toBe(false);
    expect(ideo.defaultNegativeHint).toBe("");
    expect(ideo.formatRefTag(1)).toBe("image 1");
    expect(ideo.formatRefTag(2)).toBe("image 2");
    expect(ideo.systemGuide).toContain("compositional_deconstruction");
    expect(ideo.systemGuide).toContain("instruction_caption");
    expect(ideo.systemGuide).toContain("aspect_ratio");
    expect(ideo.systemGuide).toContain("bbox");
    expect(ideo.systemGuide).toContain("东亚人像防发红/偏橘红线");
    expect(ideo.systemGuide).toContain("cool-neutral East Asian skin tone");
    expect(ideo.systemGuide).toContain("white_balance");
  });

  test("Ideogram auto-JSON detector passes native JSON through without extra LLM calls", async () => {
    const nativeEditJson = JSON.stringify({
      instruction_caption: {
        high_level_instruction: "Refine details of image 1 while preserving neutral fair skin tone.",
      },
    });
    expect(isIdeogramJsonPrompt(nativeEditJson)).toBe(true);
    expect(isIdeogramJsonPrompt("以 image 1 为参考图进行精修")).toBe(false);
    expect(isIdeogramJsonPrompt('{"unrelated":1}')).toBe(false);

    const passthrough = await autoFormatIdeogramPromptIfNeeded({
      prompt: nativeEditJson,
      modelId: "ideogram-4.6",
    });
    expect(passthrough.autoFormatted).toBe(false);
    expect(passthrough.prompt).toBe(nativeEditJson);
  });
});
