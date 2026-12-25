import { describe, expect, test } from "bun:test";
import type { EngineDescriptor } from "./engines/driver";
import {
  buildLoraAgentGuide,
  isInternalLora,
  resolveLoraCatalog,
  supportsRuntimeStyleLora,
} from "./lora_catalog";
import { buildOpenApiSpec } from "./openapi";
import { resolveRequestLora } from "./routes/openai";

const SAMPLE_PRESETS: EngineDescriptor[] = [
  {
    id: "qwen-image-2.1-4step",
    label: "Qwen-Image-2.1 4-Step Base Q4_SQ",
    family: "qwen-image-2.1",
    modelDir: "/tmp/m1",
    defaultSteps: 4,
    isTurboModel: false,
    defaultLoraPath: "/tmp/loras/Qwen-Image-2.1-Fun-Acc-4Step.safetensors",
    defaultLoraScale: 1.0,
  },
  {
    id: "qwen-image-2.1-turbo",
    label: "Qwen-Image-2.1 8-Step Turbo Q8_SQ",
    family: "qwen-image-2.1",
    modelDir: "/tmp/m2",
    defaultSteps: 8,
    isTurboModel: true,
  },
  {
    id: "z-image-turbo",
    label: "Z-Image-Turbo",
    family: "zimage",
    modelDir: "/tmp/m3",
    defaultSteps: 8,
    isTurboModel: true,
  },
];

describe("lora_catalog", () => {
  test("supportsRuntimeStyleLora allows turbo Qwen and blocks 4step/non-Qwen", () => {
    expect(supportsRuntimeStyleLora(SAMPLE_PRESETS[0])).toBe(false);
    expect(supportsRuntimeStyleLora(SAMPLE_PRESETS[1])).toBe(true);
    expect(supportsRuntimeStyleLora(SAMPLE_PRESETS[2])).toBe(false);
  });

  test("resolveLoraCatalog hides internal 4-step LoRA, enriches known LoRAs, and supports custom files", () => {
    const items = resolveLoraCatalog(
      [
        "Qwen-Image-2.1-Fun-Acc-4Step.safetensors",
        "my_custom_portrait.safetensors",
        "grainscape_qwen21.safetensors",
        "lenovo_qwen21.safetensors",
      ],
      SAMPLE_PRESETS
    );

    expect(isInternalLora("Qwen-Image-2.1-Fun-Acc-4Step.safetensors")).toBe(true);
    expect(items.map((x) => x.id)).toEqual([
      "lenovo_qwen21.safetensors",
      "grainscape_qwen21.safetensors",
      "my_custom_portrait.safetensors",
    ]);

    const lenovo = items[0];
    expect(lenovo.recommended_scale).toBe(0.85);
    expect(lenovo.compatible_models).toEqual(["qwen-image-2.1-turbo"]);
    expect(lenovo.use_when.length).toBeGreaterThan(20);

    const grainscape = items[1];
    expect(grainscape.recommended_scale).toBe(0.7);

    const custom = items[2];
    expect(custom.category).toBe("custom");
    expect(custom.compatible_models).toEqual(["qwen-image-2.1-turbo"]);
  });

  test("buildOpenApiSpec injects /v1/loras, enum, and Agent guide on generations & edits", () => {
    const catalog = resolveLoraCatalog(
      ["lenovo_qwen21.safetensors", "qwen-image-2.1-consistency.safetensors"],
      SAMPLE_PRESETS
    );
    const spec = buildOpenApiSpec("https://example.test", SAMPLE_PRESETS, catalog);

    expect(spec.paths["/v1/loras"]).toBeDefined();
    const genProps =
      spec.paths["/v1/images/generations"].post.requestBody.content["application/json"].schema.properties;
    const editProps =
      spec.paths["/v1/images/edits"].post.requestBody.content["multipart/form-data"].schema.properties;

    expect(genProps.lora_path.enum).toEqual([
      "lenovo_qwen21.safetensors",
      "qwen-image-2.1-consistency.safetensors",
    ]);
    expect(editProps.lora_path.enum).toEqual(genProps.lora_path.enum);
    expect(String(genProps.lora_path.description)).toContain("qwen-image-2.1-turbo");
    expect(String(genProps.lora_path.description)).toContain("lenovo_qwen21.safetensors");
    expect(buildLoraAgentGuide(catalog)).toContain("recommended_scale=0.85");

    const genOp = spec.paths["/v1/images/generations"].post;
    expect(genOp.description).toContain("WITHOUT Making Faces Ugly");
    expect(genOp.description).toContain("Anti-Western-Drift");
    expect(genOp.description).toContain("<ref_image_0>");
    expect(genOp["x-image-agent-guide"].model_defaults["flux3-klein"].steps).toBe(16);
    expect(genOp["x-image-agent-guide"].pitfalls.length).toBeGreaterThanOrEqual(5);

    const editOp = spec.paths["/v1/images/edits"].post;
    expect(editOp.description).toContain("<ref_image_0>");
    const optProps =
      spec.paths["/api/optimize-prompt"].post.requestBody.content["application/json"].schema.properties;
    expect(optProps.model).toBeDefined();
    expect(optProps.model_family).toBeDefined();

    // Agent-accessible Studio Assets, Projects, Recipes, Boards & LoRA Overrides OpenAPI coverage
    expect(genProps.asset_ids).toBeDefined();
    expect(spec.paths["/api/studio-assets"]?.get).toBeDefined();
    expect(spec.paths["/api/studio-assets"]?.post).toBeDefined();
    expect(spec.paths["/api/studio-assets/{id}"]?.get).toBeDefined();
    expect(spec.paths["/api/studio-assets/{id}"]?.delete).toBeDefined();
    expect(spec.paths["/api/projects"]?.get).toBeDefined();
    expect(spec.paths["/api/projects/{id}"]?.get).toBeDefined();
    expect(spec.paths["/api/recipes"]?.post).toBeDefined();
    expect(spec.paths["/api/boards"]?.post).toBeDefined();
    expect(spec.paths["/api/lora-overrides"]?.post).toBeDefined();
  });

  test("resolveRequestLora validates compatibility, defaults recommended_scale, and supports off/none", () => {
    const gwCfg = { role: "gateway" as const, loraDir: "/tmp/loras" };
    const installed = ["lenovo_qwen21.safetensors", "Qwen-Image-2.1-Fun-Acc-4Step.safetensors"];

    // Omitting or passing "none"/"off" disables LoRA on turbo
    expect(resolveRequestLora(undefined, undefined, SAMPLE_PRESETS[1], gwCfg, installed)).toEqual({
      loraPath: undefined,
      loraScale: undefined,
    });
    expect(resolveRequestLora("none", undefined, SAMPLE_PRESETS[1], gwCfg, installed)).toEqual({
      loraPath: undefined,
      loraScale: undefined,
    });

    // Omitting lora_scale applies catalog recommended_scale (0.85)
    expect(
      resolveRequestLora("lenovo_qwen21.safetensors", undefined, SAMPLE_PRESETS[1], gwCfg, installed)
    ).toEqual({
      loraPath: "lenovo_qwen21.safetensors",
      loraScale: 0.85,
    });

    // Rejects custom style LoRA on 4step & non-Qwen presets
    expect(() =>
      resolveRequestLora("lenovo_qwen21.safetensors", 0.6, SAMPLE_PRESETS[0], gwCfg, installed)
    ).toThrow(/qwen-image-2\.1-turbo/);
    expect(() =>
      resolveRequestLora("lenovo_qwen21.safetensors", 0.6, SAMPLE_PRESETS[2], gwCfg, installed)
    ).toThrow(/does not support runtime style LoRAs/);

    // Rejects path traversal, unknown LoRA on gateway, and out-of-range scale
    expect(() =>
      resolveRequestLora("../evil.safetensors", 0.6, SAMPLE_PRESETS[1], gwCfg, installed)
    ).toThrow(/no directory separators/);
    expect(() =>
      resolveRequestLora("missing.safetensors", 0.6, SAMPLE_PRESETS[1], gwCfg, installed)
    ).toThrow(/not installed/);
    expect(() =>
      resolveRequestLora("missing.safetensors", 0.6, SAMPLE_PRESETS[1], gwCfg, [])
    ).toThrow(/Available: \(none\)/);
    expect(() =>
      resolveRequestLora("lenovo_qwen21.safetensors", 2.5, SAMPLE_PRESETS[1], gwCfg, installed)
    ).toThrow(/lora_scale/);
  });
});
