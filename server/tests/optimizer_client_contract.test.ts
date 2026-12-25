import { describe, expect, test } from "bun:test";
import {
  normalizeOptimizePromptResult,
  normalizeOptimizeVideoPromptResult,
} from "../ui-app/src/api/client";

describe("optimizer API response contract normalization", () => {
  test("maps canonical /api/optimize-prompt fields (prompt, notes, web_search_used, aspect)", () => {
    const out = normalizeOptimizePromptResult({
      prompt: "保持 <image1> 至 <image5> 中 10 岁中国男孩的真实面部特征与发型，纯白无影棚背景人物锚点图，平软均匀自然光",
      negative_prompt: "",
      aspect: "3:4",
      notes: "已综合 5 张参考图固定人物面部特征，使用纯白背景与自然哑光肤质描写。",
      model_family: "qwen-image",
      web_search_enabled: true,
      web_search_used: true,
      usage: {
        model: "deepseek-flash",
        totalTokens: 1520,
        durationMs: 4200,
        costCny: 0.0021,
      },
    });

    expect(out.prompt).toContain("<image1>");
    expect(out.negative_prompt).toBe("");
    expect(out.aspect).toBe("3:4");
    expect(out.notes).toContain("5 张参考图");
    expect(out.web_search_used).toBe(true);
    expect(out.usage?.durationMs).toBe(4200);
  });

  test("falls back gracefully when alias field names are present", () => {
    const out = normalizeOptimizePromptResult({
      optimized_prompt: "A cinematic portrait in soft window light",
      reasoning: "Expanded lighting and lens details",
      search_used: false,
    });

    expect(out.prompt).toBe("A cinematic portrait in soft window light");
    expect(out.notes).toBe("Expanded lighting and lens details");
    expect(out.web_search_used).toBe(false);
  });

  test("maps canonical /api/optimize-video-prompt fields", () => {
    const out = normalizeOptimizeVideoPromptResult({
      prompt: "固定机位中景，人物缓缓转头微笑，背景传来细微雨声与远处车流声。",
      camera_move: "缓慢推镜",
      audio_summary: "细雨环境音与柔和人声",
      notes: "已按 5 秒单镜头控制运镜幅度。",
      critic_issues: [],
      warnings: [],
      usage: {
        model: "deepseek-flash",
        totalTokens: 980,
        durationMs: 3100,
        costCny: 0.0014,
      },
    });

    expect(out.prompt).toContain("固定机位中景");
    expect(out.camera_move).toBe("缓慢推镜");
    expect(out.audio_summary).toBe("细雨环境音与柔和人声");
    expect(out.notes).toContain("5 秒单镜头");
    expect(out.usage?.durationMs).toBe(3100);
  });
});
