import type { LoraCatalogItem, ModelPresetInfo } from "../api/types";

export interface WorkflowAdviceItem {
  id: string;
  tone: "info" | "warn" | "tip";
  title: string;
  detail: string;
  actionLabel?: string;
  actionPatch?: {
    srCreativity?: number;
    loraScale?: number;
    loraPath?: string | null;
    model?: string;
  };
}

export function getRefTagSyntax(modelId: string, family?: string): (index1Based: number) => string {
  const id = modelId.toLowerCase();
  const fam = (family ?? "").toLowerCase();
  if (fam === "ideogram" || id.includes("ideogram")) {
    return (i) => `image ${i}`;
  }
  if (fam === "h3image" || id.includes("h3-image") || id.includes("minimax")) {
    return (i) => `<Picture ${i}>`;
  }
  if (fam === "flux3" || id.includes("flux")) {
    return (i) => `<ref_image_${i - 1}>`;
  }
  return (i) => `<image${i}>`;
}

export function computeWorkflowAdvice(params: {
  preset?: ModelPresetInfo;
  prompt: string;
  loraPath: string | null;
  loraScale: number;
  loras: LoraCatalogItem[];
  srScale: number;
  srCreativity: number;
  refCount: number;
}): WorkflowAdviceItem[] {
  const tips: WorkflowAdviceItem[] = [];
  const { preset, prompt, loraPath, loraScale, loras, srScale, srCreativity, refCount } = params;
  const trimmed = prompt.trim();

  if (preset && preset.onlineWorkers === 0) {
    tips.push({
      id: "offline-model",
      tone: "warn",
      title: `当前模型 ${preset.label} 暂无在线算力节点`,
      detail: "请切换其他绿灯在线模型，或等待对应 GPU Worker 恢复上线。",
    });
  }

  if (preset && !preset.capabilities.supportsNegativePrompt && !preset.id.includes("base")) {
    tips.push({
      id: "distilled-mode",
      tone: "info",
      title: "蒸馏直出模型 · 已自动隐藏负向提示词与 CFG",
      detail: "正向提示词直接描述你想要的材质、光线与景别即可，避免写入「不要/禁止」类否定词。",
    });
  }

  if (preset?.family === "zimage" && refCount > 0) {
    tips.push({
      id: "zimage-no-edit",
      tone: "warn",
      title: "Z-Image 仅支持文生图",
      detail: "已上传参考图，请切换到 Qwen-Image-2.1 Turbo、Ideogram 4.6 或 FLUX.3 进行参考图编辑。",
      actionLabel: "切换 Qwen 2.1",
      actionPatch: { model: "qwen-image-2.1-turbo" },
    });
  }

  if (loraPath && preset && !preset.supportsRuntimeLora) {
    tips.push({
      id: "lora-incompatible",
      tone: "warn",
      title: `${preset.label} 不支持运行时挂载风格 LoRA`,
      detail: "切换到 Qwen-Image-2.1 Turbo 以生效 LoRA，或关闭当前 LoRA。",
      actionLabel: "关闭 LoRA",
      actionPatch: { loraPath: null },
    });
  }

  if (loraPath) {
    const meta = loras.find((l) => l.id === loraPath);
    if (meta && Math.abs(loraScale - meta.recommended_scale) >= 0.25) {
      tips.push({
        id: "lora-scale-hint",
        tone: "tip",
        title: `${meta.name} 推荐权重 ${meta.recommended_scale}`,
        detail: `当前权重 ${loraScale.toFixed(2)}，实测 ${meta.recommended_scale} 在质感与主体保真之间最均衡。`,
        actionLabel: `设为 ${meta.recommended_scale}`,
        actionPatch: { loraScale: meta.recommended_scale },
      });
    }
  }

  if (srScale > 0 && trimmed) {
    const isAnimeOrText = /(二次元|动漫|插画|漫画|赛璐璐|海报|字体|文字|logo|九宫格|anime|illustration|poster)/i.test(
      trimmed
    );
    const isMacroJewelry = /(珠宝|微距|金属|钟表|特写|钻石|jewelry|macro|watch|diamond)/i.test(trimmed);
    if (isAnimeOrText && srCreativity > 3) {
      tips.push({
        id: "sr-anime-creativity",
        tone: "tip",
        title: "检测到二次元 / 海报文字场景 · 建议超分重绘强度 2",
        detail: `当前强度 ${srCreativity} 容易给平涂线条或小字引入多余噪点，降至 2 更干净锐利。`,
        actionLabel: "调整为 2",
        actionPatch: { srCreativity: 2 },
      });
    } else if (isMacroJewelry && srCreativity < 5) {
      tips.push({
        id: "sr-macro-creativity",
        tone: "tip",
        title: "检测到微距 / 珠宝材质 · 建议超分重绘强度 5",
        detail: "适度提高重绘强度可显著增强拉丝金属、宝石切面与织物微观纹理。",
        actionLabel: "调整为 5",
        actionPatch: { srCreativity: 5 },
      });
    }
  }

  if (preset?.family === "flux3" && /(二次元|动漫|赛璐璐|水彩|油画|手绘|anime|2d)/i.test(trimmed)) {
    tips.push({
      id: "flux3-non-photo",
      tone: "tip",
      title: "FLUX.3 偏写实摄影 · 建议优先用 Qwen 2.1 生成二次元/插画",
      detail: "若继续用 FLUX.3，建议先点「AI 润色」自动补齐 2D 媒介锁死词防止变成真人 Cosplay。",
    });
  }

  if (preset?.family === "ideogram" && trimmed.length >= 6 && !trimmed.startsWith("{")) {
    tips.push({
      id: "ideogram-json-caption",
      tone: "tip",
      title: "Ideogram 4.6 原生 JSON 排版模式 · 推荐点「AI 润色」",
      detail: "DeepSeek Flash 会自动输出 Ideogram 官方单行结构化 JSON Caption（内置逐字排版与光影拆解），复杂海报与参考图重打光效果更稳。",
    });
  }

  return tips.slice(0, 3);
}
