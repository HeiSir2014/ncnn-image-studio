import fs from "node:fs";
import type { EngineDescriptor } from "./engines/driver";

export type LoraMode = "t2i" | "edit";

export interface LoraCatalogItem {
  /** Filename inside models/loras/ (passed as lora_path) */
  id: string;
  /** Human-readable display label */
  label: string;
  /** Target model family */
  family: "qwen-image-2.1";
  /** Functional category */
  category: "photorealism" | "film" | "detail_fix" | "consistency" | "restore" | "custom";
  /** Preset IDs currently online that accept this LoRA */
  compatible_models: string[];
  /** Recommended task modes */
  modes: LoraMode[];
  /** Default lora_scale applied when caller omits lora_scale */
  recommended_scale: number;
  /** Suggested safe lora_scale range [min, max] */
  scale_range: [number, number];
  /** Short Chinese + English summary for UI and docs */
  description: string;
  /** Actionable selection rule for AI Agents */
  use_when: string;
  /** When an AI Agent should NOT select this LoRA */
  avoid_when: string;
}

interface KnownLoraMeta {
  label: string;
  family: "qwen-image-2.1";
  category: LoraCatalogItem["category"];
  modes: LoraMode[];
  recommended_scale: number;
  scale_range: [number, number];
  description: string;
  use_when: string;
  avoid_when: string;
  /** Internal accelerator LoRAs bound to a dedicated preset (hidden from style selector) */
  internal?: boolean;
}

const KNOWN_LORAS: Record<string, KnownLoraMeta> = {
  "Qwen-Image-2.1-Fun-Acc-4Step.safetensors": {
    label: "4-Step 加速 LoRA（内置）",
    family: "qwen-image-2.1",
    category: "custom",
    modes: ["t2i", "edit"],
    recommended_scale: 1.0,
    scale_range: [0.5, 1.0],
    description: "内置 4 步加速 LoRA，由 qwen-image-2.1-4step 预设自动加载。",
    use_when: "Internal only; auto-applied by qwen-image-2.1-4step.",
    avoid_when: "Do not pass manually to qwen-image-2.1-turbo.",
    internal: true,
  },
  "lenovo_qwen21.safetensors": {
    label: "Lenovo 日常写实抓拍",
    family: "qwen-image-2.1",
    category: "photorealism",
    modes: ["t2i", "edit"],
    recommended_scale: 0.85,
    scale_range: [0.6, 1.15],
    description: "最稳主力写实 LoRA：去除 AI 磨皮与塑料感，保持清透自然曝光、真实皮肤肌理与生活化光影，不偏暗偏色。",
    use_when:
      "Default top choice when user wants candid, authentic, bright/natural real-life photography or natural skin texture without AI studio gloss (portraits, street snapshots, 9-grid expressions, daily lifestyle).",
    avoid_when:
      "Commercial glossy studio packshots, anime/illustration, 3D blind-box renders, or stylized graphic posters.",
  },
  "grainscape_qwen21.safetensors": {
    label: "Grainscape 35mm 胶片氛围",
    family: "qwen-image-2.1",
    category: "film",
    modes: ["t2i", "edit"],
    recommended_scale: 0.7,
    scale_range: [0.5, 0.95],
    description: "模拟 35mm 复古胶片颗粒与暗调层次（偏暖暗电影调），适合夜景与怀旧氛围人像；明亮清透写真建议改用 Lenovo。",
    use_when:
      "User explicitly asks for 35mm analog film grain, moody low-key cinematic lighting, nostalgic street/night photography, or warm retro editorial portraits.",
    avoid_when:
      "Bright high-key airy portraits, light-colored fantasy gowns, clean e-commerce packshots, anime/illustration, or UI/graphic assets.",
  },
  "canon_qwen21.safetensors": {
    label: "Canon 单反人像写实",
    family: "qwen-image-2.1",
    category: "photorealism",
    modes: ["t2i", "edit"],
    recommended_scale: 0.7,
    scale_range: [0.5, 1.0],
    description: "呈现单反人像光学质感、自然肤色过渡与浅景深虚化（推荐 0.65–0.75，过高易偏暗显成熟）。",
    use_when:
      "User asks for DSLR / full-frame camera portrait aesthetics, natural editorial skin tones, and realistic lens bokeh (keep scale around 0.65-0.75 for youthful bright portraits).",
    avoid_when:
      "Non-photographic illustrations, anime, 3D renders, or heavily stylized fantasy scenes.",
  },
  "qwen2.1-detail-fix-2.0.safetensors": {
    label: "Detail Fix v2.0 细节精修",
    family: "qwen-image-2.1",
    category: "detail_fix",
    modes: ["t2i", "edit"],
    recommended_scale: 0.5,
    scale_range: [0.3, 0.7],
    description: "强化眼部、手部、皮肤微纹理与织物材质细节，减少细小解剖瑕疵。",
    use_when:
      "Close-up portraits, complex hand poses, jewelry/fabric micro-texture, or when fixing minor anatomical/texture softness while staying faithful to base Qwen style.",
    avoid_when:
      "Scale > 0.75 may oversharpen micro-contrast; omit for minimalist flat graphics.",
  },
  "qwen-image-2.1-consistency.safetensors": {
    label: "Consistency 角色一致性",
    family: "qwen-image-2.1",
    category: "consistency",
    modes: ["edit"],
    recommended_scale: 0.7,
    scale_range: [0.5, 0.9],
    description: "提升多图参考编辑时的角色五官、发型、服饰与主体身份一致性。",
    use_when:
      "Multi-image editing (/v1/images/edits or generations with reference images) where strict subject/character identity preservation across angle/pose/scene changes is critical.",
    avoid_when:
      "Pure text-to-image without reference images (no benefit without ref images).",
  },
  "qwen-image-2.1-restore.safetensors": {
    label: "Restore 老照片/画质修复",
    family: "qwen-image-2.1",
    category: "restore",
    modes: ["edit"],
    recommended_scale: 0.8,
    scale_range: [0.6, 1.0],
    description: "针对模糊、划痕、低清或褪色参考图进行写实复原与清晰度重建。",
    use_when:
      "Image restoration tasks with a degraded/old/blurry reference image (deblur, scratch removal, color restoration, face recovery).",
    avoid_when:
      "Pure text-to-image or creative style transfers where the input is already crisp.",
  },
};

export function listLocalLoras(loraDir: string): string[] {
  const out: string[] = [];
  try {
    if (fs.existsSync(loraDir)) {
      for (const f of fs.readdirSync(loraDir)) {
        if (f.endsWith(".safetensors")) {
          out.push(f);
        }
      }
    }
  } catch {
    // non-fatal
  }
  out.sort();
  return out;
}

/**
 * Only Qwen-Image-2.1 presets that do NOT reserve their single LoRA slot for an
 * accelerator LoRA (like 4-Step) support arbitrary runtime style LoRAs.
 */
export function supportsRuntimeStyleLora(preset: Pick<EngineDescriptor, "id" | "family" | "defaultLoraPath">): boolean {
  if (preset.family !== "qwen-image-2.1") return false;
  if (preset.defaultLoraPath) return false;
  if (preset.id.includes("4step")) return false;
  return true;
}

export function isInternalLora(filename: string): boolean {
  return Boolean(KNOWN_LORAS[filename]?.internal);
}

export function getKnownLoraMeta(filename: string): KnownLoraMeta | undefined {
  return KNOWN_LORAS[filename];
}

export function resolveLoraCatalog(
  availableFilenames: string[],
  presets: Array<Pick<EngineDescriptor, "id" | "family" | "defaultLoraPath">>
): LoraCatalogItem[] {
  const compatibleQwenPresets = presets.filter(supportsRuntimeStyleLora).map((p) => p.id);
  const seen = new Set<string>();
  const items: LoraCatalogItem[] = [];

  // Put known LoRAs in curated priority order first, then any custom unknown .safetensors alphabetically
  const knownOrder = Object.keys(KNOWN_LORAS);
  const sortedNames = [...new Set(availableFilenames)].sort((a, b) => {
    const ia = knownOrder.indexOf(a);
    const ib = knownOrder.indexOf(b);
    if (ia !== -1 && ib !== -1) return ia - ib;
    if (ia !== -1) return -1;
    if (ib !== -1) return 1;
    return a.localeCompare(b);
  });

  for (const raw of sortedNames) {
    const id = raw.trim();
    if (!id || !id.endsWith(".safetensors") || seen.has(id)) continue;
    seen.add(id);

    const meta = KNOWN_LORAS[id];
    if (meta?.internal) continue;

    if (meta) {
      items.push({
        id,
        label: meta.label,
        family: meta.family,
        category: meta.category,
        compatible_models: compatibleQwenPresets,
        modes: meta.modes,
        recommended_scale: meta.recommended_scale,
        scale_range: meta.scale_range,
        description: meta.description,
        use_when: meta.use_when,
        avoid_when: meta.avoid_when,
      });
    } else {
      items.push({
        id,
        label: id.replace(/\.safetensors$/i, ""),
        family: "qwen-image-2.1",
        category: "custom",
        compatible_models: compatibleQwenPresets,
        modes: ["t2i", "edit"],
        recommended_scale: 0.7,
        scale_range: [0.3, 1.0],
        description: `自定义 Qwen-Image-2.1 LoRA (${id})`,
        use_when: `Use when explicitly requested by name (${id}).`,
        avoid_when: "Do not use unless specifically requested.",
      });
    }
  }

  return items;
}

export function buildLoraAgentGuide(loras: LoraCatalogItem[]): string {
  const lines = [
    "Optional runtime style/task LoRA filename (from GET /v1/loras). Omit (or leave unset) to disable LoRA and use clean base weights.",
    "IMPORTANT: Custom style LoRAs require 'qwen-image-2.1-turbo' (8-step); do NOT pass custom LoRAs to 'qwen-image-2.1-4step' (4-step already reserves its LoRA slot for acceleration) or non-Qwen models.",
    "When lora_path is set and lora_scale is omitted, the server automatically applies each LoRA's recommended_scale.",
  ];
  if (loras.length > 0) {
    lines.push("Installed LoRA selection guide:");
    for (const item of loras) {
      lines.push(
        `- "${item.id}" (recommended_scale=${item.recommended_scale}, range=${item.scale_range[0]}-${item.scale_range[1]}, modes=${item.modes.join("/")}): ${item.use_when}`
      );
    }
  } else {
    lines.push("Call GET /v1/loras to inspect currently installed LoRAs on online workers.");
  }
  return lines.join("\n");
}
