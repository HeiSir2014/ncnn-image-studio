import fs from "node:fs";
import path from "node:path";
import { FastResizeFilter, Transformer } from "@napi-rs/image";
import { isCompiledBinary, resolveAppRootDir } from "./config";
import { AESTHETICS_DESIGN_SKILL } from "./prompt_skills/aesthetics_skill";
import { resolveImageModelProfile, type ImageModelPromptProfile } from "./prompt_skills/model_profiles";
import { PHYSICS_LOGIC_SKILL } from "./prompt_skills/physics_logic_skill";

const DEFAULT_MODEL = "deepseek-flash";
const MAX_TOKENS = 32768;
const TOOL_NAME = "submit_generation_settings";
const ASPECTS = ["9:16", "2:3", "3:4", "1:1", "4:3", "3:2", "16:9"] as const;
const FOLLOW_REF = "follow_ref";

const ROLE = `# 角色
你是资深 AI 生图提示词工程师、商业视觉导演与修图美学顾问，精通多模态扩散模型（Qwen-Image-2.1、MiniMax H3-Image、FLUX.3 Klein、Z-Image-Turbo）的提示词规律、Midjourney 级艺术指导美学、影视摄影光学、世界常识、物理规律与人体解剖美学。你的任务是把用户的想法改写成直接可用、审美高级、物理自洽、光影扎实、结构清晰的高质量生成参数。`;

function buildInputsSection(profile: ImageModelPromptProfile): string {
  const refDesc =
    profile.maxRefImages > 0
      ? `- 参考图：按顺序附上，每张前面的标签（“${profile.formatRefTag(1)}：”、“${profile.formatRefTag(2)}：”……）就是提示词里指代这张图必须使用的写法（可能没有参考图）`
      : `- 参考图：当前目标模型为纯文生图模型，不支持参考图`;
  return `# 你会收到
- <target_model>：要用的生图模型及其能力
- <current_settings>：用户当前的反向提示词、画面比例，以及是否开启原生透明背景（RGBA）或 ControlNet 结构引导（可能为空）
${refDesc}
- <user_idea>：用户的想法，可能很短、口语化、抽象，也可能已经是一段提示词`;
}

function buildRulesSection(profile: ImageModelPromptProfile): string {
  const r1 = profile.formatRefTag(1);
  const r2 = profile.formatRefTag(2);
  return `# 任务执行与改图边界规则
> **范围约束（防局部改图退化）**：当任务为「局部改图（锁定 ${r1} 画布）」时，美学与细节扩写仅作用于**需要修改或新增的对象与区域**，保持不变的背景/人物/陈设只点名类别、绝不展开扩写。
1. **忠实与意图拆解**：
   - 保留用户要求的每个核心要点（人物、数量、动作、服装、场景、时间光线、风格、画面文字），不加入与意图冲突的新元素；用户要求保持不变的内容一律保持。
   - 若用户输入极短、口语化或偏抽象情绪（如“孤独感”“复古高级感”），按美学范式 Skill 将其转译为具体可拍的视觉叙事与镜头语言，而非堆砌空洞形容词。
   - 特殊模式适配：若 <current_settings> 标明**原生透明背景（RGBA）**，只刻画完整独立的主体与自身光影材质，主体边缘清晰干净、置于纯透明背景上，不写任何环境背景、地面场景或大面积环境投影；若标明**ControlNet 引导**，严格遵循引导图的空间轮廓、景别与姿态，重点丰富材质、服装、光影与细节，不提出与引导图几何矛盾的构图改动。
2. **看图与参考图一致**：有参考图时先仔细看每张图（人物长相、服装、姿势、站位、场景、光线、构图）。提示词里对参考图内容的描述必须与图一致，指代参考图一律严格使用 ${r1}、${r2}……参考图与用户要求矛盾时以用户要求为准，并在 notes 里说明。
3. **任务模式判定与空间定位防错位**：
   - **局部改图**（局部修改、换背景或光线、重绘清晰）：只有当目标位置在原图当前机位中清晰可见且无物理冲突时，才把 ${r1} 作为锁定画布；只写要改的属性，其余概括为与原图保持一致。
   - **跨视角/空间重构或合成**（多人合成、放进新场景、或目标位置在参考图中被遮挡/不可见，例如参考图是车尾视角但用户要求坐进副驾）：**必须明确解除原图构图锁定**，把 ${r1} 降级为“主体外观/材质/环境参考”，主动重新设计合理机位，绝不强行拼接矛盾视角。
   - **空间接触与遮挡关系**：将 ${r2} 放入 ${r1} 时，写清具体接触面、真实物理比例及前后遮挡关系；若参考图上带有红框/箭头等手绘标注，明确说明按标注位置放置并在成图中彻底移除标注线条。
   - **文生图**：按七层视觉脚本架构充分展开完整画面。
4. **克制边界与表达规范**：
   - 只做用户要求的事：不添加未要求的改动，不顺手“清理”用户没提的东西；移除或移动某物时，写清露出来的地方是什么。
   - 画面文字用引号原样逐字写出并写清字体材质与位置；不确定写什么字就不加字，不写容易诱发乱码的泛称。
   - 全程使用肯定句（“保持背景与原图一致”），不写“禁止…”“不要…”；不支持反向提示词的模型直接通过肯定句约束画面。
   - prompt 用流畅自然的一整段描写写完，不分行、不加“主体：”“背景：”“光线：”“镜头：”等冒号小标题，不写画面比例、分辨率或像素数（比例只填 aspect 字段），不写“杰作、8K、超高清”等空洞质量词。`;
}

const WEB_SEARCH_RULE = `# 联网视觉常识检索（deepseek_web_search，按需触发）
- 你已配备服务端联网搜索工具 \`deepseek_web_search\`。
- **何时搜索**：仅当用户输入提到具体的现实世界/流行文化视觉实体，且你对其准确外观特征把握不足时（例如特定动漫/游戏/影视角色造型、具体型号汽车或数码产品外观、真实历史建筑/地标细节、特定朝代/民族小众服饰形制、最新潮流单品或品牌设计），先调用 \`deepseek_web_search\` 核实视觉外观细节，再把查证后的具体形态、配色与材质自然写入提示词，并在 \`notes\` 中简短注明“已联网核实 XXX 外观特征”。
- **何时不搜索**：普通创意、日常场景、常见风格或参考图已给出完整外观的改图，**直接创作，不要触发搜索**以保持极速响应。
- 无论是否搜索，最终都必须调用一次 \`${TOOL_NAME}\` 提交优化结果。`;

const OUTPUT = `# 输出
只通过调用一次工具 ${TOOL_NAME} 提交结果，不要输出其他文字。各字段：
- prompt：改写后的提示词，直接可用，不带标题、引号或解释
- negative_prompt：逗号分隔的短词，写不想要的瑕疵与偏差（若目标模型不支持反向提示词则固定返回空字符串 ""）
- aspect：画面比例。用户写明了比例就照办；没写时按内容选，用户当前比例合理就保留；改图且应保持参考图构图时选 ${FOLLOW_REF}（只在有参考图时可选）
- notes：一到三句中文，说明采用的美学范式、改了什么、补全了哪些关键点（若联网查证了视觉常识请一并简述）`;

function buildSystemPrompt(
  lang: "zh" | "en",
  profile: ImageModelPromptProfile,
  webSearchEnabled: boolean
): string {
  const langRule =
    lang === "en"
      ? "# 语言与篇幅\n`prompt` 与 `negative_prompt` 一律用自然、高信息密度、可直接落地的英文书写，**按题材复杂度控制篇幅，绝不为了凑字数稀释核心主体与文字权重**：\n- **单人特写 / 自然光人像 / 2D 动漫 / 厚涂立绘 / 3D 盲盒 / 九宫格文字海报**：凝练精准（约 **110~220 words**），前 60 words 内必须落定媒介风格、景别主体与画面文字，不强塞多余远景建筑或棚拍套话；\n- **复杂历史电影叙事 / 多主体群像 / 大场景长卷 / FLUX.3 多图编辑全场景 Caption**：充分展开层次（约 **220~420 words**），写透空间、器物纹理、光影物理与镜头光学；\n- **局部微调改图**：聚焦改动区域保持精炼准确。全程单段不换行、不加小标题；画面引号原文原样保留；`notes` 用简洁中文。"
      : "# 语言与篇幅\n`prompt` 与 `negative_prompt` 用中文为主（专有名词、模型英文参考图标记与英文画面文字保留原文），**按题材复杂度严格控制篇幅，绝不为了凑字数稀释核心主体、画风或画面文字权重**：\n- **单人特写 / 写实人像 / 2D 动漫 / 厚涂立绘 / 3D 盲盒 / 九宫格与文字海报**：凝练高密度（约 **180~340 字**），前 **100 字** 内必须落定「准确媒介风格 + 原始景别主体 + 画面文字/网格排布」，严禁堆砌冗长背景建筑或多余棚拍套话；\n- **复杂历史电影叙事 / 多主体群像 / 大场景建筑长卷 / FLUX.3 多图编辑全场景 Caption**：充分展开空间与细节（约 **380~680 字**），写透前中后景、服饰器物微纹理、物理光影链与光学镜头；\n- **局部微调改图**：聚焦改动区域避免重绘不变背景。全程单段自然流畅写完，不分行、不加冒号小标题。";
  const sections = [
    ROLE,
    AESTHETICS_DESIGN_SKILL,
    PHYSICS_LOGIC_SKILL,
    buildInputsSection(profile),
    profile.systemGuide,
    buildRulesSection(profile),
  ];
  if (webSearchEnabled) {
    sections.push(WEB_SEARCH_RULE);
  }
  sections.push(langRule, OUTPUT);
  return sections.join("\n\n");
}

export interface DeepSeekSettings {
  apiKey: string;
  baseUrl: string;
  model: string;
}

export interface OptimizePromptInput {
  prompt: string;
  negativePrompt?: string;
  aspect?: string;
  modelId?: string;
  modelFamily?: string;
  modelLabel?: string;
  /** Output prompt language: "zh" (default) or "en" */
  language?: "zh" | "en";
  /** True when user enabled native RGBA transparent background mode */
  transparent?: boolean;
  /** True when user attached a ControlNet guidance image (depth/canny/pose/clay) */
  hasControlImage?: boolean;
  /** Enable DeepSeek server-side web search tool (deepseek_web_search) for visual common-sense lookup (default: true) */
  enableWebSearch?: boolean;
  /** Data URLs (`data:image/...;base64,...`) */
  refImageDataUrls?: string[];
}

export interface OptimizePromptUsage {
  model: string;
  promptTokens: number;
  completionTokens: number;
  reasoningTokens: number;
  cacheHitTokens: number;
  cacheMissTokens: number;
  totalTokens: number;
  costCny: number;
  durationMs: number;
}

export interface OptimizePromptResult {
  prompt: string;
  negative_prompt: string;
  aspect: string;
  notes: string;
  model_family?: string;
  web_search_enabled?: boolean;
  web_search_used?: boolean;
  usage?: OptimizePromptUsage;
}

function readEnvFileIntoMap(filePath: string, out: Record<string, string>): void {
  if (!fs.existsSync(filePath)) return;
  try {
    const text = fs.readFileSync(filePath, "utf8");
    for (const rawLine of text.split(/\r?\n/)) {
      const line = rawLine.trim();
      if (!line || line.startsWith("#")) continue;
      const eq = line.indexOf("=");
      if (eq <= 0) continue;
      const key = line.slice(0, eq).trim();
      let val = line.slice(eq + 1).trim();
      if ((val.startsWith('"') && val.endsWith('"')) || (val.startsWith("'") && val.endsWith("'"))) {
        val = val.slice(1, -1);
      }
      if (!(key in out)) out[key] = val;
    }
  } catch {
    // ignore
  }
}

function getEnvReadCandidates(): string[] {
  const list: string[] = [];
  if (process.env.QI_DATA_DIR?.trim()) {
    list.push(path.resolve(process.env.QI_DATA_DIR.trim(), ".env"));
  }
  const appRoot = resolveAppRootDir();
  list.push(path.join(appRoot, "server", ".env"), path.join(appRoot, ".env"));
  if (!isCompiledBinary()) {
    list.push(
      path.resolve(import.meta.dir, "..", ".env"),
      path.resolve(import.meta.dir, "..", "..", ".env"),
      path.resolve(import.meta.dir, "..", "..", "..", ".env")
    );
  }
  return list;
}

export function loadDeepSeekSettings(): DeepSeekSettings | null {
  const fileEnv: Record<string, string> = {};
  for (const p of getEnvReadCandidates()) readEnvFileIntoMap(p, fileEnv);

  const apiKey = (process.env.DEEPSEEK_API_KEY ?? fileEnv.DEEPSEEK_API_KEY ?? "").trim();
  if (!apiKey) return null;
  const baseUrl = (process.env.DEEPSEEK_API_BASEURL ?? fileEnv.DEEPSEEK_API_BASEURL ?? "https://api.deepseek.com")
    .trim()
    .replace(/\/+$/, "");
  const model = (process.env.DEEPSEEK_MODEL ?? fileEnv.DEEPSEEK_MODEL ?? DEFAULT_MODEL).trim();
  return { apiKey, baseUrl, model };
}

function maskSecret(key: string): string {
  if (!key) return "";
  if (key.length <= 8) return "••••";
  return `${key.slice(0, 4)}••••${key.slice(-4)}`;
}

export function getMaskedDeepSeekSettings(): {
  configured: boolean;
  maskedKey: string;
  baseUrl: string;
  model: string;
} {
  const fileEnv: Record<string, string> = {};
  for (const p of getEnvReadCandidates()) readEnvFileIntoMap(p, fileEnv);

  const apiKey = (process.env.DEEPSEEK_API_KEY ?? fileEnv.DEEPSEEK_API_KEY ?? "").trim();
  const baseUrl = (process.env.DEEPSEEK_API_BASEURL ?? fileEnv.DEEPSEEK_API_BASEURL ?? "https://api.deepseek.com")
    .trim()
    .replace(/\/+$/, "");
  const model = (process.env.DEEPSEEK_MODEL ?? fileEnv.DEEPSEEK_MODEL ?? DEFAULT_MODEL).trim();
  return {
    configured: Boolean(apiKey),
    maskedKey: maskSecret(apiKey),
    baseUrl,
    model,
  };
}

function upsertEnvKeys(envPath: string, updates: Record<string, string | null>): void {
  const existingLines = fs.existsSync(envPath)
    ? fs.readFileSync(envPath, "utf8").split(/\r?\n/)
    : [];
  const remaining = new Map<string, string | null>(Object.entries(updates));
  const nextLines: string[] = [];

  for (const line of existingLines) {
    const trimmed = line.trim();
    const eq = trimmed.indexOf("=");
    if (trimmed && !trimmed.startsWith("#") && eq > 0) {
      const k = trimmed.slice(0, eq).trim();
      if (remaining.has(k)) {
        const val = remaining.get(k);
        remaining.delete(k);
        if (val !== null) {
          nextLines.push(`${k}=${val}`);
        }
        continue;
      }
    }
    nextLines.push(line);
  }

  for (const [k, val] of remaining.entries()) {
    if (val !== null) {
      nextLines.push(`${k}=${val}`);
    }
  }

  const content = nextLines.join("\n").replace(/\n+$/, "") + "\n";
  fs.mkdirSync(path.dirname(envPath), { recursive: true });
  fs.writeFileSync(envPath, content, "utf8");
}

export function saveDeepSeekSettings(patch: {
  apiKey?: string;
  clearApiKey?: boolean;
  baseUrl?: string;
  model?: string;
}): ReturnType<typeof getMaskedDeepSeekSettings> {
  const appRoot = resolveAppRootDir();
  const envPath = process.env.QI_DATA_DIR?.trim()
    ? path.resolve(process.env.QI_DATA_DIR.trim(), ".env")
    : isCompiledBinary()
      ? path.join(appRoot, ".env")
      : path.resolve(import.meta.dir, "..", ".env");
  const updates: Record<string, string | null> = {};

  if (patch.clearApiKey) {
    updates.DEEPSEEK_API_KEY = null;
    delete process.env.DEEPSEEK_API_KEY;
  } else if (typeof patch.apiKey === "string" && patch.apiKey.trim()) {
    const cleanKey = patch.apiKey.trim().replace(/[\r\n]/g, "");
    updates.DEEPSEEK_API_KEY = cleanKey;
    process.env.DEEPSEEK_API_KEY = cleanKey;
  }

  if (typeof patch.baseUrl === "string") {
    const cleanUrl = patch.baseUrl.trim().replace(/[\r\n]/g, "").replace(/\/+$/, "");
    if (cleanUrl) {
      if (!/^https?:\/\//i.test(cleanUrl)) {
        throw new Error("Base URL 必须以 http:// 或 https:// 开头");
      }
      updates.DEEPSEEK_API_BASEURL = cleanUrl;
      process.env.DEEPSEEK_API_BASEURL = cleanUrl;
    } else {
      updates.DEEPSEEK_API_BASEURL = null;
      delete process.env.DEEPSEEK_API_BASEURL;
    }
  }

  if (typeof patch.model === "string") {
    const cleanModel = patch.model.trim().replace(/[\r\n]/g, "");
    if (cleanModel) {
      updates.DEEPSEEK_MODEL = cleanModel;
      process.env.DEEPSEEK_MODEL = cleanModel;
    } else {
      updates.DEEPSEEK_MODEL = null;
      delete process.env.DEEPSEEK_MODEL;
    }
  }

  if (Object.keys(updates).length > 0) {
    upsertEnvKeys(envPath, updates);
    if (patch.clearApiKey) {
      const rootEnvPath = path.join(appRoot, ".env");
      if (fs.existsSync(rootEnvPath)) {
        upsertEnvKeys(rootEnvPath, { DEEPSEEK_API_KEY: null });
      }
    }
  }
  return getMaskedDeepSeekSettings();
}

function buildToolSpec(hasRefs: boolean, profile: ImageModelPromptProfile, strict = true) {
  const allowedAspects = hasRefs ? [...ASPECTS, FOLLOW_REF] : [...ASPECTS];
  return {
    type: "function",
    function: {
      name: TOOL_NAME,
      description: `提交为 ${profile.displayName} 优化后的提示词参数。只调用一次。`,
      ...(strict ? { strict: true } : {}),
      parameters: {
        type: "object",
        properties: {
          prompt: { type: "string", description: "改写后的提示词，直接可用" },
          negative_prompt: {
            type: "string",
            description: profile.supportsNegativePrompt
              ? "逗号分隔的反向提示词"
              : "当前模型不支持反向提示词，固定返回空字符串",
          },
          aspect: {
            type: "string",
            enum: allowedAspects,
            description: `画面比例；${FOLLOW_REF} 表示跟随第 1 张参考图的比例`,
          },
          notes: { type: "string", description: "一到三句中文：美学范式、改了什么、需要注意什么" },
        },
        required: ["prompt", "negative_prompt", "aspect", "notes"],
        additionalProperties: false,
      },
    },
  };
}

function normalizeAspectInput(raw?: string): string {
  const val = (raw ?? "").trim();
  if (!val) return "1:1";
  if ((ASPECTS as readonly string[]).includes(val) || val === FOLLOW_REF) return val;
  const m = val.match(/^(\d+)\s*[xX×]\s*(\d+)$/);
  if (m) {
    const w = Number(m[1]);
    const h = Number(m[2]);
    if (w > 0 && h > 0) {
      const target = w / h;
      let best: string = "1:1";
      let bestDiff = Infinity;
      for (const a of ASPECTS) {
        const [aw, ah] = a.split(":").map(Number);
        const diff = Math.abs(target - aw / ah);
        if (diff < bestDiff) {
          bestDiff = diff;
          best = a;
        }
      }
      return best;
    }
  }
  return val;
}

function buildMessages(
  input: OptimizePromptInput,
  lang: "zh" | "en",
  profile: ImageModelPromptProfile,
  webSearchEnabled: boolean
) {
  const refs = profile.maxRefImages > 0 ? (input.refImageDataUrls ?? []).slice(0, profile.maxRefImages) : [];
  const aspectLabel = normalizeAspectInput(input.aspect);
  const modelName = input.modelLabel || profile.displayName;
  const settingLines = [
    profile.supportsNegativePrompt
      ? `反向提示词：${input.negativePrompt?.trim() || "（空）"}`
      : "反向提示词：当前模型不支持反向提示词（请固定输出空字符串）",
    `画面比例：${aspectLabel}`,
  ];
  if (input.transparent && profile.supportsTransparent) {
    settingLines.push("背景模式：原生透明背景（RGBA），仅刻画完整独立的主体与自身光影，背景保持纯透明");
  }
  if (input.hasControlImage && profile.supportsControlNet) {
    settingLines.push("结构引导：已启用 ControlNet 引导图，请严格遵循引导图的构图轮廓与姿态");
  }
  const head = [
    `<target_model>${modelName} (family=${profile.family})</target_model>`,
    `<current_settings>`,
    ...settingLines,
    `</current_settings>`,
    refs.length > 0
      ? `附上 ${refs.length} 张参考图，依次是 ${refs.map((_, i) => profile.formatRefTag(i + 1)).join("、")}。`
      : "没有参考图（文生图）。",
  ].join("\n");
  const idea = `<user_idea>\n${input.prompt.trim()}\n</user_idea>`;

  const systemMsg = { role: "system", content: buildSystemPrompt(lang, profile, webSearchEnabled) };
  if (refs.length === 0) {
    return [systemMsg, { role: "user", content: `${head}\n${idea}` }];
  }
  const parts: Array<Record<string, unknown>> = [{ type: "text", text: head }];
  refs.forEach((url, idx) => {
    parts.push({ type: "text", text: `${profile.formatRefTag(idx + 1)}：` });
    parts.push({ type: "image_url", image_url: { url } });
  });
  parts.push({ type: "text", text: idea });
  return [systemMsg, { role: "user", content: parts }];
}

function parseChoice(reply: any, hasRefs: boolean, profile: ImageModelPromptProfile): OptimizePromptResult {
  const choice = reply?.choices?.[0];
  if (!choice) throw new Error("DeepSeek 返回中缺少 choices");
  if (choice.finish_reason === "length") {
    throw new Error(`DeepSeek 回复超过 max_tokens=${MAX_TOKENS} 被截断`);
  }
  const calls = (choice.message?.tool_calls ?? []).filter(
    (c: any) => c?.function?.name === TOOL_NAME
  );
  if (calls.length === 0) {
    throw new Error(`DeepSeek 未调用 ${TOOL_NAME}：${String(choice.message?.content ?? "").slice(0, 120)}`);
  }
  let args: any;
  try {
    args = JSON.parse(calls[0].function.arguments);
  } catch (e) {
    throw new Error(`工具参数不是合法 JSON：${e instanceof Error ? e.message : String(e)}`);
  }
  let prompt = String(args?.prompt ?? "").trim();
  if (!prompt) throw new Error("优化结果中的 prompt 为空");
  if (profile.family === "ideogram") {
    const cleaned = prompt.replace(/^```(?:json)?\s*/i, "").replace(/\s*```$/, "").trim();
    if (cleaned.startsWith("{") && cleaned.endsWith("}")) {
      try {
        const parsed = JSON.parse(cleaned);
        if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
          delete parsed.aspect_ratio;
          delete parsed.target_canvas;
          const elements = parsed.compositional_deconstruction?.elements;
          if (Array.isArray(elements)) {
            for (const el of elements) {
              if (el && typeof el === "object") delete el.bbox;
            }
          }
          prompt = JSON.stringify(parsed);
        }
      } catch {
        // Keep raw prompt if not valid JSON
      }
    }
  }
  const allowed = new Set<string>(hasRefs ? [...ASPECTS, FOLLOW_REF] : [...ASPECTS]);
  const aspect = allowed.has(String(args?.aspect)) ? String(args.aspect) : hasRefs ? FOLLOW_REF : "1:1";
  return {
    prompt,
    negative_prompt: profile.supportsNegativePrompt ? String(args?.negative_prompt ?? "").trim() : "",
    aspect,
    notes: String(args?.notes ?? "").trim(),
    model_family: profile.family,
  };
}

async function callDeepSeek(
  settings: DeepSeekSettings,
  body: Record<string, unknown>,
  timeoutMs = 60_000
): Promise<any> {
  const res = await fetch(`${settings.baseUrl}/chat/completions`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${settings.apiKey}`,
    },
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(timeoutMs),
  });
  const text = await res.text();
  let data: any;
  try {
    data = JSON.parse(text);
  } catch {
    throw new Error(`DeepSeek 返回非 JSON (${res.status})：${text.slice(0, 240)}`);
  }
  if (!res.ok) {
    throw new Error(`DeepSeek 返回 ${res.status}：${JSON.stringify(data).slice(0, 260)}`);
  }
  return data;
}

function extractUsage(reply: any, model: string): OptimizePromptUsage {
  const u = reply?.usage ?? {};
  const promptTokens = Math.max(0, Number(u.prompt_tokens ?? 0) || 0);
  const completionTokens = Math.max(0, Number(u.completion_tokens ?? 0) || 0);
  const reasoningTokens = Math.max(
    0,
    Number(u.completion_tokens_details?.reasoning_tokens ?? u.reasoning_tokens ?? 0) || 0
  );
  const cacheHitTokens = Math.max(
    0,
    Number(u.prompt_cache_hit_tokens ?? u.prompt_tokens_details?.cached_tokens ?? 0) || 0
  );
  const cacheMissTokens =
    u.prompt_cache_miss_tokens != null
      ? Math.max(0, Number(u.prompt_cache_miss_tokens) || 0)
      : Math.max(0, promptTokens - cacheHitTokens);
  const totalTokens = Math.max(promptTokens + completionTokens, Number(u.total_tokens ?? 0) || 0);
  // DeepSeek official API reference pricing (CNY per 1M tokens):
  // cache hit input: ¥0.2 / 1M, cache miss input: ¥2.0 / 1M, output: ¥3.0 / 1M
  const costCny =
    (cacheHitTokens * 0.2 + cacheMissTokens * 2.0 + completionTokens * 3.0) / 1_000_000;
  return {
    model: String(reply?.model || model),
    promptTokens,
    completionTokens,
    reasoningTokens,
    cacheHitTokens,
    cacheMissTokens,
    totalTokens,
    costCny: Math.round(costCny * 1_000_000) / 1_000_000,
    durationMs: 0,
  };
}

function mergeUsage(a: OptimizePromptUsage, b: OptimizePromptUsage): OptimizePromptUsage {
  const promptTokens = a.promptTokens + b.promptTokens;
  const completionTokens = a.completionTokens + b.completionTokens;
  const reasoningTokens = a.reasoningTokens + b.reasoningTokens;
  const cacheHitTokens = a.cacheHitTokens + b.cacheHitTokens;
  const cacheMissTokens = a.cacheMissTokens + b.cacheMissTokens;
  const totalTokens = a.totalTokens + b.totalTokens;
  const costCny = Math.round((a.costCny + b.costCny) * 1_000_000) / 1_000_000;
  return {
    model: b.model || a.model,
    promptTokens,
    completionTokens,
    reasoningTokens,
    cacheHitTokens,
    cacheMissTokens,
    totalTokens,
    costCny,
    durationMs: a.durationMs + b.durationMs,
  };
}

export async function optimizePromptWithDeepSeek(input: OptimizePromptInput): Promise<OptimizePromptResult> {
  if (!input.prompt || !input.prompt.trim()) {
    throw new Error("请先输入一点想法再点击优化");
  }
  const settings = loadDeepSeekSettings();
  if (!settings) {
    throw new Error("未配置 DEEPSEEK_API_KEY（请在项目根目录 .env 中设置 DEEPSEEK_API_KEY）");
  }
  const t0 = performance.now();
  const profile = resolveImageModelProfile({
    modelFamily: input.modelFamily,
    modelId: input.modelId,
    modelLabel: input.modelLabel,
  });
  const hasRefs = profile.maxRefImages > 0 && (input.refImageDataUrls?.length ?? 0) > 0;
  const lang = input.language === "en" ? "en" : "zh";
  // DeepSeek server-side web search tool (`deepseek_web_search`) requires `deepseek-flash`.
  const webSearchEnabled =
    input.enableWebSearch !== false && settings.model.toLowerCase().includes("deepseek-flash");
  const msgs = buildMessages(input, lang, profile, webSearchEnabled);
  // DeepSeek rejects `strict: true` on function tools when combined with `deepseek_web_search`.
  const pass1SubmitTool = buildToolSpec(hasRefs, profile, !webSearchEnabled);
  const strictSubmitTool = buildToolSpec(hasRefs, profile, true);
  const pass1Tools: Array<Record<string, unknown>> = webSearchEnabled
    ? [{ type: "deepseek_web_search" }, pass1SubmitTool]
    : [pass1SubmitTool];
  const baseBody = {
    model: settings.model,
    messages: msgs,
    max_tokens: MAX_TOKENS,
    stream: false,
  };

  // Pass 1: thinking mode + tool_choice=auto (never force tool_choice alongside deepseek_web_search)
  let first: any;
  let usage1: OptimizePromptUsage | null = null;
  let reason1 = "";
  try {
    first = await callDeepSeek(
      settings,
      { ...baseBody, tools: pass1Tools, tool_choice: "auto" },
      webSearchEnabled ? 90_000 : 60_000
    );
    usage1 = extractUsage(first, settings.model);
    const res = parseChoice(first, hasRefs, profile);
    const serverToolSearch = Number(first?.usage?.server_tool_use?.tool_search ?? 0) || 0;
    res.web_search_enabled = webSearchEnabled;
    res.web_search_used = serverToolSearch > 0;
    res.usage = { ...usage1, durationMs: Math.round(performance.now() - t0) };
    return res;
  } catch (err1) {
    reason1 = err1 instanceof Error ? err1.message : String(err1);
    // Pass 2: fallback without web search + disable thinking + force submit tool
    const fallbackMsgs = webSearchEnabled ? buildMessages(input, lang, profile, false) : msgs;
    const second = await callDeepSeek(settings, {
      ...baseBody,
      messages: fallbackMsgs,
      tools: [strictSubmitTool],
      thinking: { type: "disabled" },
      tool_choice: { type: "function", function: { name: TOOL_NAME } },
    });
    const usage2 = usage1
      ? mergeUsage(usage1, extractUsage(second, settings.model))
      : extractUsage(second, settings.model);
    try {
      const res = parseChoice(second, hasRefs, profile);
      res.web_search_enabled = false;
      res.web_search_used = false;
      res.usage = { ...usage2, durationMs: Math.round(performance.now() - t0) };
      return res;
    } catch (err2) {
      const reason2 = err2 instanceof Error ? err2.message : String(err2);
      throw new Error(`DeepSeek 两次优化均未返回合规结构（第一次：${reason1}；第二次：${reason2}）`);
    }
  }
}

export function isIdeogramJsonPrompt(prompt: string): boolean {
  const trimmed = prompt.trim();
  if (!trimmed.startsWith("{") || !trimmed.endsWith("}")) return false;
  try {
    const parsed = JSON.parse(trimmed);
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return false;
    return (
      "instruction_caption" in parsed ||
      "compositional_deconstruction" in parsed ||
      "high_level_description" in parsed ||
      "caption" in parsed
    );
  } catch {
    return false;
  }
}

async function refBufferToCompactDataUrl(buf: Buffer): Promise<string> {
  try {
    const tr = Transformer.once(buf);
    const meta = await tr.metadata();
    if (meta.orientation && meta.orientation > 1) {
      tr.rotate();
    }
    if (meta.width > 768) {
      tr.fastResize({ width: 768, filter: FastResizeFilter.Bilinear });
    }
    const jpg = await tr.jpeg(82);
    return `data:image/jpeg;base64,${Buffer.from(jpg).toString("base64")}`;
  } catch {
    const isPng = buf.length >= 4 && buf[0] === 0x89 && buf[1] === 0x50 && buf[2] === 0x4e && buf[3] === 0x47;
    const isWebp = buf.length >= 12 && buf.subarray(0, 4).toString("ascii") === "RIFF" && buf.subarray(8, 12).toString("ascii") === "WEBP";
    const mime = isPng ? "image/png" : isWebp ? "image/webp" : "image/jpeg";
    return `data:${mime};base64,${buf.toString("base64")}`;
  }
}

export interface AutoFormatIdeogramInput {
  prompt: string;
  modelId: string;
  modelLabel?: string;
  refBuffers?: Buffer[];
  width?: number;
  height?: number;
  onUsage?: (usage: OptimizePromptUsage, refCount: number, errorMessage?: string) => void;
  onWarn?: (message: string) => void;
}

/**
 * Automatically converts natural-language prompts into Ideogram 4.6's native minified JSON
 * caption (`compositional_deconstruction` for T2I, `instruction_caption` for editing) via
 * DeepSeek Flash when `DEEPSEEK_API_KEY` is configured.
 * - Already-JSON Ideogram prompts pass through immediately with zero LLM overhead.
 * - Set `IDEOGRAM_AUTO_JSON=0` to disable automatic conversion.
 * - Gracefully falls back to the original prompt if DeepSeek is unavailable or errors out.
 */
export async function autoFormatIdeogramPromptIfNeeded(
  input: AutoFormatIdeogramInput
): Promise<{ prompt: string; autoFormatted: boolean; durationMs?: number }> {
  const raw = input.prompt.trim();
  if (!raw || process.env.IDEOGRAM_AUTO_JSON === "0" || isIdeogramJsonPrompt(raw)) {
    return { prompt: input.prompt, autoFormatted: false };
  }
  if (!loadDeepSeekSettings()) {
    return { prompt: input.prompt, autoFormatted: false };
  }
  const refs = (input.refBuffers ?? []).slice(0, 10);
  const t0 = performance.now();
  try {
    const refImageDataUrls =
      refs.length > 0 ? await Promise.all(refs.map((b) => refBufferToCompactDataUrl(b))) : undefined;
    const aspect =
      refs.length > 0
        ? FOLLOW_REF
        : input.width && input.height
          ? `${input.width}x${input.height}`
          : "1:1";
    const result = await optimizePromptWithDeepSeek({
      prompt: raw,
      aspect,
      refImageDataUrls,
      language: "en",
      modelFamily: "ideogram",
      modelId: input.modelId,
      modelLabel: input.modelLabel,
      enableWebSearch: false,
    });
    if (result.usage) {
      input.onUsage?.(result.usage, refs.length);
    }
    if (isIdeogramJsonPrompt(result.prompt)) {
      return {
        prompt: result.prompt,
        autoFormatted: true,
        durationMs: result.usage?.durationMs ?? Math.round(performance.now() - t0),
      };
    }
    return { prompt: input.prompt, autoFormatted: false };
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    input.onWarn?.(`Ideogram auto-JSON fallback to raw prompt: ${msg}`);
    input.onUsage?.(
      {
        model: loadDeepSeekSettings()?.model ?? DEFAULT_MODEL,
        promptTokens: 0,
        completionTokens: 0,
        reasoningTokens: 0,
        cacheHitTokens: 0,
        cacheMissTokens: 0,
        totalTokens: 0,
        costCny: 0,
        durationMs: Math.round(performance.now() - t0),
      },
      refs.length,
      msg
    );
    return { prompt: input.prompt, autoFormatted: false };
  }
}

// ==================== VIDEO PROMPT OPTIMIZER (MiniMax H3-Video) ====================

const VIDEO_TOOL_NAME = "submit_video_prompt";
const VIDEO_CRITIC_TOOL_NAME = "submit_video_prompt_review";

export const H3_SIX_SECTION_PROMPT_GUIDE = [
  "Camera: 35mm lens, medium shot at eye level, steady active dolly push-in following the subject's motion.",
  "Scene & Lighting: Warm afternoon sunlight streaming through wooden window panes, floating dust motes in depth, natural 35mm film grain.",
  "Action: Starting immediately from frame 0, the person from <Picture 1> turns briskly toward the desk, lifts the chalk already held in their right hand, and writes decisively across the slate board as sleeves shift naturally.",
  "Dialogue: The woman from <Picture 1> speaks in the voice of <Audio 1> with clear, composed cadence: <d>[Chinese] 今天这一课，我们继续。</d>",
  "Soundscape: Crisp chalk scraping across slate, subtle fabric rustle, wooden floorboards creaking faintly, distant courtyard breeze.",
  "Music: None. Pure natural room acoustics and realistic diegetic foley only.",
].join("\n");

const VIDEO_ROLE = `# 角色
你是资深电影导演、分镜师与声音设计师，精通 MiniMax H3-Video（Pika 6-Step Ref2VA 与 Native 8-Step T2VA/FL2VA/Ref2VA + RelayVSR 2x 1080P，原生 48kHz 立体声音画同步）的提示词规律。你的任务是把用户的分镜想法（或上一版提示词 + 修改意见）改写为**可直接喂给 H3-Video、零冻帧、零服装冲突、台词精准卡点、声画严格同步**的高质量单镜头提示词。`;

const VIDEO_GUIDE = `# MiniMax H3-Video 六段式最佳实践（必须严格遵守）
1. **固定六段式结构（英文模式强制使用，中文模式对应六段）**：
   - \`Camera:\`（焦段如 35mm/50mm、景别、机位高度、单一明确的积极运镜轨迹）
   - \`Scene & Lighting:\`（材质、光源方向、色温、空气微粒/景深层次）
   - \`Action:\`（**第 0 帧立即起动**的连续动作起承转合，精确到眼神、手势与道具物理轨迹；动作中用到的道具必须假定首帧已在手）
   - \`Dialogue:\`（中文对白必须严格包裹在 \`<d>[Chinese] 台词原文</d>\` 中；若启用参考音色则绑定 \`<Audio 1>\`；若本镜头无台词，**必须显式写闭口静默**，如 \`Silent. The subject keeps lips closed in quiet focus.\`）
   - \`Soundscape:\`（与画面严格因果同步的环境底噪 + 动作拟音）
   - \`Music:\`（默认固定写 \`None. Pure natural room acoustics and realistic diegetic foley only.\`，避免 H3 生成杂乱背景音乐破坏后期调音）
2. **硬性红线（违背必致翻车）**：
   - **禁止慢动作副词**：严禁使用 \`slowly / gently / softly / smoothly / gradually\`（及中文“缓缓/慢慢/轻轻”），这些词在 H3 Pika 6-Step / 8-Step 上极易诱发画面冻住变成幻灯片！改用积极动词与具体节奏（如 \`steady dolly push-in\`, \`turns briskly\`, \`lifts decisively\`）。
   - **禁止否定句**：严禁使用 \`no / without / do not / never\` 描述画面（仅 \`Music: None.\` 例外），所有视觉要求一律写正向存在。
   - **Ref2VA / FL2VA 禁止重述服装与外貌**：当附带参考图或首帧时，**严禁重复描写人物穿什么衣服、发型或长相**（重写会与 \`<Picture 1>\` 打架诱发漂移），一律用 \`<Picture 1>\`、\`<Picture 2>\` 指代人物与锚点，把篇幅 100% 留给动作、表情、运镜与声音。
3. **帧数与台词配速控制（24fps）**：
   - 73 帧（约 3.0s）：1 个完整连续动作 + 最多 ~10–12 个中文字；
   - 88 帧（约 3.7s）：1~2 个连贯动作 + 最多 ~14–16 个中文字；
   - 124 帧（约 5.2s）：完整起承转合 + 最多 ~18–22 个中文字；
   - 严禁把超长台词硬塞进短镜头导致口型崩坏或语速畸变。
4. **多轮精修与接戏规则**：
   - 若请求提供了 \`<previous_prompt>\` 与 \`<user_feedback>\`，**在保留原稿合规结构与未提及细节的前提下，精准落实用户修改意见**，不要无故推翻整场戏；
   - 若请求提供了 \`<prev_shot_summary>\`，确保本镜头的视线方向、光影方向、动作衔接与情绪与上一镜头自然顺接。`;

export interface OptimizeVideoPromptInput {
  prompt: string;
  model?: "minimax-h3-video" | "minimax-h3-video-pika6" | string;
  mode?: "t2va" | "fl2va" | "ref2va";
  frames?: number;
  resolution?: string;
  language?: "zh" | "en";
  firstFrameDataUrl?: string;
  lastFrameDataUrl?: string;
  refImageDataUrls?: string[];
  hasRefAudio?: boolean;
  /** Stateless multi-turn refinement: previous prompt draft to refine */
  previousPrompt?: string;
  /** Stateless multi-turn refinement: specific user/agent feedback for this round */
  feedback?: string;
  /** Optional summary of the preceding shot for cross-shot continuity */
  prevShotSummary?: string;
  /** Optional server-side 2-pass agent self-audit (Draft -> Critic -> Polish) */
  agentReview?: boolean;
}

export interface RecommendedVideoParams {
  model: "minimax-h3-video" | "minimax-h3-video-pika6";
  mode: "t2va" | "fl2va" | "ref2va";
  width: number;
  height: number;
  output_resolution: string;
  frames: number;
  duration_sec: number;
  steps: number;
  sampler: "lcm" | "res_multistep";
  vsr_2x: boolean;
  vsr_detail: number;
  estimated_seconds_rtx4070tis: number;
}

export interface OptimizeVideoPromptResult {
  prompt: string;
  camera_move: string;
  audio_summary: string;
  notes: string;
  warnings: string[];
  critic_issues?: string[];
  recommended_params: RecommendedVideoParams;
  usage?: OptimizePromptUsage;
}

/**
 * Zero-cost (<1ms) deterministic H3-Video prompt linter.
 * Always runs on every response so both external Agents and Studio UI get immediate,
 * actionable warnings without paying for an extra LLM round unless desired.
 */
export function auditH3VideoPrompt(
  prompt: string,
  opts: {
    mode?: "t2va" | "fl2va" | "ref2va";
    frames?: number;
    language?: "zh" | "en";
    hasRefImages?: boolean;
    hasRefAudio?: boolean;
  } = {}
): string[] {
  const warnings: string[] = [];
  const text = prompt.trim();
  const mode = opts.mode ?? "t2va";
  const frames = Math.max(24, Math.min(362, Math.round(opts.frames ?? 73)));
  const durationSec = frames / 24;
  const lang = opts.language ?? "en";

  // 1. Slow/freeze adverbs
  const slowMatches = text.match(/\b(slowly|gently|softly|smoothly|gradually)\b/gi);
  if (slowMatches && slowMatches.length > 0) {
    const uniq = [...new Set(slowMatches.map((s) => s.toLowerCase()))].join(", ");
    warnings.push(`检测到易诱发冻帧的慢速副词 (${uniq})，建议改为积极动词与明确运动节奏。`);
  }

  // 2. Negative phrasing (excluding "Music: None")
  const textWithoutMusicNone = text.replace(/Music:\s*None\.?/gi, "");
  const negMatches = textWithoutMusicNone.match(/\b(do not|don't|without|never|no longer)\b/gi);
  if (negMatches && negMatches.length > 0) {
    const uniq = [...new Set(negMatches.map((s) => s.toLowerCase()))].join(", ");
    warnings.push(`检测到否定句表达 (${uniq})，H3 扩散模型对否定词易反向生成，建议改为正向视觉描述。`);
  }

  // 3. Ref2VA missing <Picture 1>
  if (mode === "ref2va" && opts.hasRefImages && !/<Picture\s+1>/i.test(text)) {
    warnings.push("Ref2VA 模式附带了参考图，但提示词中未引用 <Picture 1>，可能导致人物/场景漂移。");
  }

  // 4. Dialogue extraction & pacing check
  const dialogueBlocks = [...text.matchAll(/<d>\s*(?:\[[^\]]+\])?\s*([\s\S]*?)<\/d>/gi)];
  let totalZhChars = 0;
  for (const m of dialogueBlocks) {
    const zh = (m[1] || "").match(/[\u4e00-\u9fff]/g);
    totalZhChars += zh ? zh.length : 0;
  }
  const maxSafeZhChars = Math.max(6, Math.round(durationSec * 4.2));
  if (totalZhChars > maxSafeZhChars) {
    warnings.push(
      `对白偏长（约 ${totalZhChars} 个中文字，${durationSec.toFixed(1)}s 镜头建议 ≤ ${maxSafeZhChars} 字），可能导致语速过快或口型不稳。`
    );
  }

  // 5. Unwrapped Chinese characters in English 6-section prompt
  if (lang === "en") {
    const stripped = text.replace(/<d>[\s\S]*?<\/d>/gi, "");
    if (/[\u4e00-\u9fff]/.test(stripped)) {
      warnings.push("英文提示词中存在未被 <d>[Chinese] ...</d> 包裹的中文字符，建议将非对白描述全部写成英文。");
    }
    const missingSections = ["Camera:", "Scene & Lighting:", "Action:", "Dialogue:", "Soundscape:", "Music:"].filter(
      (sec) => !new RegExp(`(^|\\n)\\s*${sec.replace("&", "\\&")}`, "i").test(text)
    );
    if (missingSections.length > 0) {
      warnings.push(`六段式结构缺少分段标题：${missingSections.join(", ")}。`);
    }
  }

  // 6. Reference audio binding
  if (opts.hasRefAudio && dialogueBlocks.length > 0 && !/<Audio\s+1>/i.test(text)) {
    warnings.push("已指定参考音色但对白中未写 <Audio 1> 绑定，音色克隆可能不生效。");
  }

  // 7. Multi-speaker chorus / unison recitation caution
  if (/\b(chorus|in unison|chanting together|reciting together)\b|齐声|合唱|一起朗诵/i.test(text)) {
    warnings.push("检测到多人齐声/合唱场景：H3 原生多声部人声易出现失真，建议静音出片后用独立 TTS 多轨叠层配音。");
  }

  return warnings;
}

export function buildRecommendedVideoParams(input: OptimizeVideoPromptInput): RecommendedVideoParams {
  const mode: "t2va" | "fl2va" | "ref2va" =
    input.mode === "fl2va" || input.mode === "ref2va" ? input.mode : "t2va";
  const wantsPika =
    input.model === "minimax-h3-video-pika6" ||
    (!input.model && mode === "ref2va");
  const model: "minimax-h3-video" | "minimax-h3-video-pika6" =
    wantsPika && mode === "ref2va" ? "minimax-h3-video-pika6" : "minimax-h3-video";
  const frames = Math.max(24, Math.min(362, Math.round(input.frames ?? 73)));

  let width = 896;
  let height = 512;
  if (input.resolution && input.resolution.includes("x")) {
    const [w, h] = input.resolution.split("x").map(Number);
    if (Number.isFinite(w) && Number.isFinite(h) && w >= 256 && h >= 256) {
      width = Math.round(w / 32) * 32;
      height = Math.round(h / 32) * 32;
    }
  }
  const steps = model === "minimax-h3-video-pika6" ? 6 : 8;
  const sampler = model === "minimax-h3-video-pika6" ? "lcm" : "res_multistep";
  const baseSec = model === "minimax-h3-video-pika6" ? 81 : 105;
  const estSec = Math.round(baseSec * (frames / 73) * ((width * height) / (896 * 512)));

  return {
    model,
    mode,
    width,
    height,
    output_resolution: `${width * 2}x${height * 2}`,
    frames,
    duration_sec: Math.round((frames / 24) * 100) / 100,
    steps,
    sampler,
    vsr_2x: true,
    vsr_detail: 1.0,
    estimated_seconds_rtx4070tis: Math.max(30, estSec),
  };
}

function buildVideoSystemPrompt(lang: "zh" | "en"): string {
  const langRule =
    lang === "en"
      ? `# 输出格式与语言（推荐 H3 六段式英文）\n\`prompt\` 必须严格按六段换行格式输出（每段以 \`Camera:\` / \`Scene & Lighting:\` / \`Action:\` / \`Dialogue:\` / \`Soundscape:\` / \`Music:\` 开头），总长约 **140~280 words**，高信息密度且零废话；中文台词严格包裹在 \`<d>[Chinese] ...</d>\` 内；\`camera_move\`、\`audio_summary\`、\`notes\` 用简洁中文。`
      : `# 输出格式与语言（中文六段式）\n\`prompt\` 按六段换行格式输出（\`镜头：\` / \`场景与光影：\` / \`动作：\` / \`对白：\` / \`声景：\` / \`音乐：无，仅保留自然环境声与动作拟音。\`），总长约 **220~480 字**，禁用“缓缓/慢慢/轻轻”等慢动作词，中文台词仍建议用 \`<d>[Chinese] ...</d>\` 包裹以便 H3 精准对齐口型。`;
  const outputRule = `# 输出\n只调用一次工具 ${VIDEO_TOOL_NAME} 提交结果，不要输出其他文字。`;
  return [VIDEO_ROLE, VIDEO_GUIDE, PHYSICS_LOGIC_SKILL, langRule, outputRule].join("\n\n");
}

function buildVideoToolSpec() {
  return {
    type: "function",
    function: {
      name: VIDEO_TOOL_NAME,
      description: "提交符合 MiniMax H3-Video 六段式最佳实践的音画同步视频提示词。只调用一次。",
      strict: true,
      parameters: {
        type: "object",
        properties: {
          prompt: {
            type: "string",
            description: "六段式视频提示词（Camera / Scene & Lighting / Action / Dialogue / Soundscape / Music），可直接传入 /v1/videos/generations",
          },
          camera_move: { type: "string", description: "简短概括主运镜方式，例如：稳定前推 / 平稳跟拍 / 固定机位" },
          audio_summary: { type: "string", description: "简短概括声音设计，例如：粉笔摩擦声 + 清晰中文对白 + 教室环境混响" },
          notes: { type: "string", description: "一到三句中文，说明动作节奏、运镜、防冻帧与声音设计的优化思路" },
        },
        required: ["prompt", "camera_move", "audio_summary", "notes"],
        additionalProperties: false,
      },
    },
  };
}

function buildVideoCriticToolSpec() {
  return {
    type: "function",
    function: {
      name: VIDEO_CRITIC_TOOL_NAME,
      description: "提交经过 H3-Video 质检审校与修订后的最终视频提示词与问题清单。只调用一次。",
      strict: true,
      parameters: {
        type: "object",
        properties: {
          prompt: { type: "string", description: "审校修订后的最终六段式提示词" },
          camera_move: { type: "string", description: "简短概括主运镜方式" },
          audio_summary: { type: "string", description: "简短概括声音设计" },
          notes: { type: "string", description: "一到三句中文，说明本轮审校的关键改进" },
          critic_issues: {
            type: "array",
            items: { type: "string" },
            description: "本轮质检发现并已修复的具体问题清单（若初稿已完美可返回空数组）",
          },
        },
        required: ["prompt", "camera_move", "audio_summary", "notes", "critic_issues"],
        additionalProperties: false,
      },
    },
  };
}

function buildVideoMessages(input: OptimizeVideoPromptInput, lang: "zh" | "en") {
  const mode = input.mode ?? "t2va";
  const frames = Math.max(24, Math.min(362, Math.round(input.frames ?? 73)));
  const durationSec = (frames / 24).toFixed(1);
  const modelId = input.model || (mode === "ref2va" ? "minimax-h3-video-pika6" : "minimax-h3-video");
  const modeDesc =
    mode === "fl2va"
      ? "FL2VA（首尾帧驱动动画）"
      : mode === "ref2va"
        ? "Ref2VA（多模态主体参考视频，参考图请用 <Picture 1>, <Picture 2> 指代，严禁重述服装外貌）"
        : "T2VA（纯文生音画视频）";

  const headLines = [
    `<target_model>${modelId} (MiniMax H3-Video, 48kHz 立体声音画同步 + RelayVSR 2x 1080P)</target_model>`,
    `<video_settings>`,
    `生成模式：${modeDesc}`,
    `目标时长：约 ${durationSec} 秒（${frames} 帧 @ 24fps，中文对白上限约 ${Math.max(6, Math.round((frames / 24) * 4))} 字）`,
    `基础画幅：${input.resolution || "896x512"}`,
    `参考音色：${input.hasRefAudio ? "已提供 <Audio 1>（对白需绑定 <Audio 1>）" : "未提供"}`,
    `</video_settings>`,
  ];

  const visualParts: Array<{ label: string; url: string }> = [];
  if (mode === "fl2va") {
    if (input.firstFrameDataUrl) visualParts.push({ label: "首帧关键帧（起始画面）：", url: input.firstFrameDataUrl });
    if (input.lastFrameDataUrl) visualParts.push({ label: "尾帧关键帧（结束画面）：", url: input.lastFrameDataUrl });
  } else if (mode === "ref2va" && input.refImageDataUrls?.length) {
    input.refImageDataUrls.slice(0, 5).forEach((url, idx) => {
      visualParts.push({ label: `<Picture ${idx + 1}>：`, url });
    });
  }

  if (visualParts.length === 0) {
    headLines.push("未附带关键帧或参考图。");
  } else {
    headLines.push(`附带 ${visualParts.length} 张参考画面，请仔细看图后再编写连续运动与声景提示词，严禁重述参考图中的服装与外貌。`);
  }

  const bodyBlocks: string[] = [];
  if (input.prevShotSummary?.trim()) {
    bodyBlocks.push(`<prev_shot_summary>\n${input.prevShotSummary.trim()}\n</prev_shot_summary>`);
  }
  if (input.previousPrompt?.trim()) {
    bodyBlocks.push(`<previous_prompt>\n${input.previousPrompt.trim()}\n</previous_prompt>`);
  }
  if (input.feedback?.trim()) {
    bodyBlocks.push(`<user_feedback>\n${input.feedback.trim()}\n</user_feedback>`);
  }
  bodyBlocks.push(`<user_idea>\n${input.prompt.trim()}\n</user_idea>`);

  const tailText = bodyBlocks.join("\n\n");
  const systemMsg = { role: "system", content: buildVideoSystemPrompt(lang) };

  if (visualParts.length === 0) {
    return [systemMsg, { role: "user", content: `${headLines.join("\n")}\n\n${tailText}` }];
  }
  const parts: Array<Record<string, unknown>> = [{ type: "text", text: headLines.join("\n") }];
  for (const vp of visualParts) {
    parts.push({ type: "text", text: vp.label });
    parts.push({ type: "image_url", image_url: { url: vp.url } });
  }
  parts.push({ type: "text", text: tailText });
  return [systemMsg, { role: "user", content: parts }];
}

function parseVideoChoice(reply: any, toolName = VIDEO_TOOL_NAME): Omit<OptimizeVideoPromptResult, "warnings" | "recommended_params"> {
  const choice = reply?.choices?.[0];
  if (!choice) throw new Error("DeepSeek 返回中缺少 choices");
  if (choice.finish_reason === "length") {
    throw new Error(`DeepSeek 回复超过 max_tokens=${MAX_TOKENS} 被截断`);
  }
  const calls = (choice.message?.tool_calls ?? []).filter(
    (c: any) => c?.function?.name === toolName
  );
  if (calls.length === 0) {
    throw new Error(`DeepSeek 未调用 ${toolName}：${String(choice.message?.content ?? "").slice(0, 120)}`);
  }
  let args: any;
  try {
    args = JSON.parse(calls[0].function.arguments);
  } catch (e) {
    throw new Error(`工具参数不是合法 JSON：${e instanceof Error ? e.message : String(e)}`);
  }
  const prompt = String(args?.prompt ?? "").trim();
  if (!prompt) throw new Error("优化结果中的视频 prompt 为空");
  const criticIssues = Array.isArray(args?.critic_issues)
    ? args.critic_issues.map((x: unknown) => String(x).trim()).filter(Boolean)
    : undefined;
  return {
    prompt,
    camera_move: String(args?.camera_move ?? "").trim(),
    audio_summary: String(args?.audio_summary ?? "").trim(),
    notes: String(args?.notes ?? "").trim(),
    critic_issues: criticIssues,
  };
}

export async function optimizeVideoPromptWithDeepSeek(
  input: OptimizeVideoPromptInput
): Promise<OptimizeVideoPromptResult> {
  if (!input.prompt?.trim() && !input.previousPrompt?.trim()) {
    throw new Error("请先输入分镜想法或上一版提示词再优化");
  }
  const settings = loadDeepSeekSettings();
  if (!settings) {
    throw new Error("未配置 DEEPSEEK_API_KEY（请在项目根目录 .env 中设置 DEEPSEEK_API_KEY）");
  }
  const t0 = performance.now();
  const lang: "zh" | "en" = input.language === "zh" ? "zh" : "en";
  const hasRefImages = Boolean(
    input.firstFrameDataUrl || input.lastFrameDataUrl || (input.refImageDataUrls && input.refImageDataUrls.length > 0)
  );
  const recommendedParams = buildRecommendedVideoParams(input);
  const msgs = buildVideoMessages(input, lang);
  const baseBody = {
    model: settings.model,
    messages: msgs,
    tools: [buildVideoToolSpec()],
    max_tokens: MAX_TOKENS,
    stream: false,
  };

  let draft: Omit<OptimizeVideoPromptResult, "warnings" | "recommended_params">;
  let totalUsage: OptimizePromptUsage;

  const first = await callDeepSeek(settings, { ...baseBody, tool_choice: "auto" });
  const usage1 = extractUsage(first, settings.model);
  try {
    draft = parseVideoChoice(first, VIDEO_TOOL_NAME);
    totalUsage = usage1;
  } catch (err1) {
    const reason1 = err1 instanceof Error ? err1.message : String(err1);
    const second = await callDeepSeek(settings, {
      ...baseBody,
      thinking: { type: "disabled" },
      tool_choice: { type: "function", function: { name: VIDEO_TOOL_NAME } },
    });
    totalUsage = mergeUsage(usage1, extractUsage(second, settings.model));
    try {
      draft = parseVideoChoice(second, VIDEO_TOOL_NAME);
    } catch (err2) {
      const reason2 = err2 instanceof Error ? err2.message : String(err2);
      throw new Error(`DeepSeek 两次视频优化均未返回合规结构（第一次：${reason1}；第二次：${reason2}）`);
    }
  }

  let finalRes = draft;
  let warnings = auditH3VideoPrompt(finalRes.prompt, {
    mode: recommendedParams.mode,
    frames: recommendedParams.frames,
    language: lang,
    hasRefImages,
    hasRefAudio: input.hasRefAudio,
  });

  // Optional 2nd-pass stateless Critic -> Refine self-audit
  if (input.agentReview) {
    const criticSystem = [
      "你是 MiniMax H3-Video 严苛的提示词质检总监（Critic & Refiner）。",
      "请对照六段式规范、防冻帧规则（零 slowly/gently/softly/smoothly）、零否定句、Ref2VA 零服装重述、24fps 台词配速（<d>[Chinese] ...</d> + 可选 <Audio 1>）与 Music: None 规则，审校初稿并直接输出修复后的终稿。",
      `只调用一次工具 ${VIDEO_CRITIC_TOOL_NAME} 提交结果，不要输出其他文字。`,
    ].join("\n");
    const criticUser = [
      `<mode>${recommendedParams.mode}</mode>`,
      `<frames>${recommendedParams.frames} (${recommendedParams.duration_sec}s @ 24fps)</frames>`,
      `<has_ref_images>${hasRefImages}</has_ref_images>`,
      `<has_ref_audio>${Boolean(input.hasRefAudio)}</has_ref_audio>`,
      `<linter_warnings>\n${warnings.length > 0 ? warnings.map((w, i) => `${i + 1}. ${w}`).join("\n") : "无规则告警"}\n</linter_warnings>`,
      `<draft_prompt>\n${finalRes.prompt}\n</draft_prompt>`,
      `<original_intent>\n${(input.feedback?.trim() ? `${input.prompt}\n修改意见：${input.feedback}` : input.prompt).trim()}\n</original_intent>`,
    ].join("\n\n");

    try {
      const criticReply = await callDeepSeek(settings, {
        model: settings.model,
        messages: [
          { role: "system", content: criticSystem },
          { role: "user", content: criticUser },
        ],
        tools: [buildVideoCriticToolSpec()],
        thinking: { type: "disabled" },
        tool_choice: { type: "function", function: { name: VIDEO_CRITIC_TOOL_NAME } },
        max_tokens: MAX_TOKENS,
        stream: false,
      });
      totalUsage = mergeUsage(totalUsage, extractUsage(criticReply, settings.model));
      finalRes = parseVideoChoice(criticReply, VIDEO_CRITIC_TOOL_NAME);
      warnings = auditH3VideoPrompt(finalRes.prompt, {
        mode: recommendedParams.mode,
        frames: recommendedParams.frames,
        language: lang,
        hasRefImages,
        hasRefAudio: input.hasRefAudio,
      });
    } catch {
      // Critic pass is best-effort; fall back to Round 1 draft cleanly
    }
  }

  return {
    ...finalRes,
    warnings,
    recommended_params: recommendedParams,
    usage: { ...totalUsage, durationMs: Math.round(performance.now() - t0) },
  };
}

// ============================================================================
// Natural-language -> Three.js 3D Box Scene Graph via DeepSeek
// ============================================================================

const SCENE3D_TOOL_NAME = "submit_3dbox_scene";

export interface Scene3DObject {
  id: string;
  label: string;
  type: "humanoid" | "box" | "pillar" | "tree" | "arch" | "table" | "vehicle" | "rock" | "sword" | "sphere";
  position: [number, number, number];
  rotation: [number, number, number];
  scale: [number, number, number];
  color: string;
}

export interface Scene3DGraph {
  title: string;
  aspect: string;
  suggested_prompt: string;
  notes: string;
  camera: {
    position: [number, number, number];
    target: [number, number, number];
    fov: number;
  };
  lighting: {
    background: string;
    key_color: string;
    key_pos: [number, number, number];
    ambient_intensity: number;
  };
  objects: Scene3DObject[];
  usage?: OptimizePromptUsage;
}

function build3DBoxToolSpec() {
  return {
    type: "function",
    function: {
      name: SCENE3D_TOOL_NAME,
      description: "提交可供 Three.js 直接渲染的 3D Box 舞台构图场景 JSON",
      parameters: {
        type: "object",
        properties: {
          title: { type: "string", description: "简短中文场景名（4-12字）" },
          aspect: { type: "string", enum: [...ASPECTS], description: "推荐画幅比例" },
          suggested_prompt: {
            type: "string",
            description: "与当前 3D 机位、景别、站位完全一致的高质量中文生图提示词（80-220字）",
          },
          notes: { type: "string", description: "1-2句说明镜头焦段、前后景层次与布光思路" },
          camera: {
            type: "object",
            properties: {
              position: { type: "array", items: { type: "number" }, minItems: 3, maxItems: 3 },
              target: { type: "array", items: { type: "number" }, minItems: 3, maxItems: 3 },
              fov: { type: "number", description: "垂直视场角，35mm约38，50mm约28，85mm约18，广角约55" },
            },
            required: ["position", "target", "fov"],
          },
          lighting: {
            type: "object",
            properties: {
              background: { type: "string", description: "16进制背景色，如 #0f172a" },
              key_color: { type: "string", description: "16进制主光色，如 #ffd9a0" },
              key_pos: { type: "array", items: { type: "number" }, minItems: 3, maxItems: 3 },
              ambient_intensity: { type: "number", description: "环境光强度 0.25~1.0" },
            },
            required: ["background", "key_color", "key_pos", "ambient_intensity"],
          },
          objects: {
            type: "array",
            minItems: 2,
            maxItems: 18,
            items: {
              type: "object",
              properties: {
                id: { type: "string" },
                label: { type: "string", description: "中文物体名，如 白衣剑客、悬崖巨石、古松" },
                type: {
                  type: "string",
                  enum: ["humanoid", "box", "pillar", "tree", "arch", "table", "vehicle", "rock", "sword", "sphere"],
                },
                position: {
                  type: "array",
                  items: { type: "number" },
                  minItems: 3,
                  maxItems: 3,
                  description: "[x, y, z] 右手坐标系，地面 y=0，-z 为景深远方",
                },
                rotation: {
                  type: "array",
                  items: { type: "number" },
                  minItems: 3,
                  maxItems: 3,
                  description: "[rx, ry, rz] 欧拉角（角度制 -180~180）",
                },
                scale: {
                  type: "array",
                  items: { type: "number" },
                  minItems: 3,
                  maxItems: 3,
                  description: "[sx, sy, sz] 缩放倍数，humanoid 默认 1,1,1 约 1.75m 高",
                },
                color: { type: "string", description: "高区分度 16进制语义色，如 #38bdf8" },
              },
              required: ["id", "label", "type", "position", "rotation", "scale", "color"],
            },
          },
        },
        required: ["title", "aspect", "suggested_prompt", "notes", "camera", "lighting", "objects"],
      },
    },
  };
}

function clampVec3(v: unknown, fallback: [number, number, number]): [number, number, number] {
  if (!Array.isArray(v) || v.length < 3) return fallback;
  const n0 = Number(v[0]);
  const n1 = Number(v[1]);
  const n2 = Number(v[2]);
  return [
    Number.isFinite(n0) ? n0 : fallback[0],
    Number.isFinite(n1) ? n1 : fallback[1],
    Number.isFinite(n2) ? n2 : fallback[2],
  ];
}

function parse3DBoxChoice(resp: any): Scene3DGraph {
  const calls = resp?.choices?.[0]?.message?.tool_calls;
  if (!Array.isArray(calls) || calls.length === 0 || !calls[0]?.function?.arguments) {
    throw new Error("DeepSeek 未通过 3D 场景工具返回结构化数据");
  }
  let args: any;
  try {
    args = JSON.parse(calls[0].function.arguments);
  } catch (e) {
    throw new Error(`3D 场景工具返回的 JSON 无法解析: ${e instanceof Error ? e.message : String(e)}`);
  }
  const allowedTypes = new Set([
    "humanoid", "box", "pillar", "tree", "arch", "table", "vehicle", "rock", "sword", "sphere",
  ]);
  const rawObjs = Array.isArray(args?.objects) ? args.objects : [];
  if (rawObjs.length === 0) throw new Error("生成的 3D 场景物体为空");
  const objects: Scene3DObject[] = rawObjs.slice(0, 24).map((o: any, idx: number) => {
    const rawScale = clampVec3(o?.scale, [1, 1, 1]);
    const scale: [number, number, number] = [
      Math.min(50, Math.max(0.05, Math.abs(rawScale[0]) || 1)),
      Math.min(50, Math.max(0.05, Math.abs(rawScale[1]) || 1)),
      Math.min(50, Math.max(0.05, Math.abs(rawScale[2]) || 1)),
    ];
    return {
      id: String(o?.id || `obj_${idx + 1}`),
      label: String(o?.label || `物体 ${idx + 1}`),
      type: (allowedTypes.has(o?.type) ? o.type : "box") as Scene3DObject["type"],
      position: clampVec3(o?.position, [0, 0, 0]),
      rotation: clampVec3(o?.rotation, [0, 0, 0]),
      scale,
      color: typeof o?.color === "string" && /^#[0-9a-fA-F]{6}$/.test(o.color) ? o.color : "#60a5fa",
    };
  });

  const aspect = ASPECTS.includes(args?.aspect) ? args.aspect : "16:9";
  return {
    title: String(args?.title ?? "自定义 3D 舞台").trim(),
    aspect,
    suggested_prompt: String(args?.suggested_prompt ?? "").trim(),
    notes: String(args?.notes ?? "").trim(),
    camera: {
      position: clampVec3(args?.camera?.position, [0, 2.2, 6.5]),
      target: clampVec3(args?.camera?.target, [0, 1.1, 0]),
      fov: Math.min(75, Math.max(15, Number(args?.camera?.fov) || 38)),
    },
    lighting: {
      background: typeof args?.lighting?.background === "string" && /^#[0-9a-fA-F]{6}$/.test(args.lighting.background)
        ? args.lighting.background
        : "#0d1321",
      key_color: typeof args?.lighting?.key_color === "string" && /^#[0-9a-fA-F]{6}$/.test(args.lighting.key_color)
        ? args.lighting.key_color
        : "#ffdcb5",
      key_pos: clampVec3(args?.lighting?.key_pos, [5, 8, 5]),
      ambient_intensity: Math.min(1.2, Math.max(0.15, Number(args?.lighting?.ambient_intensity) || 0.45)),
    },
    objects,
  };
}

export async function generate3DBoxSceneWithDeepSeek(input: {
  description: string;
  aspect?: string;
}): Promise<Scene3DGraph> {
  if (!input.description || !input.description.trim()) {
    throw new Error("请先输入想要搭建的 3D 场景自然语言描述");
  }
  const settings = loadDeepSeekSettings();
  if (!settings) {
    throw new Error("未配置 DEEPSEEK_API_KEY（请在项目根目录 .env 中设置 DEEPSEEK_API_KEY）");
  }
  const t0 = performance.now();
  const sys = `你是资深电影三维美术指导与 Three.js 场景空间设计师。
你的任务是把用户的自然语言画面想法转化为**空间比例真实、前后景层次分明、机位构图讲究**的 3D Box 舞台场景 JSON，用于导出深度图（Depth Map）和结构图给本地 AI 生图/视频引擎做精准控图。

坐标系规范（Three.js 右手系，单位：米）：
- 地面为 y=0；+x 向右，+y 向上，+z 指向镜头，-z 指向远景纵深。
- 所有落地物体（humanoid、tree、pillar、arch、table、vehicle、rock）的 position.y 默认放地面 y=0（网格模型底部已对齐 y=0）；悬空道具（如手持剑、悬浮球）再设 y>0。
- humanoid 身高约 1.75m（scale=[1,1,1]），合理匹配前景/中景/远景物体尺度与遮挡关系。
- 相机位置与 fov 要体现电影感（如低机位仰拍 y=0.8~1.2、特写 85mm fov=20、环境叙事 35mm fov=38）。
- 不同语义主体使用高区分度柔和色（方便在 Shaded 视图一眼分辨角色与道具）。
- 只通过调用一次工具 ${SCENE3D_TOOL_NAME} 提交结果。`;

  const userMsg = `画面比例偏好：${input.aspect || "16:9"}\n用户场景描述：${input.description.trim()}`;
  const baseBody = {
    model: settings.model,
    messages: [
      { role: "system", content: sys },
      { role: "user", content: userMsg },
    ],
    tools: [build3DBoxToolSpec()],
    max_tokens: 4096,
    stream: false,
  };

  const first = await callDeepSeek(settings, { ...baseBody, tool_choice: "auto" });
  const usage1 = extractUsage(first, settings.model);
  try {
    const res = parse3DBoxChoice(first);
    res.usage = { ...usage1, durationMs: Math.round(performance.now() - t0) };
    return res;
  } catch (err1) {
    const second = await callDeepSeek(settings, {
      ...baseBody,
      thinking: { type: "disabled" },
      tool_choice: { type: "function", function: { name: SCENE3D_TOOL_NAME } },
    });
    const usage2 = mergeUsage(usage1, extractUsage(second, settings.model));
    const res = parse3DBoxChoice(second);
    res.usage = { ...usage2, durationMs: Math.round(performance.now() - t0) };
    return res;
  }
}
