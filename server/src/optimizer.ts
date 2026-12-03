import fs from "node:fs";
import path from "node:path";

const DEFAULT_MODEL = "deepseek-flash";
const MAX_TOKENS = 8192;
const TOOL_NAME = "submit_generation_settings";
const ASPECTS = ["9:16", "2:3", "3:4", "1:1", "4:3", "3:2", "16:9"] as const;
const FOLLOW_REF = "follow_ref";

const ROLE = `# 角色
你是资深 AI 生图提示词工程师，熟悉 Qwen-Image 2.1 等扩散模型的提示词写法。你的任务是把用户的想法改写成能直接交给 Qwen-Image-2.1 的高质量参数。`;

const INPUTS = `# 你会收到
- <target_model>：要用的生图模型及其能力
- <current_settings>：用户当前的反向提示词和画面比例（可能为空）
- 参考图：按顺序附上，每张前面的标签（“<image1>：”、“<image2>：”……）就是提示词里指代这张图要用的写法（可能没有参考图）
- <user_idea>：用户的想法，可能很短、口语化，也可能已经是一段提示词`;

const QWEN21_GUIDE = `# 目标模型：Qwen-Image-2.1（文生图与最多 10 张参考图改图，支持反向提示词，中文理解好，能写准中英文画面文字）
参考图一律写成 <image1>、<image2>……指代（模型看到的每张参考图前面就是这个标记），不要写“图1”“第一张图”；用户想法里写的“图1”“图2”就是 <image1>、<image2>。
有参考图时写成改图指令，以要做的操作开头：先逐张说明每张参考图的作用——哪张是画布（构图和没改的内容要保留），其余各提供什么（长相、服装、场景、光线），每张单独说，不合并成一组；再按规则 3 写要改的内容。人物的长相、发型和随身饰物指向参考图（如“长相与发型和 <image2> 一致”），不要用文字描写五官——文字描写会让模型重新生成这张脸，反而不像；只有和参考图不同的地方（新的表情、动作、换了的服装）以及参考图看不出的信息才具体写。保持不变的部分只点名类别（如“其余人物、陈设与光线与 <image1> 保持一致”），不逐项重新描写：写得越细越容易被重画走样。
没有参考图时写成完整画面描述：第一句交代媒介与风格、主体与背景（如“竖幅写实电影剧照，……”）；接着按画面位置逐区写（背景与地面、上方、左侧、中间、右侧、前景），多用方位短语让每样东西都有位置；光线单独写一句（光源、方向、软硬、影子）；最后一句概括整体构图、色调与氛围。东西逐个列出，写清数量和材质，颜色带修饰词（深褐、暖金、灰白）；不写“杰作、8K、高清”这类空洞质量词。
150~400 字。反向提示词写常见瑕疵：如“低清晰度, 畸形手指, 多余肢体, 文字乱码, 过度磨皮, 塑料感, 卡通”，再加上与本图相关的偏差。`;

const RULES = `# 规则
1. 忠实：保留用户要求的每个要点（人物、数量、动作、服装、场景、时间光线、风格、画面文字）。不加入与要求冲突的新元素；可以补充让画面更清晰的细节（光线、镜头、材质），但不能改变用户的意图。用户要求保持不变的东西一律保持。
2. 看图：有参考图时先仔细看每张图（人物长相、服装、姿势、站位、场景、光线、构图）。提示词里对参考图内容的描述必须与图一致，指代参考图一律用 <image1>、<image2>……参考图与用户要求矛盾时以用户要求为准，并在 notes 里说明。
3. 先分清意图与空间可行性，再决定写多少：
   - 改这张图（局部修改、换背景或光线、重绘清晰）：只有当目标位置在原图当前机位中清晰可见且无物理冲突时，才把 <image1> 作为锁定画布；只写要改的属性，其余概括为与原图保持一致。
   - 跨视角/空间重构或合成（多人合成、放进新场景、或目标位置在参考图中被遮挡/不可见，例如参考图是车尾视角但用户要求坐进副驾）：**必须明确解除原图构图锁定**，把 <image1> 降级为“主体外观/材质/环境参考”，主动重新设计合理机位（如车侧45度中景、打开车门露出清晰可见的座椅内部），绝不强行拼接矛盾的前后视角。
   - 空间定位与遮挡防错位（关键）：将 <image2> 放入 <image1> 时，必须写清**具体接触面**（如“坐在黑色真皮副驾座椅垫上、背部靠在椅背上”）、**真实物理比例**（如“约30厘米高的盲盒公仔，占副驾座椅宽度的三分之一”而非随意放大）以及**前后遮挡关系**（如“车门框、A柱与中控台在前景部分遮挡身体，明确身处车舱内部而非车顶或车外”）；若参考图上带有红框/箭头等手绘标注，明确说明按标注位置放置并在成图中彻底移除标注线条。
   - 文生图：从无到有写完整画面。
4. 结构：先写主体（画面里共有几个主要人物、各自是谁、在做什么、朝向和视线），再写外貌服装、场景与时间、光线、镜头景别与机位、画面质感。
5. 只做用户要求的事：不添加用户没要求的改动，不顺手“清理”用户没提的东西；移除或移动某物时，写清露出来的地方是什么。
6. 画面文字：要出现在画面里的文字用引号原样逐字写出，写清位置；不确定写什么字就不加字。
7. 肯定句：想要的效果写成正面描述（“保持背景与原图一致”），不写“禁止…”“不要…”；不想要的东西放进反向提示词。
8. 语言：提示词用中文为主（专有名词与英文画面文字保留原文）；prompt 一段写完，不分行，不写画面比例、分辨率、像素数（比例只填 aspect 字段）。`;

const OUTPUT = `# 输出
只通过调用一次工具 ${TOOL_NAME} 提交结果，不要输出其他文字。各字段：
- prompt：改写后的提示词，直接可用，不带标题、引号或解释
- negative_prompt：逗号分隔的短词，写不想要的瑕疵与偏差；保留用户已有的反向提示词中仍然合理的部分
- aspect：画面比例。用户写明了比例就照办；没写时按内容选，用户当前比例合理就保留；改图且应保持参考图构图时选 ${FOLLOW_REF}（只在有参考图时可选）
- notes：一到三句中文，说明改了什么、为什么，以及需要用户注意的地方`;

const SYSTEM_PROMPT = [ROLE, INPUTS, QWEN21_GUIDE, RULES, OUTPUT].join("\n\n");

export interface DeepSeekSettings {
  apiKey: string;
  baseUrl: string;
  model: string;
}

export interface OptimizePromptInput {
  prompt: string;
  negativePrompt?: string;
  aspect?: string;
  modelLabel?: string;
  /** Output prompt language: "zh" (default) or "en" */
  language?: "zh" | "en";
  /** Data URLs (`data:image/...;base64,...`) */
  refImageDataUrls?: string[];
}

export interface OptimizePromptResult {
  prompt: string;
  negative_prompt: string;
  aspect: string;
  notes: string;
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

export function loadDeepSeekSettings(): DeepSeekSettings | null {
  const fileEnv: Record<string, string> = {};
  const candidates = [
    path.resolve(import.meta.dir, "..", ".env"),
    path.resolve(import.meta.dir, "..", "..", ".env"),
    path.resolve(import.meta.dir, "..", "..", "..", ".env"),
  ];
  for (const p of candidates) readEnvFileIntoMap(p, fileEnv);

  const apiKey = (process.env.DEEPSEEK_API_KEY ?? fileEnv.DEEPSEEK_API_KEY ?? "").trim();
  if (!apiKey) return null;
  const baseUrl = (process.env.DEEPSEEK_API_BASEURL ?? fileEnv.DEEPSEEK_API_BASEURL ?? "https://api.deepseek.com")
    .trim()
    .replace(/\/+$/, "");
  const model = (process.env.DEEPSEEK_MODEL ?? fileEnv.DEEPSEEK_MODEL ?? DEFAULT_MODEL).trim();
  return { apiKey, baseUrl, model };
}

function buildToolSpec(hasRefs: boolean) {
  const allowedAspects = hasRefs ? [...ASPECTS, FOLLOW_REF] : [...ASPECTS];
  return {
    type: "function",
    function: {
      name: TOOL_NAME,
      description: "提交为 Qwen-Image-2.1 优化后的提示词参数。只调用一次。",
      strict: true,
      parameters: {
        type: "object",
        properties: {
          prompt: { type: "string", description: "改写后的提示词，直接可用" },
          negative_prompt: { type: "string", description: "逗号分隔的反向提示词" },
          aspect: {
            type: "string",
            enum: allowedAspects,
            description: `画面比例；${FOLLOW_REF} 表示跟随图1的比例`,
          },
          notes: { type: "string", description: "一到三句中文：改了什么、为什么、需要注意什么" },
        },
        required: ["prompt", "negative_prompt", "aspect", "notes"],
        additionalProperties: false,
      },
    },
  };
}

function buildMessages(input: OptimizePromptInput) {
  const refs = input.refImageDataUrls ?? [];
  const aspectLabel = input.aspect || "1:1";
  const modelName = input.modelLabel || "Qwen-Image-2.1 (4-Step)";
  const head = [
    `<target_model>${modelName}</target_model>`,
    `<current_settings>`,
    `反向提示词：${input.negativePrompt?.trim() || "（空）"}`,
    `画面比例：${aspectLabel}`,
    `</current_settings>`,
    refs.length > 0
      ? `附上 ${refs.length} 张参考图，依次是 ${refs.map((_, i) => `<image${i + 1}>`).join("、")}。`
      : "没有参考图（文生图）。",
  ].join("\n");
  const idea = `<user_idea>\n${input.prompt.trim()}\n</user_idea>`;

  const systemMsg = { role: "system", content: SYSTEM_PROMPT };
  if (refs.length === 0) {
    return [systemMsg, { role: "user", content: `${head}\n${idea}` }];
  }
  const parts: Array<Record<string, unknown>> = [{ type: "text", text: head }];
  refs.forEach((url, idx) => {
    parts.push({ type: "text", text: `<image${idx + 1}>：` });
    parts.push({ type: "image_url", image_url: { url } });
  });
  parts.push({ type: "text", text: idea });
  return [systemMsg, { role: "user", content: parts }];
}

function parseChoice(reply: any, hasRefs: boolean): OptimizePromptResult {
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
  const prompt = String(args?.prompt ?? "").trim();
  if (!prompt) throw new Error("优化结果中的 prompt 为空");
  const allowed = new Set<string>(hasRefs ? [...ASPECTS, FOLLOW_REF] : [...ASPECTS]);
  const aspect = allowed.has(String(args?.aspect)) ? String(args.aspect) : hasRefs ? FOLLOW_REF : "1:1";
  return {
    prompt,
    negative_prompt: String(args?.negative_prompt ?? "").trim(),
    aspect,
    notes: String(args?.notes ?? "").trim(),
  };
}

async function callDeepSeek(settings: DeepSeekSettings, body: Record<string, unknown>): Promise<any> {
  const res = await fetch(`${settings.baseUrl}/chat/completions`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${settings.apiKey}`,
    },
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(60_000),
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

export async function optimizePromptWithDeepSeek(input: OptimizePromptInput): Promise<OptimizePromptResult> {
  if (!input.prompt || !input.prompt.trim()) {
    throw new Error("请先输入一点想法再点击优化");
  }
  const settings = loadDeepSeekSettings();
  if (!settings) {
    throw new Error("未配置 DEEPSEEK_API_KEY（请在项目根目录 .env 中设置 DEEPSEEK_API_KEY）");
  }
  const hasRefs = (input.refImageDataUrls?.length ?? 0) > 0;
  const lang = input.language === "en" ? "en" : "zh";
  const langInstruction =
    lang === "en"
      ? "\n\n# Output Language Override\nWrite both `prompt` and `negative_prompt` in crisp, natural English (around 80-180 words, single paragraph). Preserve any exact Chinese or English in-image quoted text verbatim."
      : "";
  const msgs = buildMessages(input);
  if (langInstruction && msgs.length > 0 && msgs[0].role === "system") {
    msgs[0] = { role: "system", content: String(msgs[0].content) + langInstruction };
  }
  const baseBody = {
    model: settings.model,
    messages: msgs,
    tools: [buildToolSpec(hasRefs)],
    max_tokens: MAX_TOKENS,
    stream: false,
  };

  // Pass 1: thinking mode + tool_choice=auto
  const first = await callDeepSeek(settings, { ...baseBody, tool_choice: "auto" });
  try {
    return parseChoice(first, hasRefs);
  } catch (err1) {
    const reason1 = err1 instanceof Error ? err1.message : String(err1);
    // Pass 2: disable thinking + force tool_choice
    const second = await callDeepSeek(settings, {
      ...baseBody,
      thinking: { type: "disabled" },
      tool_choice: { type: "function", function: { name: TOOL_NAME } },
    });
    try {
      return parseChoice(second, hasRefs);
    } catch (err2) {
      const reason2 = err2 instanceof Error ? err2.message : String(err2);
      throw new Error(`DeepSeek 两次优化均未返回合规结构（第一次：${reason1}；第二次：${reason2}）`);
    }
  }
}
