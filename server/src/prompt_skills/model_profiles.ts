/**
 * 分模型 Prompt Profile 注册表（前后端能力与参考图标记的单一真相源）。
 */

export type ImageModelFamily = "qwen-image-2.1" | "h3image" | "flux3" | "zimage";

export interface ImageModelPromptProfile {
  family: ImageModelFamily;
  displayName: string;
  maxRefImages: number;
  /** Display template shown in UI & system prompt, e.g. "<image{n}>", "<Picture {n}>", "image {n}" */
  refTagFormat?: string;
  /** Format a 1-based reference image index into the exact prompt token */
  formatRefTag: (n: number) => string;
  supportsNegativePrompt: boolean;
  supportsTransparent: boolean;
  supportsControlNet: boolean;
  /** Static model-specific system prompt guide */
  systemGuide: string;
  /** Default concise negative prompt hint (empty for models without negative prompt) */
  defaultNegativeHint: string;
}

export function isDistilledModelPreset(modelId?: string, modelLabel?: string): boolean {
  const combined = `${modelId ?? ""} ${modelLabel ?? ""}`.toLowerCase();
  return combined.includes("4step") || combined.includes("4-step") || combined.includes("turbo");
}

const QWEN21_BASE_SYSTEM_GUIDE = `# 目标模型：Qwen-Image-2.1（文生图 + 最多 10 张参考图编辑，支持原生 RGBA 透明图、ControlNet 与反向提示词，中文理解与中英文画面文字渲染极强）
- **参考图引用标记**：一律严格使用 \`<image1>\`、\`<image2>\`……（不要写“图1”“第一张图”“<Picture 1>”）；用户输入里的“图1”“图2”对应 \`<image1>\`、\`<image2>\`。
- **有参考图（编辑/合成模式）**：以明确的操作意图开头；先逐张声明每张参考图的角色——哪张是主画布（构图与未改区域保持不变），其余各提供什么（人物长相、服装、道具、场景或光线），每张单独说明不合并；人物长相与发型直接指向参考图（如“人物长相与发型和 <image2> 保持一致”），**不要用文字重新描写五官**以免重绘走样；只具体描写需要新增/修改的部分，保持不变的部分只点名类别（如“其余人物、陈设与环境光线与 <image1> 保持一致”）。
- **无参考图（文生图模式）**：第一句定调媒介风格、核心主体与整体氛围；接着按画面方位与景深落位，写清主次与材质微纹理；光线与篇幅严格按题材范式匹配（自然光写实人像克制平软、电影/大场景充分展开）。
- **反向提示词**：仅在非蒸馏 Base 模型（CFG > 1.0）下给出高价值防崩坏词；主体正提示词本身仍须足够完整。`;

const QWEN21_DISTILLED_SYSTEM_GUIDE = `# 目标模型：Qwen-Image-2.1 蒸馏极速版（4-Step / Turbo，固定 CFG=1.0，不支持反向提示词；支持最多 10 张参考图编辑、原生 RGBA 透明图与 ControlNet，中文理解与画面文字渲染极强）
- **参考图引用标记**：一律严格使用 \`<image1>\`、\`<image2>\`……（不要写“图1”“第一张图”“<Picture 1>”）；用户输入里的“图1”“图2”对应 \`<image1>\`、\`<image2>\`。
- **有参考图（编辑/合成模式）**：以明确的操作意图开头；逐张声明参考图角色，人物长相与发型直接锚定参考图，**不要用文字重新描写五官**；只具体描写需要新增/修改的区域，不变区域只点名类别。
- **无参考图（文生图模式）**：第一句定调媒介风格、核心主体与整体氛围；光线与篇幅严格按题材匹配——写实生活/情绪人像采用平软自然漫射光与克制篇幅，拒绝棚拍柔光箱高光与塑料磨皮词；历史电影/大场景长卷充分展开空间与氛围细节。
- **反向提示词（硬约束）**：当前为 CFG=1.0 蒸馏预设，推理引擎不消费反向提示词；\`negative_prompt\` 字段**必须固定返回空字符串 \`""\`**，所有防磨皮、防畸形与画质约束请用自然肯定句直接融入正向提示词。`;

const QWEN21_PROFILE: ImageModelPromptProfile = {
  family: "qwen-image-2.1",
  displayName: "Qwen-Image-2.1",
  maxRefImages: 10,
  refTagFormat: "<image{n}>",
  formatRefTag: (n) => `<image${n}>`,
  supportsNegativePrompt: true,
  supportsTransparent: true,
  supportsControlNet: true,
  defaultNegativeHint:
    "低清晰度, 畸形手指, 多余肢体, 比例失调, 穿模悬浮, 文字乱码, 过度磨皮, 塑料感, 贴图感",
  systemGuide: QWEN21_BASE_SYSTEM_GUIDE,
};

const QWEN21_DISTILLED_PROFILE: ImageModelPromptProfile = {
  ...QWEN21_PROFILE,
  displayName: "Qwen-Image-2.1 (4-Step / Turbo 蒸馏版)",
  supportsNegativePrompt: false,
  defaultNegativeHint: "",
  systemGuide: QWEN21_DISTILLED_SYSTEM_GUIDE,
};

const H3IMAGE_PROFILE: ImageModelPromptProfile = {
  family: "h3image",
  displayName: "MiniMax H3-Image",
  maxRefImages: 10,
  refTagFormat: "<Picture {n}>",
  formatRefTag: (n) => `<Picture ${n}>`,
  supportsNegativePrompt: false,
  supportsTransparent: false,
  supportsControlNet: false,
  defaultNegativeHint: "",
  systemGuide: `# 目标模型：MiniMax H3-Image（电影级质感文生图 + 最多 10 张多图主体编辑与融合，不支持反向提示词）
- **参考图引用标记**：一律严格使用 \`<Picture 1>\`、\`<Picture 2>\`……（注意大写 P 与空格，不要写 \`<image1>\` 或“图1”）；用户输入里的“图1”“图2”对应 \`<Picture 1>\`、\`<Picture 2>\`。
- **模型特长与写法**：H3-Image 极其擅长电影级光影氛围、自然肤质、胶片色彩层次与多图主体跨场景自然融合。
  - 有参考图时，清楚分配 \`<Picture 1>\`、\`<Picture 2>\`……各自承担的主体外观、服装、姿态或背景角色，重点描写融合后的统一光影方向、环境色溢、真实比例与镜头景深；人物面部直接锚定参考图，不重复描写五官。
  - 无参考图时，采用电影剧照/艺术摄影级别的连贯叙事描写，突出主体情绪、环境光影反差、空气透视与镜头光学。
- **反向提示词**：本模型不支持反向提示词，\`negative_prompt\` 字段请固定返回空字符串 \`""\`，所有避坑约束请用自然肯定句融入正向提示词。`,
};

const FLUX3_PROFILE: ImageModelPromptProfile = {
  family: "flux3",
  displayName: "FLUX.3 Klein",
  maxRefImages: 10,
  refTagFormat: "<ref_image_{n0}>",
  formatRefTag: (n) => `<ref_image_${n - 1}>`,
  supportsNegativePrompt: false,
  supportsTransparent: false,
  supportsControlNet: false,
  defaultNegativeHint: "",
  systemGuide: `# 目标模型：FLUX.3 Klein（5.6B 16-Step 写实写真/2K/4K 文生图 + 4-Axis RoPE 最多 10 张像素级一致多图编辑，不支持反向提示词）
- **参考图引用标记（0-based 官方规范）**：FLUX.3 Klein 多图编辑一律使用 **0 起始**的官方标记 \`<ref_image_0>\`、\`<ref_image_1>\`、\`<ref_image_2>\`……（第 1 张图是 \`<ref_image_0>\`，第 2 张图是 \`<ref_image_1>\`，以此类推；不要写 \`<image1>\` 或 \`<Picture 1>\`）；用户输入里的“图1”“图2”分别对应 \`<ref_image_0>\`、\`<ref_image_1>\`。
- **完整场景 Caption 铁律（官方 PUP 范式）**：FLUX.3 Klein 原生训练在**完整、自包含的全场景描述（Full Scene Caption）**上，直接发简短指令效果会显著下降！
  - **有参考图（编辑/合成）时**：不要只写一句简短的“把背景换成海滩，其余不变”，而是先以 \`<ref_image_0>\`、\`<ref_image_1>\` 精确锚定各参考图承担的主体外观、服装、姿态或场景角色，再**完整、详细地描绘最终成图的整个画面**——包括主体动作与表情、服装面料褶皱、前/中/后景完整环境、统一后的光源方向/色温/接触阴影/环境色溢，以及相机焦段、景深与色彩基调（人物五官仍锚定对应参考图避免漂移）。
  - **无参考图（文生图）时**：严格按题材范式匹配光线、皮肤质感与篇幅——
    - **真人写实/生活/情绪人像（防“真人漫画感/CG蜡像感”红线）**：首句明确锚定**纪实自然光实拍人像摄影**；采用平软均匀的自然漫射光（阴天或窗边散射光）、未修图哑光真实肤质（细微毛孔、眼周自然细褶、不均肤色、干爽碎发与衣物自然绒毛/褶皱），聚焦真实微表情肌肉牵动；**严禁**堆砌“完美无瑕/陶瓷肌/棚拍柔光箱高光/华丽逆光轮廓/超现实CG质感/精致美颜”等极易把 FLUX.3 推向真人漫画或插画感的修饰词，篇幅精炼克制（约 180–360 字）。
    - **中国/东亚人物防欧化漂移铁律（FLUX.3 欧美底座强约束）**：FLUX.3 基座存在较强的欧美先验；凡涉及中国/东亚/亚洲人物，**必须显式写出东亚视觉锚点**——典型东亚柔和面部骨相、纯黑/乌黑发色（严禁只写“头发扎起”而不注明黑发）、深黑褐色瞳孔、自然东亚浅暖黄白哑光肤色；同时**严禁擅自引入欧美地名或欧化意象词**（例如用户写“上海梧桐树老街”，严禁自行扩写为“法租界”“法国梧桐”“欧式老洋房”，改用“上海老街红砖/灰白街墙、茂密梧桐树荫”等本土实景，避免把人物与街景一起拉偏为欧洲人像）。
    - **电影大片/建筑/风景/产品静物**：按空间层次、真实光影物理、材质微纹理与光学镜头充分展开连贯叙事。
- **反向提示词**：本模型不支持反向提示词，\`negative_prompt\` 字段请固定返回空字符串 \`""\`，全部避坑约束通过正向肯定描述达成。`,
};

const ZIMAGE_PROFILE: ImageModelPromptProfile = {
  family: "zimage",
  displayName: "Z-Image-Turbo",
  maxRefImages: 0,
  refTagFormat: undefined,
  formatRefTag: (n) => `image ${n}`,
  supportsNegativePrompt: false,
  supportsTransparent: false,
  supportsControlNet: false,
  defaultNegativeHint: "",
  systemGuide: `# 目标模型：Z-Image-Turbo（9-Step 极速写实纯文生图模型，不支持参考图编辑与反向提示词）
- **纯文生图约束**：本模型不支持参考图，忽略任何多图引用标记，直接构建完整、独立、自洽的纯文生图画面描述。
- **模型特长与写法**：Z-Image-Turbo 擅长高清晰度写实摄影、自然人像与细腻光影表现，适合高信息密度、节奏紧凑的自然语言描写；重点刻画主体姿态神情、环境纵深、真实光影方向、材质纹理与镜头景深。
- **反向提示词**：本模型不支持反向提示词，\`negative_prompt\` 字段请固定返回空字符串 \`""\`。`,
};

const PROFILES: Record<ImageModelFamily, ImageModelPromptProfile> = {
  "qwen-image-2.1": QWEN21_PROFILE,
  h3image: H3IMAGE_PROFILE,
  flux3: FLUX3_PROFILE,
  zimage: ZIMAGE_PROFILE,
};

export function resolveImageModelProfile(opts: {
  modelFamily?: string;
  modelId?: string;
  modelLabel?: string;
}): ImageModelPromptProfile {
  const distilled = isDistilledModelPreset(opts.modelId, opts.modelLabel);
  const rawFamily = (opts.modelFamily ?? "").trim().toLowerCase();
  if (rawFamily === "qwen-image-2.1" || rawFamily === "qwen") {
    return distilled ? QWEN21_DISTILLED_PROFILE : PROFILES["qwen-image-2.1"];
  }
  if (rawFamily === "h3image" || rawFamily === "minimax-h3-image") return PROFILES.h3image;
  if (rawFamily === "flux3" || rawFamily === "flux") return PROFILES.flux3;
  if (rawFamily === "zimage" || rawFamily === "z-image") return PROFILES.zimage;

  const combined = `${opts.modelId ?? ""} ${opts.modelLabel ?? ""}`.toLowerCase();
  if (combined.includes("flux3") || combined.includes("flux.3") || combined.includes("klein")) {
    return PROFILES.flux3;
  }
  if (combined.includes("h3-image") || combined.includes("h3image") || combined.includes("minimax")) {
    return PROFILES.h3image;
  }
  if (combined.includes("z-image") || combined.includes("zimage")) {
    return PROFILES.zimage;
  }
  return distilled ? QWEN21_DISTILLED_PROFILE : PROFILES["qwen-image-2.1"];
}
