/**
 * 分模型 Prompt Profile 注册表（前后端能力与参考图标记的单一真相源）。
 */

export type ImageModelFamily = "qwen-image-2.1" | "h3image" | "flux3" | "ideogram" | "zimage";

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
- **无参考图（文生图模式）**：第一句严格按「媒介锁定铁律」定调准确媒介风格（真实摄影 / 2D 动漫 / 厚涂立绘 / 3D 盲盒 / 商业产品）、景别与核心主体——**日常服装（水手服/校服/汉服/礼服）若无动漫词一律保持真实摄影，严禁擅自脑补成动画**；写实少女/古风人像采用明亮通透自然光与克制篇幅，拒绝灰暗低曝与塑料磨皮词；动漫/厚涂保持鲜明高饱和对比与近中景动态张力。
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
  - **无参考图（文生图）时**：严格遵守「媒介锁定铁律」，按题材分流：
    - **非摄影媒介守卫（2D 动漫 / 游戏厚涂 / 3D 盲盒潮玩，最高优先级防真人 Cosplay 劫持）**：凡输入属于二次元动漫（含 \`1girl\`/\`solo\`/动漫游戏角色名/画师名/\`anime\`/\`cel-shade\`/\`qq space\` 等）、厚涂游戏插画或 \`3D style\` 盲盒潮玩，**严禁**套用下方「胶片人像写实实拍」与摄影光学规则！首句必须直接锚定「日系二次元赛璐璐动画插画 / 高精度游戏厚涂插画 / Q版 3D 盲盒潮玩渲染」，保持纯正二次元五官比例、清晰线条/笔触或 3D 卡通造型，绝不写成真人摄影或 Cosplay。
    - **真人写实/生活/情绪人像（仅适用于真实摄影人像，防“真人漫画感”且保东亚高级颜值红线）**：
      - 首句明确锚定**清透自然光胶片人像写真实拍**；用**真实光学与胶片物理**（明亮柔和的窗边/户外漫射自然光、清透日系胶片/Kodak Portra 400 色调、85mm/50mm 浅景深实拍、细腻自然胶片颗粒）来获得真实摄影感，而不是靠给人物脸上堆瑕疵！
      - **严禁在 FLUX.3 年轻人像中堆砌致丑/显老的瑕疵词**：FLUX.3 对字面极其死板，**除非用户明确要求中老年/沧桑感**，否则**严禁**写入“可见毛孔、肤色不均、嘴角色差、眼下细纹/细褶、干燥毛躁头发、衣物起球、皮肤凹坑”等词（这些词在 FLUX.3 上会直接把人脸画粗糙显老）；肤质改写为「**白皙清透的自然柔和哑光肤色、细腻真实肌理**」，发质改写为「**丰盈柔顺的乌黑长发、耳畔轻盈碎发**」。
      - 同样**严禁**堆砌“棚拍柔光箱高光/华丽逆光轮廓/超现实CG质感/精致美颜滤镜”等触发真人漫画感或塑料蜡像感的词；篇幅精炼克制（约 180–340 字）。
    - **中国/东亚人物颜值与防欧化漂移铁律（FLUX.3 欧美底座强约束，仅用于写实东亚人像）**：FLUX.3 基座存在较强的欧美先验；凡涉及中国/东亚年轻写实人物，**必须显式写出高审美东亚视觉锚点**——精致小巧的东亚鹅蛋脸/柔和东亚骨相、眉眼清秀、灵动清澈的深黑褐色杏眼、小巧挺直的鼻梁、纯黑/乌黑柔顺发色（严禁只写“扎发”而不注明黑发）、白皙清透的东亚自然哑光肤色；同时**严禁擅自引入欧美地名或欧化意象词**（例如用户写“上海梧桐树老街”，严禁自行扩写为“法租界”“法国梧桐”“欧式老洋房”，改用“上海老街红砖/灰白街墙、茂密梧桐树荫”等本土实景）。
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

const IDEOGRAM_PROFILE: ImageModelPromptProfile = {
  family: "ideogram",
  displayName: "Ideogram 4.6",
  maxRefImages: 10,
  refTagFormat: "image {n}",
  formatRefTag: (n) => `image ${n}`,
  supportsNegativePrompt: false,
  supportsTransparent: false,
  supportsControlNet: false,
  defaultNegativeHint: "",
  systemGuide: `# 目标模型：Ideogram 4.6（12-Step Q8_SQ 原生训练于严格精简 JSON Caption，支持精准文字海报排版、全身人像与最多 10 张参考图无缝重打光编辑，固定 CFG=1.0，不支持反向提示词）
- **核心秘诀（用 DeepSeek Flash 100% 替代官方 840MB Magic Prompt LoRA）**：Ideogram 4.6 的 DiT 原生训练分布就是**单行精简（minified）英文 JSON Caption**（无 Markdown 代码块、无换行、无多余空格、不含 \`aspect_ratio\` / \`target_canvas\` / \`bbox\` 字段）。因此 \`prompt\` 字段请直接输出符合下列官方训练 Schema 的**紧凑单行 JSON 字符串**：
  1. **无参考图（文生图 T2I Schema，字段顺序严格固定）**：
     \`{"high_level_description":"<整图一句话核心概括：媒介风格、景别、主体、构图与光影基调>","compositional_deconstruction":{"background":"<场景壳体、环境氛围、地面/背景材质与光线方向，颜色优先给十六进制色码如 #C82822>","elements":[{"type":"obj","desc":"<独立主体/人物/道具/服装配件的精细描写>"},{"type":"text","text":"<需要渲染的精确字符>","desc":"<文字位置、字体风格、大小、对齐方式与十六进制色码>"}]}}\`
     - 规则：\`elements\` 中每个独立主体是一个 \`"type":"obj"\` 条目；画面中每一处印刷/标牌/刊头文字必须拆成单独的 \`"type":"text"\` 条目并把精确文本放在 \`"text"\` 字段里（文字内容保持用户要求的语种，其余描述字段一律用精准英文）；严禁添加 \`aspect_ratio\` 或 \`bbox\` 字段。
  2. **有参考图（编辑/多图合成 Edit Schema，字段顺序严格固定，\`image 1\` 为被编辑主图）**：
     \`{"instruction_caption":{"high_level_instruction":"<一句概括核心编辑目标与光影融合方向>","content_change_instructions":[{"type":"<如 background|clothing|object|lighting>","desc":"<具体要新增或替换的内容与自然位置，严禁写坐标/bbox>"}],"content_that_stay_the_same":[{"type":"<如 subject|face|hair|skin_tone|pose|clothing>","desc":"<必须与 image 1 保持完全一致的主体部位与细节>"}],"style_change_instructions":[{"type":"<如 lighting|color_grading|atmosphere>","desc":"<为匹配新场景需要调整的光照方向、色温、阴影与环境色溢>"}],"style_that_stay_the_same":[{"type":"<如 photography_style|white_balance|lens|realism>","desc":"<保持与 image 1 一致的实拍质感、白平衡、镜头光学与画质风格>"}]}}\`
     - 规则：严格保留 \`instruction_caption\` 内上述 5 个字段名与顺序，每个列表项只含 \`"type"\` 和 \`"desc"\`；严禁出现 \`target_canvas\`、\`bbox\` 或坐标数字，方位一律用自然英文表述。
- **精炼长度红线**：JSON 整体须高信息密度、精炼克制（控制在 **150–260 个英文单词 / ≤350 tokens** 以内），每个条目用 1–2 句精准短语直击核心，严禁同义词堆砌或超长散文式描写，兼顾出图速度与指令遵循度。
- **东亚人像防发红/偏橘红线（与 Flux2 VAE 同源先验纠偏，极其重要）**：Ideogram 4.6 复用 Flux2 VAE 隐空间，在欧美摄影先验下极易把东亚人像的脸颊、眼眶、鼻尖与脖颈拉成偏红/橘黄或浓重腮红！
  - **除非用户明确要求夕阳暖金光、腮红妆或暖黄胶片色调**，否则凡涉及东亚/中国写实人像：
    - 文生图必须在人物与背景描述中显式锁定 **clean fair cool-neutral East Asian skin tone, balanced neutral daylight white balance, natural subtle lip color, without warm orange or reddish facial blush cast**；
    - 编辑模式必须在 \`content_that_stay_the_same\` 中显式加入 \`{"type":"skin_tone","desc":"Preserve the exact fair cool-neutral East Asian skin tone, natural subtle complexion, and clean facial color of image 1 with zero warm orange/red blush shift or sunburned cheek tint"}\`，并在 \`style_that_stay_the_same\` 中显式锁定 \`{"type":"white_balance","desc":"Maintain the exact neutral-cool daylight white balance and restrained low-saturation color palette of image 1; avoid warm amber, orange, or reddish skin color cast"}\`；严禁将“清晨自然光/柔润胶片”擅自翻成 warm golden-hour sunset 或 heavy Kodak amber。
- **反向提示词**：本模型不支持反向提示词，\`negative_prompt\` 字段请固定返回空字符串 \`""\`。`,
};

const PROFILES: Record<ImageModelFamily, ImageModelPromptProfile> = {
  "qwen-image-2.1": QWEN21_PROFILE,
  h3image: H3IMAGE_PROFILE,
  flux3: FLUX3_PROFILE,
  ideogram: IDEOGRAM_PROFILE,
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
  if (rawFamily === "ideogram" || rawFamily === "ideogram-4.6" || rawFamily === "ideogram4") return PROFILES.ideogram;
  if (rawFamily === "zimage" || rawFamily === "z-image") return PROFILES.zimage;

  const combined = `${opts.modelId ?? ""} ${opts.modelLabel ?? ""}`.toLowerCase();
  if (combined.includes("ideogram")) {
    return PROFILES.ideogram;
  }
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
