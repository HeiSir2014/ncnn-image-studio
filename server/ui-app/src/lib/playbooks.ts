export interface StylePlaybook {
  id: string;
  name: string;
  category: string;
  summary: string;
  palette: [string, string, string, string];
  model: string;
  aspectRatio: string;
  loraPath: string | null;
  loraScale: number;
  srScale: 0 | 1 | 2 | 4;
  srCreativity: number;
  promptPrefix: string;
}

/**
 * OpenMontage-inspired Visual Style Playbooks calibrated against our 42-case Xianggongyun benchmark.
 */
export const VISUAL_PLAYBOOKS: StylePlaybook[] = [
  {
    id: "clear-film-portrait",
    name: "清透胶片人像",
    category: "写实写真",
    summary: "清晨自然散射光 + 真实哑光毛孔肤质 + Lenovo 0.85 + KSR ×2 强度4。",
    palette: ["#E9E4DC", "#C8B8A6", "#4A443F", "#8FA4B5"],
    model: "qwen-image-2.1-turbo",
    aspectRatio: "3:4",
    loraPath: "lenovo.safetensors",
    loraScale: 0.85,
    srScale: 2,
    srCreativity: 4,
    promptPrefix: "自然散射光人像摄影，哑光真实肤质可见细微毛孔与自然发丝，浅灰素色墙面与清透胶片颗粒，",
  },
  {
    id: "hanfu-cinematic",
    name: "国风汉服电影大片",
    category: "古风电影",
    summary: "青黛与暖金电影色调 + 细腻织锦素纱层次 + 自然留白构图。",
    palette: ["#2D4A43", "#D8A95B", "#F3EDE2", "#1B2624"],
    model: "qwen-image-2.1-turbo",
    aspectRatio: "3:4",
    loraPath: "canon.safetensors",
    loraScale: 0.7,
    srScale: 2,
    srCreativity: 4,
    promptPrefix: "中国古典电影摄影质感，青黛与暖金柔和影调，宋制汉服细腻丝绸织纹与发钗光泽，江南柔光氛围，",
  },
  {
    id: "anime-cel",
    name: "纯正 2D 日系赛璐璐",
    category: "二次元动画",
    summary: "关闭写实 LoRA，锁定 2D 手绘线条与平涂赛璐璐光影，超分强度锁死 2 防加噪。",
    palette: ["#60A5FA", "#F472B6", "#FEF3C7", "#1E293B"],
    model: "qwen-image-2.1-turbo",
    aspectRatio: "3:4",
    loraPath: null,
    loraScale: 0.85,
    srScale: 2,
    srCreativity: 2,
    promptPrefix: "2D 日系手绘赛璐璐动画电影剧照，干练细腻线稿，通透清新色彩与赛璐璐硬边高光，无3D渲染感，",
  },
  {
    id: "luxury-macro-kv",
    name: "高定珠宝 / 商业微距 KV",
    category: "商业电商",
    summary: "棚拍轮廓光 + 拉丝金属与宝石切面微观纹理 + KSR ×2 强度5 拉满材质质感。",
    palette: ["#111827", "#D4AF37", "#E5E7EB", "#4B5563"],
    model: "qwen-image-2.1-turbo",
    aspectRatio: "1:1",
    loraPath: null,
    loraScale: 0.85,
    srScale: 2,
    srCreativity: 5,
    promptPrefix: "高端商业广告静物微距摄影，精确棚拍轮廓光与通透折射高光，极细拉丝金属与材质纹理，居中留白构图，",
  },
  {
    id: "retro-grain-mood",
    name: "复古胶片情绪街拍",
    category: "胶片情绪",
    summary: "Grainscape 0.7 颗粒暗调 + 35mm 定焦人文街头氛围。",
    palette: ["#1F2421", "#D97706", "#374151", "#F5EFE6"],
    model: "qwen-image-2.1-turbo",
    aspectRatio: "2:3",
    loraPath: "grainscape.safetensors",
    loraScale: 0.7,
    srScale: 2,
    srCreativity: 4,
    promptPrefix: "35mm 柯达胶片人文街拍，自然高反差光影与克制颗粒感，真实纪实抓拍氛围，",
  },
  {
    id: "watercolor-storybook",
    name: "温暖手绘水彩绘本",
    category: "绘本插画",
    summary: "纸纹水彩晕染 + 温暖柔和插画色调 + KSR ×2 强度2 保护笔触。",
    palette: ["#2D5016", "#FFB347", "#F5F0E8", "#8B9A7E"],
    model: "qwen-image-2.1-turbo",
    aspectRatio: "4:3",
    loraPath: null,
    loraScale: 0.85,
    srScale: 2,
    srCreativity: 2,
    promptPrefix: "手绘透明水彩绘本插画，清晰水彩纸纹与柔和笔触晕染，温暖治愈童话光影与丰富前景层次，",
  },
];
