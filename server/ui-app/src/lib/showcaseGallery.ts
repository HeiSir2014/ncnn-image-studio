export type ShowcaseStyleCategory =
  | "cinema"
  | "poster"
  | "portrait"
  | "product"
  | "architecture"
  | "illustration";

export interface ShowcaseGalleryItem {
  id: string;
  category: ShowcaseStyleCategory;
  styleLabel: string;
  modelId: string;
  modelLabel: string;
  title: string;
  src: string;
  width: number;
  height: number;
  aspect: string;
  prompt: string;
}

/**
 * Curated visual inspiration gallery shared by the Workbench empty state and Style Playbooks.
 * Keep filenames and prompts aligned with `server/ui/landing.html` and `server/src/remix_cache.ts`
 * so trial users clicking "做同款" receive zero-latency cached hits on first submit.
 */
export const SHOWCASE_GALLERY_ITEMS: ShowcaseGalleryItem[] = [
  {
    id: "land_05",
    category: "cinema",
    styleLabel: "电影剧照",
    modelId: "minimax-h3-image",
    modelLabel: "MiniMax H3-Image",
    title: "海滨复古列车",
    src: "/showcase/land_05_cinema_train.webp",
    width: 1344,
    height: 768,
    aspect: "16:9",
    prompt:
      "Poetic Japanese coastal cinema film still on 35mm anamorphic lens, warm late-afternoon golden sunlight streaming obliquely through tall windows of a quiet vintage wooden seaside train carriage traveling along the sparkling azure Pacific Ocean, soft sea breeze lifting a sheer white linen curtain, olive velvet seats glowing in warm sunbeams",
  },
  {
    id: "land_11",
    category: "portrait",
    styleLabel: "人像写实",
    modelId: "flux3-klein",
    modelLabel: "FLUX.3 Klein",
    title: "暗墙斜光人像",
    src: "/showcase/land_11_chiaroscuro_portrait.webp",
    width: 896,
    height: 1152,
    aspect: "3:4",
    prompt:
      "Editorial studio portrait photographed on Hasselblad medium-format film, poised young East Asian woman in a tailored black wool turtleneck standing against a textured dark charcoal plaster wall, a single crisp diagonal beam of natural architectural window light sculpting soft chiaroscuro across her face and shoulder, authentic matte skin texture",
  },
  {
    id: "land_01",
    category: "poster",
    styleLabel: "海报排版",
    modelId: "ideogram-4.6",
    modelLabel: "Ideogram 4.6",
    title: "FORM & LIGHT 器物展",
    src: "/showcase/land_01_editorial_poster.webp",
    width: 896,
    height: 1152,
    aspect: "3:4",
    prompt:
      "Minimalist Swiss-Japanese contemporary design exhibition poster photography on warm alabaster travertine plinth, sculptural frosted cobalt glass and matte white bisque ceramic vessels casting crisp diagonal afternoon shadows, bold Swiss grotesk headline 'FORM & LIGHT' and subtitle 'AUTUMN EXHIBITION 2026'",
  },
  {
    id: "land_14",
    category: "cinema",
    styleLabel: "电影剧照",
    modelId: "minimax-h3-image",
    modelLabel: "MiniMax H3-Image",
    title: "雨夜木巷灯笼",
    src: "/showcase/land_14_rain_alley_cinema.webp",
    width: 1344,
    height: 768,
    aspect: "16:9",
    prompt:
      "Atmospheric 35mm anamorphic night cinema film still, quiet rain-slicked East Asian cobblestone backstreet at dusk, warm amber tungsten glow spilling from a small wooden lantern eatery doorway contrasting with cool misty teal-blue rain reflections shimmering on wet asphalt, gentle steam rising, Kodak Vision3 500T film grain",
  },
  {
    id: "land_07",
    category: "portrait",
    styleLabel: "人像写实",
    modelId: "flux3-klein",
    modelLabel: "FLUX.3 Klein",
    title: "午后高窗胶片人像",
    src: "/showcase/land_07_fashion_portrait.webp",
    width: 896,
    height: 1152,
    aspect: "3:4",
    prompt:
      "清透自然光时尚杂志胶片人像写真实拍，年轻东亚女性侧身轻坐于极简清水混凝土艺术馆高窗旁，白皙清透的自然柔和哑光肤色与乌黑低挽长发，身着剪裁利落的象牙白亚麻羊毛西装外套，柔和明亮的午前漫射自然光斜洒肩头与浅灰墙面并投下橄榄枝树影，85mm 浅景深 Kodak Portra 400 胶片色调",
  },
  {
    id: "land_15",
    category: "architecture",
    styleLabel: "建筑空间",
    modelId: "z-image-turbo",
    modelLabel: "Z-Image-Turbo",
    title: "赤砂暮色光门",
    src: "/showcase/land_15_desert_monolith.webp",
    width: 896,
    height: 1152,
    aspect: "3:4",
    prompt:
      "Minimalist sculptural desert architecture photographed on medium-format film at twilight, a monumental monolithic pale terracotta sandstone concrete archway rising from smooth wind-rippled ochre sand dunes, framing an open expanse of serene cool turquoise-indigo dusk sky, quiet architectural light geometry",
  },
  {
    id: "land_03",
    category: "product",
    styleLabel: "产品静物",
    modelId: "ideogram-4.6",
    modelLabel: "Ideogram 4.6",
    title: "NO. 04 雪松香水",
    src: "/showcase/land_03_perfume_still.webp",
    width: 1024,
    height: 1024,
    aspect: "1:1",
    prompt:
      "Luxury Scandinavian botanical perfume commercial still-life photography, sunlit fluted amber-smoked glass flacon with matte black ceramic cap resting on wet dark volcanic basalt stone beside a fresh cedar twig, crisp luminous amber glass caustics, minimalist cream cotton paper label printed with 'NO. 04 CEDAR' and 'EAU DE PARFUM'",
  },
  {
    id: "land_12",
    category: "illustration",
    styleLabel: "动画插画",
    modelId: "qwen-image-2.1-turbo",
    modelLabel: "Qwen-Image-2.1",
    title: "夏末海风车站",
    src: "/showcase/land_12_anime_sky_station.webp",
    width: 1344,
    height: 768,
    aspect: "16:9",
    prompt:
      "纯正2D日系手绘赛璐璐剧场版动画电影剧照，夏末阳光明媚的海滨轻轨天桥与旧车站，远方是波光粼粼的蔚蓝大海，清澈碧蓝高空中翻涌着洁白明亮的巨大积雨云，暖金色午后日光在混凝土台阶与铁轨上投下干净利落的赛璐璐阴影，细腻手绘背景美术质感，无3D渲染感",
  },
  {
    id: "land_09",
    category: "poster",
    styleLabel: "海报排版",
    modelId: "qwen-image-2.1-turbo",
    modelLabel: "Qwen-Image-2.1",
    title: "《春山茶事》茶展",
    src: "/showcase/land_09_zh_tea_poster.webp",
    width: 896,
    height: 1152,
    aspect: "3:4",
    prompt:
      "现代宋式极简美学茶展艺术海报摄影，浅米白宣纸质感素雅背景，深青石板上天青色汝窑瓷壶正轻缓倾注清澈碧绿春茶落入白瓷茶盏，细腻柔白热气在清晨柔和自然光里袅袅升腾，旁置嫩绿春茶新芽，右上方留白处排版深墨色竖排宋体大字「春山茶事」，左下角配印章与细字「清明新茶 · 雅集」",
  },
  {
    id: "land_13",
    category: "product",
    styleLabel: "产品静物",
    modelId: "flux3-klein",
    modelLabel: "FLUX.3 Klein",
    title: "祖母绿金镯微距",
    src: "/showcase/land_13_jewelry_macro.webp",
    width: 896,
    height: 1152,
    aspect: "3:4",
    prompt:
      "Luxury commercial high-jewelry macro still-life photography, a sculptural brushed 18k champagne gold open cuff bracelet set with a single rectangular faceted deep forest-green emerald resting on pale fluted travertine marble, crisp morning sunbeam casting delicate golden light caustics across the stone, ultra-clean architectural minimalism, magazine editorial lighting",
  },
  {
    id: "land_10",
    category: "architecture",
    styleLabel: "建筑空间",
    modelId: "z-image-turbo",
    modelLabel: "Z-Image-Turbo",
    title: "蓝调峡湾建筑",
    src: "/showcase/land_10_nordic_pavilion.webp",
    width: 1344,
    height: 768,
    aspect: "16:9",
    prompt:
      "Minimalist Nordic architectural photography captured on medium-format camera at crisp blue-hour twilight, cantilevered pale concrete and warm cedar glass pavilion perched quietly beside a mirror-still glacial fjord surrounded by snow-dusted granite peaks, warm golden interior light reflecting cleanly across glassy dark water",
  },
  {
    id: "land_16",
    category: "poster",
    styleLabel: "海报排版",
    modelId: "qwen-image-2.1-turbo",
    modelLabel: "Qwen-Image-2.1",
    title: "FLORA 09 植物志",
    src: "/showcase/land_16_botanical_magazine.webp",
    width: 1024,
    height: 1024,
    aspect: "1:1",
    prompt:
      "独立艺术植物志杂志封面平面设计实拍，浅米白棉纸纹理底色，一朵盛开的纯白山茶花与深绿光泽叶片旁静置一块透明光学玻璃三棱镜并折射出极细微清透的光谱光斑，上方居中优雅黑色高对比衬线英文字体排版「FLORA」，下方小字「ISSUE 09 · BOTANICAL ARCHIVE」，自然散射柔和日光，瑞士与日式极简编辑美学",
  },
];
