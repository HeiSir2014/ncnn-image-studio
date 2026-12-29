export type ShowcaseStyleCategory =
  | "cinema"
  | "poster"
  | "brand"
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
 * Filenames and prompts align with `server/ui/landing.html` and `server/src/remix_cache.ts`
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
    id: "gd_logo_swiss",
    category: "brand",
    styleLabel: "品牌标志",
    modelId: "qwen-image-2.1-turbo",
    modelLabel: "Qwen-Image-2.1",
    title: "SOLIS 瑞士几何标",
    src: "/showcase/gd_logo_swiss.webp",
    width: 1024,
    height: 1024,
    aspect: "1:1",
    prompt:
      "Swiss International modernist graphic design logo identity centered on clean warm cream paper, bold geometric vermilion-red semi-circle sun and crisp ink-black architectural grid bars forming a minimal emblem, sharp neo-grotesk typography 'SOLIS ROASTERY' below, Bauhaus Swiss poster precision, flat 2D vector print aesthetic",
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
    height: 1195,
    aspect: "3:4",
    prompt:
      "Editorial studio portrait photographed on Hasselblad medium-format film, poised young East Asian woman in a tailored black wool turtleneck standing against a textured dark charcoal plaster wall, a single crisp diagonal beam of natural architectural window light sculpting soft chiaroscuro across her face and shoulder, authentic matte skin texture",
  },
  {
    id: "gd_pkg_craft",
    category: "brand",
    styleLabel: "实体包装",
    modelId: "qwen-image-2.1-turbo",
    modelLabel: "Qwen-Image-2.1",
    title: "YUZU NO.7 气泡茶罐",
    src: "/showcase/gd_pkg_craft.webp",
    width: 896,
    height: 1152,
    aspect: "3:4",
    prompt:
      "Contemporary tactile beverage packaging design studio photography, two sleek matte ivory aluminum sparkling yuzu tea cans standing at slight angles on cool pale limestone, vibrant risograph-printed citrus yellow and cobalt blue botanical wrap labels with crisp bold grotesk typography 'YUZU NO.7', fresh condensation droplets, bright architectural daylight",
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
    id: "gd_stickers_sheet",
    category: "brand",
    styleLabel: "贴纸图标",
    modelId: "qwen-image-2.1-turbo",
    modelLabel: "Qwen-Image-2.1",
    title: "瑞士风模切贴纸套组",
    src: "/showcase/gd_stickers_sheet.webp",
    width: 1024,
    height: 1024,
    aspect: "1:1",
    prompt:
      "Swiss modernist flat-vector die-cut graphic sticker sheet arranged neatly in a 3x3 grid on warm light-gray desk mat, 9 cohesive bold-white-border die-cut stickers in vermilion red, cobalt blue, ochre yellow and ink black depicting a pour-over coffee kettle, vinyl record, analog camera, croissant, tulip, star, sun, ceramic mug and typography badge 'CREATE', crisp tactile matte vinyl print aesthetic",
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
    height: 756,
    aspect: "16:9",
    prompt:
      "Atmospheric 35mm anamorphic night cinema film still, quiet rain-slicked East Asian cobblestone backstreet at dusk, warm amber tungsten glow spilling from a small wooden lantern eatery doorway contrasting with cool misty teal-blue rain reflections shimmering on wet asphalt, gentle steam rising, Kodak Vision3 500T film grain",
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
  {
    id: "land_15",
    category: "architecture",
    styleLabel: "建筑空间",
    modelId: "z-image-turbo",
    modelLabel: "Z-Image-Turbo",
    title: "赤砂暮色光门",
    src: "/showcase/land_15_desert_monolith.webp",
    width: 896,
    height: 1195,
    aspect: "3:4",
    prompt:
      "Minimalist sculptural desert architecture photographed on medium-format film at twilight, a monumental monolithic pale terracotta sandstone concrete archway rising from smooth wind-rippled ochre sand dunes, framing an open expanse of serene cool turquoise-indigo dusk sky, quiet architectural light geometry",
  },
  {
    id: "gd_logo_woodcut",
    category: "brand",
    styleLabel: "品牌标志",
    modelId: "qwen-image-2.1-turbo",
    modelLabel: "Qwen-Image-2.1",
    title: "SOLIS 木刻版画标",
    src: "/showcase/gd_logo_woodcut.webp",
    width: 1024,
    height: 1024,
    aspect: "1:1",
    prompt:
      "Minimalist artisanal woodcut linocut ink logo design centered on warm off-white cotton paper, bold hand-carved black ink rising sun and golden wheat stalk emblem inside a crisp circle, clean bold geometric uppercase wordmark 'SOLIS' underneath, Midjourney graphic design style, flat 2D print clarity, generous negative space",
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
];
