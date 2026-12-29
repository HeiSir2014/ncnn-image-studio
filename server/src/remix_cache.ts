import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import type { ServerConfig } from "./config";
import type { HistoryStore } from "./history";

export interface RemixCacheEntry {
  id: string;
  modelId: string;
  file: string;
  width: number;
  height: number;
  loraPath?: string;
  prompts: string[];
}

export const LANDING_REMIX_ENTRIES: RemixCacheEntry[] = [
  {
    id: "land_01",
    modelId: "ideogram-4.6",
    file: "land_01_editorial_poster.webp",
    width: 896,
    height: 1152,
    prompts: [
      "Minimalist Swiss-Japanese contemporary design exhibition poster photography on warm alabaster travertine plinth, sculptural frosted cobalt glass and matte white bisque ceramic vessels casting crisp diagonal afternoon shadows, bold Swiss grotesk headline 'FORM & LIGHT' and subtitle 'AUTUMN EXHIBITION 2026'",
      "Minimalist Swiss-Japanese contemporary design exhibition poster photography on warm alabaster paper, sculptural frosted cobalt glass and matte white ceramic vessels casting crisp diagonal sunlight shadows, bold Swiss grotesk headline 'FORM & LIGHT' and subtitle 'AUTUMN EXHIBITION 2026'",
    ],
  },
  {
    id: "land_02",
    modelId: "ideogram-4.6",
    file: "land_02_zh_film_poster.webp",
    width: 896,
    height: 1152,
    prompts: [
      "Refined East Asian arthouse cinema film poster photographed on 35mm film, quiet misty Jiangnan lakeside wooden veranda at cool blue-hour dawn, poised young East Asian woman in a tailored charcoal wool coat holding a pale oiled-paper umbrella looking toward the misty water, vertical Song-serif Chinese title '雾渡' in upper-right pale fog and subtle credit 'A FILM BY STUDIO'",
    ],
  },
  {
    id: "land_03",
    modelId: "ideogram-4.6",
    file: "land_03_perfume_still.webp",
    width: 1024,
    height: 1024,
    prompts: [
      "Luxury Scandinavian botanical perfume commercial still-life photography, sunlit fluted amber-smoked glass flacon with matte black ceramic cap resting on wet dark volcanic basalt stone beside a fresh cedar twig, crisp luminous amber glass caustics, minimalist cream cotton paper label printed with 'NO. 04 CEDAR' and 'EAU DE PARFUM'",
    ],
  },
  {
    id: "land_04",
    modelId: "ideogram-4.6",
    file: "land_04_vinyl_cover.webp",
    width: 1024,
    height: 1024,
    prompts: [
      "Contemporary mid-century Bauhaus indie jazz vinyl album cover graphic design printed on tactile warm ivory cotton paper, overlapping ultramarine blue quarter-circle arch, warm vermilion red solid sun disc, and crisp ink-black architectural lines, bold Swiss neo-grotesk title 'MIDNIGHT ECHO' and 'QUARTET — STEREO'",
    ],
  },
  {
    id: "land_05",
    modelId: "minimax-h3-image",
    file: "land_05_cinema_train.webp",
    width: 1344,
    height: 768,
    prompts: [
      "Poetic Japanese coastal cinema film still on 35mm anamorphic lens, warm late-afternoon golden sunlight streaming obliquely through tall windows of a quiet vintage wooden seaside train carriage traveling along the sparkling azure Pacific Ocean, soft sea breeze lifting a sheer white linen curtain, olive velvet seats glowing in warm sunbeams",
      "Poetic Japanese coastal cinema film still on 35mm anamorphic lens, warm late-afternoon golden sunlight streaming through tall windows of a quiet vintage wooden seaside train carriage overlooking the sparkling Pacific Ocean, soft sea breeze lifting a sheer linen curtain",
    ],
  },
  {
    id: "land_06",
    modelId: "minimax-h3-image",
    file: "land_06_scifi_botanical.webp",
    width: 1344,
    height: 768,
    prompts: [
      "Breathtaking solarpunk cinema wide shot filmed on IMAX 70mm, soaring curved glass and warm timber botanical conservatory atrium suspended high above clouds, lush terraced ferns and ancient olive trees reflected in a mirror-still shallow stone water channel, crisp afternoon sunbeams piercing fine drifting mist",
    ],
  },
  {
    id: "land_07",
    modelId: "flux3-klein",
    file: "land_07_fashion_portrait.webp",
    width: 896,
    height: 1152,
    prompts: [
      "清透自然光时尚杂志胶片人像写真实拍，年轻东亚女性侧身轻坐于极简清水混凝土艺术馆高窗旁，白皙清透的自然柔和哑光肤色与乌黑低挽长发，身着剪裁利落的象牙白亚麻羊毛西装外套，柔和明亮的午前漫射自然光斜洒肩头与浅灰墙面并投下橄榄枝树影，85mm 浅景深 Kodak Portra 400 胶片色调",
      "清透自然光时尚杂志胶片人像写真实拍，年轻东亚女性身着象牙白亚麻西装外套轻坐于清水混凝土艺术馆高窗旁，柔和午前漫射光斜洒墙面并投下橄榄枝树影，85mm 浅景深 Kodak Portra 400 色调",
    ],
  },
  {
    id: "land_08",
    modelId: "flux3-klein",
    file: "land_08_ceramic_atelier.webp",
    width: 1024,
    height: 1024,
    prompts: [
      "杂志级极简建筑室内自然光摄影实拍，京都安静通透的木构陶艺工作室，旧橡木长工作台上错落陈列手工拉坯哑光粗陶花器、米白釉面茶碗与竹制修坯刀，柔和清亮的清晨日光穿过半透明和纸障子门斜照桌面与素泥墙面，50mm 中画幅胶片实拍",
    ],
  },
  {
    id: "land_09",
    modelId: "qwen-image-2.1-turbo",
    file: "land_09_zh_tea_poster.webp",
    width: 896,
    height: 1152,
    prompts: [
      "现代宋式极简美学茶展艺术海报摄影，浅米白宣纸质感素雅背景，深青石板上天青色汝窑瓷壶正轻缓倾注清澈碧绿春茶落入白瓷茶盏，细腻柔白热气在清晨柔和自然光里袅袅升腾，旁置嫩绿春茶新芽，右上方留白处排版深墨色竖排宋体大字「春山茶事」，左下角配印章与细字「清明新茶 · 雅集」",
      "现代宋式极简美学茶展艺术海报摄影，浅米白宣纸素雅背景，深青石板上天青色汝窑瓷壶倾注清澈碧绿春茶落入白瓷茶盏，细柔热气袅袅升腾，右上方留白处排版深墨色竖排宋体大字「春山茶事」",
    ],
  },
  {
    id: "land_10",
    modelId: "z-image-turbo",
    file: "land_10_nordic_pavilion.webp",
    width: 1344,
    height: 768,
    prompts: [
      "Minimalist Nordic architectural photography captured on medium-format camera at crisp blue-hour twilight, cantilevered pale concrete and warm cedar glass pavilion perched quietly beside a mirror-still glacial fjord surrounded by snow-dusted granite peaks, warm golden interior light reflecting cleanly across glassy dark water",
    ],
  },
  {
    id: "land_11",
    modelId: "flux3-klein",
    file: "land_11_chiaroscuro_portrait.webp",
    width: 896,
    height: 1195,
    prompts: [
      "Editorial studio portrait photographed on Hasselblad medium-format film, poised young East Asian woman in a tailored black wool turtleneck standing against a textured dark charcoal plaster wall, a single crisp diagonal beam of natural architectural window light sculpting soft chiaroscuro across her face and shoulder, authentic matte skin texture",
    ],
  },
  {
    id: "land_12",
    modelId: "qwen-image-2.1-turbo",
    file: "land_12_anime_sky_station.webp",
    width: 1344,
    height: 768,
    prompts: [
      "纯正2D日系手绘赛璐璐剧场版动画电影剧照，夏末阳光明媚的海滨轻轨天桥与旧车站，远方是波光粼粼的蔚蓝大海，清澈碧蓝高空中翻涌着洁白明亮的巨大积雨云，暖金色午后日光在混凝土台阶与铁轨上投下干净利落的赛璐璐阴影，细腻手绘背景美术质感，无3D渲染感",
    ],
  },
  {
    id: "land_13",
    modelId: "flux3-klein",
    file: "land_13_jewelry_macro.webp",
    width: 896,
    height: 1152,
    prompts: [
      "Luxury commercial high-jewelry macro still-life photography, a sculptural brushed 18k champagne gold open cuff bracelet set with a single rectangular faceted deep forest-green emerald resting on pale fluted travertine marble, crisp morning sunbeam casting delicate golden light caustics across the stone, ultra-clean architectural minimalism, magazine editorial lighting",
    ],
  },
  {
    id: "land_14",
    modelId: "minimax-h3-image",
    file: "land_14_rain_alley_cinema.webp",
    width: 1344,
    height: 756,
    prompts: [
      "Atmospheric 35mm anamorphic night cinema film still, quiet rain-slicked East Asian cobblestone backstreet at dusk, warm amber tungsten glow spilling from a small wooden lantern eatery doorway contrasting with cool misty teal-blue rain reflections shimmering on wet asphalt, gentle steam rising, Kodak Vision3 500T film grain",
    ],
  },
  {
    id: "land_15",
    modelId: "z-image-turbo",
    file: "land_15_desert_monolith.webp",
    width: 896,
    height: 1195,
    prompts: [
      "Minimalist sculptural desert architecture photographed on medium-format film at twilight, a monumental monolithic pale terracotta sandstone concrete archway rising from smooth wind-rippled ochre sand dunes, framing an open expanse of serene cool turquoise-indigo dusk sky, quiet architectural light geometry",
    ],
  },
  {
    id: "land_16",
    modelId: "qwen-image-2.1-turbo",
    file: "land_16_botanical_magazine.webp",
    width: 1024,
    height: 1024,
    prompts: [
      "独立艺术植物志杂志封面平面设计实拍，浅米白棉纸纹理底色，一朵盛开的纯白山茶花与深绿光泽叶片旁静置一块透明光学玻璃三棱镜并折射出极细微清透的光谱光斑，上方居中优雅黑色高对比衬线英文字体排版「FLORA」，下方小字「ISSUE 09 · BOTANICAL ARCHIVE」，自然散射柔和日光，瑞士与日式极简编辑美学",
    ],
  },
  {
    id: "gd_logo_woodcut",
    modelId: "qwen-image-2.1-turbo",
    file: "gd_logo_woodcut.webp",
    width: 1024,
    height: 1024,
    prompts: [
      "Minimalist artisanal woodcut linocut ink logo design centered on warm off-white cotton paper, bold hand-carved black ink rising sun and golden wheat stalk emblem inside a crisp circle, clean bold geometric uppercase wordmark 'SOLIS' underneath, Midjourney graphic design style, flat 2D print clarity, generous negative space",
    ],
  },
  {
    id: "gd_logo_swiss",
    modelId: "qwen-image-2.1-turbo",
    file: "gd_logo_swiss.webp",
    width: 1024,
    height: 1024,
    prompts: [
      "Swiss International modernist graphic design logo identity centered on warm off-white cotton paper, bold geometric cobalt blue interlocking architectural diamond and angular diagonal bars in ink black forming a refined minimalist emblem, sharp neo-grotesk typography \"SOLIS ROASTERY\" below, Bauhaus grid precision, flat 2D print clarity, strictly blue and black ink only",
    ],
  },
  {
    id: "gd_logo_folk",
    modelId: "qwen-image-2.1-turbo",
    file: "gd_logo_folk.webp",
    width: 1024,
    height: 1024,
    prompts: [
      "Mid-century Scandinavian folk illustration flat vector bakery emblem logo centered on warm ivory textured paper, stylized terracotta sun, deep forest green botanical leaves and golden crescent bread motif arranged symmetrically, warm retro serif lettering 'SOLIS' integrated below, crisp screen-print graphic design aesthetic",
    ],
  },
  {
    id: "gd_logo_mono",
    modelId: "qwen-image-2.1-turbo",
    file: "gd_logo_mono.webp",
    width: 1024,
    height: 1024,
    prompts: [
      "Ultra-minimalist luxury editorial brand identity stationery card photographed flat-lay from straight above, heavy matte obsidian-black architectural monogram 'S' and razor-clean spaced sans-serif wordmark 'SOLIS' blind-debossed on tactile warm alabaster cotton card stock, soft diagonal studio window shadow, refined graphic design presentation",
    ],
  },
  {
    id: "gd_pkg_craft",
    modelId: "qwen-image-2.1-turbo",
    file: "gd_pkg_craft.webp",
    width: 896,
    height: 1152,
    prompts: [
      "Contemporary tactile beverage packaging design studio photography, two sleek matte ivory aluminum sparkling yuzu tea cans standing at slight angles on cool pale limestone, vibrant risograph-printed citrus yellow and cobalt blue botanical wrap labels with crisp bold grotesk typography 'YUZU NO.7', fresh condensation droplets, bright architectural daylight",
    ],
  },
  {
    id: "gd_stickers_sheet",
    modelId: "qwen-image-2.1-turbo",
    file: "gd_stickers_sheet.webp",
    width: 1024,
    height: 1024,
    prompts: [
      "Swiss modernist flat-vector die-cut graphic sticker sheet arranged neatly in a 3x3 grid on warm light-gray desk mat, 9 cohesive bold-white-border die-cut stickers in vermilion red, cobalt blue, ochre yellow and ink black depicting a pour-over coffee kettle, vinyl record, analog camera, croissant, tulip, star, sun, ceramic mug and typography badge 'CREATE', crisp tactile matte vinyl print aesthetic",
    ],
  },
  {
    id: "mj_med_cyanotype",
    modelId: "qwen-image-2.1-turbo",
    file: "mj_med_cyanotype.webp",
    width: 1024,
    height: 1024,
    prompts: [
      "Cyanotype photographic print of a serene sitting cat surrounded by delicate fern fronds on heavy rough cotton watercolor paper, deep Prussian blue exposure with luminous creamy white botanical silhouettes and hand-brushed emulsion edges, authentic 19th-century sun-print texture",
    ],
  },
  {
    id: "mj_med_risograph",
    modelId: "qwen-image-2.1-turbo",
    file: "mj_med_risograph.webp",
    width: 1024,
    height: 1024,
    prompts: [
      "Risograph two-tone print illustration of a poised sitting cat beside a potted monstera leaf on warm cream archival paper, tactile cobalt blue and warm marigold yellow soy-ink halftone grain with subtle overprint offset texture, contemporary independent print studio aesthetic",
    ],
  },
  {
    id: "mj_med_cutpaper",
    modelId: "qwen-image-2.1-turbo",
    file: "mj_med_cutpaper.webp",
    width: 1024,
    height: 1024,
    prompts: [
      "Multi-layered 3D cut paper diorama artwork of a calm sitting cat perched inside a botanical arched window, hand-cut matte cardstock layers in sage green, warm ochre, slate blue and ivory casting soft crisp directional studio shadows, tactile sculptural paper craft photography",
    ],
  },
  {
    id: "mj_med_ukiyoe",
    modelId: "qwen-image-2.1-turbo",
    file: "mj_med_ukiyoe.webp",
    width: 1024,
    height: 1024,
    prompts: [
      "Traditional carved woodblock print illustration of a serene cat gazing at drifting golden autumn ginkgo leaves and distant misty mountain ridges, printed in deep indigo, muted ochre, celadon green and sumi ink on textured handmade mulberry paper, refined museum print clarity",
    ],
  },
  {
    id: "gd_print_infographic",
    modelId: "ideogram-4.6",
    file: "gd_print_infographic.webp",
    width: 896,
    height: 1152,
    prompts: [
      "Mid-century Swiss International graphic design editorial infographic poster printed on tactile warm ivory archival cotton paper, clean bold flat geometric screen-print illustration structured in three crisp horizontal rows separated by thin charcoal hairline rules: top giant clean neo-grotesk headline \"BREWING GUIDE\" in deep cobalt blue; row 1 with a cobalt blue gooseneck pour-over kettle and clean bold label \"01 BLOOM\" and \"92°C · 40G\"; row 2 with a sage green fluted ceramic dripper and clean bold label \"02 POUR\" and \"250ML WATER\"; row 3 with a golden glass server carafe and clean bold label \"03 SERVE\" and \"TIME 2:30\"; generous clean margins, zero tiny paragraph text, razor-sharp museum typography and screen-print clarity",
    ],
  },
  {
    id: "gd_icons_cutpaper",
    modelId: "qwen-image-2.1-turbo",
    file: "gd_icons_cutpaper.webp",
    width: 1024,
    height: 1024,
    prompts: [
      "Cohesive 3x3 grid of 9 tactile layered cut-paper square rounded app icons presented cleanly on a soft light warm-gray studio backdrop, depicting a camera, music note, cloud, compass, coffee cup, leaf, paint palette, calendar and spark in harmonious pastel sage, cobalt blue, warm ochre and ivory paper craft layers, soft studio shadows",
    ],
  },
  {
    id: "gd_web_landing",
    modelId: "ideogram-4.6",
    file: "gd_web_landing.webp",
    width: 896,
    height: 1152,
    prompts: [
      "Clean modern architectural studio website landing page UI design presented flat on a soft warm alabaster desk backdrop, crisp white webpage canvas with generous whitespace: top navigation bar showing \"ATELIER NORD\" on left and \"WORKS   STUDIO   CONTACT\" on right; large ultra-clean minimalist black headline \"ARCHITECTURE IN SILENCE\" above a serene wide brutalist concrete pavilion photograph reflected in calm water; structured 3-column project gallery row below featuring three distinct minimalist architectural photographs with clean bold short titles directly underneath reading \"01 KYOTO\", \"02 OSLO\", \"03 ZURICH\" and no extra small body text; sleek matte black footer displaying \"ATELIER NORD 2026\" on left, museum-grade digital UI clarity",
    ],
  },
  {
    id: "gd_ideogram_menu",
    modelId: "ideogram-4.6",
    file: "gd_ideogram_menu.webp",
    width: 896,
    height: 1152,
    prompts: [
      "Overhead flat-lay studio photograph of a refined artisan cafe printed menu card on warm cream textured cotton linen paper resting on pale travertine stone, crisp cobalt blue minimalist botanical wheat line illustration at top, clean high-contrast charcoal serif title \"SOLIS BAKERY\" and well-spaced readable menu lines \"ESPRESSO  28\", \"POUR OVER  36\", \"MATCHA LATTE  34\", \"CARDAMOM BUN  24\", soft natural morning window light casting gentle shadow, Midjourney graphic design print clarity",
    ],
  },
  {
    id: "gd_ideogram_book",
    modelId: "ideogram-4.6",
    file: "gd_ideogram_book.webp",
    width: 896,
    height: 1152,
    prompts: [
      "Editorial still-life studio photograph of a tactile cloth-bound hardcover architecture monograph book standing upright at a slight angle on a pale limestone plinth against a warm alabaster wall, deep cobalt blue woven linen cover with razor-sharp blind-debossed ivory Swiss grotesk typography \"SYSTEMS OF SPACE\" and smaller subtitle \"VOLUME 04 — VISUAL ESSAYS\", crisp diagonal afternoon sunlight shadow",
    ],
  },
  {
    id: "gd_ideogram_poster",
    modelId: "ideogram-4.6",
    file: "gd_ideogram_poster.webp",
    width: 896,
    height: 1152,
    prompts: [
      "Contemporary Swiss International graphic design exhibition poster printed on textured off-white cotton paper, bold geometric acoustic wave arcs in ultramarine cobalt blue and obsidian black intersecting a crisp grid, large clean neo-grotesk headline \"SOUND & SPACE\" at top and crisp footer typography \"AUTUMN FESTIVAL 2026 — HALL B\", flat museum poster print photography, zero red circles",
    ],
  },
  {
    id: "cx_01",
    modelId: "qwen-image-2.1-turbo",
    loraPath: "lenovo_qwen21.safetensors",
    file: "cx_01_subway_song_landscape.webp",
    width: 1280,
    height: 768,
    prompts: [
      "真实生活抓拍摄影风格，明亮通透的现代城市高架地铁车厢内部侧拍，一位身着米白色棉麻风衣的年轻中国女孩安静靠窗坐着，身旁小桌放着一杯透明杯冰美式咖啡，眼神望向窗外；巨大的透明车窗外并非现代城市楼宇，而是阳光照耀下真实立体的宋代青绿山水云海，层峦叠翠、薄雾缭绕，山脚清澈碧江上漂着一叶乌篷扁舟，温暖清亮的午前日光透过车窗斜洒在金属扶手与她的肩头，自然真实胶片色调，无磨皮塑料感，35mm 镜头自然景深",
    ],
  },
  {
    id: "cx_02",
    modelId: "qwen-image-2.1-turbo",
    loraPath: "grainscape_qwen21.safetensors",
    file: "cx_02_changan_night_market.webp",
    width: 896,
    height: 1152,
    prompts: [
      "35mm 电影胶片纪实摄影，中国古都雨后微湿的温暖夏夜街头大排档，灯光温暖明亮地照亮两人自然笑颜；一张木质折叠小方桌上只摆着一盘红亮冒着热气的麻辣小龙虾，左侧一位梳着优雅传统唐代束发发髻并插白玉发簪的清俊古代青年，身穿天青色暗纹织金唐制圆领袍，正自然微笑着举起手中冰啤酒玻璃杯，与右侧穿简约米白卫衣的现代中国青年清脆碰杯畅饮，手部自然清晰；右侧近景有现代夜市暖黄串灯与热闹街景，远处薄雾深蓝夜空下巍峨矗立着金光璀璨的盛唐大明宫飞檐殿宇，细腻电影胶片颗粒，烟火气与奇幻古今同框浑然一体",
    ],
  },
  {
    id: "cx_03",
    modelId: "flux3-klein",
    file: "cx_03_palace_clockwork_crane.webp",
    width: 896,
    height: 1152,
    prompts: [
      "电影级超写实摄影，北京雪后初霁的清冷蓝调黄昏，前景与中景是覆着薄雪的故宫角楼琉璃金瓦、精美脊兽与朱红飞檐；一只身姿极其修长优雅的东方机械仙鹤正从角楼飞檐瓦脊上舒展双翼轻盈振翅起飞，拥有仙鹤标志性的修长S形优雅长颈、修长灵巧的鎏金黄铜细长鹤腿与宽阔舒展的宏大羽翼，鹤身由景泰蓝钴蓝掐丝珐琅、精密鎏金黄铜钟表齿轮骨架与层层叠叠半透明温润羊脂白玉羽毛榫卯镶嵌而成，羽翼内侧透出克制柔和的暖白微光，零星细雪飘落，背景是深邃蓝调天空与地平线一抹金色晚霞，中画幅 85mm 镜头，顶级博物馆级工美微距质感",
    ],
  },
  {
    id: "cx_04",
    modelId: "qwen-image-2.1-turbo",
    loraPath: "canon_qwen21.safetensors",
    file: "cx_04_museum_living_scroll.webp",
    width: 896,
    height: 1152,
    prompts: [
      "高级建筑艺术摄影，全画幅单反自然光实拍，宽敞明亮的当代极简白色美术馆展厅，一幅高达六米的巨幅宋代青绿山水丝绢长卷从天窗垂落，奇幻的是画卷下端并未终止而是化作真实清澈的碧绿溪水，轻柔流淌到抛光浅灰水磨石展厅地面上形成一片镜面浅池，水面漂浮着几片真实翠绿荷叶与涟漪；一位身着素雅新中式黑长裙的年轻女策展人侧身静立在水池边缘仰望画卷，柔和天窗漫射光洒满展厅，通透克制，博物馆高级美学",
    ],
  },
  {
    id: "cx_05",
    modelId: "qwen-image-2.1-turbo",
    loraPath: "qwen2.1-detail-fix-2.0.safetensors",
    file: "cx_05_teacup_jiangnan_town.webp",
    width: 1024,
    height: 1024,
    prompts: [
      "极致微距静物奇幻摄影，清晨柔和日光洒在温润老胡桃木茶席上，一只带有细腻冰裂开片釉面的天青色宋代汝窑瓷茶盏静置中央；茶盏内部清澈微温的茶汤宛如一面微缩江南河道，沿着茶盏内壁错落建起极其精细的微缩白墙黛瓦徽派古镇建筑、精致石拱小桥与停泊水面的微型乌篷船，微缩檐角点亮暖黄小灯笼并倒映在茶汤涟漪之中，一缕轻柔白茶汽如山间晨雾般缭绕古镇，100mm 微距镜头浅景深，釉面与瓦片细节纤毫毕现",
    ],
  },
  {
    id: "cx_06",
    modelId: "ideogram-4.6",
    file: "cx_06_porcelain_cosmos_wall.webp",
    width: 896,
    height: 1152,
    prompts: [
      "Museum-grade surreal fine-art studio photography on a serene pale warm-alabaster pedestal in soft morning daylight, an exquisite Ming Dynasty blue-and-white porcelain meiping vase painted with delicate cobalt mountain landscapes; one side of the glossy porcelain vase gracefully splits open along a shimmering golden kintsugi seam, revealing not empty clay inside but a breathtaking luminous deep-indigo cosmos nebula with a winding miniature golden Great Wall of China glowing softly across cosmic mountain ridges inside the vessel, extraordinary contrast between serene sunlit porcelain exterior and infinite starry universe within, ultra-sharp macro ceramic glaze reflections",
    ],
  },
  {
    id: "cx_07",
    modelId: "flux3-klein",
    file: "cx_07_amber_ancient_realm.webp",
    width: 1024,
    height: 1024,
    prompts: [
      "超写实微距艺术摄影，清晨清透的金色逆光中，一只修长干净的东方手掌轻轻托起一枚鸡蛋大小、晶莹剔透的蜂蜜金色透明琥珀原石；透过折射光线清晰可见琥珀内部完整封存着一座微缩远古山海秘境——云雾缭绕的青翠苍松峻岭、一道银白微缩飞瀑，以及一只半透明水晶琉璃小鹿正优雅跃过石梁，温暖剔透的金色焦散光斑折射在掌心肌肤上，极浅景深与光学级通透琥珀折射质感",
    ],
  },
  {
    id: "cx_08",
    modelId: "ideogram-4.6",
    file: "cx_08_terraces_cloud_kun.webp",
    width: 1280,
    height: 768,
    prompts: [
      "Breathtaking poetic Chinese fantasy cinema wide shot at luminous golden-hour dawn over sprawling Yuanyang terraced mountain mirror rice paddies in Yunnan, every curved water terrace reflecting glowing apricot sunrise light and pale celadon sky; in the far atmospheric distance, a colossal mythical celestial whale (Kun from Zhuangzi) gracefully arches in a fluid curve as it breaches out of and dives back into the vast volumetric sunlit sea of morning clouds, swirling cloud ribbons naturally wrapping around its flanks and tail fluke with warm golden sunrise rim light along its pale celadon-white back so it integrates seamlessly into the mist and sky, a tiny lone traveler with a woven bamboo basket standing on a narrow paddy ridge gazing upward in quiet awe, IMAX 70mm atmospheric grandeur",
    ],
  },
  {
    id: "era_01",
    modelId: "qwen-image-2.1-turbo",
    loraPath: "grainscape_qwen21.safetensors",
    file: "era_01_primitive_starfire.webp",
    width: 1024,
    height: 1024,
    prompts: [
      "史诗电影剧照摄影，远古原始社会深蓝暮色中的壮阔黄河上游大河谷，远处雪峰连绵与辽阔大河静谧蜿蜒，右侧高耸的天然赭石悬崖下燃起一簇温暖跃动的原始篝火，几位身披兽皮的远古先民围火而坐，明亮温暖的橙黄火光照亮了粗粝岩壁上用天然赭石与木炭绘制的远古奔鹿群、水纹波浪、飞鹤与北斗星象岩画（不含圆形太阳图案），头顶是清澈璀璨的银河星空，庄严震撼的文明起源气息，35mm 电影胶片颗粒质感",
    ],
  },
  {
    id: "era_02",
    modelId: "ideogram-4.6",
    file: "era_02_ancient_changan_lanterns.webp",
    width: 1024,
    height: 1024,
    prompts: [
      "Magnificent historical Chinese cinema epic scene at clear sapphire blue-hour twilight during the Tang Dynasty Shangyuan Lantern Festival, a grand winding river valley crowned with stately ancient Chang'an timber-and-tile palaces, curved flying eaves, pagodas, and stone arch bridges glowing warmly; tens of thousands of golden lotus river lanterns drifting along the mirror-still river while luminous sky lanterns rise gently into the indigo twilight sky, refined imperial elegance, crisp architectural detail, warm atmospheric depth without gaudy neon",
    ],
  },
  {
    id: "era_03",
    modelId: "qwen-image-2.1-turbo",
    loraPath: "lenovo_qwen21.safetensors",
    file: "era_03_modern_mountain_monorail.webp",
    width: 1024,
    height: 1024,
    prompts: [
      "国家地理封面级真实航拍大片，黄金日出晨光中的当代中国山水立体超级江城（重庆来福士与宏伟跨江斜拉大桥意象），饱满大气的低机位俯拍构图，前景一列极具速度感的银白色流线型高架云轨列车正优雅穿梭在绿意盎然的立体山城高架与错落建筑间，中景雄伟的白色双塔跨江斜拉大桥横跨烟波浩渺的碧绿大江，对岸极富未来雕塑感的现代化地标玻璃摩天大楼群破开洁白翻涌的平流云海直插云霄，温暖透亮的金色朝霞洒满云海、江面与玻璃幕墙，真实通透无过饱和，气势恢宏",
    ],
  },
  {
    id: "era_04",
    modelId: "flux3-klein",
    file: "era_04_future_tiangong_ecocity.webp",
    width: 1024,
    height: 1024,
    prompts: [
      "顶级未来建筑摄影大片，公元 2200 年东方太阳朋克未来山水生态城，同一片辽阔大江青山河谷在晴朗明亮的上午日光与蓬松白洁云海间延展；半空中宏伟地悬浮着一座融合现代流体曲线与汉唐舒展飞檐意韵的未来主义白色超材料生态天宫建筑群，由温润哑光洁白陶瓷复合材料、温暖原木格栅与通透曲面玻璃打造，建筑群层叠垂落着生机盎然的空中翠竹园林与多道银白飞瀑落入云海，洁净的建筑轮廓与远处连绵青绿山脉、碧蓝大江和谐共生，通透明亮的电影级日光与空气透视，极简高级建筑设计美学，画面干净克制，无任何飞碟或怪异飞行器",
    ],
  },
];

function normalizePromptKey(prompt: string): string {
  return prompt
    .trim()
    .toLowerCase()
    .replace(/\s+/g, " ")
    .replace(/[。.!！?？,，;；]+$/g, "");
}

function normalizeLoraKey(lora: unknown): string {
  if (typeof lora !== "string") return "";
  const trimmed = lora.trim().toLowerCase();
  if (!trimmed || trimmed === "none" || trimmed === "off") return "";
  return trimmed;
}

const PROMPT_LOOKUP = new Map<string, RemixCacheEntry>();
for (const entry of LANDING_REMIX_ENTRIES) {
  const loraKey = normalizeLoraKey(entry.loraPath);
  for (const p of entry.prompts) {
    PROMPT_LOOKUP.set(`${entry.modelId.toLowerCase()}::${loraKey}::${normalizePromptKey(p)}`, entry);
  }
}

export class RemixCacheService {
  // Tracks first-hit cache per (ownerId, presetId) so a second click on the same prompt runs live GPU.
  private readonly firstHits = new Map<string, number>();

  private pruneOldHits(now: number): void {
    if (this.firstHits.size <= 4096) return;
    const cutoff = now - 24 * 3600 * 1000;
    for (const [k, ts] of this.firstHits) {
      if (ts < cutoff) this.firstHits.delete(k);
    }
  }

  /**
   * Matches untouched landing showcase remix submissions for trial users (first hit only).
   * Returns a complete Response (SSE stream or OpenAI JSON) with 0 GPU execution & 0 trial points charged,
   * or null if the request should proceed to live GPU inference.
   */
  tryHandleTrialRemixCache(opts: {
    body: Record<string, unknown>;
    ownerId: string;
    showcaseDir: string;
    cfg: ServerConfig;
    history: HistoryStore;
    isStudioClient: boolean;
  }): { response: Response; entryId: string; modelId: string } | null {
    const { body, ownerId, showcaseDir, cfg, history, isStudioClient } = opts;

    const rawPrompt = typeof body.prompt === "string" ? body.prompt.trim() : "";
    const rawModel = typeof body.model === "string" ? body.model.trim() : "";
    if (!rawPrompt || !rawModel) return null;

    // Bypass cache whenever user customizes refs, assets, controlnet, LoRA, SR, seed, batch > 1, or transparency
    const hasRefs =
      (Array.isArray(body.images) && body.images.length > 0) ||
      (typeof body.image === "string" && body.image.trim().length > 0) ||
      (Array.isArray(body.asset_ids) && body.asset_ids.length > 0) ||
      (typeof body.control_image === "string" && body.control_image.trim().length > 0);
    if (hasRefs) return null;
    const reqLoraKey = normalizeLoraKey(body.lora_path);
    if (body.sr_scale !== undefined && body.sr_scale !== null && Number(body.sr_scale) > 0) return null;
    if (body.seed !== undefined && body.seed !== null && String(body.seed).trim() !== "" && Number(body.seed) >= 0) {
      return null;
    }
    if (body.n !== undefined && Number(body.n) > 1) return null;
    if (body.background === "transparent") return null;

    const entry = PROMPT_LOOKUP.get(`${rawModel.toLowerCase()}::${reqLoraKey}::${normalizePromptKey(rawPrompt)}`);
    if (!entry) return null;

    // First-hit-only per (ownerId, entry.id): second click triggers fresh GPU generation
    const now = Date.now();
    this.pruneOldHits(now);
    const hitKey = `${ownerId}::${entry.id}`;
    if (this.firstHits.has(hitKey)) return null;

    const srcFilePath = path.join(showcaseDir, entry.file);
    if (!fs.existsSync(srcFilePath)) return null;

    // Copy showcase WebP into tenant-isolated staticDir so user owns it in History/Gallery/Share
    fs.mkdirSync(cfg.staticDir, { recursive: true });
    const outFileName = `remix_${crypto.randomUUID()}.webp`;
    const outPath = path.join(cfg.staticDir, outFileName);
    const buf = fs.readFileSync(srcFilePath);
    fs.writeFileSync(outPath, buf);

    const jobId = history.startJob({
      ownerId,
      source: isStudioClient ? "studio" : "openai_gen",
      model: entry.modelId,
      backend: "showcase_cache",
      prompt: rawPrompt,
      width: entry.width,
      height: entry.height,
      steps: 0,
      seed: 0,
      batch: 1,
      refCount: 0,
      refFiles: [],
    });

    const fastTimings = {
      visionMs: 0,
      textEncoderMs: 0,
      vaeEncoderMs: 0,
      transformerMs: 0,
      vaeDecoderMs: 0,
      totalMs: 12,
    };
    history.completeJob(jobId, [outFileName], fastTimings, undefined, [
      {
        file: outFileName,
        seed: 0,
        timings: fastTimings,
        backend: "showcase_cache",
      },
    ]);
    this.firstHits.set(hitKey, now);

    const fileUrl = `/files/${outFileName}`;
    const responseFormat = body.response_format === "b64_json" ? "b64_json" : "url";
    const created = Math.floor(now / 1000);

    if (body.stream) {
      const enc = new TextEncoder();
      const emit = (event: string, data: unknown) => `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`;
      const payload =
        emit("job_id", { history_id: jobId, model: entry.modelId, n: 1, cached: true }) +
        emit("image_generation.completed", {
          index: 0,
          n: 1,
          history_id: jobId,
          url: fileUrl,
          b64_json: responseFormat === "b64_json" ? buf.toString("base64") : undefined,
          seed: 0,
          width: entry.width,
          height: entry.height,
          timings: fastTimings,
          backend: "showcase_cache",
          cached: true,
        }) +
        emit("done", { history_id: jobId, completed: 1, failed: 0, cached: true });

      return {
        entryId: entry.id,
        modelId: entry.modelId,
        response: new Response(enc.encode(payload), {
          status: 200,
          headers: {
            "Content-Type": "text/event-stream; charset=utf-8",
            "Cache-Control": "no-cache",
            "X-Remix-Cache": "HIT",
            "X-Trial-Cost-Points": "0",
          },
        }),
      };
    }

    const item =
      responseFormat === "b64_json"
        ? { b64_json: buf.toString("base64"), url: fileUrl, seed: 0, cached: true }
        : { url: fileUrl, seed: 0, cached: true };

    return {
      entryId: entry.id,
      modelId: entry.modelId,
      response: new Response(
        JSON.stringify({
          created,
          history_id: jobId,
          model: entry.modelId,
          cached: true,
          cost_points: 0,
          data: [item],
        }),
        {
          status: 200,
          headers: {
            "Content-Type": "application/json; charset=utf-8",
            "X-Remix-Cache": "HIT",
            "X-Trial-Cost-Points": "0",
          },
        }
      ),
    };
  }
}
