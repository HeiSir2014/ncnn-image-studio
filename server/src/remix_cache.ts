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
    modelId: "qwen-image-2.1-turbo",
    file: "gd_print_infographic.webp",
    width: 896,
    height: 1152,
    prompts: [
      "Mid-century Swiss-style botanical coffee print poster on warm ivory archival cotton paper, clean bold flat geometric screen-print illustration of a cobalt blue pour-over kettle, sage green ceramic dripper and golden hourglass arranged vertically in three crisp minimal panels numbered \"01\", \"02\", \"03\", bold clean Swiss grotesk headline \"BREWING GUIDE\" at top, zero small body text, museum graphic design print clarity",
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
      "Clean modern architectural studio website landing page UI design presented flat on a soft warm light-gray desk backdrop, crisp white web page layout featuring clean top navigation bar \"ATELIER NORD\" on left and \"WORKS   STUDIO   CONTACT\" on right, large minimalist headline \"ARCHITECTURE IN SILENCE\" above a wide serene concrete pavilion photograph, structured three-column architectural project thumbnail row below and a sleek dark obsidian footer",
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
];

function normalizePromptKey(prompt: string): string {
  return prompt
    .trim()
    .toLowerCase()
    .replace(/\s+/g, " ")
    .replace(/[。.!！?？,，;；]+$/g, "");
}

const PROMPT_LOOKUP = new Map<string, RemixCacheEntry>();
for (const entry of LANDING_REMIX_ENTRIES) {
  for (const p of entry.prompts) {
    PROMPT_LOOKUP.set(`${entry.modelId.toLowerCase()}::${normalizePromptKey(p)}`, entry);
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
    if (typeof body.lora_path === "string" && body.lora_path.trim() && body.lora_path.trim().toLowerCase() !== "none" && body.lora_path.trim().toLowerCase() !== "off") {
      return null;
    }
    if (body.sr_scale !== undefined && body.sr_scale !== null && Number(body.sr_scale) > 0) return null;
    if (body.seed !== undefined && body.seed !== null && String(body.seed).trim() !== "" && Number(body.seed) >= 0) {
      return null;
    }
    if (body.n !== undefined && Number(body.n) > 1) return null;
    if (body.background === "transparent") return null;

    const entry = PROMPT_LOOKUP.get(`${rawModel.toLowerCase()}::${normalizePromptKey(rawPrompt)}`);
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
