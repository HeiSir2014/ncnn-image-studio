#!/usr/bin/env bun
/**
 * Ideogram 4.6 Graphic-Design Showcase Backfill Utility
 *
 * Run this script once the Ideogram 4.6 GPU worker (e.g. HEISIRPC2020) is online & undrained:
 *   QI_GATEWAY_URL=http://127.0.0.1:8790 QI_API_KEY=sk-... bun server/scripts/render_ideogram_showcase.ts
 *
 * Renders MidLibrary-inspired graphic design showcase samples (Swiss typography poster,
 * brand packaging, tactile editorial spread, and die-cut icon sheet) with native Ideogram 4.6
 * and compresses them cleanly to WebP in `server/ui/showcase/`.
 */

import fs from "node:fs";
import path from "node:path";

interface ShowcaseSpec {
  id: string;
  file: string;
  size: string;
  prompt: string;
}

const IDEOGRAM_GRAPHIC_DESIGN_SPECS: ShowcaseSpec[] = [
  {
    id: "gd_logo_swiss",
    file: "gd_logo_swiss.webp",
    size: "1024x1024",
    prompt:
      "Swiss International modernist graphic design logo identity centered on warm off-white cotton paper, bold geometric cobalt blue interlocking architectural diamond and angular diagonal bars in ink black forming a refined minimalist emblem, sharp neo-grotesk typography \"SOLIS ROASTERY\" below, Bauhaus grid precision, flat 2D print clarity, strictly blue and black ink only",
  },
  {
    id: "gd_pkg_craft",
    file: "gd_pkg_craft.webp",
    size: "896x1152",
    prompt:
      "Contemporary tactile beverage packaging design studio photography, two sleek matte ivory aluminum sparkling yuzu tea cans standing on cool pale limestone, vibrant risograph-printed citrus yellow and cobalt blue botanical wrap labels with bold Swiss grotesk typography \"YUZU NO.7\" and \"SPARKLING BOTANICAL TEA\", crisp condensation droplets, bright architectural daylight",
  },
  {
    id: "gd_print_infographic",
    file: "gd_print_infographic.webp",
    size: "896x1152",
    prompt:
      "Mid-century Swiss-style botanical coffee print poster on warm ivory archival cotton paper, clean bold flat geometric screen-print illustration of a cobalt blue pour-over kettle, sage green ceramic dripper and golden hourglass arranged vertically in three crisp minimal panels numbered \"01\", \"02\", \"03\", bold clean Swiss grotesk headline \"BREWING GUIDE\" at top, zero small body text, museum graphic design print clarity",
  },
  {
    id: "gd_web_landing",
    file: "gd_web_landing.webp",
    size: "896x1152",
    prompt:
      "Minimalist modern architectural studio website landing page UI design mockup presented flat on light warm gray surface, crisp white web canvas with refined editorial headline \"ATELIER NORD\", wide architectural concrete pavilion hero photograph, clean 3-column bento project showcase grid and dark obsidian footer, Swiss digital design precision",
  },
  {
    id: "gd_stickers_sheet",
    file: "gd_stickers_sheet.webp",
    size: "1024x1024",
    prompt:
      "Swiss modernist flat-vector die-cut graphic sticker sheet arranged neatly in a 3x3 grid on warm light-gray desk mat, 9 cohesive thick-white-border die-cut vinyl stickers in vermilion red, cobalt blue, ochre yellow and ink black depicting a pour-over coffee kettle, vinyl record, analog camera, croissant, tulip, ceramic mug and bold badge \"CREATE\", crisp matte print",
  },
  {
    id: "land_16",
    file: "land_16_botanical_magazine.webp",
    size: "1024x1024",
    prompt:
      "Refined independent print magazine cover graphic design photographed cleanly flat-lay on tactile warm ivory cotton paper, a single pristine white camellia blossom with glossy dark green leaves placed beside a clear optical glass prism casting subtle spectral light refraction, high-contrast black serif editorial masthead \"FLORA\" centered near the top and tracked subtitle \"ISSUE 09 · BOTANICAL ARCHIVE\" below",
  },
];

async function main() {
  const gatewayUrl = (process.env.QI_GATEWAY_URL || "http://127.0.0.1:18788").replace(/\/+$/, "");
  const apiKey = (process.env.QI_API_KEY || "").trim();
  const showcaseDir = path.resolve(import.meta.dir, "../ui/showcase");
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  if (apiKey) headers["Authorization"] = `Bearer ${apiKey}`;

  // Preflight: verify ideogram-4.6 is currently online and schedulable
  const healthRes = await fetch(`${gatewayUrl}/health`, { headers });
  if (!healthRes.ok) {
    throw new Error(`Gateway /health failed (${healthRes.status}) at ${gatewayUrl}`);
  }
  const health = (await healthRes.json()) as { presets?: Array<{ id: string; available?: boolean }> };
  const ideo = (health.presets || []).find((p) => p.id === "ideogram-4.6");
  if (!ideo || ideo.available === false) {
    console.error("ideogram-4.6 is currently unavailable (check that the Ideogram worker is online and not draining).");
    process.exit(1);
  }

  fs.mkdirSync(showcaseDir, { recursive: true });
  const tmpDir = fs.mkdtempSync(path.join(process.env.TMPDIR || "/tmp", "ideogram-showcase-"));

  try {
    for (const spec of IDEOGRAM_GRAPHIC_DESIGN_SPECS) {
      const t0 = Date.now();
      console.log(`[ideogram-4.6] Rendering ${spec.id} (${spec.size})...`);
      const res = await fetch(`${gatewayUrl}/v1/images/generations`, {
        method: "POST",
        headers,
        body: JSON.stringify({
          model: "ideogram-4.6",
          prompt: spec.prompt,
          size: spec.size,
          n: 1,
          response_format: "b64_json",
        }),
      });
      const data = (await res.json()) as { data?: Array<{ b64_json?: string }>; error?: { message?: string } };
      if (!res.ok || !data.data?.[0]?.b64_json) {
        throw new Error(`Failed ${spec.id}: ${res.status} ${data.error?.message || "no b64_json"}`);
      }
      const pngPath = path.join(tmpDir, `${spec.id}.png`);
      const outWebp = path.join(showcaseDir, spec.file);
      fs.writeFileSync(pngPath, Buffer.from(data.data[0].b64_json, "base64"));

      const proc = Bun.spawn(["cwebp", "-q", "84", pngPath, "-o", outWebp], { stdout: "ignore", stderr: "pipe" });
      const code = await proc.exited;
      if (code !== 0) {
        const errText = await new Response(proc.stderr).text();
        throw new Error(`cwebp failed for ${spec.id}: ${errText}`);
      }
      const kb = Math.round(fs.statSync(outWebp).size / 1024);
      console.log(`  ✓ Saved ${spec.file} (${kb} KB) in ${((Date.now() - t0) / 1000).toFixed(1)}s`);
    }
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

main().catch((err) => {
  console.error(err instanceof Error ? err.message : String(err));
  process.exit(1);
});
