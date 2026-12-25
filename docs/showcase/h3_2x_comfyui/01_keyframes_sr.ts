#!/usr/bin/env bun
/**
 * Stage 1: Generate photorealistic host presenter keyframes via AGI Studio
 * (`qwen-image-2.1-turbo` multi-ref edit + `Kandinsky-SR 2B` 1-step photorealistic upscale/refinement).
 * Reads AGI_BASE_URL / AGI_API_KEY from environment or `server/.env.client` (zero secrets hardcoded).
 */
import * as fs from "node:fs";
import * as path from "node:path";

const REPO = path.resolve(import.meta.dir, "../../..").replace(/\\/g, "/");
const SCRATCH = (process.env.SHOWCASE_SCRATCH || `${REPO}/outputs/showcase/h3_2x_comfyui/work`).replace(/\\/g, "/");
const KF_DIR = `${SCRATCH}/keyframes`;
fs.mkdirSync(KF_DIR, { recursive: true });

const ANCHOR_CHAR = `${REPO}/outputs/showcase/vlog_3min/keyframes/anchor_character_ref.png`;
const ANCHOR_SCENE = `${REPO}/outputs/showcase/vlog_3min/keyframes/anchor_scene_empty.png`;

function loadClientEnv(): { baseUrl: string; apiKey: string } {
  const env: Record<string, string> = {};
  const envFile = `${REPO}/server/.env.client`;
  if (fs.existsSync(envFile)) {
    for (const line of fs.readFileSync(envFile, "utf8").split(/\r?\n/)) {
      const m = line.match(/^\s*([A-Za-z0-9_]+)\s*=\s*(.*)\s*$/);
      if (m) env[m[1]] = m[2].replace(/^["']|["']$/g, "");
    }
  }
  const baseUrl = (process.env.AGI_BASE_URL || env.AGI_BASE_URL || "http://127.0.0.1:8787").replace(/\/+$/, "");
  const apiKey = process.env.AGI_API_KEY || env.AGI_API_KEY || "";
  return { baseUrl, apiKey };
}

const { baseUrl, apiKey } = loadClientEnv();
const authHeaders: Record<string, string> = apiKey ? { Authorization: `Bearer ${apiKey}` } : {};

async function downloadResultImage(json: any): Promise<Buffer> {
  const item = json?.data?.[0];
  if (!item) throw new Error(`Empty response data: ${JSON.stringify(json).slice(0, 300)}`);
  if (item.b64_json) return Buffer.from(item.b64_json, "base64");
  if (item.url) {
    const u = item.url.startsWith("http") ? item.url : `${baseUrl}${item.url}`;
    const r = await fetch(u, { headers: authHeaders });
    if (!r.ok) throw new Error(`Failed downloading ${u}: HTTP ${r.status}`);
    return Buffer.from(await r.arrayBuffer());
  }
  throw new Error(`No image url or b64_json in response`);
}

async function generateAndRefine(opts: {
  name: string;
  prompt: string;
  seed: number;
  srScale: 1 | 2;
  srCreativity: number;
}) {
  const rawPath = path.join(KF_DIR, `${opts.name}_raw.png`);
  const srPath = path.join(KF_DIR, `${opts.name}_sr.png`);
  if (!process.argv.includes("--force") && fs.existsSync(srPath) && fs.statSync(srPath).size > 200_000) {
    console.log(`[skip] ${opts.name}_sr.png already exists`);
    return;
  }

  console.log(`[1/2] Generating ${opts.name} via AGI Studio qwen-image-2.1-turbo (1344x768)...`);
  const form = new FormData();
  form.append("model", "qwen-image-2.1-turbo");
  form.append("prompt", opts.prompt);
  form.append("size", "1344x768");
  form.append("steps", "8");
  form.append("seed", String(opts.seed));
  form.append("response_format", "url");
  form.append("image", new Blob([fs.readFileSync(ANCHOR_CHAR)], { type: "image/png" }), "anchor_char.png");
  form.append("image", new Blob([fs.readFileSync(ANCHOR_SCENE)], { type: "image/png" }), "anchor_scene.png");

  const t0 = performance.now();
  const r1 = await fetch(`${baseUrl}/v1/images/edits`, {
    method: "POST",
    headers: authHeaders,
    body: form,
  });
  if (!r1.ok) {
    throw new Error(`/v1/images/edits failed (${r1.status}): ${await r1.text()}`);
  }
  const j1: any = await r1.json();
  const rawBuf = await downloadResultImage(j1);
  fs.writeFileSync(rawPath, rawBuf);
  const rawUrl: string | undefined = j1?.data?.[0]?.url;
  console.log(`      raw done in ${((performance.now() - t0) / 1000).toFixed(1)}s -> ${rawPath}`);

  console.log(`[2/2] Refining ${opts.name} via AGI Studio Kandinsky-SR 2B (scale=${opts.srScale}, creativity=${opts.srCreativity})...`);
  const t1 = performance.now();
  let r2: Response;
  if (rawUrl) {
    r2 = await fetch(`${baseUrl}/v1/images/upscale`, {
      method: "POST",
      headers: { ...authHeaders, "Content-Type": "application/json" },
      body: JSON.stringify({
        image_url: rawUrl,
        scale: opts.srScale,
        creativity: opts.srCreativity,
        output_format: "png",
        response_format: "url",
      }),
    });
  } else {
    const upForm = new FormData();
    upForm.append("image", new Blob([rawBuf], { type: "image/png" }), `${opts.name}_raw.png`);
    upForm.append("scale", String(opts.srScale));
    upForm.append("creativity", String(opts.srCreativity));
    upForm.append("output_format", "png");
    r2 = await fetch(`${baseUrl}/v1/images/upscale`, {
      method: "POST",
      headers: authHeaders,
      body: upForm,
    });
  }
  if (!r2.ok) {
    throw new Error(`/v1/images/upscale failed (${r2.status}): ${await r2.text()}`);
  }
  const j2: any = await r2.json();
  const srBuf = await downloadResultImage(j2);
  fs.writeFileSync(srPath, srBuf);
  console.log(`      Kandinsky-SR done in ${((performance.now() - t1) / 1000).toFixed(1)}s -> ${srPath}`);
}

await generateAndRefine({
  name: "kf_host_intro",
  seed: 20261225,
  srScale: 2,
  srCreativity: 2,
  prompt:
    "35mm documentary cinema medium close-up shot on 50mm f/1.8 lens. The young East Asian woman from <image1> is seated naturally and calmly behind the warm walnut wood desk inside the dark acoustic-slat tech studio of <image2>. She wears a tailored charcoal grey blazer over a clean white crew-neck tee, relaxed shoulders, both hands resting lightly and naturally near the walnut desk edge (no raised fist), facing the camera with an authentic, approachable, thoughtful slight smile. Soft even broadcast key light illuminates her face cleanly with subtle natural skin texture and catchlights in her eyes, while the background preserves the exact dark vertical acoustic wall, faint cool cyan linear desk accent on the left, and warm amber wall sconce glow on the right with shallow bokeh. Clean photographic realism, natural film grain, zero text or watermarks.",
});

await generateAndRefine({
  name: "kf_host_outro",
  seed: 20261226,
  srScale: 2,
  srCreativity: 2,
  prompt:
    "35mm documentary cinema intimate medium close-up shot on 85mm f/1.8 lens. The young East Asian woman from <image1> sits relaxed at the warm walnut desk in the dark acoustic-slat studio of <image2>, wearing the same tailored charcoal grey blazer over a clean white tee, angled very slightly with a warm, sincere, humble grateful smile looking directly into the camera lens. Soft diffused studio key light with delicate rim light on her dark hair, realistic skin texture and fine hair strands, creamy shallow depth-of-field background showing warm amber practical wall light and subtle cool cyan lab glow. Clean cinema photography, natural color grade, zero text or watermarks.",
});

console.log("\nAll Kandinsky-SR keyframes ready in:", KF_DIR);
