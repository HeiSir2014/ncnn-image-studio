#!/usr/bin/env bun
/**
 * Stage 1: Generate authentic, matte, non-plastic documentary host keyframes locally via
 * `bin/qwenimage-ncnn-vulkan.exe` (`models/qwenimage21-q4sq-turbo`, native 1344x768 cinema photography,
 * NO glossy SR wax pass, 100% zero-Python local Vulkan).
 */
import { spawnSync } from "bun";
import * as fs from "node:fs";
import * as path from "node:path";

const REPO = path.resolve(import.meta.dir, "../../..").replace(/\\/g, "/");
const SCRATCH = (process.env.SHOWCASE_SCRATCH || `${REPO}/outputs/showcase/h3_2x_comfyui/work`).replace(/\\/g, "/");
const KF_DIR = `${SCRATCH}/keyframes`;
fs.mkdirSync(KF_DIR, { recursive: true });

const QWEN_BIN = `${REPO}/bin/qwenimage-ncnn-vulkan.exe`;
const QWEN_MODEL = `${REPO}/models/qwenimage21-q4sq-turbo`;
const ANCHOR_SCENE = `${REPO}/outputs/showcase/vlog_3min/keyframes/anchor_scene_empty.png`;

function generateKeyframe(opts: {
  name: string;
  refImages: string[];
  prompt: string;
  seed: number;
}): string {
  const outPath = path.join(KF_DIR, `${opts.name}.png`);
  if (!process.argv.includes("--force") && fs.existsSync(outPath) && fs.statSync(outPath).size > 200_000) {
    console.log(`[skip] ${opts.name}.png already exists`);
    return outPath;
  }

  console.log(`[QwenImage] Generating ${opts.name}.png locally via qwenimage21-q4sq-turbo (1344x768, matte documentary)...`);
  const args = ["-m", QWEN_MODEL, "-s", "1344,768", "-l", "8", "-r", String(opts.seed)];
  for (const ref of opts.refImages) {
    args.push("-i", ref);
  }
  args.push("-p", opts.prompt, "-o", outPath);

  const t0 = performance.now();
  const proc = spawnSync([QWEN_BIN, ...args], { stdout: "inherit", stderr: "inherit" });
  if (proc.exitCode !== 0) {
    throw new Error(`qwenimage-ncnn-vulkan failed for ${opts.name} (code ${proc.exitCode})`);
  }
  console.log(`      done in ${((performance.now() - t0) / 1000).toFixed(1)}s -> ${outPath}`);
  return outPath;
}

const introPath = generateKeyframe({
  name: "kf_host_intro_real",
  refImages: [ANCHOR_SCENE],
  seed: 20261231,
  prompt:
    "Candid 35mm documentary interview frame shot on Sony FX6 with a 50mm f/2.0 cinema prime lens, subtle organic Kodak Vision3 film grain. Medium waist-up shot (head occupies about 18-20 percent of frame height, natural cinema breathing room) of a real, everyday 28-year-old Chinese female software engineer seated calmly slightly right-of-center behind the warm walnut wood desk inside the dark acoustic-slat tech studio of <image1>. She wears a matte textured heather-charcoal knit crewneck sweater over a plain matte off-white cotton tee, natural dark shoulder-length hair tied loosely half-back with realistic fine stray hair strands. Completely unretouched, authentic matte human skin with realistic fine pores, subtle natural under-eye creases, and soft directional 45-degree diffused studio key light from the right casting gentle natural shadow falloff on the left side of her face — strictly zero oily specular shine, zero glossy cheeks or forehead, zero airbrushed beauty filter, zero glossy lipstick, bare-faced natural muted matte lips and natural eyebrows. Relaxed shoulders, forearms resting naturally on the walnut desk beside the closed matte black laptop, calm composed thoughtful closed-mouth neutral expression looking directly at the camera lens (no grin, no bared teeth, no exaggerated pose). Shallow depth of field softly blurring the dark vertical wood slats, faint cool cyan monitor glow on the far left, and warm tungsten shelf light on the right. Authentic unpolished documentary cinema realism, natural muted color grade, zero text or watermarks.",
});

generateKeyframe({
  name: "kf_host_outro_real",
  refImages: [introPath],
  seed: 20261232,
  prompt:
    "Candid 35mm documentary interview second-angle frame shot on Sony FX6 with a 50mm f/2.0 cinema prime lens, subtle organic film grain. Keep the EXACT same 28-year-old Chinese female software engineer from <image1> with the exact same facial features, exact same matte unretouched skin with natural pores and zero oily specular shine, exact same bare-faced matte lips, exact same natural loose half-back dark hair with fine stray strands, exact same matte heather-charcoal knit sweater, and the exact same dark wood acoustic-slat studio and warm walnut desk from <image1>. Adjust framing slightly so she sits calmly slightly left-of-center in a natural medium waist-up shot (leaving clean softly blurred dark studio space on the right third of the frame), angled very gently toward the lens with relaxed shoulders, hands resting quietly on the desk, and a calm, sincere, understated closed-mouth slight warmth in her eyes looking directly at the camera (no wide grin, no bared teeth). Same soft directional 45-degree diffused key light with gentle natural shadow depth and zero plastic highlights. Authentic documentary cinema realism, zero text or watermarks.",
});

console.log("\nAll matte documentary host keyframes ready in:", KF_DIR);
