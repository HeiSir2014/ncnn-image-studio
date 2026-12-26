#!/usr/bin/env bun
/**
 * Stage 3: Film live-action lip-synced host intro/outro + 100% apples-to-apples 1080P ComfyUI comparison clip
 * using our newly deployed `bin/h3-ncnn-vulkan.exe` (with RelayVSR 2x + --drive-audio + DPB).
 */
import { spawnSync } from "bun";
import * as fs from "node:fs";
import * as path from "node:path";

const REPO = path.resolve(import.meta.dir, "../../..").replace(/\\/g, "/");
const SCRATCH = (process.env.SHOWCASE_SCRATCH || `${REPO}/outputs/showcase/h3_2x_comfyui/work`).replace(/\\/g, "/");
const KF_DIR = `${SCRATCH}/keyframes`;
const FILM_DIR = `${SCRATCH}/filmed`;
fs.mkdirSync(FILM_DIR, { recursive: true });

const H3_BIN = `${REPO}/bin/h3-ncnn-vulkan.exe`;
const MODEL_TURBO8 = `${REPO}/models/h3-turbo8-q4sq`;
const MODEL_PIKA6 = `${REPO}/models/h3-pika6-q4sq`;
const VSR_WAN = `${REPO}/models/relayvsr/relayvsr_x2_lightx2v_int8_convrot.safetensors`;
const VSR_VAE = `${REPO}/models/relayvsr/relayvsr_flash_vae_x2_fp32.safetensors`;

const KF_INTRO = `${KF_DIR}/kf_host_intro_real.png`;
const KF_OUTRO = `${KF_DIR}/kf_host_outro_real.png`;

const force = process.argv.includes("--force");

// 1. Apples-to-apples 1080P ComfyUI vs New h3-ncnn-vulkan proof (Shot 02 of tingkeling_1937, 73f, 896x512 -> 1792x1024)
// Uses lossless kernels + Spark 0.2 (NO --spectral on 6-step LCM fine chalk text so calligraphy stays razor-sharp!)
const proofOut = `${FILM_DIR}/proof_tingkeling_crisp.raw.mkv`;
const proofMeta = `${FILM_DIR}/proof_timing.json`;
if (force || !fs.existsSync(proofOut) || fs.statSync(proofOut).size < 10_000_000) {
  const shot02Prompt =
    'Camera: 35mm cinema medium close-up camera positioned at eye level in front of the wooden lectern from <Picture 1>, gliding forward in a steady intimate push-in toward the teacher. Scene & Lighting: 1937 wooden classroom preserving the exact dark green chalkboard with crisp white chalk calligraphy "天下兴亡", the single wooden lectern, empty aisle behind the lectern, and warm golden afternoon sunlight streaming from the right-side lattice windows of <Picture 1>. Action: Already in natural poised motion from frame 0, the young female teacher defined exclusively by <Picture 1> and <Picture 2> pauses her chalk hand beside the lectern, glances swiftly toward the sunlit right-side window as the distant bell rings, then turns her head firmly back toward her students with steady luminous eyes, gripping the white chalk cleanly in her right fingers. Dialogue: The teacher (S1, warm, calm, resolute young Chinese female voice matching <Audio 1>, natural wooden classroom acoustics) speaks with crisp synced lips and reassuring poise: <d>[Chinese] 别慌，先把这一句写完。</d> Soundscape: Faint fading clang of the courtyard brass bell outside, subtle distant muffled rumble, clear resonant wooden classroom room tone, light rustle as students quiet down. Music: None. Pure natural wooden classroom acoustics, clear voice, and realistic diegetic foley only.';

  const args = [
    "-m", MODEL_PIKA6,
    "-t", "ref2va",
    "-i", `${REPO}/outputs/showcase/tingkeling_1937/frames/shot02_ff.png`,
    "-i", `${REPO}/outputs/showcase/tingkeling_1937/refs/char_linzhixia.png`,
    "--reference-audio", `${REPO}/outputs/showcase/tingkeling_1937/audio/voice_linzhixia.wav`,
    "--reference-short-edge", "512",
    "-s", "896,512",
    "-f", "73",
    "-l", "7",
    "--sampler", "lcm",
    "--sigmas", "1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0",
    "--spark", "0.2",
    "--vsr-2x", VSR_WAN,
    "--vsr-vae", VSR_VAE,
    "--vsr-detail", "0.95",
    "--vram-budget", "14200",
    "-r", "193711",
    "-p", shot02Prompt,
    "-o", proofOut,
  ];
  console.log("\n>>> [1/3] Filming crisp 1080P proof (73f, lossless kernels + --spark 0.2 + RelayVSR 2x)...");
  const t0 = performance.now();
  const proc = spawnSync([H3_BIN, ...args], { stdout: "inherit", stderr: "inherit" });
  const wallSec = (performance.now() - t0) / 1000;
  if (proc.exitCode !== 0) throw new Error(`proof_tingkeling_crisp failed (code ${proc.exitCode})`);
  fs.writeFileSync(proofMeta, JSON.stringify({ wallSec: Number(wallSec.toFixed(2)), comfyuiSec: 103.46 }, null, 2));
  console.log(`<<< proof_tingkeling_crisp done in ${wallSec.toFixed(2)}s -> ${proofOut}`);
} else {
  console.log("[skip] proof_tingkeling_crisp.raw.mkv already exists");
}

// 2. Film natural, non-plastic 8-step turbo8 ref2va native joint audio-video host clips
// - Native 1024x576 (175f = 7.29s), 100% dense (NO --spark, NO --drive-audio, NO glossy RelayVSR sharpening)
// - Unhurried documentary speech cadence (~3.6-4.2 chars/sec) with calm composed expressions
const HOST_REF_AUDIO = `${REPO}/outputs/showcase/vlog_3min/audio/refs/host_master_24k.wav`;
const hostJobs = [
  {
    id: "ch1_host_v2_turbo8",
    kf: KF_INTRO,
    frames: 175,
    seed: 202661,
    prompt:
      "Camera: 35mm documentary static tripod medium waist-up shot on Sony FX6 50mm f/2.0 lens, locked steadily on the calm 28-year-old Chinese female software engineer from <Picture 1>. Raw uncropped camera feed with strictly zero on-screen subtitles, captions, or text. Scene & Lighting: Exact dark acoustic-slat studio and warm walnut desk from <Picture 1>, soft directional 45-degree diffused studio key light maintaining completely matte unretouched skin with zero glossy highlights and subtle organic film grain. Action: Completely calm, natural, and composed from frame 0, keeping the exact facial geometry, matte bare-faced skin, and relaxed posture of <Picture 1>; subtle natural blinking, slight gentle head nods while speaking, calm understated documentary interview demeanor — no forced grinning, no bared teeth, no exaggerated mouth shapes, no waving hands. Dialogue: The engineer (S1, calm unhurried natural young Chinese female voice matching <Audio 1>, clean quiet studio acoustics) speaks at a relaxed, unhurried documentary pace directly to the camera: <d>[Chinese] 上个月我们只快了两成。参考特拉等开源方案之后，才发现还能再快一倍。</d> Soundscape: Clean quiet studio voice, zero background music.",
  },
  {
    id: "ch5_host_real_turbo8",
    kf: KF_OUTRO,
    frames: 175,
    seed: 202652,
    prompt:
      "Camera: 35mm documentary static tripod medium waist-up shot on Sony FX6 50mm f/2.0 lens, locked steadily on the calm 28-year-old Chinese female software engineer from <Picture 1>. Raw uncropped camera feed with strictly zero on-screen subtitles, captions, or text. Scene & Lighting: Exact dark acoustic-slat studio and warm walnut desk from <Picture 1>, soft directional 45-degree diffused studio key light maintaining completely matte unretouched skin with zero glossy highlights and subtle organic film grain. Action: Completely calm, sincere, and composed from frame 0, keeping the exact facial geometry, matte bare-faced skin, and relaxed posture of <Picture 1>; subtle natural blinking, slight appreciative nod and gentle closed-lip warmth at the end — no forced wide grin, no exaggerated mouth shapes, no waving hands. Dialogue: The engineer (S1, calm unhurried warm young Chinese female voice matching <Audio 1>, clean quiet studio acoustics) speaks slowly, sincerely, and naturally directly to the camera: <d>[Chinese] 代码和基准都已开源，欢迎各位同行继续挑刺，我们下期见。</d> Soundscape: Clean quiet studio voice, zero background music.",
  },
];

for (const j of hostJobs) {
  const outPath = `${FILM_DIR}/${j.id}.raw.mkv`;
  if (!force && fs.existsSync(outPath) && fs.statSync(outPath).size > 5_000_000) {
    console.log(`[skip] ${j.id}.raw.mkv already exists`);
    continue;
  }
  const args = [
    "-m", MODEL_TURBO8,
    "-t", "ref2va",
    "-i", j.kf,
    "--reference-audio", HOST_REF_AUDIO,
    "--reference-short-edge", "512",
    "-s", "1024,576",
    "-f", String(j.frames),
    "-l", "9",
    "--sampler", "res_multistep",
    "--vram-budget", "14200",
    "-r", String(j.seed),
    "-p", j.prompt,
    "-o", outPath,
  ];
  console.log(`\n>>> Filming ${j.id} (${j.frames}f native 8-step turbo8 ref2va @ 1024x576, zero VSR gloss)...`);
  const t0 = performance.now();
  const proc = spawnSync([H3_BIN, ...args], { stdout: "inherit", stderr: "inherit" });
  if (proc.exitCode !== 0) throw new Error(`${j.id} failed (code ${proc.exitCode})`);
  console.log(`<<< ${j.id} done in ${((performance.now() - t0) / 1000).toFixed(1)}s -> ${outPath}`);
}

console.log("\nAll H3 live-action clips filmed successfully!");
