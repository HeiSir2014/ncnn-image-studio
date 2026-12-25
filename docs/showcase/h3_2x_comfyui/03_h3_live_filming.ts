#!/usr/bin/env bun
/**
 * Stage 3: Film live-action lip-synced host intro/outro + 100% apples-to-apples 1080P ComfyUI comparison clip
 * using our newly deployed `bin/h3-ncnn-vulkan.exe` (with RelayVSR 2x + --drive-audio + DPB).
 */
import { spawn, spawnSync } from "bun";
import * as fs from "node:fs";
import * as path from "node:path";

const REPO = path.resolve(import.meta.dir, "../../..").replace(/\\/g, "/");
const SCRATCH = (process.env.SHOWCASE_SCRATCH || `${REPO}/outputs/showcase/h3_2x_comfyui/work`).replace(/\\/g, "/");
const AUDIO_DIR = `${SCRATCH}/audio`;
const KF_DIR = `${SCRATCH}/keyframes`;
const FILM_DIR = `${SCRATCH}/filmed`;
fs.mkdirSync(FILM_DIR, { recursive: true });

const H3_BIN = `${REPO}/bin/h3-ncnn-vulkan.exe`;
const MODEL_TURBO8 = `${REPO}/models/h3-turbo8-q4sq`;
const MODEL_PIKA6 = `${REPO}/models/h3-pika6-q4sq`;
const VSR_WAN = `${REPO}/models/relayvsr/relayvsr_x2_lightx2v_int8_convrot.safetensors`;
const VSR_VAE = `${REPO}/models/relayvsr/relayvsr_flash_vae_x2_fp32.safetensors`;

const KF_INTRO = `${KF_DIR}/kf_host_intro_sr.png`;
const KF_OUTRO = `${KF_DIR}/kf_host_outro_sr.png`;

function probeDuration(p: string): number {
  const r = spawnSync(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", p]);
  return parseFloat(r.stdout.toString().trim());
}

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

// 2. Prepare ch5_outro_crisp.wav (13.69s after 12.5s split-screen race -> only 3 wide 121f windows, ZERO DPB drift!)
const ch5Wav = `${AUDIO_DIR}/ch5.wav`;
const ch5Dur = probeDuration(ch5Wav);
const raceSec = 12.5;
const ch5OutroWav = `${AUDIO_DIR}/ch5_outro_crisp.wav`;
const ch5OutroDur = Math.max(4.0, ch5Dur - raceSec);
{
  const r = spawnSync([
    "ffmpeg", "-y", "-i", ch5Wav,
    "-ss", raceSec.toFixed(3),
    "-ar", "48000", "-ac", "1", "-c:a", "pcm_s16le",
    ch5OutroWav,
  ]);
  if (r.exitCode !== 0) throw new Error("Failed slicing ch5_outro_crisp.wav");
  fs.writeFileSync(`${FILM_DIR}/ch5_split.json`, JSON.stringify({ ch5Dur, raceSec, ch5OutroDur }, null, 2));
}

// 3. Film crisp wide-window (121f, <=3 windows, ZERO drift!) live-action host outro via `--serve` + RelayVSR 2x
// (Ch1 uses crisp windows 1-4 [0..11.5s] of ch1_host.raw.mkv followed by full-screen Ch1B overview card!)
const hostJobs = [
  {
    id: "ch5_host_crisp",
    kf: KF_OUTRO,
    wav: ch5OutroWav,
    seed: 20268,
    prompt:
      "35mm cinema intimate medium close-up camera locked steadily on the warm studio presenter from <Picture 1>, soft flattering broadcast lighting with natural skin texture and bright eyes. Already in warm natural motion from frame 0, the young East Asian female host smiles with genuine gratitude and humility, tilting her head gently and giving a subtle appreciative nod as she speaks warmly to the camera with crisp lip-sync matching <Audio 1>, finishing with a gentle relaxed smile and subtle wave goodbye. Dark studio background with warm amber light remains completely steady. Pure clean studio voice, no background music.",
  },
];

const needServe = hostJobs.some((j) => force || !fs.existsSync(`${FILM_DIR}/${j.id}.raw.mkv`) || fs.statSync(`${FILM_DIR}/${j.id}.raw.mkv`).size < 5_000_000);
if (needServe) {
  const proc = spawn([H3_BIN, "--serve"], { stdin: "pipe", stdout: "pipe", stderr: "inherit" });
  const reader = proc.stdout.getReader();
  const dec = new TextDecoder();
  let buf = "";
  async function readLine(): Promise<string> {
    while (true) {
      const nl = buf.indexOf("\n");
      if (nl !== -1) {
        const line = buf.slice(0, nl).replace(/\r$/, "");
        buf = buf.slice(nl + 1);
        return line;
      }
      const { value, done } = await reader.read();
      if (done) throw new Error("h3-ncnn-vulkan --serve exited unexpectedly");
      buf += dec.decode(value, { stream: true });
    }
  }
  const ready = await readLine();
  if (ready !== "H3_SERVE_READY") {
    proc.kill();
    throw new Error(`Unexpected ready: ${ready}`);
  }
  const esc = (s: string) => s.replace(/\\/g, "\\\\").replace(/\r/g, "\\r").replace(/\n/g, "\\n");

  try {
    for (const j of hostJobs) {
      const outPath = `${FILM_DIR}/${j.id}.raw.mkv`;
      if (!force && fs.existsSync(outPath) && fs.statSync(outPath).size > 5_000_000) {
        console.log(`[skip] ${j.id}.raw.mkv already exists`);
        continue;
      }
      const dur = probeDuration(j.wav);
      const frames = Math.ceil(dur * 24) + 2;
      const args = [
        "-m", MODEL_TURBO8,
        "-t", "fl2va",
        "-i", j.kf,
        "--dpb-id-image", j.kf,
        "--drive-audio", j.wav,
        "-s", "640,384",
        "-f", String(frames),
        "-l", "9",
        "--sampler", "res_multistep",
        "--md-window", "121",
        "--md-overlap", "17",
        "--md-blend", "dpb",
        "--vsr-2x", VSR_WAN,
        "--vsr-vae", VSR_VAE,
        "--vsr-detail", "0.85",
        "--vram-budget", "13400",
        "-r", String(j.seed),
        "-p", j.prompt,
        "-o", outPath,
      ];
      console.log(`\n>>> Filming ${j.id} (${dur.toFixed(2)}s, ${frames}f @ 640x384 -> RelayVSR 2x 1280x768)...`);
      const t0 = performance.now();
      proc.stdin.write(`RUN ${args.length}\n${args.map(esc).join("\n")}\n`);
      proc.stdin.flush();
      const reply = await readLine();
      if (!reply.startsWith("H3_SERVE_OK")) throw new Error(`${j.id} failed: ${reply}`);
      console.log(`<<< ${j.id} done in ${((performance.now() - t0) / 1000).toFixed(1)}s -> ${outPath}`);
    }
  } finally {
    try {
      proc.stdin.write("QUIT\n");
      proc.stdin.flush();
    } catch {}
    await proc.exited;
  }
}

console.log("\nAll H3 live-action clips filmed successfully!");
