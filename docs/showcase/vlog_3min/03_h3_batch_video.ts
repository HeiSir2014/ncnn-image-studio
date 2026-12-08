#!/usr/bin/env bun
/**
 * Stage 3: Persistent Batch 720P H3-Video Generation via `h3-ncnn-vulkan --serve`
 * Uses `models/h3-turbo4` (4-step) + Coarse-to-Fine (0.5 -> 1280x736) + FP16 3D Latent Upscaler
 * + `--reference-audio` for consistent lip-sync & crisp snap Foley.
 */

import { spawn } from "bun";
import { existsSync, mkdirSync, readFileSync, statSync } from "fs";
import { join, resolve } from "path";

const WORK_DIR = resolve("outputs/showcase/vlog_3min");
const KF_DIR = join(WORK_DIR, "keyframes");
const CLIPS_DIR = join(WORK_DIR, "h3_clips");
mkdirSync(CLIPS_DIR, { recursive: true });

interface H3ClipSpec {
  id: string;
  first_frame: string;
  voice_ref?: string;
  frames: number;
  seed: number;
  prompt: string;
}

const sb = JSON.parse(readFileSync("docs/showcase/vlog_3min/storyboard.json", "utf8")) as {
  h3_width: number;
  h3_height: number;
  h3_clips: H3ClipSpec[];
};

const force = process.argv.includes("--force");
const h3Bin = [
  resolve("h3-ncnn-vulkan/build/h3-ncnn-vulkan.exe"),
  resolve("bin/h3-ncnn-vulkan.exe"),
  resolve("bin/h3-ncnn-vulkan"),
].find((p) => existsSync(p));
if (!h3Bin) throw new Error("h3-ncnn-vulkan binary not found");

const modelDir = [resolve("models/h3-turbo4-q4sq"), resolve("models/h3-turbo4")].find((p) => existsSync(p))!;
const upscalerDir = resolve("models/h3-latent-upscaler");
const refAudioDir = join(WORK_DIR, "audio/refs");

const pending = sb.h3_clips.filter((c) => {
  const out = join(CLIPS_DIR, `${c.id}.webm`);
  return force || !existsSync(out) || statSync(out).size < 50_000;
});

if (pending.length === 0) {
  console.log("[Stage 3] All H3-Video clips already exist. Use --force to regenerate.");
  process.exit(0);
}

console.log(`=== Stage 3: Generating ${pending.length}/${sb.h3_clips.length} 720P Clips via h3-ncnn-vulkan --serve ===`);
const proc = spawn([h3Bin, "--serve"], {
  stdin: "pipe",
  stdout: "pipe",
  stderr: "inherit",
});

const reader = proc.stdout.getReader();
const decoder = new TextDecoder();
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
    buf += decoder.decode(value, { stream: true });
  }
}

const ready = await readLine();
if (ready !== "H3_SERVE_READY") {
  proc.kill();
  throw new Error(`Unexpected ready line: ${ready}`);
}
console.log("[H3] Persistent worker ready.");

const escapeArg = (s: string) => s.replace(/\\/g, "\\\\").replace(/\r/g, "\\r").replace(/\n/g, "\\n");

try {
  const useTwoPhase = pending.length > 1;
  if (useTwoPhase) {
    console.log(`[H3] Using Two-Phase Batch (Encode-All -> Denoise-All -> Decode-All) for ${pending.length} clips!`);
    proc.stdin.write("BATCH_BEGIN\n");
    proc.stdin.flush();
    const bReply = await readLine();
    if (!bReply.startsWith("H3_SERVE_OK")) throw new Error(`BATCH_BEGIN failed: ${bReply}`);
  }

  for (const clip of pending) {
    const kfPath = join(KF_DIR, `${clip.first_frame}.png`);
    const outPath = join(CLIPS_DIR, `${clip.id}.webm`);
    if (!existsSync(kfPath)) throw new Error(`Missing keyframe: ${kfPath}`);

    const args = [
      "-m",
      modelDir,
      "-t",
      "fl2va",
      "-i",
      kfPath,
      "-s",
      `${sb.h3_width},${sb.h3_height}`,
      "-f",
      String(clip.frames),
      "-l",
      "5", // 4 denoising steps (h3-turbo4)
      "-r",
      String(clip.seed),
      ...(sb.h3_height > 544
        ? ["--draft-scale", "0.5", "--draft-steps", "2", "--latent-upscaler", upscalerDir]
        : ["--latent-upscaler", upscalerDir, "--upscale-scale", "1.5"]),
      "--vram-budget",
      "14200",
      "-p",
      clip.prompt,
      "-o",
      outPath,
    ];
    const clipRefAudio = clip.voice_ref ? join(refAudioDir, clip.voice_ref) : join(refAudioDir, "host_master_48k.wav");
    if (existsSync(clipRefAudio)) {
      args.push("--reference-audio", clipRefAudio);
    }

    if (useTwoPhase) {
      console.log(`>>> [Batch Queue] ${clip.id} (${sb.h3_width}x${sb.h3_height}, ${clip.frames}f, seed=${clip.seed})`);
      proc.stdin.write(`BATCH_ADD ${args.length}\n${args.map(escapeArg).join("\n")}\n`);
      proc.stdin.flush();
      const addReply = await readLine();
      if (!addReply.startsWith("H3_SERVE_OK")) throw new Error(`BATCH_ADD ${clip.id} failed: ${addReply}`);
    } else {
      console.log(`\n>>> [H3-Video] ${clip.id} (${sb.h3_width}x${sb.h3_height}, ${clip.frames}f, seed=${clip.seed})`);
      const t0 = performance.now();
      proc.stdin.write(`RUN ${args.length}\n${args.map(escapeArg).join("\n")}\n`);
      proc.stdin.flush();

      const reply = await readLine();
      const sec = ((performance.now() - t0) / 1000).toFixed(2);
      if (!reply.startsWith("H3_SERVE_OK")) {
        throw new Error(`Clip ${clip.id} failed: ${reply}`);
      }
      console.log(`<<< ${clip.id} done in ${sec}s -> ${outPath}`);
    }
  }

  if (useTwoPhase) {
    const t0 = performance.now();
    proc.stdin.write("BATCH_RUN\n");
    proc.stdin.flush();
    const runReply = await readLine();
    const sec = ((performance.now() - t0) / 1000).toFixed(2);
    if (!runReply.startsWith("H3_SERVE_OK")) throw new Error(`BATCH_RUN failed: ${runReply}`);
    console.log(`<<< Two-Phase Batch (${pending.length} clips) finished in ${sec}s!`);
  }
  proc.stdin.write("QUIT\n");
  proc.stdin.flush();
} finally {
  proc.kill();
}

console.log("\n[Stage 3] All 720P H3-Video clips generated!");
