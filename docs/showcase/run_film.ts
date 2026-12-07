#!/usr/bin/env bun
/**
 * Multi-Shot Narrative Short Film Runner (with automatic FL2VA last-frame chaining & resume)
 *
 * Pure Bun + FFmpeg + `bin/h3-ncnn-vulkan --serve`.
 *
 * Usage:
 *   bun run docs/showcase/run_film.ts docs/showcase/xianxia_60s.json
 *   bun run docs/showcase/run_film.ts docs/showcase/xianxia_60s.json --force
 */

import { spawn, spawnSync } from "bun";
import { existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from "fs";
import { join } from "path";

interface FilmShot {
  id: string;
  act: string;
  first_frame?: string;
  chain_from?: string;
  seed: number;
  prompt: string;
}

interface FilmSpec {
  id: string;
  title: string;
  genre: string;
  model: string;
  latent_upscaler: string;
  width: number;
  height: number;
  frames: number;
  steps: number;
  draft_scale: number;
  draft_steps: number;
  output_dir: string;
  final_mp4: string;
  shots: FilmShot[];
}

const argsCli = process.argv.slice(2);
const specPath = argsCli.find((a) => !a.startsWith("--"));
const force = argsCli.includes("--force");
if (!specPath) {
  console.error("Usage: bun run docs/showcase/run_film.ts <film_spec.json> [--force]");
  process.exit(1);
}

const isWin = process.platform === "win32";
const exe = (name: string) => join("bin", isWin ? `${name}.exe` : name);
const spec: FilmSpec = JSON.parse(readFileSync(specPath, "utf8"));
mkdirSync(spec.output_dir, { recursive: true });

const shotPath = (id: string) => join(spec.output_dir, `${id}.webm`).replace(/\\/g, "/");
const lastFramePath = (id: string) => join(spec.output_dir, `${id}_last.png`).replace(/\\/g, "/");
const isDone = (path: string) => !force && existsSync(path) && statSync(path).size > 10_000;

function extractLastFrame(webmPath: string, outPng: string) {
  const res = spawnSync(
    ["ffmpeg", "-y", "-sseof", "-0.12", "-i", webmPath, "-update", "1", "-q:v", "1", outPng],
    { stdio: ["ignore", "pipe", "pipe"] }
  );
  if (res.exitCode !== 0 || !existsSync(outPng)) {
    throw new Error(`Failed to extract last frame from ${webmPath}`);
  }
}

console.log(`=== Film: ${spec.title} (${spec.shots.length} shots @ ${spec.width}x${spec.height}, ${spec.frames}f) ===`);

const proc = spawn([exe("h3-ncnn-vulkan"), "--serve"], {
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
    buf += decoder.decode(value);
  }
}

while ((await readLine()) !== "H3_SERVE_READY") {}

const timings: Array<{ id: string; elapsed_s: number; skipped: boolean }> = [];
const totalStart = performance.now();

for (const shot of spec.shots) {
  const out = shotPath(shot.id);
  if (isDone(out)) {
    console.log(`>>> [skip] ${shot.id} (${shot.act}) already exists`);
    timings.push({ id: shot.id, elapsed_s: 0, skipped: true });
    continue;
  }

  let firstFrame = shot.first_frame;
  if (!firstFrame && shot.chain_from) {
    const prevWebm = shotPath(shot.chain_from);
    if (!existsSync(prevWebm)) {
      throw new Error(`Missing chain_from source ${prevWebm} for ${shot.id}`);
    }
    const lf = lastFramePath(shot.chain_from);
    extractLastFrame(prevWebm, lf);
    firstFrame = lf;
  }

  const workflow = firstFrame ? "fl2va" : "t2va";
  const runArgs = [
    "-m",
    spec.model,
    "-t",
    workflow,
    ...(firstFrame ? ["-i", firstFrame] : []),
    "-s",
    `${spec.width},${spec.height}`,
    "-f",
    String(spec.frames),
    "--steps",
    String(spec.steps),
    "--seed",
    String(shot.seed),
    "--draft-scale",
    String(spec.draft_scale),
    "--draft-steps",
    String(spec.draft_steps),
    "--latent-upscaler",
    spec.latent_upscaler,
    "-p",
    shot.prompt,
    "-o",
    out,
  ];

  console.log(`\n>>> [${shot.act}] ${shot.id} (${workflow}, seed=${shot.seed})`);
  const t0 = performance.now();
  proc.stdin.write(`RUN ${runArgs.length}\n${runArgs.join("\n")}\n`);
  proc.stdin.flush();

  while (true) {
    const line = await readLine();
    if (line === "H3_SERVE_OK") {
      const elapsed_s = Number(((performance.now() - t0) / 1000).toFixed(2));
      timings.push({ id: shot.id, elapsed_s, skipped: false });
      console.log(`<<< ${shot.id} completed in ${elapsed_s}s`);
      break;
    }
    if (line.startsWith("H3_SERVE_ERR")) {
      throw new Error(`Shot ${shot.id} failed: ${line}`);
    }
  }
}

proc.stdin.write("QUIT\n");
proc.stdin.flush();
await proc.exited;

// Stitch all shots into final H.264 + AAC +faststart MP4
const concatList = join(spec.output_dir, "concat.txt");
const listContent = spec.shots.map((s) => `file '${s.id}.webm'`).join("\n") + "\n";
writeFileSync(concatList, listContent);

console.log(`\n=== Stitching ${spec.shots.length} shots into ${spec.final_mp4} ===`);
const stitch = spawnSync(
  [
    "ffmpeg",
    "-y",
    "-f",
    "concat",
    "-safe",
    "0",
    "-i",
    concatList,
    "-c:v",
    "libx264",
    "-preset",
    "slow",
    "-crf",
    "21",
    "-pix_fmt",
    "yuv420p",
    "-c:a",
    "aac",
    "-b:a",
    "128k",
    "-movflags",
    "+faststart",
    spec.final_mp4,
  ],
  { stdio: ["ignore", "inherit", "inherit"] }
);
if (stitch.exitCode !== 0) {
  throw new Error("FFmpeg stitch failed");
}

const total_s = Number(((performance.now() - totalStart) / 1000).toFixed(2));
writeFileSync(
  join(spec.output_dir, "timings.json"),
  JSON.stringify({ id: spec.id, total_s, shots: timings }, null, 2)
);
console.log(`\n=== DONE: ${spec.final_mp4} (session elapsed: ${total_s}s) ===`);
