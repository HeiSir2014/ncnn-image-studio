#!/usr/bin/env bun
/**
 * Official Reproducible Showcase & Benchmark Runner for ncnn-image-studio
 *
 * Pure Bun (zero-Python) script that reads `docs/showcase/manifest.json` and
 * reproduces all Showcase images (H3-Image 2K C2F+2D Upscaler, Qwen-Image-2.1,
 * Z-Image-Turbo) and the 4-genre 8-shot native audio-video Showreel via
 * `bin/h3-ncnn-vulkan --serve` (Coarse-to-Fine + 3D Latent Upscaler).
 *
 * Usage:
 *   bun run docs/showcase/run_showcase.ts            # run images + videos
 *   bun run docs/showcase/run_showcase.ts --images   # images only
 *   bun run docs/showcase/run_showcase.ts --videos   # videos only
 */

import { spawn, spawnSync } from "bun";
import { existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from "fs";
import { join } from "path";

interface ImageEntry {
  id: string;
  engine: "h3image" | "qwenimage" | "zimage";
  title: string;
  model: string;
  width: number;
  height: number;
  steps: number;
  seed: number;
  draft_scale?: number;
  draft_steps?: number;
  latent_upscaler?: string;
  prompt: string;
  output: string;
}

interface VideoEntry {
  id: string;
  genre: string;
  genre_zh: string;
  type: "dialogue" | "motion";
  model: string;
  workflow: string;
  first_frame: string;
  width: number;
  height: number;
  frames: number;
  steps: number;
  seed: number;
  draft_scale: number;
  draft_steps: number;
  latent_upscaler: string;
  vram_budget?: number;
  prompt: string;
  output: string;
}

interface Manifest {
  version: string;
  images: ImageEntry[];
  videos: VideoEntry[];
}

const isWin = process.platform === "win32";
const exe = (name: string) => join("bin", isWin ? `${name}.exe` : name);

const manifestPath = "docs/showcase/manifest.json";
const manifest: Manifest = JSON.parse(readFileSync(manifestPath, "utf8"));

const flags = new Set(process.argv.slice(2));
const force = flags.has("--force");
const runImages = flags.has("--images") || (!flags.has("--videos") && !flags.has("--images"));
const runVideos = flags.has("--videos") || (!flags.has("--videos") && !flags.has("--images"));

const isDone = (path: string) => !force && existsSync(path) && statSync(path).size > 10_000;

mkdirSync("outputs/showcase", { recursive: true });

if (runImages) {
  console.log("=== Running Image Showcase Benchmark ===");
  for (const img of manifest.images) {
    if (isDone(img.output)) {
      console.log(`>>> [skip] ${img.id} already exists (${img.output})`);
      continue;
    }
    const binName =
      img.engine === "h3image"
        ? "h3image-ncnn-vulkan"
        : img.engine === "qwenimage"
          ? "qwenimage-ncnn-vulkan"
          : "zimage-ncnn-vulkan";
    const args = [
      "-m",
      img.model,
      "-s",
      `${img.width},${img.height}`,
      "-l",
      String(img.steps),
      "-r",
      String(img.seed),
    ];
    if (img.draft_scale) args.push("--draft-scale", String(img.draft_scale));
    if (img.draft_steps) args.push("--draft-steps", String(img.draft_steps));
    if (img.latent_upscaler) args.push("--latent-upscaler", img.latent_upscaler);
    args.push("-p", img.prompt, "-o", img.output);

    console.log(`\n>>> [${img.engine}] ${img.id} (${img.width}x${img.height}, seed=${img.seed})`);
    const t0 = performance.now();
    const res = spawnSync([exe(binName), ...args], { stdio: ["ignore", "inherit", "inherit"] });
    const sec = ((performance.now() - t0) / 1000).toFixed(2);
    if (res.exitCode !== 0) {
      throw new Error(`Image ${img.id} failed with exit code ${res.exitCode}`);
    }
    console.log(`<<< ${img.id} completed in ${sec}s`);
  }
}

if (runVideos) {
  console.log("\n=== Running 8-Shot Native Audio-Video Showreel via h3-ncnn-vulkan --serve ===");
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

  const results: Array<{ id: string; elapsed_s: number }> = [];
  const totalStart = performance.now();

  for (const shot of manifest.videos) {
    if (isDone(shot.output)) {
      console.log(`>>> [skip] ${shot.id} already exists (${shot.output})`);
      continue;
    }
    if (!existsSync(shot.first_frame)) {
      throw new Error(`Missing first_frame ${shot.first_frame}. Run with --images first.`);
    }
    const args = [
      "-m",
      shot.model,
      "-t",
      shot.workflow,
      "-i",
      shot.first_frame,
      "-s",
      `${shot.width},${shot.height}`,
      "-f",
      String(shot.frames),
      "--steps",
      String(shot.steps),
      "--seed",
      String(shot.seed),
      "--draft-scale",
      String(shot.draft_scale),
      "--draft-steps",
      String(shot.draft_steps),
      "--latent-upscaler",
      shot.latent_upscaler,
      ...(shot.vram_budget ? ["--vram-budget", String(shot.vram_budget)] : []),
      "-p",
      shot.prompt,
      "-o",
      shot.output,
    ];

    console.log(`\n>>> [${shot.genre}] ${shot.id} (${shot.width}x${shot.height}, ${shot.frames}f, seed=${shot.seed})`);
    const t0 = performance.now();
    proc.stdin.write(`RUN ${args.length}\n${args.join("\n")}\n`);
    proc.stdin.flush();

    while (true) {
      const line = await readLine();
      if (line === "H3_SERVE_OK") {
        const elapsed_s = Number(((performance.now() - t0) / 1000).toFixed(2));
        results.push({ id: shot.id, elapsed_s });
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

  const total_s = Number(((performance.now() - totalStart) / 1000).toFixed(2));
  writeFileSync("outputs/showcase/last_run_timings.json", JSON.stringify({ total_s, results }, null, 2));
  console.log(`\n=== All ${results.length} shots completed in ${total_s}s ===`);
}
