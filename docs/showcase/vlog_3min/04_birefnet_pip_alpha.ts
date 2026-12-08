#!/usr/bin/env bun
/**
 * Stage 4: BiRefNet_dynamic Native Vulkan Alpha Matting for Bottom-Right PiP Overlay
 * Extracts frames from two 4.3s host clips (`clip_suit_intro` & `clip_xianxia_snap`),
 * runs our own BiRefNet_dynamic Vulkan cutout endpoint (`POST /v1/images/cutout`),
 * applies 3-frame temporal alpha smoothing to eliminate edge flicker, and encodes
 * lossless RGBA `.mov` (qtrle) overlays ready for Stage 5 composition.
 */

import { spawnSync } from "bun";
import { existsSync, mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from "fs";
import { join, resolve } from "path";

const STUDIO_URL = process.env.STUDIO_URL ?? "http://127.0.0.1:8787";
const WORK_DIR = resolve("outputs/showcase/vlog_3min");
const CLIPS_DIR = join(WORK_DIR, "h3_clips");
const PIP_DIR = join(WORK_DIR, "pip_alpha");
mkdirSync(PIP_DIR, { recursive: true });

const force = process.argv.includes("--force");
const targets = ["clip_suit_intro", "clip_xianxia_snap"];

// Ensure local studio server is online with cutout enabled
const healthRes = await fetch(`${STUDIO_URL}/health`).catch(() => null);
if (!healthRes || !healthRes.ok) {
  throw new Error(`Local studio server not reachable at ${STUDIO_URL}. Start it first (bun start).`);
}
const health = (await healthRes.json()) as { cutoutAvailable?: boolean };
if (!health.cutoutAvailable) {
  throw new Error("BiRefNet_dynamic cutout engine is not available on local studio server");
}

for (const clipId of targets) {
  const outMov = join(PIP_DIR, `${clipId}_alpha.mov`);
  if (!force && existsSync(outMov) && statSync(outMov).size > 200_000) {
    console.log(`>>> [skip] ${outMov}`);
    continue;
  }

  const srcWebm = join(CLIPS_DIR, `${clipId}.webm`);
  if (!existsSync(srcWebm)) throw new Error(`Missing source clip: ${srcWebm}`);

  const rawDir = join(PIP_DIR, `${clipId}_raw`);
  const cutDir = join(PIP_DIR, `${clipId}_cut`);
  mkdirSync(rawDir, { recursive: true });
  mkdirSync(cutDir, { recursive: true });

  console.log(`\n>>> [BiRefNet] Extracting 640px desk-cropped PiP frames from ${clipId}...`);
  const ext = spawnSync([
    "ffmpeg",
    "-y",
    "-i",
    srcWebm,
    "-vf",
    "crop=iw:floor(ih*0.87):0:0,scale=640:-2:flags=lanczos",
    "-r",
    "24",
    join(rawDir, "frame_%04d.png"),
  ]);
  if (ext.exitCode !== 0) throw new Error(`ffmpeg extract failed: ${ext.stderr.toString()}`);

  const frames = readdirSync(rawDir)
    .filter((f) => f.endsWith(".png"))
    .sort();
  console.log(`>>> [BiRefNet] Running Vulkan cutout on ${frames.length} frames...`);
  const t0 = performance.now();

  for (let i = 0; i < frames.length; i++) {
    const f = frames[i];
    const inPng = join(rawDir, f);
    const outPng = join(cutDir, f);
    if (!force && existsSync(outPng) && statSync(outPng).size > 5_000) continue;

    const form = new FormData();
    form.append("image", new Blob([readFileSync(inPng)], { type: "image/png" }), f);
    form.append("bg", "transparent");
    form.append("output_format", "png");
    form.append("response_format", "binary");
    const r = await fetch(`${STUDIO_URL}/v1/images/cutout`, { method: "POST", body: form });
    if (!r.ok) {
      throw new Error(`Cutout failed on ${f} (${r.status}): ${await r.text()}`);
    }
    const buf = Buffer.from(await r.arrayBuffer());
    writeFileSync(outPng, buf);
    if ((i + 1) % 24 === 0 || i === frames.length - 1) {
      console.log(`    ${clipId}: ${i + 1}/${frames.length} (${((performance.now() - t0) / 1000).toFixed(1)}s)`);
    }
  }

  console.log(`>>> [BiRefNet] Encoding temporally-smoothed RGBA overlay -> ${outMov}`);
  const enc = spawnSync([
    "ffmpeg",
    "-y",
    "-framerate",
    "24",
    "-i",
    join(cutDir, "frame_%04d.png"),
    "-filter_complex",
    "[0:v]format=rgba,split=2[rgb][a];[a]alphaextract,tmix=frames=3:weights='1 2 1'[as];[rgb][as]alphamerge[out]",
    "-map",
    "[out]",
    "-c:v",
    "qtrle",
    "-pix_fmt",
    "argb",
    outMov,
  ]);
  if (enc.exitCode !== 0) throw new Error(`ffmpeg alpha encode failed: ${enc.stderr.toString()}`);
  console.log(`<<< ${clipId} RGBA PiP ready in ${((performance.now() - t0) / 1000).toFixed(1)}s`);
}

console.log("\n[Stage 4] BiRefNet alpha PiP overlays complete!");
