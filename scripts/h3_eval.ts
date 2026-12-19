#!/usr/bin/env bun
// Zero-Python objective video quality & drift evaluator for Codec-Native H3 DPB ablations.
// Metrics:
//   1. PGR (16x16 Patch-Boundary Grid Ratio): boundary |dx|+|dy| / interior |dx|+|dy| (ideal ~1.00, <1.02)
//   2. HFD (High-Frequency Crunch Drift): late-half gradient energy / early-quarter gradient energy (ideal ~1.00)
//   3. Luma/Chroma Drift: |mean_late - mean_early| & std ratio (detects exposure/yellowing burn-in)
//   4. Non-Adjacent Similarity Peak (Loop Proxy): max frame cosine similarity for |t1 - t2| >= 2.0s

import path from "node:path";

const videoPath = process.argv[2];
if (!videoPath) {
  console.error("Usage: bun scripts/h3_eval.ts <video.webm|mp4>");
  process.exit(1);
}

// Probe width/height via ffprobe
const probe = Bun.spawnSync([
  "ffprobe",
  "-v",
  "error",
  "-select_streams",
  "v:0",
  "-show_entries",
  "stream=width,height",
  "-of",
  "csv=p=0:s=x",
  videoPath,
]);
const [wStr, hStr] = probe.stdout.toString().trim().split("x");
const width = Number(wStr);
const height = Number(hStr);
if (!Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) {
  console.error("Failed to probe video dimensions:", probe.stderr.toString());
  process.exit(1);
}

// Sample at 2 fps into raw RGB24 (fast, deterministic, zero disk bloat)
const fpsSample = 2;
const dec = Bun.spawnSync(
  ["ffmpeg", "-v", "error", "-i", videoPath, "-vf", `fps=${fpsSample}`, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
  { maxBuffer: 512 * 1024 * 1024 }
);
if (dec.exitCode !== 0) {
  console.error("FFmpeg decode failed:", dec.stderr.toString());
  process.exit(1);
}

const raw = dec.stdout;
const frameBytes = width * height * 3;
const numFrames = Math.floor(raw.length / frameBytes);
if (numFrames < 4) {
  console.error(`Too few sampled frames (${numFrames})`);
  process.exit(1);
}

interface FrameStats {
  pgr: number;
  hfEnergy: number;
  meanLuma: number;
  stdLuma: number;
  meanR: number;
  meanG: number;
  meanB: number;
  thumb: Float32Array; // 16x16 luma thumbnail for non-adjacent similarity
}

const stats: FrameStats[] = [];
const thumbW = 16;
const thumbH = 16;

for (let f = 0; f < numFrames; f++) {
  const base = f * frameBytes;
  let boundSum = 0;
  let boundCnt = 0;
  let interSum = 0;
  let interCnt = 0;
  let hfSum = 0;
  let lSum = 0;
  let lSq = 0;
  let rSum = 0;
  let gSum = 0;
  let bSum = 0;

  const luma = new Float32Array(width * height);
  for (let i = 0, p = base; i < width * height; i++, p += 3) {
    const r = raw[p];
    const g = raw[p + 1];
    const b = raw[p + 2];
    const y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    luma[i] = y;
    lSum += y;
    lSq += y * y;
    rSum += r;
    gSum += g;
    bSum += b;
  }

  for (let y = 1; y < height - 1; y++) {
    const row = y * width;
    const isYBound = y % 16 === 0;
    for (let x = 1; x < width - 1; x++) {
      const idx = row + x;
      const dx = Math.abs(luma[idx] - luma[idx - 1]);
      const dy = Math.abs(luma[idx] - luma[idx - width]);
      const lap = Math.abs(4 * luma[idx] - luma[idx - 1] - luma[idx + 1] - luma[idx - width] - luma[idx + width]);
      hfSum += lap;
      if (x % 16 === 0) {
        boundSum += dx;
        boundCnt++;
      } else {
        interSum += dx;
        interCnt++;
      }
      if (isYBound) {
        boundSum += dy;
        boundCnt++;
      } else {
        interSum += dy;
        interCnt++;
      }
    }
  }

  // 16x16 normalized thumbnail
  const thumb = new Float32Array(thumbW * thumbH);
  const bx = width / thumbW;
  const by = height / thumbH;
  for (let ty = 0; ty < thumbH; ty++) {
    for (let tx = 0; tx < thumbW; tx++) {
      const sx = Math.min(width - 1, Math.floor((tx + 0.5) * bx));
      const sy = Math.min(height - 1, Math.floor((ty + 0.5) * by));
      thumb[ty * thumbW + tx] = luma[sy * width + sx];
    }
  }
  const tMean = thumb.reduce((a, v) => a + v, 0) / thumb.length;
  let tNorm = 0;
  for (let i = 0; i < thumb.length; i++) {
    thumb[i] -= tMean;
    tNorm += thumb[i] * thumb[i];
  }
  tNorm = Math.sqrt(Math.max(1e-6, tNorm));
  for (let i = 0; i < thumb.length; i++) thumb[i] /= tNorm;

  const nPix = width * height;
  const mL = lSum / nPix;
  stats.push({
    pgr: (boundSum / Math.max(1, boundCnt)) / Math.max(1e-6, interSum / Math.max(1, interCnt)),
    hfEnergy: hfSum / Math.max(1, (width - 2) * (height - 2)),
    meanLuma: mL,
    stdLuma: Math.sqrt(Math.max(0, lSq / nPix - mL * mL)),
    meanR: rSum / nPix,
    meanG: gSum / nPix,
    meanB: bSum / nPix,
    thumb,
  });
}

const q1End = Math.max(2, Math.floor(numFrames * 0.25));
const q4Start = Math.min(numFrames - 2, Math.floor(numFrames * 0.75));
const avg = (arr: FrameStats[], fn: (s: FrameStats) => number) =>
  arr.reduce((acc, s) => acc + fn(s), 0) / Math.max(1, arr.length);

const early = stats.slice(0, q1End);
const late = stats.slice(q4Start);

const maxPgr = Math.max(...stats.map((s) => s.pgr));
const latePgr = avg(late, (s) => s.pgr);
const hfEarly = avg(early, (s) => s.hfEnergy);
const hfLate = avg(late, (s) => s.hfEnergy);
const hfDriftRatio = hfLate / Math.max(1e-6, hfEarly);
const lumaDrift = Math.abs(avg(late, (s) => s.meanLuma) - avg(early, (s) => s.meanLuma));
const stdLumaRatio = avg(late, (s) => s.stdLuma) / Math.max(1e-6, avg(early, (s) => s.stdLuma));
const rgbDrift = Math.sqrt(
  Math.pow(avg(late, (s) => s.meanR) - avg(early, (s) => s.meanR), 2) +
    Math.pow(avg(late, (s) => s.meanG) - avg(early, (s) => s.meanG), 2) +
    Math.pow(avg(late, (s) => s.meanB) - avg(early, (s) => s.meanB), 2)
);

// Non-adjacent similarity peak (lag >= 2.0s = 4 sampled frames)
let maxNonAdjSim = 0;
const minLag = fpsSample * 2;
for (let i = 0; i < numFrames; i++) {
  for (let j = i + minLag; j < numFrames; j++) {
    let dot = 0;
    for (let k = 0; k < thumbW * thumbH; k++) dot += stats[i].thumb[k] * stats[j].thumb[k];
    if (dot > maxNonAdjSim) maxNonAdjSim = dot;
  }
}

const report = {
  file: path.basename(videoPath),
  width,
  height,
  sampledFrames: numFrames,
  pgrLate: Number(latePgr.toFixed(4)),
  pgrMax: Number(maxPgr.toFixed(4)),
  hfDriftRatio: Number(hfDriftRatio.toFixed(4)),
  lumaDrift: Number(lumaDrift.toFixed(2)),
  stdLumaRatio: Number(stdLumaRatio.toFixed(4)),
  rgbDrift: Number(rgbDrift.toFixed(2)),
  nonAdjSimPeak: Number(maxNonAdjSim.toFixed(4)),
};

console.log(JSON.stringify(report, null, 2));
