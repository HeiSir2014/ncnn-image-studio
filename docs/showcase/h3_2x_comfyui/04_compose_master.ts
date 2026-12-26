#!/usr/bin/env bun
/**
 * Stage 4: Compose the Bilibili-paced 1920x1080 @ 30fps broadcast master for
 * "H3-Video + RelayVSR 2x Engineering Retrospective (2.05x ComfyUI)"
 * - 10 crisp scenes / 14 visual beats (hard cuts, zero 30s PPT walls!)
 * - True 16:9 side-by-side race & final proof (zero cropped chalk text)
 * - Real 200% live pixel magnifier loupe + near-fullscreen 720p Spark wipe
 * - Pure-Bun synthesized Bilibili tech SFX (Whoosh / Pop / Click / Ding / Thud / Beep / Chime)
 * - EQ-matched voice bus (Qwen3-TTS + native 8-step H3 live-action host) + ducked ambient BGM
 */
import * as fs from "node:fs";
import * as path from "node:path";
import { CHAPTERS, probeDuration, toDisplayText } from "./02_tts_narration";
import { MotionRenderer } from "./render_motion";

const REPO = path.resolve(import.meta.dir, "../../..").replace(/\\/g, "/");
const BRAIN_SCRATCH = (process.env.SHOWCASE_BENCH_DIR || `${REPO}/outputs/showcase/h3_2x_comfyui/bench`).replace(/\\/g, "/");
const SCRATCH = (process.env.SHOWCASE_SCRATCH || `${REPO}/outputs/showcase/h3_2x_comfyui/work`).replace(/\\/g, "/");
const AUDIO_DIR = `${SCRATCH}/audio`;
const KF_DIR = `${SCRATCH}/keyframes`;
const FILM_DIR = `${SCRATCH}/filmed`;
const COMP_DIR = `${SCRATCH}/compose_v2`;
const OUT_DIR = `${REPO}/outputs/showcase/h3_2x_comfyui`;
const DOC_DIR = `${REPO}/docs/showcase/h3_2x_comfyui`;

fs.mkdirSync(COMP_DIR, { recursive: true });
fs.mkdirSync(OUT_DIR, { recursive: true });

function run(cmd: string[], label: string): void {
  const proc = Bun.spawnSync(cmd, { stdout: "pipe", stderr: "pipe" });
  if (proc.exitCode !== 0) {
    throw new Error(`[${label}] failed (${proc.exitCode}):\n${new TextDecoder().decode(proc.stderr).slice(-1600)}`);
  }
}

function writeStereoWav(outPath: string, pcm: Int16Array, sr = 48000): void {
  const dataBytes = pcm.byteLength;
  const header = Buffer.alloc(44);
  header.write("RIFF", 0);
  header.writeUInt32LE(36 + dataBytes, 4);
  header.write("WAVE", 8);
  header.write("fmt ", 12);
  header.writeUInt32LE(16, 16);
  header.writeUInt16LE(1, 20);
  header.writeUInt16LE(2, 22);
  header.writeUInt32LE(sr, 24);
  header.writeUInt32LE(sr * 4, 28);
  header.writeUInt16LE(4, 32);
  header.writeUInt16LE(16, 34);
  header.write("data", 36);
  header.writeUInt32LE(dataBytes, 40);
  fs.writeFileSync(outPath, Buffer.concat([header, Buffer.from(pcm.buffer)]));
}

// Warm calm procedural ambient piano/pad stereo BGM (48 kHz, zero copyright)
function synthAmbientBgm(outWav: string, durationSec: number): void {
  const sr = 48000;
  const n = Math.ceil((durationSec + 2.0) * sr);
  const pcm = new Int16Array(n * 2);
  const chords = [
    [130.81, 196.0, 246.94, 293.66, 329.63],
    [110.0, 164.81, 220.0, 246.94, 261.63],
    [87.31, 130.81, 174.61, 220.0, 261.63],
    [98.0, 146.83, 196.0, 246.94, 329.63],
  ];
  const arpNotes = [523.25, 587.33, 659.25, 783.99, 659.25, 587.33];

  for (let i = 0; i < n; i++) {
    const t = i / sr;
    const chordIdx = Math.floor(t / 4.0) % chords.length;
    const chordT = t % 4.0;
    const nextIdx = (chordIdx + 1) % chords.length;
    const blend = chordT > 3.5 ? (chordT - 3.5) / 0.5 : 0;

    let padL = 0;
    let padR = 0;
    const cur = chords[chordIdx];
    const nxt = chords[nextIdx];
    for (let k = 0; k < cur.length; k++) {
      const f = cur[k] * (1 - blend) + nxt[k] * blend;
      const lfo = 0.78 + 0.22 * Math.sin(2 * Math.PI * (0.15 + k * 0.04) * t + k);
      const s1 = Math.sin(2 * Math.PI * f * t) + 0.16 * Math.sin(2 * Math.PI * f * 2 * t);
      const s2 = Math.sin(2 * Math.PI * (f * 1.002) * t + 0.7) + 0.14 * Math.sin(2 * Math.PI * f * 2 * t + 0.4);
      padL += s1 * lfo * 0.08;
      padR += s2 * lfo * 0.08;
    }

    const beatT = t % 2.0;
    const noteF = arpNotes[Math.floor(t / 2.0) % arpNotes.length];
    const env = Math.exp(-beatT * 2.8) * Math.min(1, beatT / 0.015);
    const bell = (Math.sin(2 * Math.PI * noteF * t) + 0.22 * Math.sin(2 * Math.PI * noteF * 2 * t)) * env * 0.055;

    const fadeIn = Math.min(1, t / 1.2);
    const fadeOut = Math.min(1, Math.max(0, (durationSec + 0.8 - t) / 1.8));
    const gain = fadeIn * fadeOut;

    pcm[i * 2] = Math.round(Math.max(-0.95, Math.min(0.95, (padL + bell * 0.9) * gain)) * 32767);
    pcm[i * 2 + 1] = Math.round(Math.max(-0.95, Math.min(0.95, (padR + bell * 1.1) * gain)) * 32767);
  }
  writeStereoWav(outWav, pcm, sr);
}

// Pure-Bun Procedural Bilibili Tech SFX Cue Track (Whoosh / Pop / Click / Ding / Thud / Beep / Chime)
type SfxType = "whoosh" | "pop" | "click" | "ding" | "thud" | "beep" | "chime";
function synthSfxTrack(outWav: string, durationSec: number, cues: Array<{ t: number; type: SfxType; gain?: number }>): void {
  const sr = 48000;
  const n = Math.ceil((durationSec + 1.0) * sr);
  const bufL = new Float32Array(n);
  const bufR = new Float32Array(n);

  let rng = 133742;
  const rand = () => {
    rng = (rng * 1664525 + 1013904223) >>> 0;
    return (rng / 0xffffffff) * 2 - 1;
  };

  for (const cue of cues) {
    const startIdx = Math.max(0, Math.floor(cue.t * sr));
    const g = cue.gain ?? 0.35;
    if (cue.type === "whoosh") {
      const len = Math.floor(0.28 * sr);
      let lp = 0;
      for (let i = 0; i < len && startIdx + i < n; i++) {
        const u = i / len;
        const env = Math.sin(Math.PI * u) * Math.pow(1 - u, 0.5);
        const alpha = 0.04 + 0.16 * Math.sin(Math.PI * u);
        lp += alpha * (rand() - lp);
        const s = lp * env * g * 0.85;
        bufL[startIdx + i] += s * (0.85 + 0.3 * u);
        bufR[startIdx + i] += s * (1.15 - 0.3 * u);
      }
    } else if (cue.type === "pop") {
      const len = Math.floor(0.11 * sr);
      for (let i = 0; i < len && startIdx + i < n; i++) {
        const dt = i / sr;
        const freq = 520 + 380 * Math.exp(-dt * 42);
        const env = Math.exp(-dt * 36) * Math.min(1, dt / 0.004);
        const s = Math.sin(2 * Math.PI * freq * dt) * env * g * 0.7;
        bufL[startIdx + i] += s;
        bufR[startIdx + i] += s;
      }
    } else if (cue.type === "click") {
      const len = Math.floor(0.09 * sr);
      for (let i = 0; i < len && startIdx + i < n; i++) {
        const dt = i / sr;
        const env = Math.exp(-dt * 65);
        const s = (Math.sin(2 * Math.PI * 1450 * dt) * 0.6 + Math.sin(2 * Math.PI * 320 * dt) * 0.4 + rand() * 0.25) * env * g;
        bufL[startIdx + i] += s;
        bufR[startIdx + i] += s;
      }
    } else if (cue.type === "ding") {
      const len = Math.floor(0.65 * sr);
      for (let i = 0; i < len && startIdx + i < n; i++) {
        const dt = i / sr;
        const env = Math.exp(-dt * 6.5) * Math.min(1, dt / 0.004);
        const s = (Math.sin(2 * Math.PI * 1046.5 * dt) + 0.45 * Math.sin(2 * Math.PI * 1567.98 * dt) + 0.2 * Math.sin(2 * Math.PI * 2093 * dt)) * env * g * 0.5;
        bufL[startIdx + i] += s;
        bufR[startIdx + i] += s;
      }
    } else if (cue.type === "thud") {
      const len = Math.floor(0.24 * sr);
      for (let i = 0; i < len && startIdx + i < n; i++) {
        const dt = i / sr;
        const freq = 62 + 95 * Math.exp(-dt * 28);
        const env = Math.exp(-dt * 14) * Math.min(1, dt / 0.003);
        const s = (Math.sin(2 * Math.PI * freq * dt) + 0.2 * Math.exp(-dt * 55) * rand()) * env * g * 1.1;
        bufL[startIdx + i] += s;
        bufR[startIdx + i] += s;
      }
    } else if (cue.type === "beep") {
      const len = Math.floor(0.28 * sr);
      for (let i = 0; i < len && startIdx + i < n; i++) {
        const dt = i / sr;
        const pulse = dt < 0.11 || (dt >= 0.15 && dt < 0.26) ? 1 : 0;
        const env = pulse * Math.min(1, (dt % 0.15) / 0.005);
        const s = (Math.sin(2 * Math.PI * 660 * dt) + 0.35 * Math.sin(2 * Math.PI * 990 * dt)) * env * g * 0.45;
        bufL[startIdx + i] += s;
        bufR[startIdx + i] += s;
      }
    } else if (cue.type === "chime") {
      const len = Math.floor(0.60 * sr);
      const freqs = [523.25, 659.25, 783.99, 1046.5];
      for (let i = 0; i < len && startIdx + i < n; i++) {
        const dt = i / sr;
        let s = 0;
        freqs.forEach((f, idx) => {
          const d = dt - idx * 0.035;
          if (d > 0) s += Math.sin(2 * Math.PI * f * d) * Math.exp(-d * 6.0) * Math.min(1, d / 0.005) * 0.25;
        });
        bufL[startIdx + i] += s * g * 0.75;
        bufR[startIdx + i] += s * g * 0.75;
      }
    }
  }

  const pcm = new Int16Array(n * 2);
  for (let i = 0; i < n; i++) {
    pcm[i * 2] = Math.round(Math.max(-0.95, Math.min(0.95, bufL[i])) * 32767);
    pcm[i * 2 + 1] = Math.round(Math.max(-0.95, Math.min(0.95, bufR[i])) * 32767);
  }
  writeStereoWav(outWav, pcm, sr);
}

function fmtAssTime(sec: number): string {
  const s = Math.max(0, sec);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const ss = Math.floor(s % 60);
  const cs = Math.floor((s - Math.floor(s)) * 100);
  return `${h}:${String(m).padStart(2, "0")}:${String(ss).padStart(2, "0")}.${String(cs).padStart(2, "0")}`;
}

function buildAssSubtitles(
  segments: Array<{ id: string; displayText: string; startSec: number; durSec: number }>,
  outAss: string
): void {
  const lines: string[] = [
    "[Script Info]",
    "ScriptType: v4.00+",
    "PlayResX: 1920",
    "PlayResY: 1080",
    "ScaledBorderAndShadow: yes",
    "",
    "[V4+ Styles]",
    "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
    "Style: Main,Microsoft YaHei,44,&H00FFFFFF,&H0000FFFF,&H00080E1C,&H88000000,-1,0,0,0,100,100,1,0,1,3.2,1.2,2,80,80,44,1",
    "",
    "[Events]",
    "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
  ];

  for (const seg of segments) {
    const rawClauses = seg.displayText
      .split(/(?<=[。！？；，：])/)
      .map((s) => s.trim())
      .filter(Boolean);
    const merged: string[] = [];
    for (const c of rawClauses) {
      if (merged.length > 0 && merged[merged.length - 1].length + c.length <= 24 && !/[。！？]$/.test(merged[merged.length - 1])) {
        merged[merged.length - 1] += c;
      } else {
        merged.push(c);
      }
    }
    const cleanClauses = merged.map((c) => c.replace(/[，。；：]$/, ""));
    const totalChars = cleanClauses.reduce((acc, s) => acc + Math.max(2, s.length), 0);
    const speakDur = Math.max(1.0, seg.durSec - 0.25);
    let cursor = seg.startSec + 0.06;
    for (const clause of cleanClauses) {
      const segDur = (Math.max(2, clause.length) / totalChars) * speakDur;
      const t0 = cursor;
      const t1 = Math.min(seg.startSec + seg.durSec - 0.06, cursor + segDur);
      lines.push(`Dialogue: 0,${fmtAssTime(t0)},${fmtAssTime(t1)},Main,,0,0,0,,{\\fad(100,100)}${clause}`);
      cursor = t1;
    }
  }
  fs.writeFileSync(outAss, lines.join("\n"), "utf8");
}

// 1. Load exact durations of all 8 TTS chapters + 2 native 8-step H3 live-action host clips
const byId = Object.fromEntries(CHAPTERS.map((c) => [c.id, c]));
const ttsDur = (id: string) => probeDuration(`${AUDIO_DIR}/${id}.wav`);

const hostOpenClip = `${FILM_DIR}/ch1_host_v2_turbo8.raw.mkv`;
const hostOutroClip = `${FILM_DIR}/ch5_host_real_turbo8.raw.mkv`;
const dS01 = ttsDur("s01_hook");
const dS02 = probeDuration(hostOpenClip);
const dS03 = ttsDur("s03_roadmap");
const dS04 = ttsDur("s04_dit_fuse");
const dS05 = ttsDur("s05_spark_wipe");
const dS06 = ttsDur("s06_vsr_pipe");
const dS07 = ttsDur("s07_vsr_zoom");
const dS08 = ttsDur("s08_nan_fix");
const dS09 = ttsDur("s09_final_proof");
const dS10 = probeDuration(hostOutroClip);

console.log(
  `[Durations] s01=${dS01.toFixed(2)}s s02=${dS02.toFixed(2)}s s03=${dS03.toFixed(2)}s s04=${dS04.toFixed(2)}s s05=${dS05.toFixed(2)}s ` +
    `s06=${dS06.toFixed(2)}s s07=${dS07.toFixed(2)}s s08=${dS08.toFixed(2)}s s09=${dS09.toFixed(2)}s s10=${dS10.toFixed(2)}s`
);

// 2. Build dynamic B-roll backgrounds (True 16:9 side-by-side, near-fullscreen 720p wipe, real 200% live magnifier!)
const comfyVid = `${REPO}/outputs/showcase/ncnn_vs_comfyui/comfyui_pika6_73f_1080p.mp4`;
const newH3Vid = `${FILM_DIR}/proof_tingkeling_crisp.raw.mkv`;
const dense720Vid = `${BRAIN_SCRATCH}/bench_720p_dense.raw.mkv`;
const spark720Vid = `${BRAIN_SCRATCH}/bench_720p_spark20.raw.mkv`;

function buildSideBySideBg(outPath: string, dur: number, label: string): void {
  console.log(`\n>>> Building ${label} (True 16:9 944x531 side-by-side, zero cropped chalk text, ${dur.toFixed(2)}s)...`);
  // Trim bottom 15% of old ComfyUI clip (100% removes old bottom caption while preserving full 16:9 "天下兴亡"!), keep right panel full 16:9!
  run(
    [
      "ffmpeg", "-y",
      "-stream_loop", "-1", "-i", comfyVid,
      "-stream_loop", "-1", "-i", newH3Vid,
      "-f", "lavfi", "-i", `color=c=0x050914:s=1920x1080:r=30:d=${dur.toFixed(3)}`,
      "-filter_complex",
      `[0:v]fps=30,crop=iw*0.85:ih*0.85:iw*0.075:0,scale=944:531:flags=lanczos,setsar=1,trim=0:${dur.toFixed(3)},setpts=PTS-STARTPTS[left];` +
        `[1:v]fps=30,scale=944:531:flags=lanczos,setsar=1,trim=0:${dur.toFixed(3)},setpts=PTS-STARTPTS[right];` +
        `[2:v][left]overlay=12:235:shortest=1[t1];` +
        `[t1][right]overlay=964:235:shortest=1[vout]`,
      "-map", "[vout]", "-an", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", outPath,
    ],
    label
  );
}

const s01Bg = `${COMP_DIR}/s01_hook_bg.mp4`;
buildSideBySideBg(s01Bg, dS01, "s01_hook_bg");

const s09Bg = `${COMP_DIR}/s09_proof_bg.mp4`;
buildSideBySideBg(s09Bg, dS09, "s09_proof_bg");

// Near-fullscreen 720p Dense vs Spark Top-20% moving wipe (1760x890 @ x=80, y=56; synced to Beat 5B at t=9.2s!)
const s05Bg = `${COMP_DIR}/s05_wipe_bg.mp4`;
{
  console.log(`\n>>> Building S05 near-fullscreen 720p Dense vs Spark moving wipe (${dS05.toFixed(2)}s)...`);
  run(
    [
      "ffmpeg", "-y",
      "-stream_loop", "-1", "-i", dense720Vid,
      "-stream_loop", "-1", "-i", spark720Vid,
      "-f", "lavfi", "-i", `color=c=0x050914:s=1920x1080:r=30:d=${dS05.toFixed(3)}`,
      "-filter_complex",
      `[0:v]fps=30,scale=1760:890:force_original_aspect_ratio=increase:flags=lanczos,crop=1760:890,setsar=1,trim=0:${dS05.toFixed(3)},setpts=PTS-STARTPTS[d];` +
        `[1:v]fps=30,scale=1760:890:force_original_aspect_ratio=increase:flags=lanczos,crop=1760:890,setsar=1,trim=0:${dS05.toFixed(3)},setpts=PTS-STARTPTS[s];` +
        `[s]format=yuva420p,geq=lum='lum(X,Y)':cb='cb(X,Y)':cr='cr(X,Y)':a='if(gte(X,W*(0.5+0.34*sin((T-9.2)*0.85))),255,0)'[smask];` +
        `[d][smask]overlay=0:0:shortest=1[wipe];` +
        `[2:v][wipe]overlay=80:56:shortest=1[vout]`,
      "-map", "[vout]", "-an", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", s05Bg,
    ],
    "s05_wipe_bg"
  );
}

// Real pixel Magnifier Loupe over live 1080P proof_tingkeling_crisp footage ("天下兴亡" complete!)
const s07Bg = `${COMP_DIR}/s07_zoom_bg.mp4`;
{
  console.log(`\n>>> Building S07 real pixel magnifier loupe (${dS07.toFixed(2)}s)...`);
  run(
    [
      "ffmpeg", "-y",
      "-stream_loop", "-1", "-i", newH3Vid,
      "-filter_complex",
      `[0:v]fps=30,scale=1920:1080:flags=lanczos,setsar=1,trim=0:${dS07.toFixed(3)},setpts=PTS-STARTPTS,split=2[full][src];` +
        `[full]eq=brightness=-0.12:saturation=0.92[dim];` +
        `[src]crop=540:414:25:175,scale=860:660:flags=lanczos[zoom];` +
        `[dim][zoom]overlay=960:150:shortest=1[vout]`,
      "-map", "[vout]", "-an", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", s07Bg,
    ],
    "s07_zoom_bg"
  );
}

// 3. Render all 10 scenes via Headless Edge CDP (crisp hard cuts, fade only at very start & very end!)
const forceRender = process.argv.includes("--force");
const clipReady = (p: string, expectedDur: number): boolean =>
  !forceRender && fs.existsSync(p) && fs.statSync(p).size > 200_000 && Math.abs(probeDuration(p) - expectedDur) < 0.15;

const hostPreCrop = "crop=912:512:56:0";
const hostFilmFilter = "noise=alls=4:allf=t+u,eq=saturation=0.96:contrast=1.02";

const renderer = new MotionRenderer();
await renderer.start(9238);
try {
  if (clipReady(`${COMP_DIR}/s01.mp4`, dS01)) console.log("[skip] S01 unchanged");
  else {
    console.log("\n>>> [1/10] Rendering S01 Hook Race...");
    await renderer.renderOverlay("s01_hook", s01Bg, `${COMP_DIR}/s01.mp4`, dS01, 30, "", "", 0.35, 0);
  }

  if (clipReady(`${COMP_DIR}/s02.mp4`, dS02)) console.log("[skip] S02 unchanged");
  else {
    console.log(">>> [2/10] Rendering S02 Matte Real Host Open (full native 16:9, zero captions)...");
    await renderer.renderOverlay("s02_host_open", hostOpenClip, `${COMP_DIR}/s02.mp4`, dS02, 30, hostFilmFilter, "", 0, 0);
  }

  if (clipReady(`${COMP_DIR}/s03.mp4`, dS03)) console.log("[skip] S03 unchanged");
  else {
    console.log(">>> [3/10] Rendering S03 3-Pillar Roadmap...");
    await renderer.renderStandalone("s03_roadmap", `${COMP_DIR}/s03.mp4`, dS03, 30, 0, 0);
  }

  if (clipReady(`${COMP_DIR}/s04.mp4`, dS04)) console.log("[skip] S04 unchanged");
  else {
    console.log(">>> [4/10] Rendering S04 DiT Hero Stat + 5->1 Magnetic Fusion...");
    await renderer.renderStandalone("s04_dit_fuse", `${COMP_DIR}/s04.mp4`, dS04, 30, 0, 0);
  }

  if (clipReady(`${COMP_DIR}/s05.mp4`, dS05)) console.log("[skip] S05 unchanged");
  else {
    console.log(">>> [5/10] Rendering S05 Spark Grid -> Near-Fullscreen 720p Wipe...");
    await renderer.renderOverlay("s05_spark_wipe", s05Bg, `${COMP_DIR}/s05.mp4`, dS05, 30, "", "", 0, 0);
  }

  if (clipReady(`${COMP_DIR}/s06.mp4`, dS06)) console.log("[skip] S06 unchanged");
  else {
    console.log(">>> [6/10] Rendering S06 Async DMA Pipeline -> 3.70x Hero Reveal...");
    await renderer.renderStandalone("s06_vsr_pipe", `${COMP_DIR}/s06.mp4`, dS06, 30, 0, 0);
  }

  if (clipReady(`${COMP_DIR}/s07.mp4`, dS07)) console.log("[skip] S07 unchanged");
  else {
    console.log(">>> [7/10] Rendering S07 Real Magnifier + PSNR=inf Stamp...");
    await renderer.renderOverlay("s07_vsr_zoom", s07Bg, `${COMP_DIR}/s07.mp4`, dS07, 30, "", "", 0, 0);
  }

  if (clipReady(`${COMP_DIR}/s08.mp4`, dS08)) console.log("[skip] S08 unchanged");
  else {
    console.log(">>> [8/10] Rendering S08 SIMT NaN Terminal -> FP16 Overflow -> 4-Vendor Green...");
    await renderer.renderStandalone("s08_nan_fix", `${COMP_DIR}/s08.mp4`, dS08, 30, 0, 0);
  }

  if (clipReady(`${COMP_DIR}/s09.mp4`, dS09)) console.log("[skip] S09 unchanged");
  else {
    console.log(">>> [9/10] Rendering S09 True-16:9 1080P Final Proof...");
    await renderer.renderOverlay("s09_final_proof", s09Bg, `${COMP_DIR}/s09.mp4`, dS09, 30, "", "", 0, 0);
  }

  if (clipReady(`${COMP_DIR}/s10.mp4`, dS10)) console.log("[skip] S10 unchanged");
  else {
    console.log(">>> [10/10] Rendering S10 Matte Real Host Outro + Credits...");
    await renderer.renderOverlay("s10_host_outro", hostOutroClip, `${COMP_DIR}/s10.mp4`, dS10, 30, hostFilmFilter, hostPreCrop, 0, 0.55);
  }

  // Render updated 16:9 Broadcast Cover
  console.log(">>> Rendering updated 16:9 Broadcast Cover...");
  const coverDir = `${COMP_DIR}/cover_tmp`;
  await renderer.renderSequenceToDir("cover_16x9", coverDir, 1 / 30, 30);
  const coverOverlay = path.join(coverDir, "f_0001.png");
  const coverJpg = `${OUT_DIR}/cover_16x9.jpg`;
  const coverWebp = `${OUT_DIR}/cover_16x9.webp`;
  const docCoverWebp = `${DOC_DIR}/cover_16x9.webp`;
  run(
    [
      "ffmpeg", "-y",
      "-i", `${KF_DIR}/kf_host_intro_real.png`,
      "-i", coverOverlay,
      "-filter_complex",
      `[0:v]scale=1920:1080:force_original_aspect_ratio=increase:flags=lanczos,crop=1920:1080,eq=contrast=1.02:saturation=0.98[bg];[bg][1:v]overlay=0:0[v]`,
      "-map", "[v]", "-q:v", "2", coverJpg,
    ],
    "cover_jpg"
  );
  run(["ffmpeg", "-y", "-i", coverJpg, "-c:v", "libwebp", "-quality", "88", coverWebp], "cover_webp");
  fs.copyFileSync(coverWebp, docCoverWebp);
  fs.rmSync(coverDir, { recursive: true, force: true });
} finally {
  renderer.close();
}

// 4. Concatenate all 10 clips + align EQ-matched voice bus + synthesize exact-beat SFX bus
const sceneClips = Array.from({ length: 10 }, (_, i) => `${COMP_DIR}/s${String(i + 1).padStart(2, "0")}.mp4`);
const concatList = `${COMP_DIR}/concat.txt`;
fs.writeFileSync(concatList, sceneClips.map((p) => `file '${p.replace(/\\/g, "/")}'`).join("\n"));

const rawVideo = `${COMP_DIR}/master_video_no_sub.mp4`;
run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concatList, "-c", "copy", rawVideo], "concat_video");
const totalVideoDur = probeDuration(rawVideo);
const realDurs = sceneClips.map((p) => probeDuration(p));

const audioPlan: Array<{ id: string; displayText: string; src: string; dur: number; isNativeHost?: boolean }> = [
  { id: "s01", displayText: toDisplayText(byId.s01_hook.narration), src: `${AUDIO_DIR}/s01_hook.wav`, dur: realDurs[0] },
  { id: "s02", displayText: "上个月我们只快了两成，参考 Tela 等开源方案之后，才发现还能再快一倍。", src: hostOpenClip, dur: realDurs[1], isNativeHost: true },
  { id: "s03", displayText: toDisplayText(byId.s03_roadmap.narration), src: `${AUDIO_DIR}/s03_roadmap.wav`, dur: realDurs[2] },
  { id: "s04", displayText: toDisplayText(byId.s04_dit_fuse.narration), src: `${AUDIO_DIR}/s04_dit_fuse.wav`, dur: realDurs[3] },
  { id: "s05", displayText: toDisplayText(byId.s05_spark_wipe.narration), src: `${AUDIO_DIR}/s05_spark_wipe.wav`, dur: realDurs[4] },
  { id: "s06", displayText: toDisplayText(byId.s06_vsr_pipe.narration), src: `${AUDIO_DIR}/s06_vsr_pipe.wav`, dur: realDurs[5] },
  { id: "s07", displayText: toDisplayText(byId.s07_vsr_zoom.narration), src: `${AUDIO_DIR}/s07_vsr_zoom.wav`, dur: realDurs[6] },
  { id: "s08", displayText: toDisplayText(byId.s08_nan_fix.narration), src: `${AUDIO_DIR}/s08_nan_fix.wav`, dur: realDurs[7] },
  { id: "s09", displayText: toDisplayText(byId.s09_final_proof.narration), src: `${AUDIO_DIR}/s09_final_proof.wav`, dur: realDurs[8] },
  { id: "s10", displayText: "代码和基准都已开源，欢迎各位同行继续挑刺，我们下期见。", src: hostOutroClip, dur: realDurs[9], isNativeHost: true },
];

const alignedWavs: string[] = [];
const sceneStarts: number[] = [];
const subInputs: Array<{ id: string; displayText: string; startSec: number; durSec: number }> = [];
let cursor = 0;

for (const seg of audioPlan) {
  sceneStarts.push(cursor);
  const outWav = `${COMP_DIR}/${seg.id}_voice.wav`;
  // Acoustic cohesion: gentle studio-warmth EQ on TTS so transitions to/from native H3 host sound unified
  const af = seg.isNativeHost
    ? `highpass=f=75,loudnorm=I=-15:TP=-1.5:LRA=8,apad=whole_dur=${seg.dur.toFixed(4)},atrim=0:${seg.dur.toFixed(4)}`
    : `highpass=f=75,equalizer=f=240:width_type=o:width=1.4:g=1.6,equalizer=f=6200:width_type=o:width=1.2:g=-1.5,loudnorm=I=-15:TP=-1.5:LRA=8,apad=whole_dur=${seg.dur.toFixed(4)},atrim=0:${seg.dur.toFixed(4)}`;
  run(["ffmpeg", "-y", "-i", seg.src, "-vn", "-af", af, "-ar", "48000", "-ac", "1", "-c:a", "pcm_s16le", outWav], `voice_${seg.id}`);
  alignedWavs.push(outWav);
  subInputs.push({ id: seg.id, displayText: seg.displayText, startSec: cursor, durSec: seg.dur });
  cursor += seg.dur;
}

const fullVoiceWav = `${COMP_DIR}/voice_full.wav`;
const voiceList = `${COMP_DIR}/voice_concat.txt`;
fs.writeFileSync(voiceList, alignedWavs.map((p) => `file '${p.replace(/\\/g, "/")}'`).join("\n"));
run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", voiceList, "-c", "copy", fullVoiceWav], "concat_voice");

// Exact-beat Bilibili tech SFX cues synced to sceneStarts + micro-beat timestamps!
const sfxCues: Array<{ t: number; type: SfxType; gain?: number }> = [
  { t: sceneStarts[0] + 9.0, type: "ding", gain: 0.34 },     // S01 H3 crosses finish line "五十秒出片"!
  { t: sceneStarts[1], type: "whoosh", gain: 0.28 },         // Hard cut -> Live-action host open
  { t: sceneStarts[2], type: "whoosh", gain: 0.24 },         // Hard cut -> 3-pillar roadmap
  { t: sceneStarts[2] + 2.3, type: "pop", gain: 0.30 },      // Pillar 01
  { t: sceneStarts[2] + 3.9, type: "pop", gain: 0.30 },      // Pillar 02
  { t: sceneStarts[2] + 5.3, type: "pop", gain: 0.30 },      // Pillar 03
  { t: sceneStarts[3], type: "whoosh", gain: 0.26 },         // S04 DiT hero stat
  { t: sceneStarts[3] + 2.6, type: "whoosh", gain: 0.22 },   // S04 Beat B: 5 scattered blocks
  { t: sceneStarts[3] + 6.0, type: "click", gain: 0.38 },    // S04 Magnetic 5->1 fusion snap!
  { t: sceneStarts[4], type: "whoosh", gain: 0.25 },         // S05 Spark grid
  { t: sceneStarts[4] + 9.2, type: "whoosh", gain: 0.32 },   // S05 Beat B: Near-fullscreen 720p wipe reveal!
  { t: sceneStarts[5], type: "whoosh", gain: 0.25 },         // S06 VSR async timeline
  { t: sceneStarts[5] + 8.0, type: "ding", gain: 0.34 },     // S06 Beat B: BOOM 3.70x hero reveal!
  { t: sceneStarts[6], type: "whoosh", gain: 0.25 },         // S07 200% live magnifier loupe
  { t: sceneStarts[6] + 5.4, type: "thud", gain: 0.36 },     // S07 PSNR = inf stamp slam!
  { t: sceneStarts[7], type: "whoosh", gain: 0.26 },         // S08 NaN terminal
  { t: sceneStarts[7] + 5.2, type: "beep", gain: 0.26 },     // S08 ERROR: non-finite alert!
  { t: sceneStarts[7] + 12.0, type: "chime", gain: 0.30 },   // S08 FP32-FMA green fix!
  { t: sceneStarts[7] + 16.5, type: "chime", gain: 0.28 },   // S08 4-vendor green pass!
  { t: sceneStarts[8], type: "whoosh", gain: 0.26 },         // S09 Final 1080P proof
  { t: sceneStarts[9], type: "whoosh", gain: 0.22 },         // S10 Real host closing smile
];
const sfxWav = `${COMP_DIR}/sfx_tech.wav`;
console.log(`\n>>> Synthesizing ${sfxCues.length} beat-synced Bilibili tech SFX cues...`);
synthSfxTrack(sfxWav, totalVideoDur, sfxCues);

const bgmWav = `${COMP_DIR}/bgm_ambient.wav`;
console.log(`>>> Synthesizing calm procedural ambient BGM (${totalVideoDur.toFixed(1)}s)...`);
synthAmbientBgm(bgmWav, totalVideoDur);

const assPath = `${OUT_DIR}/subtitles.ass`;
buildAssSubtitles(subInputs, assPath);

// 5. Final 3-bus master encode: Voice + Beat-Synced SFX + Sidechain-Ducked BGM + ASS Subtitles
const finalMp4 = `${OUT_DIR}/h3_2x_comfyui_showcase_1080p.mp4`;
const assEsc = assPath.replace(/\\/g, "/").replace(/:/g, "\\:");
console.log(`\n>>> Mastering final 1080P Bilibili-cut MP4 -> ${finalMp4}...`);
run(
  [
    "ffmpeg", "-y",
    "-i", rawVideo,
    "-i", fullVoiceWav,
    "-i", bgmWav,
    "-i", sfxWav,
    "-filter_complex",
    `[0:v]ass='${assEsc}'[vsub];` +
      `[1:a]pan=stereo|c0=c0|c1=c0,asplit=2[v_main][v_sc];` +
      `[2:a]volume=-15.5dB[bgm_low];` +
      `[bgm_low][v_sc]sidechaincompress=threshold=0.03:ratio=5:attack=15:release=300:makeup=1[bgm_duck];` +
      `[3:a]volume=-6dB[sfx_bus];` +
      `[v_main][bgm_duck][sfx_bus]amix=inputs=3:duration=first:dropout_transition=2:normalize=0,loudnorm=I=-15:TP=-1.5:LRA=8[aout]`,
    "-map", "[vsub]",
    "-map", "[aout]",
    "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p",
    "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
    "-movflags", "+faststart",
    finalMp4,
  ],
  "final_master"
);

// 6. Extract 10 QA frames across every single visual beat!
const qaDir = `${COMP_DIR}/qa`;
fs.mkdirSync(qaDir, { recursive: true });
const qaPoints = [
  { name: "qa_01_hook_finish.png", t: sceneStarts[0] + 9.8 },
  { name: "qa_02_host_open.png", t: sceneStarts[1] + 3.5 },
  { name: "qa_03_roadmap.png", t: sceneStarts[2] + 6.2 },
  { name: "qa_04_dit_fuse.png", t: sceneStarts[3] + 7.2 },
  { name: "qa_05a_spark_grid.png", t: sceneStarts[4] + 6.0 },
  { name: "qa_05b_spark_wipe.png", t: sceneStarts[4] + 13.0 },
  { name: "qa_06_vsr_hero.png", t: sceneStarts[5] + 10.0 },
  { name: "qa_07_magnifier_stamp.png", t: sceneStarts[6] + 7.0 },
  { name: "qa_08_nan_overflow.png", t: sceneStarts[7] + 10.0 },
  { name: "qa_09_final_proof.png", t: sceneStarts[8] + 5.0 },
  { name: "qa_10_host_outro.png", t: sceneStarts[9] + 6.2 },
];
for (const q of qaPoints) {
  run(["ffmpeg", "-y", "-ss", q.t.toFixed(2), "-i", finalMp4, "-frames:v", "1", path.join(qaDir, q.name)], q.name);
}

console.log(`\n✅ Master video ready: ${finalMp4} (${probeDuration(finalMp4).toFixed(2)}s)`);
console.log(`✅ Cover ready: ${OUT_DIR}/cover_16x9.webp`);
console.log(`✅ QA frames saved in: ${qaDir}`);
