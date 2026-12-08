#!/usr/bin/env bun
/**
 * Stage 5: Code-Video 1080P Composition
 * - Full-screen `host_clip` shots preserve native 48kHz H3-Video lip-synced audio (no looping, no muting!)
 * - `screen_pip` & `showcase_pip` shots use 1.7B-Base cloned narration (same host voice master) + BiRefNet alpha PiP
 * - All voice segments are matched in EQ & loudness (-16 LUFS) for seamless transition between H3 native & TTS
 * - Generates exact dual-layer ASS subtitles from real mixed timeline, 3-Bus sidechain-ducked audio & 1080P H.264 output
 */

import { spawnSync } from "bun";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "fs";
import { join, resolve } from "path";

const WORK_DIR = resolve("outputs/showcase/vlog_3min");
const SEG_DIR = join(WORK_DIR, "segments");
const SFX_DIR = join(WORK_DIR, "sfx");
const CLIPS_DIR = join(WORK_DIR, "h3_clips");
const LINES_DIR = join(WORK_DIR, "audio/lines");
const SCREEN_DIR = join(WORK_DIR, "screens");
const PIP_DIR = join(WORK_DIR, "pip_alpha");
const KF_DIR = join(WORK_DIR, "keyframes");
mkdirSync(SEG_DIR, { recursive: true });
mkdirSync(SFX_DIR, { recursive: true });

interface ShotSpec {
  id: string;
  act: string;
  audio_source: "h3_native" | "tts_clone";
  visual_type: "host_clip" | "screen_pip" | "showcase_pip";
  clip_id?: string;
  trim_start?: number;
  trim_end?: number;
  screen_asset?: string;
  screen_asset_2?: string;
  showcase_video?: string;
  showcase_start?: number;
  pip_clip?: string;
  snap_after?: boolean;
  text: string;
}

const sb = JSON.parse(readFileSync("docs/showcase/vlog_3min/storyboard.json", "utf8")) as {
  fps: number;
  output_width: number;
  output_height: number;
  shots: ShotSpec[];
};

const W = sb.output_width; // 1920
const H = sb.output_height; // 1080
const FPS = sb.fps; // 24

function runFfmpeg(args: string[], label: string) {
  const res = spawnSync(["ffmpeg", "-y", ...args]);
  if (res.exitCode !== 0) {
    throw new Error(`FFmpeg failed (${label}):\n${res.stderr.toString().slice(-1200)}`);
  }
}

function probeDurationMs(filePath: string): number {
  const res = spawnSync([
    "ffprobe",
    "-v",
    "error",
    "-show_entries",
    "format=duration",
    "-of",
    "default=noprint_wrappers=1:nokey=1",
    filePath,
  ]);
  const sec = Number(res.stdout.toString().trim());
  if (!Number.isFinite(sec) || sec <= 0) throw new Error(`Cannot probe duration for ${filePath}`);
  return Math.round(sec * 1000);
}

function fmtAssTime(ms: number): string {
  const totalCs = Math.max(0, Math.round(ms / 10));
  const cs = totalCs % 100;
  const totalSec = Math.floor(totalCs / 100);
  const s = totalSec % 60;
  const totalMin = Math.floor(totalSec / 60);
  const m = totalMin % 60;
  const h = Math.floor(totalMin / 60);
  return `${h}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}.${String(cs).padStart(2, "0")}`;
}

function splitCaptionChunks(text: string, maxChars = 22): string[] {
  const rawParts = text
    .split(/(?<=[。！？；，、：!?,;—~])/)
    .map((s) => s.trim())
    .filter(Boolean);
  const chunks: string[] = [];
  let cur = "";
  const pushHardSplit = (s: string) => {
    // Tokenize keeping ASCII words/numbers intact so English terms never split mid-word
    const tokens = s.match(/[A-Za-z0-9._/+-]+|\s+|./g) ?? [s];
    let line = "";
    for (const tok of tokens) {
      if (line && (line + tok).length > maxChars) {
        chunks.push(line.trim());
        line = tok.trimStart();
      } else {
        line += tok;
      }
    }
    if (line.trim()) chunks.push(line.trim());
  };
  for (const part of rawParts) {
    if ((cur + part).length <= maxChars) cur += part;
    else {
      if (cur) chunks.push(cur);
      if (part.length <= maxChars) cur = part;
      else {
        pushHardSplit(part);
        cur = "";
      }
    }
  }
  if (cur) chunks.push(cur);
  return chunks.length > 0 ? chunks : [text];
}

function buildPiecewiseExpr(
  keyframes: Array<{ t: number; v: number }>,
  timeVar: string
): string {
  // Smoothstep (3p^2 - 2p^3) piecewise interpolation in FFmpeg expression syntax
  if (keyframes.length === 1) return keyframes[0].v.toFixed(4);
  let expr = keyframes[keyframes.length - 1].v.toFixed(4);
  for (let i = keyframes.length - 2; i >= 0; i--) {
    const a = keyframes[i];
    const b = keyframes[i + 1];
    const dt = Math.max(0.001, b.t - a.t);
    const dv = b.v - a.v;
    const p = `clip((${timeVar}-${a.t.toFixed(3)})/${dt.toFixed(3)},0,1)`;
    const eased = Math.abs(dv) < 1e-4
      ? a.v.toFixed(4)
      : `(${a.v.toFixed(4)}+(${dv.toFixed(4)})*(3*pow(${p},2)-2*pow(${p},3)))`;
    expr = `if(lt(${timeVar},${b.t.toFixed(3)}),${eased},${expr})`;
  }
  return expr;
}

function ensureCursorAssets(): { cursorPng: string; ringPng: string } {
  const cursorPng = join(SFX_DIR, "cursor_arrow.png");
  const ringPng = join(SFX_DIR, "click_ring.png");
  // Crisp anti-aliased macOS-style pointer arrow (64x64 RGBA) via pure TS + FFmpeg
  const cw = 64;
  const ch = 64;
  const cBuf = Buffer.alloc(cw * ch * 4);
  const poly: Array<[number, number]> = [
    [6, 4], [6, 48], [17, 38], [24, 54], [31, 51], [24, 35], [38, 35],
  ];
  const pointInPoly = (px: number, py: number) => {
    let inside = false;
    for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      const [xi, yi] = poly[i];
      const [xj, yj] = poly[j];
      const intersect = yi > py !== yj > py && px < ((xj - xi) * (py - yi)) / (yj - yi + 1e-9) + xi;
      if (intersect) inside = !inside;
    }
    return inside;
  };
  const distToSeg = (px: number, py: number, x1: number, y1: number, x2: number, y2: number) => {
    const dx = x2 - x1;
    const dy = y2 - y1;
    const t = Math.max(0, Math.min(1, ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy + 1e-9)));
    return Math.hypot(px - (x1 + t * dx), py - (y1 + t * dy));
  };
  const distToEdges = (px: number, py: number) => {
    let minD = 1e9;
    for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      minD = Math.min(minD, distToSeg(px, py, poly[j][0], poly[j][1], poly[i][0], poly[i][1]));
    }
    return minD;
  };
  for (let y = 0; y < ch; y++) {
    for (let x = 0; x < cw; x++) {
      const idx = (y * cw + x) * 4;
      const inside = pointInPoly(x + 0.5, y + 0.5);
      const edgeD = distToEdges(x + 0.5, y + 0.5);
      const shInside = pointInPoly(x - 1.5, y - 2.5);
      const shD = distToEdges(x - 1.5, y - 2.5);
      if (inside) {
        if (edgeD < 2.2) {
          cBuf[idx] = 255; cBuf[idx + 1] = 255; cBuf[idx + 2] = 255; cBuf[idx + 3] = 255;
        } else {
          cBuf[idx] = 15; cBuf[idx + 1] = 23; cBuf[idx + 2] = 42; cBuf[idx + 3] = 255;
        }
      } else if (edgeD < 2.6) {
        const a = Math.max(0, Math.min(255, Math.round((1 - (edgeD - 1.6) / 1.0) * 255)));
        cBuf[idx] = 255; cBuf[idx + 1] = 255; cBuf[idx + 2] = 255; cBuf[idx + 3] = a;
      } else if (shInside || shD < 5.0) {
        const a = shInside ? 95 : Math.max(0, Math.round((1 - shD / 5.0) * 85));
        cBuf[idx] = 15; cBuf[idx + 1] = 23; cBuf[idx + 2] = 42; cBuf[idx + 3] = a;
      }
    }
  }
  const cRaw = join(SFX_DIR, "_cursor_raw.rgba");
  writeFileSync(cRaw, cBuf);
  runFfmpeg(["-f", "rawvideo", "-pix_fmt", "rgba", "-s", `${cw}x${ch}`, "-i", cRaw, cursorPng], "build cursor png");

  // Glowing cyan focus click ring (96x96 RGBA)
  const rw = 96;
  const rh = 96;
  const rBuf = Buffer.alloc(rw * rh * 4);
  for (let y = 0; y < rh; y++) {
    for (let x = 0; x < rw; x++) {
      const d = Math.hypot(x + 0.5 - rw / 2, y + 0.5 - rh / 2);
      const ring = Math.exp(-Math.pow((d - 28) / 4.2, 2));
      const fill = d < 28 ? 0.16 * (1 - d / 28) : 0;
      const a = Math.max(0, Math.min(255, Math.round((ring * 0.92 + fill) * 255)));
      const idx = (y * rw + x) * 4;
      rBuf[idx] = 2; rBuf[idx + 1] = 132; rBuf[idx + 2] = 199; rBuf[idx + 3] = a;
    }
  }
  const rRaw = join(SFX_DIR, "_ring_raw.rgba");
  writeFileSync(rRaw, rBuf);
  runFfmpeg(["-f", "rawvideo", "-pix_fmt", "rgba", "-s", `${rw}x${rh}`, "-i", rRaw, ringPng], "build click ring png");
  return { cursorPng, ringPng };
}

interface FocusStop {
  cx: number; // normalized 0..1 on 1920x1080 screen
  cy: number;
  zoom: number;
  at: number; // normalized 0..1 timestamp when narration hits this focus
}

const SCREEN_FOCUS_MAP: Record<string, [FocusStop, FocusStop]> = {
  ui_repo_ncnn_nihui: [
    // "先致敬腾讯 ncnn 框架" (~38%) -> "以及倪辉大佬开源的纯 C++ 推理底座" (~68%)
    { cx: 0.24, cy: 0.45, zoom: 1.36, at: 0.34 },
    { cx: 0.60, cy: 0.46, zoom: 1.36, at: 0.66 },
  ],
  ui_repo_studio: [
    // "这就是我们的开源工作台" (~24%) -> "整合四大引擎与桌面端" (~60%)
    { cx: 0.36, cy: 0.34, zoom: 1.35, at: 0.24 },
    { cx: 0.68, cy: 0.44, zoom: 1.32, at: 0.58 },
  ],
  card_quant_size: [
    // "原版 206G 压到 24.29G 瘦身 87%" (~26%) -> "核心 DiT 9.99G / 16G 显卡常驻" (~62%)
    { cx: 0.42, cy: 0.34, zoom: 1.36, at: 0.24 },
    { cx: 0.56, cy: 0.34, zoom: 1.40, at: 0.58 },
  ],
  card_quant_speed: [
    // "八步生图砍到 9.88 秒提速超过两倍" (~36%) -> "视频提速近 1.5 倍显存再省 2.34G" (~68%)
    { cx: 0.47, cy: 0.42, zoom: 1.40, at: 0.32 },
    { cx: 0.50, cy: 0.72, zoom: 1.40, at: 0.66 },
  ],
  ui_studio_create: [
    // "本地实机界面，多图一致性编辑 + Q8_SQ 默认"
    { cx: 0.42, cy: 0.36, zoom: 1.28, at: 0.26 },
    { cx: 0.36, cy: 0.89, zoom: 1.38, at: 0.62 },
  ],
  ui_studio_3dbox: [
    // "三维舞台深度控图 + 原生透明抠图"
    { cx: 0.22, cy: 0.42, zoom: 1.30, at: 0.24 },
    { cx: 0.56, cy: 0.56, zoom: 1.32, at: 0.60 },
  ],
  card_pipeline_arch: [
    // "双锚点出图、原生音画同步" (~34%) -> "无绿幕抠图与代码自动剪辑" (~66%)
    { cx: 0.38, cy: 0.39, zoom: 1.34, at: 0.30 },
    { cx: 0.46, cy: 0.63, zoom: 1.34, at: 0.64 },
  ],
  card_open_source_tree: [
    // "全部文案分镜脚本开源在演示目录" (~28%) -> "欢迎克隆复现" (~64%)
    { cx: 0.38, cy: 0.48, zoom: 1.36, at: 0.26 },
    { cx: 0.38, cy: 0.71, zoom: 1.38, at: 0.62 },
  ],
};

function renderCodeMotionScreenClip(
  screenPng: string,
  assetKey: string,
  durSecNum: number,
  outMp4: string,
  cursorPng: string,
  ringPng: string
): void {
  const stops = SCREEN_FOCUS_MAP[assetKey] ?? [
    { cx: 0.42, cy: 0.42, zoom: 1.30, at: 0.26 },
    { cx: 0.52, cy: 0.58, zoom: 1.30, at: 0.62 },
  ];
  const [f1, f2] = stops;
  const d = Math.max(2.0, durSecNum);
  const t2 = d * f1.at;
  const t1 = Math.max(0.25, t2 - Math.min(0.85, d * 0.11));
  const t4 = d * f2.at;
  const t3 = Math.max(t2 + 0.35, t4 - Math.min(0.85, d * 0.11));
  const t5 = Math.max(t4 + 0.45, d * 0.85);
  const t6 = d * 0.95;

  const zKfs = [
    { t: 0, v: 1.0 },
    { t: t1, v: 1.0 },
    { t: t2, v: f1.zoom },
    { t: t3, v: f1.zoom },
    { t: t4, v: f2.zoom },
    { t: t5, v: f2.zoom },
    { t: t6, v: 1.0 },
    { t: d, v: 1.0 },
  ];
  const cxKfs = [
    { t: 0, v: 0.5 },
    { t: t1, v: 0.5 },
    { t: t2, v: f1.cx },
    { t: t3, v: f1.cx },
    { t: t4, v: f2.cx },
    { t: t5, v: f2.cx },
    { t: t6, v: 0.5 },
    { t: d, v: 0.5 },
  ];
  const cyKfs = [
    { t: 0, v: 0.5 },
    { t: t1, v: 0.5 },
    { t: t2, v: f1.cy },
    { t: t3, v: f1.cy },
    { t: t4, v: f2.cy },
    { t: t5, v: f2.cy },
    { t: t6, v: 0.5 },
    { t: d, v: 0.5 },
  ];

  // Cursor glides slightly ahead of camera focus and clicks on Focus 1 (t2) & Focus 2 (t4)
  const curXKfs = [
    { t: 0, v: 0.18 * W },
    { t: t1, v: 0.28 * W },
    { t: t2, v: f1.cx * W },
    { t: t3, v: (f1.cx + 0.03) * W },
    { t: t4, v: f2.cx * W },
    { t: t5, v: (f2.cx + 0.03) * W },
    { t: t6, v: 0.52 * W },
    { t: d, v: 0.52 * W },
  ];
  const curYKfs = [
    { t: 0, v: 0.25 * H },
    { t: t1, v: 0.30 * H },
    { t: t2, v: f1.cy * H },
    { t: t3, v: (f1.cy + 0.015) * H },
    { t: t4, v: f2.cy * H },
    { t: t5, v: (f2.cy + 0.015) * H },
    { t: t6, v: 0.48 * H },
    { t: d, v: 0.48 * H },
  ];

  const curXExpr = buildPiecewiseExpr(curXKfs, "t");
  const curYExpr = buildPiecewiseExpr(curYKfs, "t");
  const ring1Enable = `between(t,${t2.toFixed(3)},${(t2 + 0.55).toFixed(3)})`;
  const ring2Enable = `between(t,${t4.toFixed(3)},${(t4 + 0.55).toFixed(3)})`;

  // Zoompan uses `it` (input timestamp in seconds) when processing a video stream
  const zExpr = buildPiecewiseExpr(zKfs, "it");
  const cxExpr = buildPiecewiseExpr(cxKfs, "it");
  const cyExpr = buildPiecewiseExpr(cyKfs, "it");
  const zpX = `clip((${cxExpr})*iw - (iw/zoom)/2, 0, iw - iw/zoom)`;
  const zpY = `clip((${cyExpr})*ih - (ih/zoom)/2, 0, ih - ih/zoom)`;

  runFfmpeg(
    [
      "-loop",
      "1",
      "-framerate",
      String(FPS),
      "-t",
      d.toFixed(3),
      "-i",
      screenPng,
      "-loop",
      "1",
      "-framerate",
      String(FPS),
      "-t",
      d.toFixed(3),
      "-i",
      cursorPng,
      "-loop",
      "1",
      "-framerate",
      String(FPS),
      "-t",
      d.toFixed(3),
      "-i",
      ringPng,
      "-filter_complex",
      // 1) Composite click rings & virtual cursor directly in 1920x1080 screen space
      `[0:v]scale=${W}:${H}:flags=lanczos,format=rgba[base];` +
        `[2:v]format=rgba[r1];[2:v]format=rgba[r2];` +
        `[base][r1]overlay=x=${(f1.cx * W - 48).toFixed(1)}:y=${(f1.cy * H - 48).toFixed(1)}:enable='${ring1Enable}':shortest=1[s1];` +
        `[s1][r2]overlay=x=${(f2.cx * W - 48).toFixed(1)}:y=${(f2.cy * H - 48).toFixed(1)}:enable='${ring2Enable}':shortest=1[s2];` +
        `[s2][1:v]overlay=x='${curXExpr}-6':y='${curYExpr}-4':shortest=1[cur];` +
        // 2) Smooth eased keyframe camera zoom & focus tracking + subtle cinema bottom scrim for crisp editorial subtitles
        `[cur]scale=${W * 2}:${H * 2}:flags=lanczos,zoompan=z='${zExpr}':x='${zpX}':y='${zpY}':d=1:s=${W}x${H}:fps=${FPS},drawbox=x=0:y=ih-150:w=iw:h=150:color=0x0f172a@0.12:t=fill,drawbox=x=0:y=ih-96:w=iw:h=96:color=0x0f172a@0.22:t=fill,format=yuv420p[out]`,
      "-map",
      "[out]",
      "-t",
      d.toFixed(3),
      "-an",
      "-c:v",
      "libx264",
      "-crf",
      "14",
      "-preset",
      "veryfast",
      "-pix_fmt",
      "yuv420p",
      outMp4,
    ],
    `code-motion ${assetKey}`
  );
}

const { cursorPng: CURSOR_PNG, ringPng: RING_PNG } = ensureCursorAssets();

// 1. Procedural SFX (crisp finger snap reinforcement + subtle UI whoosh)
const snapSfx = join(SFX_DIR, "snap.wav");
if (!existsSync(snapSfx)) {
  runFfmpeg(
    [
      "-f",
      "lavfi",
      "-i",
      "anoisesrc=d=0.14:c=white:r=48000,highpass=f=1500,lowpass=f=7000,afade=t=in:st=0:d=0.004,afade=t=out:st=0.012:d=0.11,volume=1.3",
      "-ar",
      "48000",
      "-ac",
      "2",
      "-c:a",
      "pcm_s16le",
      snapSfx,
    ],
    "synth snap sfx"
  );
}
const whooshSfx = join(SFX_DIR, "whoosh.wav");
if (!existsSync(whooshSfx)) {
  runFfmpeg(
    [
      "-f",
      "lavfi",
      "-i",
      "anoisesrc=d=0.35:c=pink:r=48000,bandpass=f=700:width_type=h:w=500,afade=t=in:st=0:d=0.12,afade=t=out:st=0.15:d=0.20,volume=0.45",
      "-ar",
      "48000",
      "-ac",
      "2",
      "-c:a",
      "pcm_s16le",
      whooshSfx,
    ],
    "synth whoosh sfx"
  );
}

// 2. Render each shot video segment + prepare loudness-matched 48kHz voice track
interface RealTimelineEntry {
  id: string;
  act: string;
  visual_type: string;
  snap_after: boolean;
  text: string;
  voice_wav: string;
  start_ms: number;
  end_ms: number;
  duration_ms: number;
}

const segFiles: string[] = [];
const timeline: RealTimelineEntry[] = [];
let cursorMs = 0;

for (const shot of sb.shots) {
  const segOut = join(SEG_DIR, `${shot.id}.mp4`);
  const voiceOut = join(SEG_DIR, `${shot.id}_voice.wav`);

  if (shot.visual_type === "host_clip") {
    // Full-screen H3-Video: preserve native 48kHz lip-synced audio & trim dead air around snaps for zero-latency cuts!
    const srcClip = join(CLIPS_DIR, `${shot.clip_id}.webm`);
    if (!existsSync(srcClip)) throw new Error(`Missing H3 clip: ${srcClip}`);
    const fullMs = probeDurationMs(srcClip);
    const trimStart = Math.max(0, shot.trim_start ?? 0);
    const trimEnd = Math.min(fullMs / 1000, shot.trim_end ?? fullMs / 1000);
    const trimDur = Math.max(1.0, trimEnd - trimStart);
    const durMs = Math.round(trimDur * 1000);
    const durSec = trimDur.toFixed(3);
    const flashFilter = shot.snap_after
      ? `,geq=r='if(gte(T,${Math.max(0, trimDur - 0.08).toFixed(3)}),min(255,r(X,Y)+165),r(X,Y))':g='if(gte(T,${Math.max(0, trimDur - 0.08).toFixed(3)}),min(255,g(X,Y)+205),g(X,Y))':b='if(gte(T,${Math.max(0, trimDur - 0.08).toFixed(3)}),min(255,b(X,Y)+225),b(X,Y))'`
      : "";

    console.log(`[Compose] ${shot.id} (H3 native lip-sync, ${trimStart.toFixed(2)}s..${trimEnd.toFixed(2)}s -> ${durSec}s)...`);
    // Extract & EQ/loudness-match trimmed H3 native audio to match 1.7B-Base TTS
    runFfmpeg(
      [
        "-ss",
        trimStart.toFixed(3),
        "-t",
        durSec,
        "-i",
        srcClip,
        "-vn",
        "-af",
        "aresample=48000,highpass=f=85,lowpass=f=11000,loudnorm=I=-16:TP=-1.5:LRA=7",
        "-ar",
        "48000",
        "-ac",
        "2",
        "-c:a",
        "pcm_s16le",
        voiceOut,
      ],
      `${shot.id} extract native audio`
    );
    // Upscale 720P H3 clip to crisp 1080P @ 24fps with subtle sharpening & cinematic color grading
    runFfmpeg(
      [
        "-ss",
        trimStart.toFixed(3),
        "-t",
        durSec,
        "-i",
        srcClip,
        "-vf",
        `scale=${W}:${H}:flags=lanczos:force_original_aspect_ratio=increase,crop=${W}:${H},unsharp=5:5:0.45:3:3:0.15,eq=contrast=1.04:saturation=1.06:gamma=1.02,fps=${FPS},vignette=PI/6${flashFilter}`,
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "14",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        segOut,
      ],
      shot.id
    );
    segFiles.push(segOut);
    timeline.push({
      id: shot.id,
      act: shot.act,
      visual_type: shot.visual_type,
      snap_after: Boolean(shot.snap_after),
      text: shot.text,
      voice_wav: voiceOut,
      start_ms: cursorMs,
      end_ms: cursorMs + durMs,
      duration_ms: durMs,
    });
    cursorMs += durMs;
  } else {
    // Screen / Showcase + BiRefNet transparent PiP driven by 1.7B-Base cloned narration
    const ttsWav = join(LINES_DIR, `${shot.id}.wav`);
    if (!existsSync(ttsWav)) throw new Error(`Missing TTS wav: ${ttsWav}`);
    const voiceMs = probeDurationMs(ttsWav);
    const padMs = 280;
    const durMs = voiceMs + padMs;
    const durSec = (durMs / 1000).toFixed(3);

    // Pad stereo voice clip to exact segment duration
    runFfmpeg(
      ["-i", ttsWav, "-af", `apad=pad_dur=${(padMs / 1000).toFixed(3)}`, "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", voiceOut],
      `${shot.id} prep tts voice`
    );

    const pipMov = join(PIP_DIR, `${shot.pip_clip || "clip_suit_intro"}_alpha.mov`);
    console.log(`[Compose] ${shot.id} (${shot.visual_type}, ${durSec}s)...`);

    if (shot.visual_type === "screen_pip") {
      const screenPng = join(SCREEN_DIR, `${shot.screen_asset}.png`);
      if (!existsSync(screenPng)) throw new Error(`Missing screen PNG: ${screenPng}`);
      const screenPng2 = shot.screen_asset_2 ? join(SCREEN_DIR, `${shot.screen_asset_2}.png`) : "";
      const durNum = Number(durSec);
      const bgMotion1 = join(SEG_DIR, `${shot.id}_bg1.mp4`);
      if (screenPng2 && existsSync(screenPng2)) {
        const switchSec = durNum * 0.44;
        const bgMotion2 = join(SEG_DIR, `${shot.id}_bg2.mp4`);
        renderCodeMotionScreenClip(screenPng, shot.screen_asset!, switchSec + 0.5, bgMotion1, CURSOR_PNG, RING_PNG);
        renderCodeMotionScreenClip(screenPng2, shot.screen_asset_2!, durNum - switchSec + 0.5, bgMotion2, CURSOR_PNG, RING_PNG);
        runFfmpeg(
          [
            "-i",
            bgMotion1,
            "-i",
            bgMotion2,
            "-stream_loop",
            "-1",
            "-i",
            pipMov,
            "-t",
            durSec,
            "-filter_complex",
            `[0:v][1:v]xfade=transition=fade:duration=0.45:offset=${switchSec.toFixed(3)}[bg];` +
              `[2:v]fps=${FPS},scale=580:-1:flags=lanczos,format=rgba[pip];` +
              `[bg][pip]overlay=x=W-w-20:y=H-h+4:shortest=1:format=auto,format=yuv420p[out]`,
            "-map",
            "[out]",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "14",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            segOut,
          ],
          shot.id
        );
      } else {
        renderCodeMotionScreenClip(screenPng, shot.screen_asset!, durNum, bgMotion1, CURSOR_PNG, RING_PNG);
        runFfmpeg(
          [
            "-i",
            bgMotion1,
            "-stream_loop",
            "-1",
            "-i",
            pipMov,
            "-t",
            durSec,
            "-filter_complex",
            `[1:v]fps=${FPS},scale=580:-1:flags=lanczos,format=rgba[pip];` +
              `[0:v][pip]overlay=x=W-w-20:y=H-h+4:shortest=1:format=auto,format=yuv420p[out]`,
            "-map",
            "[out]",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "14",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            segOut,
          ],
          shot.id
        );
      }
    } else {
      const showVid = resolve(shot.showcase_video!);
      const startSec = String(shot.showcase_start ?? 0);
      runFfmpeg(
        [
          "-ss",
          startSec,
          "-stream_loop",
          "-1",
          "-i",
          showVid,
          "-stream_loop",
          "-1",
          "-i",
          pipMov,
          "-t",
          durSec,
          "-filter_complex",
          `color=c=0x070b14:s=${W}x${H}:r=${FPS}:d=${durSec}[canvas];` +
            `[0:v]fps=${FPS},scale=1728:972:flags=lanczos:force_original_aspect_ratio=decrease,pad=1736:980:4:4:color=0x38bdf8@0.65[framed];` +
            `[canvas][framed]overlay=(W-w)/2:(H-h)/2-12[bg];` +
            `[1:v]fps=${FPS},scale=540:-1:flags=lanczos,format=rgba[pip];` +
            `[bg][pip]overlay=x=W-w-20:y=H-h+4:shortest=1:format=auto,format=yuv420p[out]`,
          "-map",
          "[out]",
          "-an",
          "-c:v",
          "libx264",
          "-crf",
          "14",
          "-preset",
          "veryfast",
          "-pix_fmt",
          "yuv420p",
          segOut,
        ],
        shot.id
      );
    }
    segFiles.push(segOut);
    timeline.push({
      id: shot.id,
      act: shot.act,
      visual_type: shot.visual_type,
      snap_after: Boolean(shot.snap_after),
      text: shot.text,
      voice_wav: voiceOut,
      start_ms: cursorMs,
      end_ms: cursorMs + durMs,
      duration_ms: durMs,
    });
    cursorMs += durMs;
  }
}

const totalSec = (cursorMs / 1000).toFixed(3);
writeFileSync(join(WORK_DIR, "timeline_final.json"), JSON.stringify({ total_ms: cursorMs, shots: timeline }, null, 2), "utf8");

// 3. Generate frame-accurate dual-layer ASS subtitles from real mixed timeline
const assLines: string[] = [
  "[Script Info]",
  "ScriptType: v4.00+",
  `PlayResX: ${W}`,
  `PlayResY: ${H}`,
  "ScaledBorderAndShadow: yes",
  "",
  "[V4+ Styles]",
  "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
  "Style: Caption,Microsoft YaHei,44,&H00FFFFFF,&H0000FFFF,&H220F172A,&H900F172A,-1,0,0,0,100,100,2.2,0,1,2.4,2.2,2,90,90,34,1",
  "",
  "[Events]",
  "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
];

for (const item of timeline) {
  const chunks = splitCaptionChunks(item.text, 19);
  const totalChars = chunks.reduce((a, b) => a + b.length, 0) || 1;
  let cur = item.start_ms;
  for (let i = 0; i < chunks.length; i++) {
    const ch = chunks[i];
    const segMs = i === chunks.length - 1 ? item.end_ms - cur : Math.round((item.duration_ms * ch.length) / totalChars);
    const next = Math.min(item.end_ms, cur + Math.max(300, segMs));
    assLines.push(`Dialogue: 2,${fmtAssTime(cur)},${fmtAssTime(next)},Caption,,0,0,0,,{\\fad(80,80)}${ch.replace(/\n/g, "\\N")}`);
    cur = next;
  }
}
const assPath = join(WORK_DIR, "subtitles_final.ass");
writeFileSync(assPath, "\uFEFF" + assLines.join("\n") + "\n", "utf8");

// 4. Concat video segments & concat voice segments
const listTxt = join(WORK_DIR, "concat_video.txt");
writeFileSync(listTxt, segFiles.map((p) => `file '${p.replace(/\\/g, "/").replace(/'/g, "'\\''")}'`).join("\n"), "utf8");
const videoMerged = join(WORK_DIR, "video_merged.mp4");
runFfmpeg(["-f", "concat", "-safe", "0", "-i", listTxt, "-c", "copy", videoMerged], "concat video");

const voiceListTxt = join(WORK_DIR, "concat_voice.txt");
writeFileSync(voiceListTxt, timeline.map((t) => `file '${t.voice_wav.replace(/\\/g, "/").replace(/'/g, "'\\''")}'`).join("\n"), "utf8");
const voiceBusWav = join(WORK_DIR, "voice_bus.wav");
runFfmpeg(["-f", "concat", "-safe", "0", "-i", voiceListTxt, "-c:a", "pcm_s16le", voiceBusWav], "concat voice bus");

// 5. Procedural ambient tech BGM + 3-Bus Sidechain-Ducked Mix
const bgmWav = join(SFX_DIR, "tech_bgm.wav");
runFfmpeg(
  [
    "-f",
    "lavfi",
    "-i",
    `aevalsrc='0.14*sin(2*PI*110*t)+0.10*sin(2*PI*164.81*t)+0.08*sin(2*PI*220*t)+0.06*sin(2*PI*261.63*t)*0.5*(1+sin(2*PI*0.25*t))+0.05*sin(2*PI*329.63*t)*0.5*(1+sin(2*PI*0.16*t))+0.04*sin(2*PI*55*t)*(0.6+0.4*sin(2*PI*2*t))':s=48000:d=${totalSec}`,
    "-af",
    `lowpass=f=1800,highpass=f=45,afade=t=in:st=0:d=1.8,afade=t=out:st=${Math.max(0, Number(totalSec) - 2.2).toFixed(2)}:d=2.2,volume=0.38`,
    "-ac",
    "2",
    "-c:a",
    "pcm_s16le",
    bgmWav,
  ],
  "synth tech bgm"
);

const audioInputs = ["-i", bgmWav, "-i", voiceBusWav];
const filterParts = [
  "[1:a]asplit=2[voice_main][voice_sc]",
  "[0:a][voice_sc]sidechaincompress=threshold=0.03:ratio=4.5:attack=25:release=320[bgm_ducked]",
];
const sfxLabels: string[] = [];
let idx = 2;
for (const item of timeline) {
  if (item.snap_after) {
    const ms = Math.max(0, item.end_ms - 120);
    audioInputs.push("-i", snapSfx);
    filterParts.push(`[${idx}:a]adelay=${ms}|${ms},volume=0.85[sx${idx}]`);
    sfxLabels.push(`[sx${idx}]`);
    idx++;
  } else if (item.visual_type !== "host_clip") {
    const ms = Math.max(0, item.start_ms - 100);
    audioInputs.push("-i", whooshSfx);
    filterParts.push(`[${idx}:a]adelay=${ms}|${ms},volume=0.40[sx${idx}]`);
    sfxLabels.push(`[sx${idx}]`);
    idx++;
  }
}
if (sfxLabels.length > 0) {
  filterParts.push(`${sfxLabels.join("")}amix=inputs=${sfxLabels.length}:normalize=0:dropout_transition=0[sfx_bus]`);
  filterParts.push(`[voice_main][sfx_bus][bgm_ducked]amix=inputs=3:normalize=0:dropout_transition=0,loudnorm=I=-15:TP=-1.5:LRA=8[aout]`);
} else {
  filterParts.push(`[voice_main][bgm_ducked]amix=inputs=2:normalize=0:dropout_transition=0,loudnorm=I=-15:TP=-1.5:LRA=8[aout]`);
}

const mixedAudio = join(WORK_DIR, "audio_mix.wav");
runFfmpeg([...audioInputs, "-filter_complex", filterParts.join(";"), "-map", "[aout]", "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", mixedAudio], "3-bus mix");

// 6. Final 1080P Deliverable Encode + WebP Cover
const finalOut = resolve("outputs/showcase/ncnn_studio_vlog_3min.mp4");
const assEscaped = assPath.replace(/\\/g, "/").replace(/^([A-Za-z]):/, "$1\\:");
console.log(`[Compose] Encoding final 1080P deliverable (${totalSec}s) -> ${finalOut}`);
runFfmpeg(
  [
    "-i",
    videoMerged,
    "-i",
    mixedAudio,
    "-vf",
    `ass='${assEscaped}'`,
    "-map",
    "0:v:0",
    "-map",
    "1:a:0",
    "-c:v",
    "libx264",
    "-crf",
    "18",
    "-preset",
    "medium",
    "-pix_fmt",
    "yuv420p",
    "-c:a",
    "aac",
    "-b:a",
    "192k",
    "-movflags",
    "+faststart",
    "-shortest",
    finalOut,
  ],
  "final 1080p encode"
);

const coverSrc = join(KF_DIR, "kf_cover_16x9.png");
const coverWebp = resolve("docs/showcase/vlog_3min/cover_16x9.webp");
if (existsSync(coverSrc)) {
  runFfmpeg(["-i", coverSrc, "-vf", "scale=1280:720:flags=lanczos", "-c:v", "libwebp", "-quality", "86", coverWebp], "export webp cover");
}

console.log(`\n=== ALL DONE! Final 1080P Vlog (${totalSec}s): ${finalOut} ===`);
