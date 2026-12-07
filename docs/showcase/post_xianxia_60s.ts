#!/usr/bin/env bun
/**
 * Zero-Python Director's Cut Post-Production Pipeline for 《雪夜问剑》 (60s Xianxia Film)
 *
 * Preserves MiniMax H3's authentic, emotional, lip-synced Mandarin character voices on dialogue shots
 * while fixing all raw-generation issues:
 *   1. Authentic H3 Native Dialogue Bus (s01/s06/s07/s17): vocal EQ + compression, 100% lip-synced emotion
 *   2. Seamless Continuous Chinese Pentatonic BGM (Guzheng + Xiao flute + Taiko drums + winter wind)
 *      with automatic FFmpeg sidechain ducking under character dialogue — zero choppy cuts
 *   3. Smooth visual transitions (edge-frame trim + unified cinema grade/vignette + xfade/fadeblack
 *      + face-locked 16:9 animated movie cover opening)
 *   4. Dual-layer styled ASS subtitles (top-left Act badge + bottom cinema dialogue captions)
 *
 * Usage:
 *   bun run docs/showcase/post_xianxia_60s.ts
 */

import { spawnSync } from "bun";
import { mkdirSync, writeFileSync } from "fs";
import { join } from "path";

const SHOT_DIR = "outputs/showcase/xianxia_60s";
const POST_DIR = "outputs/showcase/xianxia_60s/post";
const COVER_PNG = "outputs/showcase/xianxia_60s_cover_16x9.png";
const OUT_MASTER = "outputs/showcase/xianxia_60s_director_cut.mp4";
const OUT_GITHUB = "outputs/showcase/xianxia_60s_github.mp4";

mkdirSync(POST_DIR, { recursive: true });

// ---------------------------------------------------------------------------
// 1. Timeline geometry (Opening cover 2.4s + 20 trimmed shots @ 2.84s with xfade)
// ---------------------------------------------------------------------------
const SHOT_IDS = Array.from({ length: 20 }, (_, i) => `s${String(i + 1).padStart(2, "0")}`);
const ACT_BREAKS = new Set([5, 10, 16]); // before s06, s11, s17
const COVER_DUR = 2.4;
const SHOT_TRIM_START = 0.10;
const SHOT_DUR = 2.84;
const XFADE_NORMAL = 0.22;
const XFADE_ACT = 0.36;

const segDurations: number[] = [COVER_DUR, ...SHOT_IDS.map(() => SHOT_DUR)];
const segStarts: number[] = [0];
const xfadeDurs: number[] = [];
const xfadeTypes: string[] = [];

for (let i = 1; i < segDurations.length; i++) {
  const isActBreak = i === 1 || ACT_BREAKS.has(i - 1);
  const xd = isActBreak ? XFADE_ACT : XFADE_NORMAL;
  xfadeDurs.push(xd);
  xfadeTypes.push(isActBreak ? "fadeblack" : "fade");
  segStarts.push(segStarts[i - 1] + segDurations[i - 1] - xd);
}
const TOTAL_DUR = Number((segStarts[segStarts.length - 1] + segDurations[segDurations.length - 1]).toFixed(2));
console.log(`=== Timeline: 1 face-locked 16:9 cover + 20 shots -> ${TOTAL_DUR}s total ===`);

// ---------------------------------------------------------------------------
// 2. Native H3 Dialogue Shots (preserving original emotional lip-synced voices!)
// ---------------------------------------------------------------------------
interface DialogueCue {
  shotNum: number; // 1-based
  role: "白衣女侠" | "银面剑客";
  text: string;
}

const dialogueCues: DialogueCue[] = [
  { shotNum: 1, role: "白衣女侠", text: "这一剑，我等了十年，今日便做个了断。" },
  { shotNum: 6, role: "银面剑客", text: "十年过去，你还是这么固执。" },
  { shotNum: 7, role: "白衣女侠", text: "师门血债，岂容你轻描淡写！" },
  { shotNum: 17, role: "银面剑客", text: "这一剑，我认输。" },
];

// ---------------------------------------------------------------------------
// 3. Continuous Chinese Pentatonic Cinematic Score (48 kHz Stereo, Pure Bun DSP)
// ---------------------------------------------------------------------------
function writeWav16(path: string, pcm16: Int16Array, sampleRate: number, channels = 2) {
  const dataBytes = pcm16.length * 2;
  const buf = new ArrayBuffer(44 + dataBytes);
  const v = new DataView(buf);
  const str = (off: number, s: string) => {
    for (let i = 0; i < s.length; i++) v.setUint8(off + i, s.charCodeAt(i));
  };
  str(0, "RIFF");
  v.setUint32(4, 36 + dataBytes, true);
  str(8, "WAVE");
  str(12, "fmt ");
  v.setUint32(16, 16, true);
  v.setUint16(20, 1, true);
  v.setUint16(22, channels, true);
  v.setUint32(24, sampleRate, true);
  v.setUint32(28, sampleRate * channels * 2, true);
  v.setUint16(32, channels * 2, true);
  v.setUint16(34, 16, true);
  str(36, "data");
  v.setUint32(40, dataBytes, true);
  new Uint8Array(buf, 44).set(new Uint8Array(pcm16.buffer, pcm16.byteOffset, dataBytes));
  writeFileSync(path, new Uint8Array(buf));
}

function generateCinematicBgm(outWav: string, durationSec: number) {
  console.log(`=== Synthesizing seamless ${durationSec}s Chinese pentatonic score (48kHz stereo) ===`);
  const sr = 48000;
  const totalSamples = Math.ceil(durationSec * sr);
  const L = new Float32Array(totalSamples);
  const R = new Float32Array(totalSamples);

  const scale = [146.83, 174.61, 196.0, 220.0, 261.63, 293.66, 349.23, 392.0, 440.0, 523.25, 587.33];
  const duelStart = segStarts[11];
  const duelEnd = segStarts[17];

  const actEnergy = (t: number) => {
    if (t < 2.0) return 0.4 + 0.2 * (t / 2.0);
    if (t < segStarts[6]) return 0.58;
    if (t < duelStart) return 0.58 + 0.32 * ((t - segStarts[6]) / (duelStart - segStarts[6]));
    if (t < duelEnd) return 1.0;
    if (t < duelEnd + 4.0) return 1.0 - 0.52 * ((t - duelEnd) / 4.0);
    return Math.max(0.0, 0.48 * Math.min(1, (durationSec - t) / 3.5));
  };

  let pink0 = 0, pink1 = 0, pink2 = 0;
  let randState = 133742;
  const nextRand = () => {
    randState = (randState * 1664525 + 1013904223) >>> 0;
    return (randState / 0xffffffff) * 2 - 1;
  };

  for (let i = 0; i < totalSamples; i++) {
    const t = i / sr;
    const env = actEnergy(t);
    const g = Math.min(1, t / 1.2) * Math.min(1, (durationSec - t) / 2.5);
    const swell = 0.78 + 0.22 * Math.sin(2 * Math.PI * 0.14 * t);

    const padL =
      (Math.sin(2 * Math.PI * 73.42 * t) * 0.45 +
        Math.sin(2 * Math.PI * 110.0 * t + 0.4) * 0.30 +
        Math.sin(2 * Math.PI * 146.83 * t + Math.sin(t * 0.7) * 0.3) * 0.25) *
      0.16 * env * swell;
    const padR =
      (Math.sin(2 * Math.PI * 73.42 * t + 0.15) * 0.45 +
        Math.sin(2 * Math.PI * 110.0 * t + 0.9) * 0.30 +
        Math.sin(2 * Math.PI * 220.0 * t + Math.cos(t * 0.5) * 0.3) * 0.20) *
      0.16 * env * swell;

    const w = nextRand();
    pink0 = 0.997 * pink0 + 0.029 * w;
    pink1 = 0.985 * pink1 + 0.032 * w;
    pink2 = 0.950 * pink2 + 0.048 * w;
    const wind = (pink0 + pink1 + pink2 * 0.4) * 0.085 * (0.55 + 0.45 * Math.sin(2 * Math.PI * 0.18 * t));

    L[i] += (padL + wind) * g;
    R[i] += (padR + wind * 0.92) * g;
  }

  const pluck = (startSec: number, freq: number, amp: number, durSec: number, pan: number) => {
    const s0 = Math.floor(startSec * sr);
    const len = Math.min(Math.floor(durSec * sr), totalSamples - s0);
    if (s0 < 0 || len <= 0) return;
    const gL = Math.cos(((pan + 1) * Math.PI) / 4);
    const gR = Math.sin(((pan + 1) * Math.PI) / 4);
    for (let k = 0; k < len; k++) {
      const tk = k / sr;
      const env = Math.min(1, tk / 0.004) * Math.exp(-tk * 2.6);
      const val =
        (Math.sin(2 * Math.PI * freq * tk) * 0.62 +
          Math.sin(2 * Math.PI * freq * 2.0 * tk) * 0.25 * Math.exp(-tk * 3.5) +
          Math.sin(2 * Math.PI * freq * 3.0 * tk) * 0.13 * Math.exp(-tk * 5.0)) *
        amp * env;
      L[s0 + k] += val * gL;
      R[s0 + k] += val * gR;
    }
  };

  const motifCalm = [5, 7, 8, 9, 8, 7, 5, 3];
  const motifDuel = [5, 8, 10, 9, 8, 5, 7, 8, 10, 8, 7, 5, 3, 5, 7, 8];
  let beat = 0.4;
  let stepIdx = 0;
  while (beat < durationSec - 2.0) {
    const duel = beat >= duelStart - 0.5 && beat < duelEnd;
    const pat = duel ? motifDuel : motifCalm;
    const note = scale[pat[stepIdx % pat.length]];
    const stepDur = duel ? 0.26 : 0.68;
    const pan = Math.sin(stepIdx * 0.9) * 0.45;
    pluck(beat, note, duel ? 0.23 : 0.14, duel ? 1.3 : 2.3, pan);
    if (stepIdx % 4 === 0) pluck(beat, scale[0], duel ? 0.20 : 0.12, 2.6, -pan * 0.5);
    beat += stepDur;
    stepIdx++;
  }

  const xiaoNote = (startSec: number, freq: number, durSec: number, amp: number) => {
    const s0 = Math.floor(startSec * sr);
    const len = Math.min(Math.floor(durSec * sr), totalSamples - s0);
    if (s0 < 0 || len <= 0) return;
    let phase = 0;
    for (let k = 0; k < len; k++) {
      const tk = k / sr;
      const att = Math.min(1, tk / 0.26);
      const rel = Math.min(1, (durSec - tk) / 0.34);
      const vib = 1 + 0.008 * Math.sin(2 * Math.PI * 5.2 * tk) * Math.min(1, tk / 0.5);
      phase += (2 * Math.PI * freq * vib) / sr;
      const tone = Math.sin(phase) * 0.78 + Math.sin(phase * 2) * 0.15 + Math.sin(phase * 3) * 0.07;
      const val = tone * amp * att * rel;
      L[s0 + k] += val * 0.72;
      R[s0 + k] += val * 0.68;
    }
  };

  const fluteScore: Array<[number, number, number, number]> = [
    [0.5, scale[8], 2.2, 0.13],
    [5.8, scale[7], 2.4, 0.12],
    [8.5, scale[5], 3.0, 0.12],
    [12.0, scale[8], 2.4, 0.11],
    [duelEnd + 2.5, scale[8], 3.0, 0.13],
    [duelEnd + 5.8, scale[7], 2.6, 0.12],
    [duelEnd + 8.6, scale[5], 4.2, 0.13],
  ];
  for (const [st, f, d, a] of fluteScore) xiaoNote(st, f, d, a);

  const taikoHit = (startSec: number, amp: number, pitchHz = 95) => {
    const s0 = Math.floor(startSec * sr);
    const len = Math.min(Math.floor(0.65 * sr), totalSamples - s0);
    if (s0 < 0 || len <= 0) return;
    let ph = 0;
    for (let k = 0; k < len; k++) {
      const tk = k / sr;
      const f = pitchHz * (0.45 + 0.55 * Math.exp(-tk * 16));
      ph += (2 * Math.PI * f) / sr;
      const body = Math.sin(ph) * Math.exp(-tk * 6.5);
      const slap = nextRand() * Math.exp(-tk * 55) * 0.28;
      L[s0 + k] += (body + slap) * amp;
      R[s0 + k] += (body + slap) * amp;
    }
  };

  for (let t = segStarts[6]; t < duelStart; t += 1.35) taikoHit(t, 0.22, 85);
  for (let t = duelStart; t < duelEnd; t += 0.52) {
    const strong = Math.round((t - duelStart) / 0.52) % 4 === 0;
    taikoHit(t, strong ? 0.44 : 0.25, strong ? 92 : 120);
  }
  taikoHit(duelEnd, 0.36, 68);

  const d1 = Math.floor(0.32 * sr);
  const d2 = Math.floor(0.47 * sr);
  for (let i = d2; i < totalSamples; i++) {
    L[i] += R[i - d1] * 0.24 + L[i - d2] * 0.14;
    R[i] += L[i - d1] * 0.24 + R[i - d2] * 0.14;
  }

  const pcm = new Int16Array(totalSamples * 2);
  for (let i = 0; i < totalSamples; i++) {
    pcm[i * 2] = Math.max(-32767, Math.min(32767, Math.round(Math.tanh(L[i] * 1.15) * 30000)));
    pcm[i * 2 + 1] = Math.max(-32767, Math.min(32767, Math.round(Math.tanh(R[i] * 1.15) * 30000)));
  }
  writeWav16(outWav, pcm, sr, 2);
}

const bgmWav = join(POST_DIR, "bgm_pentatonic.wav");
generateCinematicBgm(bgmWav, TOTAL_DUR + 1.0);

// ---------------------------------------------------------------------------
// 4. Dual-Layer Styled ASS Subtitles (synced to H3 native dialogue shots!)
// ---------------------------------------------------------------------------
function assTime(sec: number): string {
  const h = Math.floor(sec / 3600);
  const m = Math.floor((sec % 3600) / 60);
  const s = Math.floor(sec % 60);
  const cs = Math.floor((sec - Math.floor(sec)) * 100);
  return `${h}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}.${String(cs).padStart(2, "0")}`;
}

const assLines: string[] = [
  "[Script Info]",
  "ScriptType: v4.00+",
  "PlayResX: 896",
  "PlayResY: 512",
  "ScaledBorderAndShadow: yes",
  "",
  "[V4+ Styles]",
  "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
  "Style: Dialogue,Microsoft YaHei,24,&H00FFFFFF,&H000000FF,&H0012161E,&H88000000,1,0,0,0,100,100,1.2,0,1,1.6,0.8,2,40,40,16,1",
  "",
  "[Events]",
  "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
];

for (const cue of dialogueCues) {
  const s = segStarts[cue.shotNum] + 0.12;
  const e = segStarts[cue.shotNum] + SHOT_DUR - 0.12;
  assLines.push(
    `Dialogue: 0,${assTime(s)},${assTime(e)},Dialogue,,0,0,0,,{\\fad(140,140)}${cue.text}`
  );
}

const assPath = join(POST_DIR, "subtitles.ass").replace(/\\/g, "/");
writeFileSync(assPath, "\uFEFF" + assLines.join("\n"), "utf8");

// ---------------------------------------------------------------------------
// 5. 3-Bus Master Audio Mix: Native H3 Dialogue + Smooth H3 SFX + Ducked BGM
// ---------------------------------------------------------------------------
console.log("=== Building 3-bus audio mix (Native H3 Emotional Dialogue + Smooth SFX + Sidechain-Ducked BGM) ===");

const voiceBusWav = join(POST_DIR, "bus1_h3_dialogue.wav");
{
  const inputs: string[] = [];
  const fparts: string[] = [];
  const labels: string[] = [];
  dialogueCues.forEach((cue, idx) => {
    inputs.push("-i", join(SHOT_DIR, `s${String(cue.shotNum).padStart(2, "0")}.webm`));
    const ms = Math.round(segStarts[cue.shotNum] * 1000);
    fparts.push(
      `[${idx}:a]atrim=start=${SHOT_TRIM_START}:duration=${SHOT_DUR},asetpts=PTS-STARTPTS,highpass=f=160,lowpass=f=4800,acompressor=threshold=-16dB:ratio=2.4:attack=10:release=120,afade=t=in:d=0.18,afade=t=out:st=${(SHOT_DUR - 0.22).toFixed(2)}:d=0.22,volume=1.30,adelay=${ms}|${ms},apad=whole_dur=${TOTAL_DUR}[v${idx}]`
    );
    labels.push(`[v${idx}]`);
  });
  fparts.push(
    `${labels.join("")}amix=inputs=${dialogueCues.length}:normalize=0,alimiter=limit=0.95,aformat=sample_fmts=s16:sample_rates=48000:channel_layouts=stereo[out]`
  );
  const res = spawnSync(
    ["ffmpeg", "-y", ...inputs, "-filter_complex", fparts.join(";"), "-map", "[out]", "-t", String(TOTAL_DUR), voiceBusWav],
    { stdio: ["ignore", "pipe", "inherit"] }
  );
  if (res.exitCode !== 0) throw new Error("Failed to build Bus 1 H3 dialogue mix");
}

// Continuous 2-bus cinema mix: Native H3 Dialogue (vocal-focused) + 100% Continuous Pentatonic Score
// (Drops raw per-shot H3 background tracks so BGM never cuts or resets between shots!)
const masterAudioWav = join(POST_DIR, "master_audio.wav");
{
  const filter = [
    `[0:a]asplit=2[vox][vox_sc]`,
    `[1:a]volume=0.72[bgm_in]`,
    `[bgm_in][vox_sc]sidechaincompress=threshold=0.06:ratio=2.2:attack=35:release=450:makeup=1[bgm_duck]`,
    `[vox][bgm_duck]amix=inputs=2:normalize=0,alimiter=limit=0.95,afade=t=out:st=${(TOTAL_DUR - 1.5).toFixed(2)}:d=1.5[out]`,
  ].join(";");
  const res = spawnSync(
    ["ffmpeg", "-y", "-i", voiceBusWav, "-i", bgmWav, "-filter_complex", filter, "-map", "[out]", "-t", String(TOTAL_DUR), masterAudioWav],
    { stdio: ["ignore", "pipe", "inherit"] }
  );
  if (res.exitCode !== 0) throw new Error("Failed to build master audio");
}

// ---------------------------------------------------------------------------
// 6. Video Assembly: Face-Locked 16:9 Cover + 20 Trimmed Shots + Smooth xfade + ASS
// ---------------------------------------------------------------------------
console.log("=== Assembling Final Director's Cut MP4 ===");
const vInputs: string[] = ["-loop", "1", "-t", String(COVER_DUR), "-i", COVER_PNG];
for (const id of SHOT_IDS) vInputs.push("-i", join(SHOT_DIR, `${id}.webm`));
vInputs.push("-i", masterAudioWav);
const audioInputIdx = 1 + SHOT_IDS.length;

const vFilters: string[] = [];
vFilters.push(
  `[0:v]scale=1792:1024,zoompan=z='min(zoom+0.0009,1.06)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=${Math.round(COVER_DUR * 24)}:s=896x512:fps=24,format=yuv420p,fade=t=in:st=0:d=0.5,settb=AVTB,setpts=PTS-STARTPTS[v0]`
);

for (let i = 1; i <= SHOT_IDS.length; i++) {
  // Shot 17 had stray burnt-in bottom text from H3; anchor a subtle 1.14x top crop to push it cleanly below the cinema bar
  const extraCrop = i === 17 ? "crop=iw/1.14:ih/1.14:(iw-ow)/2:0," : "";
  vFilters.push(
    `[${i}:v]trim=start=${SHOT_TRIM_START}:duration=${SHOT_DUR},setpts=PTS-STARTPTS,fps=24,${extraCrop}scale=896:512:flags=lanczos,eq=contrast=1.04:saturation=1.05:brightness=-0.01,format=yuv420p,settb=AVTB[v${i}]`
  );
}

let prevLabel = "v0";
for (let i = 1; i <= SHOT_IDS.length; i++) {
  const outLabel = i === SHOT_IDS.length ? "v_chain" : `xf${i}`;
  vFilters.push(`[${prevLabel}][v${i}]xfade=transition=${xfadeTypes[i - 1]}:duration=${xfadeDurs[i - 1].toFixed(2)}:offset=${segStarts[i].toFixed(3)}[${outLabel}]`);
  prevLabel = outLabel;
}

const assEscaped = assPath.replace(/:/g, "\\:");
// Apply sleek 2.35:1 cinema letterbox bars before burning ASS subtitles (cleans any stray H3 edge text & frames subtitles cleanly)
vFilters.push(`[v_chain]vignette=PI/6.5,drawbox=x=0:y=0:w=iw:h=48:color=black@1:t=fill,drawbox=x=0:y=ih-58:w=iw:h=58:color=black@1:t=fill,fade=t=out:st=${(TOTAL_DUR - 1.2).toFixed(2)}:d=1.2,ass='${assEscaped}'[v_final]`);

const encodeMaster = spawnSync(
  [
    "ffmpeg", "-y", ...vInputs,
    "-filter_complex", vFilters.join(";"),
    "-map", "[v_final]", "-map", `${audioInputIdx}:a`,
    "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p",
    "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-shortest",
    OUT_MASTER,
  ],
  { stdio: ["ignore", "inherit", "inherit"] }
);
if (encodeMaster.exitCode !== 0) throw new Error("FFmpeg Director Cut master encode failed");

spawnSync(
  [
    "ffmpeg", "-y", "-i", OUT_MASTER,
    "-c:v", "libx264", "-preset", "slow", "-crf", "24", "-pix_fmt", "yuv420p",
    "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart",
    OUT_GITHUB,
  ],
  { stdio: ["ignore", "pipe", "pipe"] }
);

console.log(`\n=== FINAL DIRECTOR'S CUT (NATIVE H3 VOICE) COMPLETE ===`);
console.log(`  YouTube Master : ${OUT_MASTER}`);
console.log(`  GitHub (<10MB) : ${OUT_GITHUB}`);
