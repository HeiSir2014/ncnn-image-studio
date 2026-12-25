#!/usr/bin/env bun
/**
 * Stage 4: Compose the complete 1920x1080 @ 30fps broadcast master for
 * "H3-Video + RelayVSR 2x Engineering Retrospective (2.05x ComfyUI, Humble Notes)"
 * + dual-layer ASS subtitles + procedural warm ambient BGM with sidechain ducking + 16:9 cover + QA strip.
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
const COMP_DIR = `${SCRATCH}/compose`;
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

// Generate warm, calm procedural ambient piano/pad stereo BGM (48 kHz, zero copyright, pure Bun Float32)
function synthAmbientBgm(outWav: string, durationSec: number): void {
  const sr = 48000;
  const n = Math.ceil((durationSec + 2.0) * sr);
  const pcm = new Int16Array(n * 2);
  // Warm progression: Cmaj9 -> Am9 -> Fmaj7 -> G6 (4s per chord, soft pentatonic shimmer)
  const chords = [
    [130.81, 196.0, 246.94, 293.66, 329.63], // Cmaj9
    [110.0, 164.81, 220.0, 246.94, 261.63],  // Am9
    [87.31, 130.81, 174.61, 220.0, 261.63],  // Fmaj7
    [98.0, 146.83, 196.0, 246.94, 329.63],   // G6
  ];
  const arpNotes = [523.25, 587.33, 659.25, 783.99, 659.25, 587.33]; // C5 D5 E5 G5 E5 D5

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
      const s1 = Math.sin(2 * Math.PI * f * t) + 0.18 * Math.sin(2 * Math.PI * f * 2 * t);
      const s2 = Math.sin(2 * Math.PI * (f * 1.002) * t + 0.7) + 0.16 * Math.sin(2 * Math.PI * f * 2 * t + 0.4);
      padL += s1 * lfo * 0.085;
      padR += s2 * lfo * 0.085;
    }

    // Gentle sparse felt-piano bell pulse every 2.0s
    const beatT = t % 2.0;
    const noteF = arpNotes[Math.floor(t / 2.0) % arpNotes.length];
    const env = Math.exp(-beatT * 2.6) * Math.min(1, beatT / 0.015);
    const bell = (Math.sin(2 * Math.PI * noteF * t) + 0.25 * Math.sin(2 * Math.PI * noteF * 2 * t)) * env * 0.06;

    const fadeIn = Math.min(1, t / 1.5);
    const fadeOut = Math.min(1, Math.max(0, (durationSec + 1.0 - t) / 2.0));
    const gain = fadeIn * fadeOut;

    const l = Math.max(-0.95, Math.min(0.95, (padL + bell * 0.9) * gain));
    const r = Math.max(-0.95, Math.min(0.95, (padR + bell * 1.1) * gain));
    pcm[i * 2] = Math.round(l * 32767);
    pcm[i * 2 + 1] = Math.round(r * 32767);
  }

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
  fs.writeFileSync(outWav, Buffer.concat([header, Buffer.from(pcm.buffer)]));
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
  chapters: Array<{ id: string; tag: string; displayText: string; startSec: number; durSec: number }>,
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
    "Style: Main,Microsoft YaHei,44,&H00FFFFFF,&H0000FFFF,&H00090F1E,&H88000000,-1,0,0,0,100,100,1,0,1,3.2,1.2,2,80,80,46,1",
    "",
    "[Events]",
    "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
  ];

  for (const ch of chapters) {
    // Split cleanly by Chinese punctuation into comfortable 14-26 char subtitle clauses
    const rawClauses = ch.displayText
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
    const speakDur = Math.max(1.0, ch.durSec - 0.3);
    let cursor = ch.startSec + 0.08;
    for (const clause of cleanClauses) {
      const segDur = (Math.max(2, clause.length) / totalChars) * speakDur;
      const t0 = cursor;
      const t1 = Math.min(ch.startSec + ch.durSec - 0.08, cursor + segDur);
      lines.push(`Dialogue: 0,${fmtAssTime(t0)},${fmtAssTime(t1)},Main,,0,0,0,,{\\fad(120,120)}${clause}`);
      cursor = t1;
    }
  }

  fs.writeFileSync(outAss, lines.join("\n"), "utf8");
}

// 1. Load exact chapter durations from Stage 2 audio
const chDurs: Record<string, number> = {};
for (const ch of CHAPTERS) {
  const wav = `${AUDIO_DIR}/${ch.id}.wav`;
  chDurs[ch.id] = probeDuration(wav);
  console.log(`[Audio] ${ch.id}: ${chDurs[ch.id].toFixed(2)}s`);
}
const ch5Split = JSON.parse(fs.readFileSync(`${FILM_DIR}/ch5_split.json`, "utf8")) as {
  ch5Dur: number;
  raceSec: number;
  ch5OutroDur: number;
};

// 2. Build dynamic backgrounds for Ch2 (720p dense vs Spark moving wipe) & Ch5A (1080P ComfyUI vs New H3 side-by-side)
const ch2Bg = `${COMP_DIR}/ch2_wipe_bg.mp4`;
{
  const dur = chDurs.ch2;
  const denseVid = `${BRAIN_SCRATCH}/bench_720p_dense.raw.mkv`;
  const sparkVid = `${BRAIN_SCRATCH}/bench_720p_spark20.raw.mkv`;
  console.log(`\n>>> Building Ch2 real 720p Dense vs Spark Top-20% moving wipe (${dur.toFixed(2)}s)...`);
  // Right panel: 1214x640 placed at (650, 205) over dark obsidian background #050914
  run(
    [
      "ffmpeg", "-y",
      "-stream_loop", "-1", "-i", denseVid,
      "-stream_loop", "-1", "-i", sparkVid,
      "-f", "lavfi", "-i", `color=c=0x050914:s=1920x1080:r=30:d=${dur.toFixed(3)}`,
      "-filter_complex",
      `[0:v]fps=30,scale=1214:640:force_original_aspect_ratio=increase:flags=lanczos,crop=1214:640,setsar=1,trim=0:${dur.toFixed(3)},setpts=PTS-STARTPTS[d];` +
        `[1:v]fps=30,scale=1214:640:force_original_aspect_ratio=increase:flags=lanczos,crop=1214:640,setsar=1,trim=0:${dur.toFixed(3)},setpts=PTS-STARTPTS[s];` +
        `[s]format=yuva420p,geq=lum='lum(X,Y)':cb='cb(X,Y)':cr='cr(X,Y)':a='if(gte(X,W*(0.5+0.34*sin(T*0.75))),255,0)'[smask];` +
        `[d][smask]overlay=0:0:shortest=1[wipe];` +
        `[2:v][wipe]overlay=650:205:shortest=1[vout]`,
      "-map", "[vout]", "-an", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", ch2Bg,
    ],
    "ch2_wipe_bg"
  );
}

const ch5aBg = `${COMP_DIR}/ch5a_race_bg.mp4`;
{
  const dur = ch5Split.raceSec;
  const comfyVid = `${REPO}/outputs/showcase/ncnn_vs_comfyui/comfyui_pika6_73f_1080p.mp4`;
  const newH3Vid = `${FILM_DIR}/proof_tingkeling_crisp.raw.mkv`;
  console.log(`\n>>> Building Ch5A real 1080P ComfyUI vs New h3-ncnn-vulkan split-screen (${dur.toFixed(2)}s)...`);
  run(
    [
      "ffmpeg", "-y",
      "-stream_loop", "-1", "-i", comfyVid,
      "-stream_loop", "-1", "-i", newH3Vid,
      "-f", "lavfi", "-i", `color=c=0x050914:s=1920x1080:r=30:d=${dur.toFixed(3)}`,
      "-filter_complex",
      `[0:v]fps=30,scale=940:675:force_original_aspect_ratio=increase:flags=lanczos,crop=940:675,setsar=1,trim=0:${dur.toFixed(3)},setpts=PTS-STARTPTS[left];` +
        `[1:v]fps=30,scale=940:675:force_original_aspect_ratio=increase:flags=lanczos,crop=940:675,setsar=1,trim=0:${dur.toFixed(3)},setpts=PTS-STARTPTS[right];` +
        `[2:v][left]overlay=16:185:shortest=1[t1];` +
        `[t1][right]overlay=964:185:shortest=1[vout]`,
      "-map", "[vout]", "-an", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", ch5aBg,
    ],
    "ch5a_race_bg"
  );
}

// 3. Render Coding Motion overlays & standalone chapters via Headless Edge CDP
const ch1HostSec = 11.5; // Razor-sharp windows 1-4 of ch1_host (zero multi-window DPB drift!)
const ch1CardSec = Math.max(4.0, chDurs.ch1 - ch1HostSec);
const renderer = new MotionRenderer();
await renderer.start(9237);
try {
  console.log(`\n>>> Rendering Ch1A (Razor-Sharp Live-Action Host Cold Open ${ch1HostSec.toFixed(2)}s)...`);
  await renderer.renderOverlay("ch1_intro_hud", `${FILM_DIR}/ch1_host.raw.mkv`, `${COMP_DIR}/ch1a.mp4`, ch1HostSec, 30);

  console.log(`>>> Rendering Ch1B (Obsidian Glass Engineering Overview Card ${ch1CardSec.toFixed(2)}s)...`);
  await renderer.renderStandalone("ch1_overview_card", `${COMP_DIR}/ch1b.mp4`, ch1CardSec, 30);

  console.log(">>> Rendering Ch2 (DiT Waterfall + Real 720p Spark Wipe)...");
  await renderer.renderOverlay("ch2_dit_hud", ch2Bg, `${COMP_DIR}/ch2.mp4`, chDurs.ch2, 30);

  console.log(">>> Rendering Ch3 (RelayVSR 2x Lossless Deep-Dive + 5-Round PSNR=inf Ledger)...");
  await renderer.renderStandalone("ch3_relayvsr", `${COMP_DIR}/ch3.mp4`, chDurs.ch3, 30);

  console.log(">>> Rendering Ch4 (Cross-Vendor SIMT NaN Catch + P0 vk_runtime Cleanup)...");
  await renderer.renderStandalone("ch4_hardening", `${COMP_DIR}/ch4.mp4`, chDurs.ch4, 30);

  console.log(">>> Rendering Ch5A (1080P ComfyUI vs New H3 Split-Screen Race)...");
  await renderer.renderOverlay("ch5_race_hud", ch5aBg, `${COMP_DIR}/ch5a.mp4`, ch5Split.raceSec, 30);

  console.log(">>> Rendering Ch5B (Wide-Window Crisp Live-Action Host Outro + Open-Source Credits)...");
  await renderer.renderOverlay("ch5_outro_hud", `${FILM_DIR}/ch5_host_crisp.raw.mkv`, `${COMP_DIR}/ch5b.mp4`, ch5Split.ch5OutroDur, 30);

  // Render Cover Overlay PNG
  console.log(">>> Rendering 16:9 Broadcast Cover...");
  const coverDir = `${COMP_DIR}/cover_tmp`;
  await renderer.renderSequenceToDir("cover_16x9", coverDir, 1 / 30, 30);
  const coverOverlay = path.join(coverDir, "f_0001.png");
  const coverJpg = `${OUT_DIR}/cover_16x9.jpg`;
  const coverWebp = `${OUT_DIR}/cover_16x9.webp`;
  const docCoverWebp = `${DOC_DIR}/cover_16x9.webp`;
  run(
    [
      "ffmpeg", "-y",
      "-i", `${KF_DIR}/kf_host_intro_sr.png`,
      "-i", coverOverlay,
      "-filter_complex",
      `[0:v]scale=1920:1080:force_original_aspect_ratio=increase:flags=lanczos,crop=1920:1080,eq=contrast=1.04:saturation=1.06[bg];[bg][1:v]overlay=0:0[v]`,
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

// 4. Concatenate video clips + exact aligned narration WAVs + build ASS subtitles
const chClips = [
  `${COMP_DIR}/ch1a.mp4`,
  `${COMP_DIR}/ch1b.mp4`,
  `${COMP_DIR}/ch2.mp4`,
  `${COMP_DIR}/ch3.mp4`,
  `${COMP_DIR}/ch4.mp4`,
  `${COMP_DIR}/ch5a.mp4`,
  `${COMP_DIR}/ch5b.mp4`,
];
const concatList = `${COMP_DIR}/concat.txt`;
fs.writeFileSync(concatList, chClips.map((p) => `file '${p.replace(/\\/g, "/")}'`).join("\n"));

const rawVideo = `${COMP_DIR}/master_video_no_sub.mp4`;
run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concatList, "-c", "copy", rawVideo], "concat_video");
const totalVideoDur = probeDuration(rawVideo);

// Build exact narration track aligned with actual chapter clip durations
const realClipDurs = chClips.map((p) => probeDuration(p));
const chapterTimeline = [
  { id: "ch1", dur: realClipDurs[0] + realClipDurs[1] },
  { id: "ch2", dur: realClipDurs[2] },
  { id: "ch3", dur: realClipDurs[3] },
  { id: "ch4", dur: realClipDurs[4] },
  { id: "ch5", dur: realClipDurs[5] + realClipDurs[6] },
];

const paddedAudioClips: string[] = [];
let startCursor = 0;
const subInputs: Array<{ id: string; tag: string; displayText: string; startSec: number; durSec: number }> = [];
for (let i = 0; i < CHAPTERS.length; i++) {
  const ch = CHAPTERS[i];
  const targetDur = chapterTimeline[i].dur;
  const padded = `${COMP_DIR}/${ch.id}_aligned.wav`;
  run(
    [
      "ffmpeg", "-y",
      "-i", `${AUDIO_DIR}/${ch.id}.wav`,
      "-af", `apad=whole_dur=${targetDur.toFixed(4)},atrim=0:${targetDur.toFixed(4)}`,
      "-ar", "48000", "-ac", "1", "-c:a", "pcm_s16le",
      padded,
    ],
    `align_${ch.id}`
  );
  paddedAudioClips.push(padded);
  subInputs.push({
    id: ch.id,
    tag: ch.tag,
    displayText: toDisplayText(ch.narration),
    startSec: startCursor,
    durSec: targetDur,
  });
  startCursor += targetDur;
}

const fullVoiceWav = `${COMP_DIR}/voice_full.wav`;
const voiceList = `${COMP_DIR}/voice_concat.txt`;
fs.writeFileSync(voiceList, paddedAudioClips.map((p) => `file '${p.replace(/\\/g, "/")}'`).join("\n"));
run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", voiceList, "-c", "copy", fullVoiceWav], "concat_voice");

// Procedural ambient BGM + sidechain ducking
const bgmWav = `${COMP_DIR}/bgm_ambient.wav`;
console.log(`\n>>> Synthesizing calm procedural ambient BGM (${totalVideoDur.toFixed(1)}s)...`);
synthAmbientBgm(bgmWav, totalVideoDur);

const assPath = `${OUT_DIR}/subtitles.ass`;
buildAssSubtitles(subInputs, assPath);

// 5. Final broadcast master encode (1920x1080 @ 30fps, ASS burned-in, -15 LUFS ducked audio mix)
const finalMp4 = `${OUT_DIR}/h3_2x_comfyui_showcase_1080p.mp4`;
const assEsc = assPath.replace(/\\/g, "/").replace(/:/g, "\\:");
console.log(`\n>>> Mastering final 1080P broadcast MP4 -> ${finalMp4}...`);
run(
  [
    "ffmpeg", "-y",
    "-i", rawVideo,
    "-i", fullVoiceWav,
    "-i", bgmWav,
    "-filter_complex",
    `[0:v]ass='${assEsc}'[vsub];` +
      `[1:a]pan=stereo|c0=c0|c1=c0,asplit=2[v_main][v_sc];` +
      `[2:a]volume=-15dB[bgm_low];` +
      `[bgm_low][v_sc]sidechaincompress=threshold=0.03:ratio=5:attack=15:release=320:makeup=1[bgm_duck];` +
      `[v_main][bgm_duck]amix=inputs=2:duration=first:dropout_transition=2:normalize=0,loudnorm=I=-15:TP=-1.5:LRA=8[aout]`,
    "-map", "[vsub]",
    "-map", "[aout]",
    "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p",
    "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
    "-movflags", "+faststart",
    finalMp4,
  ],
  "final_master"
);

// 6. Extract 6 QA frames (every chapter + Ch5A race + Ch5B outro) for mandatory visual inspection!
const qaDir = `${COMP_DIR}/qa`;
fs.mkdirSync(qaDir, { recursive: true });
const qaPoints = [
  { name: "qa_01a_ch1_host.png", t: 6.0 },
  { name: "qa_01b_ch1_card.png", t: 16.0 },
  { name: "qa_02_ch2_dit_wipe.png", t: subInputs[1].startSec + 6.0 },
  { name: "qa_03_ch3_relayvsr.png", t: subInputs[2].startSec + 10.0 },
  { name: "qa_04_ch4_hardening.png", t: subInputs[3].startSec + 12.0 },
  { name: "qa_05_ch5a_race.png", t: subInputs[4].startSec + 4.0 },
  { name: "qa_06_ch5b_outro_mid.png", t: subInputs[4].startSec + ch5Split.raceSec + 5.0 },
  { name: "qa_07_ch5b_outro_end.png", t: subInputs[4].startSec + ch5Split.raceSec + ch5Split.ch5OutroDur - 1.5 },
];
for (const q of qaPoints) {
  run(
    ["ffmpeg", "-y", "-ss", q.t.toFixed(2), "-i", finalMp4, "-frames:v", "1", path.join(qaDir, q.name)],
    q.name
  );
}

console.log(`\n✅ Master video ready: ${finalMp4} (${probeDuration(finalMp4).toFixed(2)}s)`);
console.log(`✅ Cover ready: ${OUT_DIR}/cover_16x9.webp`);
console.log(`✅ QA frames saved in: ${qaDir}`);
