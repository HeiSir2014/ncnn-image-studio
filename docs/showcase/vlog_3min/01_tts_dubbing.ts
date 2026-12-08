#!/usr/bin/env bun
/**
 * Stage 1: Zero-Python Voice Clone Narration Generator (`Qwen3-TTS-12Hz-1.7B-Base`)
 *
 * Clones the locked H3-designed host voice master (`audio/refs/host_master_24k.wav`)
 * for all `tts_clone` narration shots (screen_pip / showcase_pip with exact metrics & repo names),
 * while `h3_native` full-screen shots keep their native 48kHz H3 lip-synced audio!
 */

import { spawnSync } from "bun";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "fs";
import { join, resolve } from "path";

const TTS_BASE = process.env.TTS_BASE_URL ?? "http://127.0.0.1:5001";
const WORK_DIR = resolve("outputs/showcase/vlog_3min");
const REF_DIR = join(WORK_DIR, "audio/refs");
const LINES_DIR = join(WORK_DIR, "audio/lines");
mkdirSync(REF_DIR, { recursive: true });
mkdirSync(LINES_DIR, { recursive: true });

const HOST_REF_WAV = join(REF_DIR, "host_master_24k.wav");
const HOST_REF_EMB = join(REF_DIR, "host_master_17b.bin");
const HOST_REF_TEXT = "哈喽大家好，欢迎来到桌面实验室。今天带你看看，";

interface ShotSpec {
  id: string;
  act: string;
  audio_source: "h3_native" | "tts_clone";
  visual_type: string;
  text: string;
}

const sb = JSON.parse(readFileSync("docs/showcase/vlog_3min/storyboard.json", "utf8")) as {
  voice: { language: string };
  shots: ShotSpec[];
};
const force = process.argv.includes("--force");

if (!existsSync(HOST_REF_WAV)) {
  throw new Error(`Missing host voice master: ${HOST_REF_WAV}`);
}

async function decodeTtsStreamToWav(res: Response): Promise<{ wav: Buffer; sampleRate: number }> {
  if (!res.ok) throw new Error(`TTS HTTP ${res.status}: ${await res.text()}`);
  const raw = Buffer.from(await res.arrayBuffer());
  const pcmChunks: Buffer[] = [];
  let sampleRate = 24000;
  let off = 0;
  while (off + 16 <= raw.length) {
    const f0 = raw.readUInt32BE(off);
    const f1 = raw.readUInt32BE(off + 4);
    const sr = raw.readUInt32BE(off + 8);
    const dataLen = raw.readUInt32BE(off + 12);
    off += 16;
    if (f0 === 0xfffffffd) break;
    if (f0 === 0xffffffff) {
      throw new Error(`TTS stream error: ${raw.subarray(off, Math.min(raw.length, off + dataLen)).toString("utf8")}`);
    }
    if (f1 === 0xfffffffe) {
      if (sr > 0) sampleRate = sr;
      if (off + dataLen > raw.length) break;
      pcmChunks.push(raw.subarray(off, off + dataLen));
    }
    off += dataLen;
  }
  const pcm = Buffer.concat(pcmChunks);
  if (pcm.length === 0) throw new Error("Empty PCM audio from TTS server");
  const header = Buffer.alloc(44);
  header.write("RIFF", 0);
  header.writeUInt32LE(36 + pcm.length, 4);
  header.write("WAVE", 8);
  header.write("fmt ", 12);
  header.writeUInt32LE(16, 16);
  header.writeUInt16LE(1, 20);
  header.writeUInt16LE(1, 22);
  header.writeUInt32LE(sampleRate, 24);
  header.writeUInt32LE(sampleRate * 2, 28);
  header.writeUInt16LE(2, 32);
  header.writeUInt16LE(16, 34);
  header.write("data", 36);
  header.writeUInt32LE(pcm.length, 40);
  return { wav: Buffer.concat([header, pcm]), sampleRate };
}

function normalizeVoiceWav(inPath: string, outPath: string): number {
  const res = spawnSync([
    "ffmpeg",
    "-y",
    "-i",
    inPath,
    "-af",
    "aresample=48000,silenceremove=start_periods=1:start_silence=0.05:start_threshold=-45dB,areverse,silenceremove=start_periods=1:start_silence=0.08:start_threshold=-45dB,areverse,highpass=f=85,lowpass=f=11000,loudnorm=I=-16:TP=-1.5:LRA=7",
    "-ar",
    "48000",
    "-ac",
    "1",
    "-c:a",
    "pcm_s16le",
    outPath,
  ]);
  if (res.exitCode !== 0) throw new Error(`ffmpeg normalize failed: ${res.stderr.toString()}`);
  const probe = spawnSync([
    "ffprobe",
    "-v",
    "error",
    "-show_entries",
    "format=duration",
    "-of",
    "default=noprint_wrappers=1:nokey=1",
    outPath,
  ]);
  return Math.round(Number(probe.stdout.toString().trim()) * 1000);
}

for (let i = 0; i < 60; i++) {
  try {
    const r = await fetch(`${TTS_BASE}/health`);
    if (r.ok) break;
  } catch {
    // wait
  }
  await Bun.sleep(1000);
}

// Extract reusable 2048-dim 1.7B-Base speaker embedding once from H3-designed host voice master
if (force || !existsSync(HOST_REF_EMB)) {
  console.log(`[TTS 1.7B-Base] Extracting speaker embedding from ${HOST_REF_WAV}...`);
  const res = await fetch(`${TTS_BASE}/extract-embedding`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      ref_audio_path: HOST_REF_WAV,
      ref_text: HOST_REF_TEXT,
      output_path: HOST_REF_EMB,
    }),
  });
  if (!res.ok) throw new Error(`extract-embedding failed (${res.status}): ${await res.text()}`);
}

const ttsShots = sb.shots.filter((s) => s.audio_source === "tts_clone");
console.log(`[TTS 1.7B-Base] Cloning ${ttsShots.length} narration shots from locked host voice master...`);

for (const shot of ttsShots) {
  const rawWav = join(LINES_DIR, `${shot.id}_raw.wav`);
  const cleanWav = join(LINES_DIR, `${shot.id}.wav`);
  if (!force && existsSync(cleanWav)) {
    console.log(`>>> [skip] ${shot.id}`);
    continue;
  }
  const t0 = performance.now();
  console.log(`>>> [Clone 1.7B] ${shot.id} (${shot.text.length} chars)...`);
  const res = await fetch(`${TTS_BASE}/clone-stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      ref_audio_path: HOST_REF_WAV,
      ref_text: HOST_REF_TEXT,
      embedding_path: HOST_REF_EMB,
      text: shot.text,
      language: sb.voice.language,
      chunk_frames: 16,
    }),
  });
  const { wav } = await decodeTtsStreamToWav(res);
  writeFileSync(rawWav, wav);
  const ms = normalizeVoiceWav(rawWav, cleanWav);
  console.log(`<<< ${shot.id}: ${(ms / 1000).toFixed(2)}s (synth in ${((performance.now() - t0) / 1000).toFixed(1)}s)`);
}

console.log("\n[Stage 1] 1.7B-Base cloned narration lines complete!");
