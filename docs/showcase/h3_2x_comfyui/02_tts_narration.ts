#!/usr/bin/env bun
/**
 * Stage 2: Synthesize 5 humble-tone engineering-notes narration chapters via local pure-Rust
 * `qwen3-tts-candle` (`Qwen3-TTS-12Hz-1.7B-Base`) cloning the locked Desktop Lab host voice
 * (`host_master_17b.bin` / `host_master_24k.wav`), followed by 48 kHz resampling & -15 LUFS loudness norm.
 */
import * as fs from "node:fs";
import * as path from "node:path";

const REPO = path.resolve(import.meta.dir, "../../..").replace(/\\/g, "/");
const SCRATCH = (process.env.SHOWCASE_SCRATCH || `${REPO}/outputs/showcase/h3_2x_comfyui/work`).replace(/\\/g, "/");
const AUDIO_DIR = `${SCRATCH}/audio`;
const TTS_URL = "http://127.0.0.1:5001";

const HOST_REF_WAV = `${REPO}/outputs/showcase/vlog_3min/audio/refs/host_master_24k.wav`;
const HOST_REF_EMB = `${REPO}/outputs/showcase/vlog_3min/audio/refs/host_master_17b.bin`;
const HOST_REF_TEXT = "哈喽大家好，欢迎来到桌面实验室。今天带你看看，";

fs.mkdirSync(AUDIO_DIR, { recursive: true });

export interface ChapterScript {
  id: string;
  tag: string;
  titleZh: string;
  subEn: string;
  narration: string;
  seed: number;
}

export const CHAPTERS: ChapterScript[] = [
  {
    id: "s01_hook",
    tag: "HOOK · 1080P 同卡实机赛跑",
    titleZh: "同卡同参：103.5s vs 50.5s (31s GPU)",
    subEn: "RTX 4070 Ti SUPER 16GB · 1792×1024 73f Audio-Video",
    seed: 201,
    narration:
      "同一张十六 GB 消费卡，跑同一段 {1080P|一零八零 P} 有声视频：左边 ComfyUI 要一分四十三秒；右边这套零 Python 引擎，五十秒出片，纯 {GPU|G P U} 只要三十一秒。",
  },
  {
    id: "s03_roadmap",
    tag: "INTRO · 三件事摊开聊透",
    titleZh: "不吹牛，把提速翻倍的三件事摊开聊",
    subEn: "01 主干算子减负 · 02 超分 3.7× 零误差 · 03 跨卡排雷",
    seed: 203,
    narration:
      "差距其实就在自己代码里。这期不吹牛，花两分钟，把提速翻倍的三件事和踩过的坑摊开聊透。",
  },
  {
    id: "s04_dit_fuse",
    tag: "01 · 主干算子减负",
    titleZh: "5 步显存读写焊进 1 条内核（默认无损）",
    subEn: "DiT 40.79s → 16.76s (2.43×) · 5-in-1 Fused FFN + INT8 Gemm",
    seed: 204,
    narration:
      "先看最吃时间的主干网络。以前一步前向要在显存里来回倒腾五趟，我们把这五步直接焊进一条内核，顺手优化了 {INT8|int 八} 矩阵排布，默认无损就省下大段等待。",
  },
  {
    id: "s05_spark_wipe",
    tag: "01 · 动态稀疏路由 Spark",
    titleZh: "只算最关键的前 20%，720P 单步 13.4s → 7.4s",
    subEn: "Spark Top-20% Router + Optional 2D-DCT Spectral (Default OFF)",
    seed: 205,
    narration:
      "更关键的是参考 {Tela|特拉} 思路做的动态稀疏路由 Spark：一帧画面里其实八成像素彼此无关，每步只算最关键的前两成。看这段 {720P|七二零 P} 实机划像，单步从十三秒四降到七秒四，细节依然稳健；它和可选的光谱追踪默认都关闭，画质和速度留给你按需选。",
  },
  {
    id: "s06_vsr_pipe",
    tag: "02 · 超分 3.7× 提速",
    titleZh: "2× 超分：9.91s → 2.66s，搬运与计算双槽并行",
    subEn: "RelayVSR Wan 3.70× + Flash 2.38× · GPU im2col + 2-Slot Async DMA",
    seed: 206,
    narration:
      "真正让我们意外的，反而是原本不起眼的二倍超分。把图像展平搬上显卡、让数据搬运和计算双槽并行之后，单步直接从近十秒掉到两秒六六，足足快了三点七倍。",
  },
  {
    id: "s07_vsr_zoom",
    tag: "02 · 画质红线",
    titleZh: "5 轮二分验证：PSNR = ∞，逐像素零误差",
    subEn: "Bit-Exact Bisect Ledger · max_diff = 0 · Zero Quality Compromise",
    seed: 207,
    narration:
      "而且每提速一项，我们都和旧版做逐像素二分校验。这五项底层内核改动全部逐比特零误{差|插}，快，但绝不靠糊画质换速度。",
  },
  {
    id: "s08_nan_fix",
    tag: "03 · 跨卡排雷",
    titleZh: "关掉张量核测老卡爆 NaN → 纯 FP32-FMA 稳住",
    subEn: "FP16 Overflow (76800 > 65504) → Pure FP32-FMA SIMT + AMD Wave32",
    seed: 208,
    narration:
      "当然，跑快容易，跑稳很难。我们强行关掉张量核测老卡回退路径时，解码器直接爆红报错。一查才发现，老版半精度累加一碰到宽动态范围就会溢出。老老实实改成纯单精度乘加、补上 AMD 子群适配后才彻底稳住。只在一张新卡上跑分快不算本事，跨厂商都不炸才算过关。",
  },
  {
    id: "s09_final_proof",
    tag: "VERIFY · 1080P 实机定论与致谢",
    titleZh: "11.0 GiB 零换页 · 2.05× ComfyUI · 致谢开源同行",
    subEn: "Same 16GB GPU · 103.46s vs ~50.5s E2E (31.0s GPU) · Open-Source Peers",
    seed: 209,
    narration:
      "最后回到同一张四零七零 Ti Super、同首帧同声线的 {1080P|一零八零 P} 实机对比：画面和口型稳稳跟住，显存压在十一 GB 零换页，整体快了两倍多。这份进步离不开 {Tela|特拉}、{ncnn|N C N N}、nihui、SageAttention 与 ComfyUI 社区的开源积淀。",
  },
];

export function toDisplayText(s: string): string {
  return s.replace(/\{([^|{}]+)\|[^|{}]+\}/g, "$1");
}

export function toSpokenText(s: string): string {
  return s.replace(/\{[^|{}]+\|([^|{}]+)\}/g, "$1");
}

function run(cmd: string[], label: string): void {
  const proc = Bun.spawnSync(cmd, { stdout: "pipe", stderr: "pipe" });
  if (proc.exitCode !== 0) {
    throw new Error(`[${label}] failed (${proc.exitCode}):\n${new TextDecoder().decode(proc.stderr).slice(-1200)}`);
  }
}

export function probeDuration(filePath: string): number {
  const proc = Bun.spawnSync(
    ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", filePath],
    { stdout: "pipe", stderr: "pipe" }
  );
  const v = Number(new TextDecoder().decode(proc.stdout).trim());
  return Number.isFinite(v) && v > 0 ? v : 5.0;
}

async function synthChapter(ch: ChapterScript): Promise<number> {
  const rawWav = `${AUDIO_DIR}/${ch.id}_raw.wav`;
  const cleanWav = `${AUDIO_DIR}/${ch.id}.wav`;
  if (!process.argv.includes("--force") && fs.existsSync(cleanWav) && fs.statSync(cleanWav).size > 8192) {
    const dur = probeDuration(cleanWav);
    console.log(`[skip] ${ch.id}.wav (${dur.toFixed(2)}s)`);
    return dur;
  }

  console.log(`[TTS] Synthesizing ${ch.id} (${ch.tag}) via Qwen3-TTS 1.7B-Base...`);
  const resp = await fetch(`${TTS_URL}/clone-stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json; charset=utf-8" },
    body: JSON.stringify({
      text: toSpokenText(ch.narration),
      language: "zh",
      embedding_path: HOST_REF_EMB,
      ref_audio_path: HOST_REF_WAV,
      ref_text: HOST_REF_TEXT,
      seed: ch.seed,
    }),
  });
  if (!resp.ok || !resp.body) {
    throw new Error(`TTS HTTP ${resp.status} for ${ch.id}: ${await resp.text()}`);
  }

  const buf = new Uint8Array(await resp.arrayBuffer());
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const pcmChunks: Uint8Array[] = [];
  let sampleRate = 24000;
  let off = 0;
  while (off + 16 <= buf.byteLength) {
    const w0 = view.getUint32(off, false);
    const w1 = view.getUint32(off + 4, false);
    const w2 = view.getUint32(off + 8, false);
    const w3 = view.getUint32(off + 12, false);
    off += 16;
    if (w1 === 0xfffffffe) {
      sampleRate = w2 || 24000;
      pcmChunks.push(buf.subarray(off, off + w3));
      off += w3;
    } else if (w0 === 0xfffffffd) {
      break;
    } else if (w0 === 0xffffffff) {
      throw new Error(`TTS error: ${new TextDecoder().decode(buf.subarray(off, off + w3))}`);
    } else {
      break;
    }
  }
  const totalBytes = pcmChunks.reduce((a, b) => a + b.length, 0);
  const wav = new Uint8Array(44 + totalBytes);
  const wv = new DataView(wav.buffer);
  const ws = (p: number, s: string) => {
    for (let i = 0; i < s.length; i++) wav[p + i] = s.charCodeAt(i);
  };
  ws(0, "RIFF");
  wv.setUint32(4, 36 + totalBytes, true);
  ws(8, "WAVE");
  ws(12, "fmt ");
  wv.setUint32(16, 16, true);
  wv.setUint16(20, 1, true);
  wv.setUint16(22, 1, true);
  wv.setUint32(24, sampleRate, true);
  wv.setUint32(28, sampleRate * 2, true);
  wv.setUint16(32, 2, true);
  wv.setUint16(34, 16, true);
  ws(36, "data");
  wv.setUint32(40, totalBytes, true);
  let pos = 44;
  for (const c of pcmChunks) {
    wav.set(c, pos);
    pos += c.length;
  }
  fs.writeFileSync(rawWav, wav);

  // Trim excessive silence, 48 kHz mono clean broadcast speech @ -15 LUFS
  run(
    [
      "ffmpeg",
      "-y",
      "-i",
      rawWav,
      "-af",
      "highpass=f=75,silenceremove=start_periods=1:start_silence=0.05:start_threshold=-45dB,areverse,silenceremove=start_periods=1:start_silence=0.08:start_threshold=-45dB,areverse,loudnorm=I=-15:TP=-1.5:LRA=8,apad=pad_dur=0.25",
      "-ar",
      "48000",
      "-ac",
      "1",
      "-c:a",
      "pcm_s16le",
      cleanWav,
    ],
    `norm_${ch.id}`
  );
  const dur = probeDuration(cleanWav);
  console.log(`      ${ch.id}.wav ready (${dur.toFixed(2)}s)`);
  return dur;
}

if (import.meta.main) {
  const manifest: Record<string, { durationSec: number; displayText: string; tag: string; titleZh: string; subEn: string }> = {};
  let total = 0;
  for (const ch of CHAPTERS) {
    const dur = await synthChapter(ch);
    total += dur;
    manifest[ch.id] = {
      durationSec: dur,
      displayText: toDisplayText(ch.narration),
      tag: ch.tag,
      titleZh: ch.titleZh,
      subEn: ch.subEn,
    };
  }
  fs.writeFileSync(`${AUDIO_DIR}/manifest.json`, JSON.stringify(manifest, null, 2));
  console.log(`\nAll 5 chapters synthesized! Total narration: ${total.toFixed(2)}s -> ${AUDIO_DIR}/manifest.json`);
}
