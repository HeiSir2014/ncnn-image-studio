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
    id: "ch1",
    tag: "01 · 工程自省",
    titleZh: "从 21% 到 2.05×：读完 Tela 后的桌面实验室复盘",
    subEn: "Desktop Lab Engineering Notes · Inspired by sfumato-ai/tela · 68.05s -> 31.0s GPU (2.20x)",
    seed: 101,
    narration:
      "哈喽大家好，欢迎回到桌面实验室。前不久我们把零 Python 的 {H3|H 三} 视频引擎做到比 ComfyUI 快两成，本来觉得还不错。直到认真读完开源项目 Tela 的实现，才发现人家已经跑到近两倍，差距其实就在我们自己的代码里。今天做一期诚实的工程复盘：怎么老老实实向同行学习，把单卡十六 GB 的 {1080P|一零八零 P} 纯 {GPU|G P U} 耗时从六十八秒压到三十一秒，顺便把踩过的坑也摊开来聊。",
  },
  {
    id: "ch2",
    tag: "02 · DiT 提速拆解",
    titleZh: "内核融合 + 动态稀疏路由：把 40.79s 压进 16.76s",
    subEn: "DiT 40.79s -> 16.76s (2.43x) · H3QuantFFN + BM128 + Spark Top-20% (720p 1.81x) + Optional 2D-DCT",
    seed: 202,
    narration:
      "先拆最吃时间的 {DiT|D I T} 主干。我们把 {FFN|F F N} 五步算子焊进一条融合管线，给 {W4A8|W 四 A 八} 量化矩阵加上 {L2|L 二} 分块{重|崇}排、位运算解包与八路大瓦片；接着借鉴 Tela 的思路，在 SageAttention 内部直接嵌入了动态前两成稀疏路由 Spark，以及可选的正交二维 {DCT|D C T} 光谱追踪。看 {720P|七二零 P} 实机划像：Spark 把单步从十三点四秒压到七点三八秒，画面依然稳健；叠加光谱追踪后，六步 {DiT|D I T} 从四十点八秒降到十六点八秒，而且这两个提速挡位默认关闭，留给大家按需选择。",
  },
  {
    id: "ch3",
    tag: "03 · RelayVSR 无损深挖",
    titleZh: "3.70× 与 2.38× 背后：五轮二分守住 PSNR = inf",
    subEn: "RelayVSR Wan 9.91s -> 2.66s (3.70x) · Flash 9.17s -> 3.79s (2.38x) · 5-Round Bisect PSNR = inf",
    seed: 303,
    narration:
      "真正让我们意外的，反而是原本不起眼的 RelayVSR 两倍超分。把卷积展平搬上显卡、把旋转量化塞进共享内存，再配合双槽异步 {DMA|D M A} 与磁盘预热，Wan 单步从九点九秒直接掉到二点六六秒，快了三点七倍；Flash 解码也从九点二秒降到三点七九秒。更让我们踏实的是，这五项内核改动逐轮二分校验，和原版比全部是逐比特零误{差|插}、{PSNR|P S N R} 无穷大。",
  },
  {
    id: "ch4",
    tag: "04 · 排雷与克制",
    titleZh: "跨厂商稳得住，才算真正的工程过关",
    subEn: "Cross-Vendor Hardening · FP32-FMA SIMT NaN Fix · AMD Wave32 · P0 vk_runtime Cleanup",
    seed: 404,
    narration:
      "当然，写快容易，写稳其实挺难。当我们强行关掉张量核、去测非 CoopMat 显卡的回退路径时，视频解码直接爆出非有限值报错。一查才发现，老版 {SIMT|S I M T} 着色器用半精度累加，一碰到宽动态范围就会溢出。我们老老实实改成纯单精度乘加，补上 AMD 三十二路子群适配，还停下来把五处分散缓存收口成统一设备层。只在一张卡上跑分快不算本事，跨厂商都稳得住才算过关。",
  },
  {
    id: "ch5",
    tag: "05 · 同屏实测与致谢",
    titleZh: "站在开源巨人的肩膀上，继续老老实实打磨",
    subEn: "Same 16GB GPU · 103.46s ComfyUI vs ~50.5s E2E (31.0s GPU) · Thanks to Open-Source Peers",
    seed: 505,
    narration:
      "最后看同一张四零七零 Ti Super、同首帧同声线的 {1080P|一零八零 P} 实机对比：ComfyUI 全程约一百零三秒，现在我们的零 Python 引擎纯 {GPU|G P U} 三十一秒、端到端约五十点五秒，显存仍稳在十一 GB 零换页。这份进步离不开 Tela、ncnn、nihui、SageAttention 与 ComfyUI 社区的开源积淀。代码与基准都已公开，欢迎各位同行继续挑刺，一起把端侧视频引擎做得更扎实。下期见！",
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
