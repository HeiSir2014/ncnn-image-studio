# 3-Minute Tech Vlog Showcase: `ncnn` H3 Vulkan Quantization & One-Shot Transformation

> Full zero-Python, 100% local production pipeline running on a single 16 GB GPU (RTX 4070 Ti SUPER) using **C++17 (`ncnn-vulkan`) + Rust (`qwen3-tts-candle` / `qwenimage-quantize`) + Bun (TypeScript) + FFmpeg**.

[![Watch Full 1080P Showcase Vlog](./cover_16x9.webp)](https://www.bilibili.com/video/BV1VmkZzyEfQ/)

**Watch Full 1080P Video**: [📺 Bilibili (`BV1VmkZzyEfQ`)](https://www.bilibili.com/video/BV1VmkZzyEfQ/) · [▶️ YouTube (`rISsFNBH56E`)](https://youtu.be/rISsFNBH56E)

<details>
<summary>Embed Codes for Blogs / Docs Sites (Bilibili & YouTube iframe)</summary>

```html
<!-- Bilibili Embed -->
<iframe src="https://player.bilibili.com/player.html?bvid=BV1VmkZzyEfQ&high_quality=1&danmaku=0" width="100%" height="540" frameborder="0" allowfullscreen></iframe>

<!-- YouTube Embed -->
<iframe src="https://www.youtube.com/embed/rISsFNBH56E" width="100%" height="540" frameborder="0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture" allowfullscreen></iframe>
```

</details>

## Upstream Credits

This showcase and our quantization work stand on the shoulders of upstream open-source engineering:

- **[Tencent/ncnn](https://github.com/Tencent/ncnn)** — Clean, dependency-free C++ Vulkan inference framework.
- **[@nihui](https://github.com/nihui)** — Upstream `qwenimage-ncnn-vulkan` and `h3-ncnn-vulkan` Vulkan inference engines, on top of which we implemented `INT8 16×16×32` Cooperative Matrix + SmoothQuant (`Q4_SQ` / `Q8_SQ`) kernels and unified multi-engine orchestration in **ncnn-image-studio**.

## Quantization Highlights Featured in This Film

| Engine / Model | Official BF16/FP32 | Quantized (`ncnn-image-studio`) | Disk / VRAM Reduction | Speedup (RTX 4070 Ti SUPER 16 GB) |
| :--- | :---: | :---: | :---: | :---: |
| **MiniMax H3-Video** | ~206 GB | **24.29 GB** incremental (`Q4_SQ` DiT `9.99 GB`) | **-87%** | **1.43× – 1.51×** (`INT8 16×16×32` CoopMat, `100%` VRAM resident DiT) |
| **MiniMax H3-Image** | 93.5 ~ 119.6 GB | **31.67 GB** (`Q4_SQ` DiT `9.99 GB`) | **-66% ~ -74%** | **1.57× – 1.66×** (`2K` 6-step `~10.5s`) |
| **Qwen-Image-2.1** | ~29.0 GB | **3.84 GB** (`q4-sq`) / **6.51 GB** (`q8-sq`) | **-60% ~ -70%** | **2.04×** (`1024×1024` 8-step `9.88s`, SSIM `0.9834`) |
| **Z-Image-Turbo** | ~20.6 GB | **9.19 GB** (`Q8_0`) | **-55%** | Warm DiT **~2×** (`W8A8-INT8`) |

## Pipeline Architecture (5 Stages)

All scripts in this directory are directly reproducible from the repository root:

1. **[`storyboard.json`](./storyboard.json)** — Master 16-shot script, dual-anchor keyframe prompts, 7 lip-synced H3-Video clip specs (including dual-voice switch for the anthropomorphic cat transformation), and 9 cloned narration lines.
2. **[`01_tts_dubbing.ts`](./01_tts_dubbing.ts)** — Synthesizes the 9 screen/data-card narration tracks via local pure-Rust `qwen3-tts-candle` (`Qwen3-TTS-12Hz-1.7B-Base`) cloning the locked host voice master (`host_master_24k.wav`), followed by 48 kHz resampling and `-16 LUFS` loudness normalization.
3. **[`02_keyframes_and_ui.ts`](./02_keyframes_and_ui.ts)** — Generates pixel-locked 5-outfit studio keyframes (`Qwen-Image-2.1` multi-reference editing from empty-room & character anchors) plus 1080P benchmark cards and zero-privacy Studio UI captures.
4. **[`03_h3_batch_video.ts`](./03_h3_batch_video.ts)** — Runs persistent `h3-ncnn-vulkan --serve` with `models/h3-turbo4-q4sq` (`832×480` DiT 100% VRAM resident + `W4A8-INT8 16×16×32` CoopMat) and post-denoise `1.5×` FP16 3D Latent Upscaler (`1248×736 @ 24fps`) with per-clip `--reference-audio` lip-sync.
5. **[`04_birefnet_pip_alpha.ts`](./04_birefnet_pip_alpha.ts)** — Crops the lower desk edge and runs native `BiRefNet_dynamic` Vulkan FP16 matting + 3-frame temporal alpha smoothing to export lossless RGBA `qtrle` PiP overlays (no green screen required).
6. **[`05_compose_vlog.ts`](./05_compose_vlog.ts)** — Composes the final `1920×1080 @ 24fps` film (`outputs/showcase/ncnn_studio_vlog_3min.mp4`) with Lanczos 1080P upscaling, subtle sharpening & color grading, transparent bottom-right PiP, frame-accurate dual-layer ASS subtitles, and 3-bus sidechain-ducked audio mix, plus exports `./cover_16x9.webp`.

## Quick Reproduction

```bash
# 1. Synthesize 1.7B-Base cloned narration (requires local qwen3-tts-candle on :5001)
bun run docs/showcase/vlog_3min/01_tts_dubbing.ts

# 2. Generate pixel-locked keyframes & 1080P data cards
bun run docs/showcase/vlog_3min/02_keyframes_and_ui.ts

# 3. Batch-generate 7 lip-synced H3-Video clips (1248x736 via Q4_SQ + 1.5x 3D Latent Upscaler)
bun run docs/showcase/vlog_3min/03_h3_batch_video.ts

# 4. Extract transparent BiRefNet PiP overlays (requires local Studio server on :8787 or STUDIO_URL)
bun run docs/showcase/vlog_3min/04_birefnet_pip_alpha.ts

# 5. Compose final 1080P film & WebP cover
bun run docs/showcase/vlog_3min/05_compose_vlog.ts
```
