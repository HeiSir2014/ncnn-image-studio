<div align="center">

# ncnn-image-studio

[简体中文](README.md) | **English**

**Zero-Python Full-Stack Local AI Image, Super-Resolution, Cutout, Audio-Synced Video & Voice Studio for Consumer Vulkan GPUs**

`C++17 (ncnn-vulkan · INT8 CoopMat)` · `Rust (napi-rs · SmoothQuant · Candle)` · `Bun (TypeScript)` · `Tauri v2`

[Studio Monorepo](https://github.com/HeiSir2014/ncnn-image-studio) ·
[h3-ncnn-vulkan](https://github.com/HeiSir2014/h3-ncnn-vulkan) ·
[h3image-ncnn-vulkan](https://github.com/HeiSir2014/h3image-ncnn-vulkan) ·
[qwenimage-ncnn-vulkan](https://github.com/HeiSir2014/qwenimage-ncnn-vulkan) ·
[flux3-ncnn-vulkan](https://github.com/HeiSir2014/flux3-ncnn-vulkan) ·
[ideogram-ncnn-vulkan](https://github.com/HeiSir2014/ideogram-ncnn-vulkan) ·
[zimage-ncnn-vulkan](https://github.com/HeiSir2014/zimage-ncnn-vulkan) ·
[kandinsky-sr-ncnn-vulkan](kandinsky-sr-ncnn-vulkan/) ·
[qwen3-tts-candle](https://github.com/HeiSir2014/qwen3-tts-candle) ·
[Codec-Native H3 Paper](docs/codec-native-h3/README.en.md) ·
[Latest Releases](https://github.com/HeiSir2014/ncnn-image-studio/releases)

<img src="docs/showcase/qwen_02_studio_poster.webp" alt="NCNN IMAGE STUDIO — Zero-Python Consumer-GPU Image & Video Studio" width="92%" />

</div>

> On a single **8–16 GB consumer GPU** (or Apple Silicon unified memory) with **0 MiB RAM/PCIe paging**, generate **2K/4K cinematic stills & multi-ref edits**, **1-step Kandinsky-SR in-place refinement & 2×/4× upscaling**, **single-take 20s true 1080P (`1920×1088`) up to 2-minute (2,895f) $O(1)$-VRAM 48kHz audio-synced videos**, **zero-FFmpeg voice cloning**, and **`< 3ms` live denoising previews** completely offline.

### 🧩 Zero-Python Native Engine Matrix

| Engine / Module | Modality & Role | Quantization & Key Accelerations | Min VRAM | Highlights |
| :--- | :--- | :--- | :---: | :--- |
| **[Qwen-Image-2.1](https://github.com/HeiSir2014/qwenimage-ncnn-vulkan)** | Flagship T2I / 1–10 Ref Edit / Bilingual Typography / ControlNet / LoRA | `Q8_SQ` / `Dynamic Q4_SQ` · `W8A8/W4A8` INT8 CoopMat · `QwenSageAttention` · KIVI KV | 8 GB | `~4.3s` 4-step, `13.36s` warm 8-step edit, LAN Split TE+DiT |
| **[FLUX.3 Image Klein (5.6B)](https://github.com/HeiSir2014/flux3-ncnn-vulkan)** | Photorealistic Portraits / 1K–4K Pyramid / Up to 10-Ref Edit | `Q8_SQ` / `Q4_SQ` · 12-in-1 `Flux3QkvRopeSwiGLU` · `Flux3SageAttention` · `TaylorSeer` | 8–12 GB | **`9.60s`** 12-step `1024²` on RTX 3060 12G, LAN Split TE+DiT |
| **[Ideogram 4.6](https://github.com/HeiSir2014/ideogram-ncnn-vulkan)** | Full-Page Bilingual Typography / Full-Body Portraits / Seamless Relighting Edit | Native `Q8_SQ` (`8.08 GB` 100% resident) · `W8A8-INT8` CoopMat · 13-Layer Qwen3-VL Tap · Pure C++17 `Diff Snapback` | 12–16 GB | 12-step `3.15–4.2s/step` zero-paging; DeepSeek Flash native minified JSON captions achieve zero-gibberish 80-char bilingual posters |
| **[MiniMax H3-Image](https://github.com/HeiSir2014/h3image-ncnn-vulkan)** | 2K (`1920×1088`) Cinematic Stills & Coarse-to-Fine Refinement | Direct INT8 `Pure Q8_SQ` (`18.74 GB`) / `Direct Q4_SQ` (`9.99 GB`) · Offline 6-Step `H3FIXED` Bank · BF16 CoopMat VAE | 12–16 GB | `10.5–13.8s` 2K, eliminates double-quantization artifacts, shares TE/Vision natively with H3-Video |
| **[Z-Image-Turbo](https://github.com/HeiSir2014/zimage-ncnn-vulkan)** | Lightweight Fast Concept Art & 4MP (`2048×2048`) | `Q8_0` (`9.19 GB`) · `W8A8-INT8` CoopMat | 8 GB | Fast generation, 100% resident up to 4MP on 16 GB GPU |
| **[Kandinsky-ImageSR-2.0-Flash (2B)](kandinsky-sr-ncnn-vulkan/)** | **Model-Agnostic 1-Step Refinement (`×1`) & `×2`/`×4` Upscaling** | `Q8_SQ` (`2.3 GB`, `avg_cos=0.99994`) · `31×31` NA2D FlashAttention · Hann Tiled VAE · Wavelet Color | 8 GB | $O(N)$ linear VRAM up to `8MP` zero OOM; **in-place gallery/lightbox SR + split curtain + `2×` zoom** |
| **[MiniMax H3-Video + RelayVSR 2×](https://github.com/HeiSir2014/h3-ncnn-vulkan)** | T2VA / FL2VA / Ref2VA 48kHz Audio-Synced Video & Minute-Scale Takes | Native `Q4_SQ (0=5)` · `128×128 8-warp` · `H3QuantFFN` · `Spark Top-20%` · `2D-DCT Spectral` · `VaeFused` · Codec-Native DPB/CTU/GOP | 8–16 GB | 16 GB 1080P 73f **`~50.5s` E2E (`31.0s` GPU) — `2.05×` faster than ComfyUI `103.46s`**; true 2-min 1080P |
| **[Qwen3-TTS](https://github.com/HeiSir2014/qwen3-tts-candle) & BiRefNet_dynamic** | Pure-Rust TTS / Voice Cloning / VoiceDesign & Vulkan Smart Cutout | Rust Candle (CUDA/Metal/CPU) · Static Opus/MP3 · FP16 ncnn Cutout | 4 GB | Zero-FFmpeg native Opus (`11.6×` smaller), `{display\|spoken}` polyphones, `~165ms` cutout |

---

## 🎬 Showcase (RTX 4070 Ti SUPER 16 GB · 100% Local Zero-Python)

### 1. Codec-Native H3: $O(1)$-VRAM 20s True 1080P & 2-Minute HD Single-Take Breakthrough

> Brings four core H.265/AV1 codec primitives into pretrained video DiT latent space **100% training-free**: **Dual-Slot DPB** (immutable Slot-0 ID-LTP + beat-refreshed Slot-1 Scene-LTP + STR), **Variance-Preserving CTU Skip** (`1.86×` per skipped step), **GOP I/B Temporal Pyramid with 24-ch Bidirectional MV Warping** (`2.11×` Stage-1 / `1.40×` end-to-end on fast action), plus **Chunked Audio VAE**, **Chunked RelayVSR 2×**, and atomic **GOP Checkpointing**. Read the full paper & ablations: [📄 Technical Paper (Markdown)](docs/codec-native-h3/README.en.md) · [🌐 Interactive Visualizer (HTML)](docs/codec-native-h3/index.en.html).

**1. True 2-Minute 1080P (`1920×1088` · `120.625s` / `2,895f` / 85 GOPs / Timed `Ns:` Beats + A3 Post-Action Lock · Constant `11,170 MiB` DiT VRAM, 0 PCIe Swap, 0 Action Loops, 100% Sharp Faces)** · [🎬 Download / Watch Full Video (`167.4 MB WebM`)](https://github.com/HeiSir2014/ncnn-image-studio/releases/download/v0.9.1/kyoto_2min_1920x1088_flagship.webm) · [🎬 Architecture Deep-Dive Showcase (`1080P MP4`)](https://github.com/HeiSir2014/ncnn-image-studio/releases/download/v0.9.1/codec_native_h3_showcase_1080p.mp4)

<img src="docs/codec-native-h3/assets/exp4_kyoto_2min_12grid.png" alt="True 2-Minute 1080P 2895-Frame 12-Frame Chronological Grid" width="96%" />

> t=0s–10s Kyoto lantern eaves opening → t=21s single clean shoji door entry (0 loops) → t=35s–50s single indoor tea pour & razor-sharp close-up sipping → t=60s–95s misty garden veranda & golden-screen calligraphy desk → t=105s–116s lantern corridor finale with 100% identity & floral kimono closure across all 85 GOPs via immutable Slot-0 ID-LTP.

**2. 20-Second True 1080P (`1920×1088` · Base `960×544` + `RelayVSR 2x` · Constant `11,163 MiB` DiT VRAM)** · [🎬 Download / Watch Full Video (`30.0 MB WebM`)](https://github.com/HeiSir2014/ncnn-image-studio/releases/download/v0.9.1/kyoto_20s_1920x1088.webm)

<img src="docs/codec-native-h3/assets/exp3_kyoto_20s_1080p_grid.png" alt="20-Second 1920x1088 True 1080P 6-Frame Grid" width="96%" />

<details>
<summary><b>▶️ Expand 4 classic 20s inline demos (Battle Mech / 1971 Car Chase / Falcon Dive / Flower Shop)</b></summary>

**1. 180m Battle-Damaged Red Mech vs. Quadruped Kaiju (`mech-at-the-intersection` · 20s zero drift)**

https://github.com/user-attachments/assets/2a11c83a-a8bd-4279-afd2-3ac7d4fc0db7

**2. 1971 San Francisco Daytime Car Chase (`seventies-car-chase` · 35mm film)**

https://github.com/user-attachments/assets/79c9024b-4274-494e-9b61-9efcf255d8c6

**3. Peregrine Falcon Sunrise Dive into Street Market (`falcon-market-dive` · FPV one-take)**

https://github.com/user-attachments/assets/ee672f66-7ba5-49a6-bc5a-48685eeeee72

**4. Chinese Morning Flower Shop One-Take (`flower-shop-walk` · consistent face, coat & peonies)**

https://github.com/user-attachments/assets/0e9bf0ef-e922-472a-8edd-f4bfd77d3f6c

</details>

### 2. Full-Length 1080P Productions (YouTube & Bilibili)

- **Zero-Python Vulkan MiniMax-H3 + RelayVSR 2×: 2.05× Faster Than ComfyUI at 1080P on a Single 16 GB GPU (2m Engineering Retrospective)**: [📺 Bilibili](https://www.bilibili.com/video/BV1XdSjzkEJy/) · [📂 Reproducible Scripts](docs/showcase/h3_2x_comfyui/)
- **MiniMax H3-Video Quantization Tech Vlog (3m · 5-Outfit Snap Transformation)**: [▶️ YouTube](https://youtu.be/rISsFNBH56E) · [📺 Bilibili](https://www.bilibili.com/video/BV1VmkZzyEfQ/) · [📂 Open-Source Scripts & Storyboard](docs/showcase/vlog_3min/README.md)
- ***Snowy Night Sword Duel* (20-Shot 60s Xianxia Short Film)**: [▶️ YouTube](https://youtu.be/KaniSNNxAP8) · [📺 Bilibili](https://www.bilibili.com/video/BV1H8kdzEEFx/) · [📂 Script](docs/showcase/xianxia_60s.json)
- **4-Genre Cinematic Showreel (24s · 8 Shots)**: [▶️ YouTube](https://youtu.be/Yehbt8oLFCQ) · [📺 Bilibili](https://www.bilibili.com/video/BV1JYkdzjEU7/) · [📂 Manifest](docs/showcase/manifest.json)

### 3. Ideogram 4.6: Native `Q8_SQ` Full-Page Bilingual Typography & Seamless Relighting Edit

> **100% VRAM resident on 16 GB GPUs (`8.08 GB` DiT, zero paging) · 12 steps @ `3.21 s/step` · No 840 MB Magic Prompt LoRA required**. Paired with Studio's built-in **DeepSeek Flash native minified JSON Caption engine** (`compositional_deconstruction` for T2I, `instruction_caption` for editing), Ideogram 4.6 achieves **100% zero-typo, zero-blur, zero-gibberish** across dense 80-character bilingual posters at `896×1344` and pixel-locked identity preservation with physical relighting on reference edits:

| Editorial Fashion Cover (`832×1248` · `79.1 s`) | Chinese Xuan-Paper Magazine (`896×1344` · `72.7 s` · Crisp Micro Footer) |
| :---: | :---: |
| <img src="docs/showcase/ideogram_01_fashion_poster.webp" alt="Ideogram 4.6 Fashion Poster" height="360" /> | <img src="docs/showcase/ideogram_02_zh_magazine.webp" alt="Ideogram 4.6 Chinese Editorial Magazine Cover" height="360" /> |
| **80-Char Bilingual Tech Poster (`896×1344` · `70.4 s` · Zero Gibberish)** | **Reference Image Relighting Edit (`768×1344` · `81.5 s` · Before → After)** |
| <img src="docs/showcase/ideogram_03_zh_tech_poster.webp" alt="Ideogram 4.6 80-Char Bilingual Tech Poster" height="360" /> | <img src="docs/showcase/ideogram_04_edit_relight.webp" alt="Ideogram 4.6 Reference Image Relighting Edit" height="360" /> |

<details>
<summary><b>🖼️ Expand Additional Image Engine Gallery (H3-Image 2K / Qwen-Image-2.1 / Z-Image-Turbo)</b></summary>

#### MiniMax H3-Image (2K `1920×1088` Coarse-to-Fine + 2D Latent Upscaler)

| Noir Detective (`seed=101`) | Xianxia Swordswoman (`seed=202`) |
| :---: | :---: |
| <img src="docs/showcase/h3img_01_noir.webp" alt="Noir Detective" width="100%" /> | <img src="docs/showcase/h3img_02_xianxia.webp" alt="Xianxia Swordswoman" width="100%" /> |
| **Rainy Emotional Drama (`seed=303`)** | **Hard Sci-Fi Explorer (`seed=404`)** |
| <img src="docs/showcase/h3img_03_drama.webp" alt="Emotional Drama" width="100%" /> | <img src="docs/showcase/h3img_04_scifi.webp" alt="Hard Sci-Fi" width="100%" /> |

#### Qwen-Image-2.1 (Bilingual Typography) & Z-Image-Turbo (Fast Concept Art)

| Qwen-Image-2.1 Poster (`896×1280`) | Z-Image-Turbo Cyber Rain (`1024×1024`) | Z-Image-Turbo Immortal Peaks (`1024×1024`) |
| :---: | :---: | :---: |
| <img src="docs/showcase/qwen_01_xianxia_poster.webp" alt="Xianxia Poster" height="260" /> | <img src="docs/showcase/zimg_01_cyber_alley.webp" alt="Cyber Alley" height="260" /> | <img src="docs/showcase/zimg_02_immortal_peaks.webp" alt="Immortal Peaks" height="260" /> |

</details>

---

## 🚀 Quick Start (3 Steps, Zero Python)

### Prerequisites
- **Runtime**: [Bun](https://bun.sh/) `>= 1.2` (no Python, Conda, or CUDA Toolkit required)
- **GPU Driver**: Vulkan 1.3 capable driver (NVIDIA RTX 20/30/40/50, AMD RDNA2/3/4, Intel Arc, or Apple Silicon)
- **Optional**: `ffmpeg` in `PATH` for multi-shot video concatenation & post-processing

### Option A: One-Command Setup (Recommended)

```bash
# 1. Clone the repository
git clone https://github.com/HeiSir2014/ncnn-image-studio.git
cd ncnn-image-studio

# 2. Download prebuilt native binaries (bin/) + quantized Qwen-Image-2.1 starter pack (models/)
bun run setup

# 3. Launch Studio WebUI & OpenAI-compatible API (http://127.0.0.1:8787)
bun start
```

### Option B: Manual Deployment from GitHub Releases

1. Download the platform archive from [Releases](https://github.com/HeiSir2014/ncnn-image-studio/releases) (e.g. `ncnn-image-studio-native-win32-x64.zip`).
2. Extract all native files (`qwenimage_c.dll`, `flux3_c.dll`, `ideogram_c.dll`, `zimage_c.dll`, `h3image_c.dll`, `h3-ncnn-vulkan.exe`, `kandinsky-sr-ncnn-vulkan.exe`, `tts-server.exe`, `qwenimage_native.node`, etc. — `.so`/`.dylib`/extensionless binaries on Linux/macOS) into `bin/`.
3. Place converted models under `models/` and run `bun start`.

### Option C: 🤖 One-Click AI Agent Setup & Original `.safetensors` Conversion Prompt

> Using **Claude Code / Antigravity / Cursor / Codex**? Paste the prompt below directly into your AI Agent (replace `<LOCAL_SAFETENSORS_DIR>` with your ComfyUI / HuggingFace raw weights folder, or leave blank to pull the starter pack):

```text
Please set up ncnn-image-studio on this machine (strictly zero-Python Vulkan stack), convert my original-precision safetensors weights if present, and run a smoke test:
1. Environment check: verify GPU/VRAM (nvidia-smi or Vulkan 1.3 info), Bun (>=1.2), and Rust/Cargo (only needed for local safetensors conversion). Do NOT install Python, PyTorch, or Conda.
2. Clone & fetch prebuilt binaries: if not already in the repo, run `git clone https://github.com/HeiSir2014/ncnn-image-studio.git && cd ncnn-image-studio`, then run `bun run setup` to populate `bin/` and starter weights.
3. Convert raw safetensors (optional, my local raw weights dir: <LOCAL_SAFETENSORS_DIR>):
   - If Qwen-Image-2.1 raw safetensors exist (DiT / VAE / Qwen3-VL-8B), run `cargo run --release --manifest-path tools/qwenimage-convert/Cargo.toml -- --dit <dit> --vae <vae> --text-encoder <te> --dit-quant q4 --te-quant q4 --out models/qwenimage21-q4` (append `--lora <lora>:1.0` if merging a 4-Step LoRA).
   - If FLUX.3 Image Klein raw safetensors exist, run `cargo run --release --manifest-path tools/flux3-convert/Cargo.toml -- --src <flux3_src_dir> --out models/flux3-klein-q8sq --quant q8sq --te-quant q4` (or `--quant q4sq` for 8–12 GB GPUs).
   - If Ideogram 4.6 raw safetensors exist (DiT, Qwen3-VL-8B & Flux2 VAE; no Magic Prompt LoRA needed), run `cargo run --release --manifest-path tools/ideogram-convert/Cargo.toml -- --src <ideogram_src_dir> --out models/ideogram-4.6-q8sq --dit-quant q8sq --te-quant q4sq` (`14.26 GB` total, `8.08 GB` DiT).
   - If Kandinsky-ImageSR-2.0-Flash 2B raw safetensors exist (with `transformer/` and `vae/`), run `cargo run --release --manifest-path tools/kandinsky-sr-convert/Cargo.toml -- -i <ksr_src_dir> -o models/kandinsky-sr-2b-q8sq --quant q8sq` (~5s, outputs `2.3 GB`).
   - If MiniMax H3-Video raw safetensors exist (FL2VA / Ref2VA / Video VAE / Audio VAE), run `cargo run --release --manifest-path tools/h3video-convert/Cargo.toml -- --fl2va <fl2va> --ref2va <ref2va> --video-vae <vvae> --audio-vae <avae> --h3image-dir models/h3image-q4sq --dit-quant q4 --vae-quant q4 --out models/h3-turbo8` (append `--fl2va-lora` / `--ref2va-lora` for Turbo/Pika LoRAs), then offline-bake native Q4_SQ (0=5) via `bin/h3-ncnn-vulkan -m models/h3-turbo8 --export-q4sq models/h3-turbo8-q4sq`.
   - If RelayVSR 2x safetensors exist (`relayvsr_x2_lightx2v_int8_convrot.safetensors` & `relayvsr_flash_vae_x2_fp32.safetensors`), copy them directly into `models/relayvsr/` (no conversion needed).
4. Start & verify: launch `bun start` (http://127.0.0.1:8787), check `GET /v1/models` to confirm all engines are online, and if H3-Video is ready run `bin/h3-ncnn-vulkan -m models/h3-turbo8-q4sq -p "smoke test" -s 768,448 -f 73 -l 9 --estimate-memory` to confirm 100% VRAM residency.
```

### Recommended `models/` Directory Layout

```text
models/
├── loras/                                          # Runtime hot-loaded LoRAs (auto-discovered by GET /v1/loras)
│   ├── Qwen-Image-2.1-Fun-Acc-4Step.safetensors    # 4-Step acceleration LoRA
│   └── ...                                         # Custom style / photography LoRAs (.safetensors)
├── qwenimage21-q4-base-4step/                      # Qwen-Image-2.1 4-Step primary generator
├── qwenimage21-q8-turbo/                           # Qwen-Image-2.1 8-Step Turbo (Q8_SQ / W8A8-INT8)
├── flux3-klein-q8sq/                               # FLUX.3 Klein 5.6B high-fidelity (Q8_SQ DiT + Qwen3-VL-4B TE; or flux3-klein-q4sq/)
├── ideogram-4.6-q8sq/                              # Ideogram 4.6 full-page typography & relighting edit (14.26 GB: 8.08 GB Q8_SQ DiT + Q4_SQ 13-layer TE + Flux2 VAE)
├── kandinsky-sr-2b-q8sq/                           # Kandinsky-ImageSR-2.0-Flash 2B super-resolution (Q8_SQ 2.3 GB)
├── z-image-turbo/                                  # Z-Image-Turbo 9-Step fast photorealism
├── h3image-direct-q8sq/                            # MiniMax H3-Image 2K Pure Q8_SQ (18.74 GB DiT + shared text_encoder / vision; or h3image-q4sq/)
├── h3-turbo8-v12-q8sq/                             # MiniMax H3-Video 8-Step dual-mode Q8_SQ (fl2va v1.2 + ref2va v1.1; or h3-turbo8-q4sq/)
├── h3-pika6-direct-q8sq/                           # MiniMax H3-Video Pika 6-Step native Q8_SQ / Q4_SQ fast Ref2VA
├── relayvsr/                                       # RelayVSR 2x raw safetensors (drop-in, no conversion needed)
│   ├── relayvsr_x2_lightx2v_int8_convrot.safetensors
│   └── relayvsr_flash_vae_x2_fp32.safetensors
├── qwen3-tts/                                      # Qwen3-TTS 0.6B / 1.7B weights (Base / CustomVoice / VoiceDesign)
└── birefnet-dynamic/                               # BiRefNet_dynamic Vulkan smart cutout
```

### Converting Original-Precision `.safetensors` (Pure Rust, Zero Python)

```bash
# 1) Qwen-Image-2.1 (BF16/FP8 safetensors -> ncnn Q4 + optional offline LoRA merge)
cargo run --release --manifest-path tools/qwenimage-convert/Cargo.toml -- \
  --dit /path/to/qwen_image_2.1_bf16.safetensors \
  --vae /path/to/qwen_image_vae.safetensors \
  --text-encoder /path/to/qwen_3_vl_8b_bf16.safetensors \
  --dit-quant q4 --te-quant q4 \
  --lora models/loras/Qwen-Image-2.1-Fun-Acc-4Step.safetensors:1.0 \
  --out models/qwenimage21-q4-base-4step

# 2) Ideogram 4.6 (BF16/FP8 safetensors -> 14.26 GB: 8.08 GB Q8_SQ DiT + 5.86 GB Q4_SQ 13-layer Qwen3-VL-8B + Flux2 VAE)
# No 840 MB Magic Prompt LoRA required (Studio DeepSeek Flash emits native minified JSON captions)
cargo run --release --manifest-path tools/ideogram-convert/Cargo.toml -- \
  --src /path/to/ideogram-4.6-src \
  --out models/ideogram-4.6-q8sq \
  --dit-quant q8sq --te-quant q4sq

# 3) FLUX.3 Image Klein 5.6B (recommended Q8_SQ for portrait fidelity; use --quant q4sq on 8-12 GB GPUs)
cargo run --release --manifest-path tools/flux3-convert/Cargo.toml -- \
  --src /path/to/flux3-klein-src \
  --out models/flux3-klein-q8sq \
  --quant q8sq --te-quant q4

# 4) Kandinsky-ImageSR-2.0-Flash 2B (4.65s: 4.04 GB BF16 + FLUX.1 16ch VAE -> 2.3 GB Q8_SQ, avg_cos = 0.99994)
cargo run --release --manifest-path tools/kandinsky-sr-convert/Cargo.toml -- \
  --input /path/to/kandinsky-sr-2b-src \
  --output models/kandinsky-sr-2b-q8sq \
  --quant q8sq

# 5) MiniMax H3-Video (raw safetensors -> ncnn -> native Q4_SQ (0=5) offline bake)
cargo run --release --manifest-path tools/h3video-convert/Cargo.toml -- \
  --fl2va /path/to/h3_fl2va_bf16.safetensors \
  --ref2va /path/to/h3_ref2va_bf16.safetensors \
  --video-vae /path/to/h3_video_vae.safetensors \
  --audio-vae /path/to/h3_audio_vae.safetensors \
  --h3image-dir models/h3image-q4sq \
  --dit-quant q4 --vae-quant q4 \
  --fl2va-lora /path/to/h3_turbo8_lora.safetensors --lora-scale 1.0 \
  --out models/h3-turbo8
bin/h3-ncnn-vulkan -m models/h3-turbo8 --export-q4sq models/h3-turbo8-q4sq
# RelayVSR 2x: drop both official .safetensors directly into models/relayvsr/ (no conversion required)

# 6) MiniMax H3-Image & Z-Image-Turbo converters
cargo run --release --manifest-path tools/h3image-convert/Cargo.toml -- --help
cargo run --release --manifest-path tools/zimage-convert/Cargo.toml -- --help
```

---

## 🖥️ Standalone Tauri v2 Desktop Client & 🧊 3D Box Stage

- **Native Desktop App ([`desktop/`](desktop/README.md))**: Reuses `server/ui/` directly (zero duplicate frontend), automatically launches a local loopback server (`127.0.0.1`, **no login token required**), includes a live bottom GPU VRAM/temperature/utilization bar, and one-click local `outputs/` folder access.
  ```bash
  cd desktop && bun install && bun run dev   # Dev preview
  bun run build                              # Build native installer
  ```
- **Interactive 3D Box Stage (`🧊 3D 舞台`)**: Powered by Three.js with `OrbitControls` & `TransformControls` (`W`/`E`/`R`/`Del`), drag-and-drop free `.glb`/`.gltf` model import (Poly Pizza / Poly Haven / local, auto-scaled & floor-aligned), **DeepSeek natural-language 3D scene builder** (`POST /api/3dbox/generate-scene`), and one-click export to **ControlNet Depth** or **Edit Reference**.
- **Built-in Local Settings UI (`⚙️ 设置`)**: Configure DeepSeek / OpenAI-compatible LLM API Key, Base URL, and model right in the UI — persisted to local `server/.env` and applied immediately without restart.

---

## ⚡ INT8 `16×16×32` CoopMat + SmoothQuant Benchmarks (RTX 4070 Ti SUPER 16 GB)

| Engine | Quantization | Weight Size | Warm DiT Time | Speedup | Quality / VRAM Impact |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Qwen-Image-2.1** (1024×1024, 8-step) | `Q8_SQ` (W8A8 INT8) | `6.51 GB` | **`9.88 s`** | **2.04×** vs Q4_1 | SSIM `0.9834` / PSNR `34.54 dB` |
| **Qwen-Image-2.1 Edit** (`1024×1024`, 1-Ref, 8-step, `v0.8.1`) | `Q4_SQ` DiT + `Q4_SQ` TE + Full Fusion + SageINT8 | `4.1 GB` DiT + `4.6 GB` TE | **`13.36 s`** (warm L1) / **`29.71 s`** (cold) | **4.0×** warm / **2.17×** cold | Dark-scene `PSNR 28.58 dB` / `SSIM 0.868` (`ΔYAVG < 0.6%`), 0 eviction on 16GB |
| **Qwen-Image-2.1** (1024×1024, 4-step LoRA) | `Q8_SQ` | `6.51 GB` | **`~4.3 s`** | **1.68×** vs Q4_1 | Crisp details & hands |
| **Qwen-Image-2.1** (1024×1024, 8-step) | `Dynamic Q4_SQ` (4.26 bpw) | `3.84 GB` | **`12.11 s`** | **1.45×** vs Q4_1 | PSNR `26.77 dB` (> Q4_1 `25.54 dB`) |
| **MiniMax H3-Video** (960×544, 56f, 8-step) | `Q4_SQ` / Direct `Q8_SQ` + Paged Retention | `9.99 GB` / `18.74 GB` | **`59.93 s`** (`Q4_SQ`) / **`35.9–37.7 s` DiT** (`4.86–4.99 s/step`, `Q8_SQ`) | **1.43×–2.37×** | `Q4_SQ` VRAM -2.34 GB; `Q8_SQ` paged block retention `-16%` (`PSNR=inf`), `fl2va v1.2 + ref2va v1.1` |
| **MiniMax H3-Video 1080P** (`1792×1024`, 73f, Pika 6-step + RelayVSR 2x) | Native `Q4_SQ` + `BM128` + `H3QuantFFN` + `Spark 0.2` + `Spectral on` + Async RelayVSR | `10.1 GB` DiT | **`~50.5 s` E2E (`31.0 s` GPU)** (DiT `16.76s` + VAE `7.9s` + Wan `2.66s` + Flash `3.79s`) | **`2.05×` faster than ComfyUI `103.46s` (`2.20×` GPU speedup)** | **`11.0 GiB` DiT VRAM (0 PCIe swap)** · bit-exact Wan/QuantGemm `PSNR inf` |
| **Codec-Native H3 CTU / GOP I/B** (`768×448`, 90f, 8-step) | Variance-Preserving CTU (`0.70`) / GOP-4 + 24-ch MV Warp | Zero extra weights | **`35.64 s`** (CTU) / **`34.41 s`** (GOP-4) | **`1.86×` / `2.11×` step** · **`1.40×` total** | Zero seams, zero extra limbs on fast tracking action (`24.4 ms` MV warp) |
| **Codec-Native H3 Minute-Scale 1080P** (`20s` / `2m 1920×1088`) | Dual-Slot DPB + A3 Lock + Timed `Ns:` + GOP-4 + Chunked Audio/VSR | `270` LTP tokens | `38.2 s/GOP` (20s) · `33.3–36.0 s/GOP` (2m, 85 GOPs) | **VRAM $O(T^2) \to O(1)$** | **`11,170 MiB` DiT VRAM** · 0 Loops · 100% Sharp Faces · Chunked VSR `~6.8 GB` |
| **MiniMax H3-Image** (2K `1920×1088`, 6-step) | Direct `Q4_SQ` / `Pure Q8_SQ` | `9.99 GB` / `18.74 GB` | **`10.54–11.16 s`** (`Q4_SQ`) / **`11.66–13.76 s`** (`Q8_SQ`) | **1.57×–1.66×** | Direct genuine-INT8 `Pure Q8_SQ` eliminates 4-bit FFN small-face/eye distortion |
| **Ideogram 4.6** (`832×1248` / `896×1344` / `768×1344`, 12-step) | Native `Q8_SQ` (`W8A8-INT8` CoopMat) | **`8.08 GB`** DiT (`14.26 GB` total) | **`40.1 s` DiT** (`3.21 s/step` · VAE `1.36 s`) · `70.4 s` 80-char poster · `81.5 s` edit | **Zero-paging 100% resident** | 80-char bilingual poster **100% zero typos / zero gibberish**; pixel-locked relighting edits |
| **FLUX.3 Klein 5.6B** (`1024×1024`, 12-step, RTX 3060) | `Q4_SQ` / `Q8_SQ` + SageINT8 + TaylorSeer | `3.8 GB` / `5.8 GB` DiT | **`9.60 s`** | **11.67×** vs baseline | PSNR `24.69 dB` · 2K/4K pixel-space pyramid |
| **Kandinsky-ImageSR-2.0-Flash 2B** (`1-step` SR) | `Q8_SQ` (`W8A8-INT8` CoopMat + `31×31` NA2D) | **`2.30 GB`** total | **RTX 3060 `2MP ×1` DiT `8.00s` (`33.7s` cold total)** · **Apple M4 `736×1280 ×1` `19.0s` / `×2 (3.77MP)` `77.9s`** | **$O(N)$ linear VRAM** | **`avg_cos = 0.99994`** + 5-level wavelet color · `8MP` zero OOM |
| **Z-Image-Turbo** (1024×1024, 8-step) | `W8A8-INT8` + SQ | — | **~2× faster** | **~2.0×** | SSIM `0.9205` |

### `h3-ncnn-vulkan` vs `ComfyUI --sage` Apples-to-Apples 1080P Benchmark (RTX 4070 Ti SUPER 16 GB)

> Identical hardware (`RTX 4070 Ti SUPER 16 GB`, Windows WDDM), identical weights (`MiniMax H3` + `Pika 6-Step Ref2VA` + `RelayVSR 2x`), identical 3D-anchored first frame + reference voice audio + seed (`193711`), identical `896×512 → 1792×1024 (1080P)` output.

| Metric | `ComfyUI --sage` (PyTorch 2.14 + CUDA 13.0) | **`h3-ncnn-vulkan` (Native `Q4_SQ` + Vulkan CoopMat)** | Delta |
| :--- | :---: | :---: | :--- |
| **Runtime & Stack** | Python + PyTorch + CUDA + SageAttention | **Zero Python, Zero CUDA, single `37 MB` binary** | Cross-vendor (NVIDIA / AMD / Apple) |
| **73f (3.0s · 1792×1024) Total Time** | `103.46 s` (with async PCIe offload) | **`~50.5 s` E2E (`31.0 s` pure GPU; `~63 s` dense without Spectral)** | **`2.05×` faster than ComfyUI (`-51%`)** |
| **73f DiT Peak VRAM** | `~15.2 GiB` (PCIe offloading active) | **`11.0 GiB`** (`0 MiB` PCIe swap) | **`~4.2 GiB` lower VRAM** |
| **124f (5.2s · 1792×1024) Batch Production** | Heavy PCIe thrashing on 16 GB GPUs | **DiT `11.5–11.99 GiB` (`0 PCIe` swap)**; 12-shot 62s 1080P short film `BATCH_RUN`: `24m 52s` (further accelerated by the new kernels) | Full 60s 1080P short film on a single 16 GB GPU |
| **Key Subsystem Gains** | — | `QuantGemm` 8-wide L2 Swizzle + 2×16b SWAR + **`128×128 8-warp`** + 5-in-1 `H3QuantFFN` + **`Spark Top-20%`** (720p `13.44→7.38s/step` = **`1.81×`**) + **`2D-DCT Spectral`** (DiT `40.79→16.76s` = **`2.43×`**); 4-in-1 `VaeFused` (`16.21→7.87s`); RelayVSR Wan **GPU `im2col` + single-pass `ConvRot256` + 2-slot async `VkTransfer` DMA + NVMe prefetch** (`9.91→2.66s` = **`3.70×`**, bit-exact `PSNR inf`); Flash 2x **CoopMat + persistent KV slots** (`9.17→3.79s` = **`2.38×`**) | Bit-exact `PSNR inf` across all kernel optimizations, zero watermark hallucinations |

### Disk Footprint Compression (vs. Upstream BF16 / FP32)

| Engine / Model | Upstream Size | Quantized Size | Reduction | Consumer GPU Residency |
| :--- | :---: | :---: | :---: | :--- |
| **Qwen-Image-2.1** | ~29.0 GB | **11.56 GB** (`Dynamic-Q4`) / **3.84 GB** (`q4-sq` DiT) | **-60% ~ -70%** | 100% VRAM resident on 16 GB (`0 MiB` paging) |
| **Z-Image-Turbo** | ~20.6 GB | **9.19 GB** (`Q8_0`) | **-55%** | 100% resident up to **4MP (`2048×2048`)** |
| **MiniMax H3-Image** | 93.46–119.57 GB | **31.67 GB** (`Q4_SQ` DiT `9.99 GB`) | **-66% ~ -74%** | 100% VRAM resident on 16 GB (`0 MiB` paging) |
| **FLUX.3 Klein (5.6B)** | ~20.4 GB (FP8+BF16) | **~6.2 GB** (`Q4_SQ` DiT `3.8 GB`) / **~8.2 GB** (`Q8_SQ` DiT `5.8 GB`) | **-60% ~ -70%** | **8–12 GB resident**, supports 1K/2K/4K & Split TE+DiT |
| **Ideogram 4.6** | ~33.1 GB (BF16 DiT + Qwen3-VL-8B + Flux2 VAE) | **14.26 GB** (`Q8_SQ` DiT `8.08 GB` + `Q4_SQ` 13-layer TE `5.86 GB` + VAE `0.32 GB`) | **-57%** | **100% VRAM resident on 16 GB (`0 MiB` paging)**, no 840 MB Magic Prompt LoRA needed |
| **Kandinsky-ImageSR-2.0-Flash (2B)** | 4.04 GB (BF16 DiT + FLUX.1 VAE) | **2.30 GB** (`Q8_SQ` DiT `2.14 GB` + FP16 VAE `160 MB`) | **-43%** | **8 GB GPU / 16 GB Mac**, `8MP` zero OOM |
| **MiniMax H3-Video** | ~206 GB | **24.29 GB** incremental (`Q4_SQ` DiT `9.99 GB`, Video VAE `1.47 GB`) | **-87%** | **T2VA / FL2VA / Ref2VA `0 MiB` disk paging** |

---

## 🎨 Ideogram 4.6 Zero-Python Engine & Full-Page Typography Guide

The standalone C++17/Vulkan submodule [`ideogram-ncnn-vulkan`](https://github.com/HeiSir2014/ideogram-ncnn-vulkan) packages Ideogram 4.6's **34-layer `Q8_SQ` DiT (`8.08 GB` 100% resident on 16 GB GPUs) + Qwen3-VL-8B 13-layer multi-depth tap (`Q4_SQ` `5.86 GB`) + Flux2 16× VAE + pure-C++17 `Diff Snapback`** behind the wire-compatible `qi_*` C ABI (`ideogram_c.dll` / `libideogram_c.so` / `libideogram_c.dylib`).

- **Why full-page Chinese/English small glyphs stay razor-sharp**: Compared to 32× spatial-stride models, Ideogram 4.6 uses a **16× Flux2 spatial stride (4× latent token density)** with 34 layers of native 8-bit `Q8_SQ` weights. In our 3-way `896×1344` full-page Chinese typography benchmark (vs Qwen-Image-2.1-Turbo & H3-Image), Ideogram 4.6 rendered both micro editorial footers (`第 46 期 定价 ¥68.00 ISSN 2026-0460`) and an 80-character bilingual Swiss-grid tech poster with **100% zero typos, zero blur, and zero hallucinated filler text**.
- **DeepSeek Flash Native Minified JSON Captions (replaces the 840 MB Magic Prompt LoRA)**: Studio's prompt optimizer ships Ideogram 4.6's native single-line JSON schemas (`compositional_deconstruction` for T2I; `instruction_caption` using `image 1` / `image 2` tags for edits) and automatically strips layout-polluting `aspect_ratio` / `target_canvas` / `bbox` keys. Select `ideogram-4.6` in Studio and click **AI Polish** once to unlock peak typography and relighting quality.
- **Pure-C++17 `Diff Snapback` Pixel Preservation**: Pass `--snapback` on CLI (or set `IDEOGRAM_SNAPBACK=1` on the Studio server) to smoothly blend untouched background regions back to the original image via a difference mask during localized edits.

```bash
# Standalone native CLI (12-step T2I, full UTF-8 CJK argv support on Windows)
bin/ideogram-ncnn-vulkan -m models/ideogram-4.6-q8sq \
  -p '{"caption":"Minimalist Chinese editorial magazine cover..."}' -s 896,1344 -l 12 -r 42 -o poster.png

# Standalone native CLI (reference image relighting edit + optional --snapback)
bin/ideogram-ncnn-vulkan -m models/ideogram-4.6-q8sq \
  -i ref_person.png -p '{"instruction_caption":"Keep the exact woman from image 1 and relocate her into a sunlit vintage wooden bookstore..."}' \
  -s 768,1344 -l 12 -r 42 -o edit_bookstore.png

# Studio OpenAI-compatible API (unified endpoint across all image engines)
curl -s http://127.0.0.1:8787/v1/images/generations \
  -H "Authorization: Bearer $AGI_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"ideogram-4.6","prompt":"Modern minimalist bilingual tech launch poster...","size":"896x1344"}'
```

---

## ✨ Kandinsky-ImageSR-2.0-Flash (2B) Native Super-Resolution & In-Place Refinement

Powered by the pure-C++17/Vulkan engine in [`kandinsky-sr-ncnn-vulkan/`](kandinsky-sr-ncnn-vulkan/), packing a **47-block 1-step Flash DiT + `31×31` sliding Neighborhood FlashAttention ($O(N)$ linear VRAM) + 4-subgraph zero-WDDM-TDR split + boundary-aware Hann tiled FLUX.1 16ch VAE + 5-level wavelet color preservation** into a single zero-Python binary. Works seamlessly on outputs from **every Studio image model** (`Qwen-Image-2.1`, `Ideogram 4.6`, `FLUX.3 Klein`, `Z-Image-Turbo`, `MiniMax H3-Image`) as well as arbitrary user photos.

### 1. Parameter Cheat Sheet (`scale` & `creativity`)

| Parameter | Recommended Values | Effect & Best Use Case |
| :--- | :---: | :--- |
| **`scale`** | **`1`** | **Same-resolution 1-step detail refinement**: strips plastic AI skin, sharpens hair/eyes/fabric texture at original size (fastest) |
| | **`2`** (Default ⭐) | **2× HD upscaling (sweet spot)**: e.g. `1K → 2K` or `2MP → 8MP`, ideal sharpness-to-speed ratio |
| | **`4`** | **4× print-grade upscaling**: for small/cropped images (keep input short edge ≤ 768 for reasonable output size) |
| **`creativity`** (`0–8`) | **`0`** | **Strict fidelity**: typography posters, ID photos, strict facial geometry & text preservation |
| | **`2`** (Default ⭐) | **Crisp photorealistic detail**: natural pores, fine hair strands, subtle grain, architectural textures without altering likeness |
| | **`4–6`** | **Strong texture synthesis**: rescuing soft/blurry sources, rich fabric/foliage/water micro-texture |
| | **`7–8`** | **High re-imagination**: aggressive hallucination of missing fine surface details |

### 2. Zero-Jump Studio UX

- **Creation Panel Auto-SR Capsule**: Toggle 1-step post-refinement on any image generation or edit model directly in the creation bar (or pass `"sr_scale": 2, "sr_creativity": 2` to `POST /v1/images/generations`).
- **Zero-Jump In-Place Gallery & Lightbox Refinement**: Upscale any historical gallery card or Lightbox image **in place without jumping back to the creation panel**. When done, the original is preserved and the viewer opens an interactive **Before/After split-curtain reveal** with a **`2×` synchronized detail zoom** toggle.

### 3. CLI & API Usage

```bash
# Standalone native CLI (2× upscale, creativity=2)
bin/kandinsky-sr-ncnn-vulkan -m models/kandinsky-sr-2b-q8sq \
  -i input.png -o output_2x.png --scale 2 --creativity 2 --gpu 0

# Studio API endpoint (accepts image_url or multipart/form-data, with heterogeneous cluster routing)
curl -s http://127.0.0.1:8787/v1/images/upscale \
  -H "Authorization: Bearer $AGI_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"image_url": "/files/xxx.png", "scale": 2, "creativity": 2}'
```

### Pure-Rust Offline `repack-q4-sq` (Zero Extra Downloads)

Convert existing local `11.72 GB` `Q4_1` H3-Video / H3-Image weights to `9.99 GB` `Q4_SQ` in ~20 seconds:

```bash
cargo run --release --manifest-path tools/qwenimage-quantize/Cargo.toml -- \
  repack-q4-sq \
  --in  models/h3/transformer \
  --out models/h3/transformer_q4sq
```

> **H3-Image fixed modulation bank**: re-converting or replacing `transformer-core.ncnn.*` changes the model identity baked into `fixed-modulations-bf16.bin`. Re-bake the bank with `h3image-convert --only modulations`, otherwise H3 initialization fails with `fixed modulation bank does not match model or execution backend` and falls back to the missing 26.11 GB `transformer/fixed-build/`.

---

## 🎛️ GPU VRAM Tuning Matrix & Environment Variables

| GPU Tier | Recommended Image Models | Recommended Video Settings (MiniMax H3) |
| :--- | :--- | :--- |
| **8 GB VRAM** | `Qwen-Image-2.1 Dynamic Q4_SQ` (`3.84 GB`) · `FLUX.3 Klein Q4_SQ` · `Z-Image-Turbo` · `Kandinsky-SR 2B` (`2.3 GB`) | `640×384` · 32–40 frames · `Q4_SQ` + low-VRAM streaming |
| **12 GB VRAM** | `Qwen-Image-2.1 Q8_SQ` (`6.51 GB`) · `Ideogram 4.6 Q8_SQ` (`8.08 GB` DiT) · `FLUX.3 Klein Q8_SQ` (ideal with LAN Split TE) · `Kandinsky-SR 2B` (up to `8MP` zero OOM) | `768×448` · 40–56 frames · `Q4_SQ` |
| **16 GB VRAM** | All 6 image/SR engines (`Qwen Q8_SQ`, `Ideogram 4.6 Q8_SQ`, `FLUX.3 1K–4K`, `2K H3-Image Pure Q8_SQ`, `Z-Image 4MP`, `Kandinsky-SR 2B`) | **1080P Direct (`896×512 → 1792×1024`)**: `Pika 6-Step` (`~74.4s` warm 73f / `124s` 124f batch, `11.0–11.5 GiB`, 0 PCIe swap) or `Native 8-Step` + `RelayVSR 2x` |
| **24 GB+ VRAM / Apple Silicon Unified** | Full resident multi-engine (`Q8_SQ` / BF16); Apple Silicon excels as LAN `encode` TE worker + `Kandinsky-SR 2B` (`19s` `×1`) | `1280×704`+ native 80–120f + `RelayVSR 2x` / Codec-Native DPB long takes |

### Key Acceleration & Runtime Environment Variables

| Variable | Engine | Description |
| :--- | :--- | :--- |
| `QWEN_W8A8_INT8=1` | Qwen-Image (`Q8_0`) | Enable on-the-fly `16×16×32` INT8 CoopMat for legacy `Q8_0` weights (automatic on `q8-sq`/`q4-sq`) |
| `H3_W4A8_INT8=1` | H3-Video / H3-Image (`Q4_1`) | On-the-fly `Q4_1` → `Q4_INT` CoopMat conversion (prefer offline `--export-q4sq` / `repack-q4-sq`) |
| `H3_NO_HEADGROUP_QKV=1` | H3-Video (`Q4_SQ`/`Q8_SQ`) | Disable default `H3HeadGroupAttention` (debugging only; enabled by default to save `0.4–1.56 GB`) |
| `ZIMAGE_W8A8_INT8=1` | Z-Image-Turbo (`Q8_0`) | Enable `16×16×32` INT8 CoopMat acceleration |
| `H3IMAGE_ROUGH_MODE` | H3-Image | `0` (full precision) to `3` (aggressive reuse), default `2` |
| `H3VIDEO_VRAM_BUDGET_MB` | H3-Video | Explicit VRAM budget (MB) for video child processes |
| `QI_IDLE_UNLOAD_SEC` | Studio Server | Idle seconds before unloading image engine VRAM (useful on 8–12 GB GPUs) |
| `QI_LORA_DIR` | Qwen-Image / Studio | Custom runtime LoRA directory (default `models/loras`, scanned by `GET /v1/loras`) |
| `QI_UPSCALE_BIN_PATH` / `QI_UPSCALE_MODEL_DIR` | Kandinsky-SR 2B | Override upscaler binary (`bin/kandinsky-sr-ncnn-vulkan[.exe]`) and `Q8_SQ` model dir (`models/kandinsky-sr-2b-q8sq`) |
| `FLUX3_C_DLL_PATH` | FLUX.3 Klein | Override `flux3_c` shared library path (auto-detected from `bin/` by default) |
| `IDEOGRAM_C_DLL_PATH` / `IDEOGRAM_SNAPBACK` | Ideogram 4.6 | Override `ideogram_c` shared library path; set `IDEOGRAM_SNAPBACK=1` to enable pure-C++17 Diff Snapback pixel preservation on edits |
| `QI_WORKER_ROLES` / `QI_WORKER_LAN_GROUP` | Cluster Workers | Pipeline roles (`full` / `encode` / `denoise,full`) & LAN group for Qwen/FLUX.3 Split TE+DiT |
| `QI_TTS_IDLE_UNLOAD_SEC` / `TTS_MODELS_DIR` / `TTS_DEVICE` | Qwen3-TTS (`tts-server`) | Idle unload timeout (default `180s`), local weights dir (`models/qwen3-tts`), and backend (`cuda`/`metal`/`cpu`/`auto`) |

> **Multi-shot dialogue short-drama recipe** (portrait `544×960` → RelayVSR 2× true 1080P, one native ~5s window per shot; exercised on a 24-shot 2-minute short):

```bash
# Start every "||" shot with "1w:" (exactly one native 121f window, so one action sentence is never replayed by a 2nd window)
# --dpb-idr-beat: H.265/AV1-style IDR hard cut between shots (flush STR overlap, keep Slot-0 face memory from frame 0)
# --live-webm: zero-FFmpeg growing WebM; --checkpoint-dir: per-window checkpoints for resume
bin/h3-ncnn-vulkan -m models/h3-turbo8-q4sq -t t2va \
  -p "1w:shot 1 || 1w:shot 2 || ..." \
  -s 544,960 -f 2861 -l 9 --sampler res_multistep \
  --md-window 121 --md-overlap 0 --md-blend dpb --dpb-idr-beat \
  --stream-vae --live-webm out_live.webm --checkpoint-dir ./ckpt \
  --vsr-2x models/relayvsr/relayvsr_x2_lightx2v_int8_convrot.safetensors \
  --vsr-vae models/relayvsr/relayvsr_flash_vae_x2_fp32.safetensors \
  --vram-budget 13800 -r 2026 -o out_1088x1920.webm

# Re-roll only some shots (1-based windows) and re-export from the same checkpoint: add --reroll-wins 23,24
```

> **Writing dialogue shots (field experience, not a general guarantee)**: use the official H3 format `(S1) says: <d>[Chinese] verbatim line</d>` with English scene text; the 7 special tokens (`<d>`, `</d>`, `<|cutoff|>`, `<|lyrics_*|>`, `<|caption_*|>`) are registered by the engine. Do **not** write `9:16 vertical` in the prompt (aspect comes from `-s`), and we suggest **not** enabling `--codec-gop` on lip-sync shots (half-rate video vs full-rate audio joint alignment is unverified). Portrait Chinese-dialogue shots can still occasionally burn in hard subtitles (the MiniMax H3 community reports the same): re-roll the shot with `--reroll-wins`; if it persists, regenerate it from its clean first frame + original audio with `-t fl2va -i first.png --drive-audio audio.wav` and an English-only prompt.

---

## 🎙️ Qwen3-TTS Voice Studio & Dubbing Best Practices (Pure Rust · Zero Python · Zero FFmpeg)

Integrates the pure-Rust `qwen3-tts-candle` submodule under the Worker's unified single-GPU `GpuScheduler` (**Image / Cutout ↔ H3-Video ↔ Qwen3-TTS** deterministic VRAM handoff; consecutive TTS calls stay 100% hot-resident, and VRAM is auto-released on switch or idle). Built-in static Rust codecs in `server/native` encode **RFC 7845 Ogg Opus (32 kbps, `11.6×` smaller than WAV)** and **LAME MP3 (64 kbps, `6×` smaller)** in-process with **zero FFmpeg**, plus `2.28 ms` native Opus-to-WAV decoding for lossless `.opus` round-trip cloning. GitHub Release native packages and desktop installers now bundle prebuilt `tts-server` (**Windows CUDA 13, Linux CPU, macOS arm64 Metal**), installed to `bin/` by `bun run setup`.

### 1. `0.6B` vs `1.7B` Model Selection Guide (RTX 4070 Ti SUPER 16 GB)

| Local Model (`models/qwen3-tts/`) | `model_size` | Capability | VRAM (BF16) | Recommended Use |
| :--- | :---: | :--- | :---: | :--- |
| `Qwen3-TTS-12Hz-0.6B-Base` | `0.6b` | Voice Cloning (ICL) | ~2.5 GB | High-throughput dialogue & batch dubbing |
| `Qwen3-TTS-12Hz-1.7B-Base` | `1.7b` | High-Fidelity Cloning | ~4.5 GB | Lead character close-ups & nuanced emotion |
| `Qwen3-TTS-12Hz-0.6B-CustomVoice` | `0.6b` | 9 Preset Speakers | ~2.5 GB | Fast neutral narration (no `instruct`) |
| `Qwen3-TTS-12Hz-1.7B-CustomVoice` | `1.7b` | 9 Presets + `instruct` | ~4.5 GB | Natural-language style, emotion & pacing control |
| `Qwen3-TTS-12Hz-1.7B-VoiceDesign` | Fixed `1.7b` | Text-Described Voice Design | ~4.5 GB | Invent novel character voices from text (`1.83 s` warm for 2.96s audio, **`1.62×` real-time**) |

> 9 built-in preset speakers: `serena`, `vivian`, `uncle_fu`, `ryan`, `aiden`, `ono_anna`, `sohee`, `eric`, `dylan`.

### 2. Short-Drama Emotion Bank Workflow (Zero Re-Upload)

Base cloning models do not take `instruct`—they transfer emotion and cadence directly from reference audio via ICL:

1. **Create 2–4 Emotion Refs per Character (6–10s each)**: Use Studio **🎙️ Voice Studio (`/tts`)** or `POST /v1/audio/voice-design` (or clean voice recordings) for `calm` / `angry` / `sad` tones.
2. **Extract & Register `.bin` Embeddings Once**: Call `POST /v1/audio/extract-embedding` with `ref_audio` + `ref_text` + `voice_id` + `model_size`. Gateway persists the `.bin` embedding and records its `model_size` so future clone calls automatically match `0.6b`/`1.7b` dimensions.
3. **Synthesize Lines with Zero Re-Upload**: Call `POST /v1/audio/speech` (OpenAI-compatible) or `POST /v1/audio/voice-clone` passing only `voice: "<voice_id>"` and `return_url: true` → returns `/files/<name>.opus` + exact `duration_ms` (ready for `.srt`/`.ass` subtitle timing or H3-Video `ref_audio`).

### 3. Chinese Polyphone & Pronunciation Overrides

Qwen3-TTS uses the Qwen2 text BPE tokenizer—**never write pinyin tags like `[chong2]`** (they will be spoken as English). Use same-tone homophone overrides across all synthesis endpoints:

- **Inline ruby override (highest priority)**: `{display|spoken}`, e.g. `今夜{重|崇}铸江湖，{单于|善玉}退避` (spoken side goes to TTS; strip to display side for subtitles).
- **Dictionary override**: pass `pronunciations: {"阿房宫": "阿旁宫"}` per request or `--pronunciations-file pronunciations.json` globally (longest-key-first; never overrides inline `{display|spoken}`).

### 4. Zero-FFmpeg Transport Formats (10s 24 kHz Mono Speech)

- **`opus` (default, ~41 KB, `11.6×` smaller)**: Native 24 kHz Ogg Opus (`32 kbps`), web/mobile/Agent optimal, auto-decoded natively if fed back into voice cloning.
- **`mp3` (~80 KB, `6.0×` smaller)**: Static LAME `64 kbps`, universal legacy player compatibility.
- **`wav` / `pcm` (480 KB, `1×`)**: Uncompressed 24 kHz mastering for post-production mixing.

---

## 🌐 Distributed Gateway / Worker Cluster

Connect heterogeneous Windows / Linux / macOS GPUs behind NAT via outbound reverse WebSockets (`WSS`) — no public IP required on GPU nodes:

```mermaid
flowchart LR
    UI["Studio WebUI / OpenAI SDK"] --> GW["Gateway Node (Lightweight CPU Server)<br/>Auth · SQLite · WorkerHub Scheduler"]
    GW <-->|"Outbound Reverse WSS (NAT-Friendly)"| W1["12–16GB+ Discrete GPU Worker (denoise,full)<br/>Qwen · FLUX.3 · H3 · Kandinsky-SR · TTS"]
    GW <-->|"Outbound Reverse WSS"| W2["Unified-Memory / High-RAM Worker (encode,full)<br/>Qwen3-VL Text Encoding · Kandinsky-SR"]
    W2 -.->|"Direct LAN Condition Transfer (QIC1 / FLUX.3)"| W1
```

```bash
# Gateway (lightweight CPU server)
cp .env.example .env   # Set QI_ROLE=gateway, QI_API_KEYS, QI_WORKER_TOKENS
bun run setup:gateway && bun run gateway

# GPU Worker (run one per GPU with QI_GPU_ID=0, 1, ...)
cp .env.example server/.env.worker   # Set QI_ROLE=worker, QI_GATEWAY_URL, QI_WORKER_TOKENS, QI_WORKER_ROLES
bun run worker
```

- **Decoupled Split TE + DiT LAN Pipeline (Qwen-Image-2.1 & FLUX.3 Klein)**: Pair a unified-memory / high-RAM node (`QI_WORKER_ROLES=encode,full`, e.g. Apple Silicon) with a 12 GB discrete GPU node (`QI_WORKER_ROLES=denoise,full`) on the same LAN. Gateway dispatches 4B/8B VLM text encoding to the `encode` node and transfers condition tensors over LAN HTTP (with L2 caching) directly to the GPU denoiser — **keeping 12 GB GPUs 100% resident on `Q8_SQ` DiT with zero TE loading or VRAM thrashing**.
- **Per-Model & Per-Megapixel (`ms/MP`) Heterogeneous Routing**: `WorkerHub` tracks EWMA latency per image model and normalizes Kandinsky-SR upscale EWMA per output megapixel (`ms/MP`) so mixed-resolution jobs route accurately across NVIDIA and Apple Silicon workers; on each GPU, `GpuScheduler` arbitrates **Image / Cutout / Upscale ↔ H3-Video ↔ Qwen3-TTS** deterministically.

---

## 🔌 API Endpoints, Source Build & Changelog

| Endpoint | Method | Description |
| :--- | :---: | :--- |
| `/v1/images/generations` | `POST` | Multi-engine T2I (`qwen-image-2.1-*` / `ideogram-4.6` / `flux3-klein*` / `z-image-turbo` / `minimax-h3-image`), multi-ref edit, ControlNet, runtime LoRA (`lora_path`/`lora_scale`), inline SR (`sr_scale`/`sr_creativity`), SSE progress |
| `/v1/images/edits` | `POST` | Multipart 1–10 reference image editing (Qwen / Ideogram 4.6 / FLUX.3 / H3-Image) |
| `/v1/images/upscale` | `POST` | Kandinsky-ImageSR-2.0-Flash (2B `Q8_SQ`) 1-step native detail refinement (`×1`) & HD upscaling (`×2`/`×4`), model-agnostic with automatic Before/After linkage |
| `/v1/images/cutout` | `POST` | BiRefNet_dynamic Vulkan smart cutout (~165 ms) |
| `/v1/loras` | `GET` | List hot-loadable `.safetensors` LoRAs discovered under `models/loras/` |
| `/v1/videos/generations` | `POST` | MiniMax H3-Video dual-model (`minimax-h3-video` Native 8-Step / `minimax-h3-video-pika6` Pika 6-Step, `vsr_2x: true` 1080P direct, `ref_audio_url` voice clone; `/openapi.json` includes Agent presets, ETAs & 6-section prompt paradigm) |
| `/v1/videos/concat` | `POST` | FFmpeg multi-shot concatenation into `+faststart` MP4 |
| `/v1/audio/speech` | `POST` | OpenAI-compatible Qwen3-TTS (`0.6b`/`1.7b`, 9 presets + saved `voice_id`, `instruct`, `{display\|spoken}`, native `opus`/`mp3`/`wav`) |
| `/v1/audio/voice-design` / `voice-clone` / `extract-embedding` / `voices` | `POST` / `GET` / `DELETE` | 1.7B VoiceDesign, zero-reupload VoiceClone, `.bin` speaker embedding extraction & persistent Voice Bank |
| `/v1/files` | `POST` | SHA-256 deduplicated reference image/audio upload (`/files/refs/...` zero-reupload reuse across shots) |
| `/api/optimize-prompt` / `/api/optimize-video-prompt` | `POST` | DeepSeek visual prompt & 6-section audiovisual storyboard optimizer |
| `/api/3dbox/generate-scene` / `/api/settings` | `POST` / `GET` | DeepSeek natural-language → Three.js 3D stage scene graph & local LLM settings persistence |
| `/health` / `/v1/models` / `/openapi.json` / `/docs` | `GET` | Cluster telemetry, capabilities matrix, OpenAPI 3.1 spec & interactive developer docs |

<details>
<summary>Expand Full Source Build Instructions</summary>

```bash
git submodule update --init --recursive

# 1. Build C++17 Vulkan image & super-resolution engines (MSVC Release on Windows; Ninja/Make on macOS & Linux)
for eng in qwenimage-ncnn-vulkan flux3-ncnn-vulkan ideogram-ncnn-vulkan zimage-ncnn-vulkan h3image-ncnn-vulkan kandinsky-sr-ncnn-vulkan; do
  cmake -S "$eng/src" -B "$eng/build" -DCMAKE_BUILD_TYPE=Release
  cmake --build "$eng/build" --config Release -j
done

# 2. Build MiniMax H3-Video engine (MSYS2 UCRT64 Ninja recommended on Windows)
cmake -S h3-ncnn-vulkan/src -B h3-ncnn-vulkan/build -DCMAKE_BUILD_TYPE=Release
cmake --build h3-ncnn-vulkan/build --config Release -j

# 3. Build pure-Rust Qwen3-TTS server (--features metal on macOS; --features cuda on NVIDIA GPU)
cargo build --release --manifest-path qwen3-tts-candle/Cargo.toml --bin tts-server

# 4. Build Rust napi-rs native addon (C ABI bridge + static Opus/MP3 codecs)
bun run build:native
```

</details>

See [CHANGELOG.md](CHANGELOG.md) for full version history and per-release notes.

---

## 🗺️ Roadmap

- [x] **Multi-Engine `INT8 16×16×32 → INT32` CoopMat + SmoothQuant (`Q8_SQ` / `Q4_SQ`)**: Deployed and benchmarked across Qwen-Image, H3-Video, H3-Image, and Z-Image-Turbo
- [x] **Pure-Rust Streaming Offline `repack-q4-sq`**: Zero-download conversion of local `Q4_1` weights into `Q4_SQ` (-2.34 GB VRAM on H3-Video)
- [x] **Zero-Dependency Tauri v2 Desktop Client, Gallery UI, Asset Library & Persistent Drafts**: Double-click native app with compiled Sidecar, system tray, resumable local model downloader, signed GitHub Releases auto-updater, full-page Assets/Models/Settings/About views, museum-grade Gallery Lightbox, multi-prompt async queue, and `localStorage + IndexedDB` auto-saved workspace drafts (Create + Video)
- [x] **16GB Single-GPU 20s Flat-VRAM Long Video & Lossless `H3-Image` BF16 VAE**: Flat-VRAM MultiDiffusion sliding window (`--md-window 121 --md-overlap 33 --md-blend pin` + `||` beat prompts + original 7-latent overlapping Video VAE) + CoopMat `pack1` Radial sparse attention + `--strict-vram` zero-PCIe guard + `H3-Image` BF16 CoopMat VAE Decoder (`< 0.92s` @ `1024×1024`)
- [x] **H3-Video `H3HeadGroupAttention` (Head-Grouped Zero-Copy QKV Slicing + Fused RMSNorm/RoPE/Permute/Scatter Shaders)**: Adaptively groups the 50 DiT attention blocks into `G=8` (short sequences) or `G=4` (`>24K` tokens) head groups for `W4A8/W8A8` CoopMat QKV projection and `pack1` FlashAttention, cutting `896×512 · 73f` workspace by **`416 MiB`** with **`+2.9%`** steady-state DiT speedup, and slashing `896×512 · 243f` (10.1s single-window, no sliding window) workspace by **`1,559 MiB` (-26.2%)** — turning 10s single-window generation on 16GB GPUs from PCIe-paged into **100% VRAM resident (`0 MiB` paging)**
- [x] **H3-Video End-to-End 1080P Faster Than ComfyUI & Agent-First Dual-Model Cluster Service**: Zero-Python Vulkan `RelayVSR 2x` + `15.0 KB` SMEM 3-WG/SM (Wan 1-step `10.21s → 6.54s`, `1.56×` bit-exact `PSNR inf`) + Flash 2x upload merge (`8.79s`) + `H3AdaLN` (`-2.3 GB`) + 4-in-1 `VaeFused` (`16.21s → 7.91s`) + upstream `#48` multi-shape CoopMat Attention (`8×8×8`/`8×8×16`/`8×16×16`) + `--export-q4sq` offline baker + lossless `.raw.mkv`; on RTX 4070 Ti SUPER 16GB (same Pika 6-step `ref2va` 73f `1792×1024`), hits **`81.92s` (`~74.4s` `--serve`) vs ComfyUI `--sage` `103.46s` (`-21% ~ -28%`)** at only **`11.0 GiB` DiT VRAM** (`124f` 12-shot 62s 1080P film `BATCH_RUN`: **`24m 52s` / `124.4s/shot`**, 0 PCIe swap); online API, cluster workers, WebUI & `/openapi.json` now ship both **Pika 6-Step & Native 8-Step + RelayVSR 2x 1080P**, zero-reupload asset reuse (`POST /v1/files`), unified single-GPU priority scheduling, and stateless 6-section video prompt optimization
- [x] **Pure-Rust `qwen3-tts-candle` Submodule & Unified Single-GPU Worker Scheduling (`Image ↔ Video ↔ TTS`)**: Added `qwen3-tts-candle` submodule managed by the Worker's `GpuScheduler` with deterministic 3-way VRAM handoff (unloads Image/Video before TTS, keeps back-to-back TTS hot-resident, auto-releases VRAM on switch or idle); Gateway exposes OpenAI-compatible `POST /v1/audio/speech` (with `{display|spoken}` polyphone overrides, `pronunciations`, `instruct`, `return_url`), `/v1/audio/voice-design`, `/v1/audio/voice-clone`, `/v1/audio/extract-embedding`, and persistent custom voice registry (`/v1/audio/voices`)
- [x] **FLUX.3 Image Klein (5.6B) Zero-Python Full Stack (`flux3-ncnn-vulkan` + `tools/flux3-convert` + Studio `flux3` Driver)**: Pure-Rust offline `Q4_SQ` converter & fused Qwen3-VL-4B text encoder (`86ms` compute) + 12-in-1 `Flux3QkvRopeSwiGLU` + `QuantGemm` W4A8 SWAR/L2 swizzle + `Flux3SageAttention` full INT8 `16×16×32` (`Q@K^T` + Smooth-K + `P@V` + `kv_tile=64`) + full-DiT velocity `TaylorSeer` (**`9.60s` warm DiT @ `1024×1024` 12-step on RTX 3060 12 GB**, zero plastic skin) + pixel-space tiled-VAE progressive 2K/4K pyramid (zero grid/seam artifacts) & up to 10-ref editing
- [x] **Qwen-Image 2.1 KIVI INT8 KV Cache, Async Prefetch & 16GB Multi-Turn Edit Stability**: KIVI INT8 prefix KV cache with async Vulkan Transfer Queue prefetch, isolated transformer workspace allocator fixing `VkBlobAllocator` wild-free crashes, dynamic weight-aware eviction before edit `text_encoder`, T2I ↔ Edit memory budget init fix, automatic VAE decode OOM fallback retry, and native Vulkan ICD `FreeLibrary` deadlock prevention
- [x] **Qwen-Image 2.1 Full-Stack Vulkan Acceleration & Zero-Eviction Residency (`v0.8.1`)**: `QuantGemm` `15.0 KB` SMEM (3-WG/SM) + W4A8 2-lane SWAR + W4A8/W8A8 `GROUP_M=8` L2 tile swizzling + global pipeline cache (**4×** cold load) + zero-weight-change runtime graph fusion (DiT `1,293 → 877` layers: single-row broadcast `QwenAdaLN` eliminating `256–534 MB/step` PCIe copies, `QwenSwiGLU`/`QwenPrepV`/`QwenAttnUnpack`/`QwenPermuteRope`, full INT8 `16×16×32` `QwenSageAttention` with zero-copy two-segment Prefix KV; TE `1,101 → 1,029`; 3-in-1 `QwenVaeNormScaleSwish` `209 → 138` cutting `1088×1920` VAE decode `4.8–5.9s → 3.37s`) + `edit_input` CPU precomputation/caching + `ncnn #7304` + 16GB `Q4_SQ` TE residency fix (RTX 4070 Ti SUPER 8-step 1-Ref `1024²` Edit: Prefill **2.10×**, cold `64.54s → 29.71s`, warm **`13.36s`**, dark/bright multi-angle `ΔYAVG < 1.2%`, `PSNR 28.58 dB`)
- [x] **DeepSeek Visual Director Prompt Skill Engine & Multi-Ref UX**: Modular Midjourney-grade aesthetics skill (7-layer visual script, multi-ref anti-contamination & relighting) + physical/causal logic consistency skill (with explicit sci-fi/surreal exemption) + per-model ref tag registry (Qwen `<image1>`, H3 `<Picture 1>`, FLUX.3 0-based `<ref_image_0>` Full Scene Caption) + `deepseek_web_search` visual common-sense toggle + 32K detailed image & video prompts + drag-and-drop reference image reordering
- [x] **Codec-Native H3 Architecture + Pure-C++17/Vulkan CodecOPSD ($O(1)$-VRAM True 2-Minute 1080P Single-Take Video)**: Training-free neuralization of H.265/AV1 primitives in video DiT latent space — **Dual-Slot DPB + A3 Post-Action Scene-LTP Lock + Timed `Ns:`/`Nw:` Beat Scheduler + `--dpb-id-image`** (no action loops or identity drift on the dialogue-free Kyoto one-take; generalization limits and later-found failures are in [Paper §5](docs/codec-native-h3/README.en.md)), **Variance-Preserving CTU Skip** (`--codec-skip`: **`1.86×`** skipped-step speedup), **GOP I/B Temporal Pyramid with 24-ch Bidirectional MV Warping** (`--codec-gop 4`: **`2.11×`** Stage-1 / **`1.40×`** end-to-end speedup), **4 Pure-C++17/Vulkan CodecOPSD Features** (`--codec-ref-prune`, `--vlm-drop`, `--ref-lora` PACK4 shader, `--taeh3` 24-ch fast codec), plus **Chunked Audio VAE & RelayVSR 2× + GOP Checkpointing**; verified on a single 16 GB GPU with a **True 2-Minute 1080P (`1920×1088` / `120.625s` / 2,895f / 85 GOPs / `11,170 MiB` VRAM / 0 loops / 100% sharp faces)** flagship one-take ([Paper](docs/codec-native-h3/README.en.md) · [Interactive Visualizer](docs/codec-native-h3/index.en.html))
- [x] **Zero-FFmpeg Live WebM Stream, Multi-Shot IDR Cuts & In-Place Latent Re-Roll**: `--stream-vae` keeps the Video VAE co-resident with the DiT and decodes per GOP; `--live-webm` hand-writes known-size VP9 Clusters per GOP in pure C++ (Windows shared reads + atomic `.meta.json`), with a new Studio `GET /api/live-video` and native-browser MSE playback (no Safari WebM MSE; falls back to PNG preview); `--dpb-idr-beat` does H.265/AV1 IDR hard cuts between shots while keeping `Slot-0` face memory; `--reroll-wins` re-rolls chosen windows in place from `dpb_state.bin`; AV1 `GOLDEN_FRAME` rolling LTP, HEVC-SAO-style high-frequency cap, Diffusion-Forcing history noise; fixed mismatched audio/video sampler order and RelayVSR over-long submissions that trigger the Windows TDR (`vkWaitForFences -4`); registered the 7 official `<d>`/`<|caption_*|>` tokens and added the zero-Python `scripts/h3_eval.ts` metrics script. On a 24-shot 2-minute `1088×1920` short: 23/24 shots were subtitle-free after re-rolls and the last shot needed an `fl2va + --drive-audio` fallback (Studio end-to-end live preview is not yet fully verified on real hardware)
- [x] **Kandinsky-ImageSR-2.0-Flash (2B) Zero-Python Super-Resolution & In-Place Studio Refinement (`kandinsky-sr-ncnn-vulkan` + `tools/kandinsky-sr-convert` + Studio In-Place SR)**: Pure-Rust 4.65s offline `Q8_SQ` converter (`2.3 GB`, `avg_cos=0.99994`) + C++17/Vulkan 47-block Flash DiT + `31×31` sliding Neighborhood FlashAttention ($O(N)$ linear VRAM) + 4-subgraph zero-WDDM-TDR split + boundary-aware Hann tiled FLUX.1 16ch VAE + 5-level wavelet color preservation; all image generation/edit models support `sr_scale`/`sr_creativity` post-refinement, plus standalone `POST /v1/images/upscale` with heterogeneous cluster ETA routing; Studio ships a creation-panel SR capsule and **zero-jump in-place gallery card & Lightbox upscaling** with automatic Before/After split-curtain reveal and `2×` synchronized detail zoom
- [x] **H3-Video + RelayVSR 2× >2× ComfyUI Full-Stack Vulkan Acceleration & Cross-Vendor Hardening**: Shipped 5-in-1 fused `H3QuantFFN` + `SageAttention` `exp2`/HeadGroup fusion + **Spark Dynamic Top-20% Content-Adaptive Sparse Attention (`--spark 0.2`, 720p DiT `13.44→7.38s/step` = `1.81×`)** + **Orthonormal 2D-DCT Spectral Tracing (`--spectral on|speed`)** + `QuantGemm` 8-wide L2 Swizzle / 2×16-bit SWAR / `128×128 8-warp` (`BM128`) + RelayVSR Wan **GPU `im2col` + single-pass SMEM `ConvRot256` + 2-slot async `VkTransfer` DMA + NVMe prefetcher** (`9.91→2.66s` = **`3.70×`**, bit-exact `PSNR inf`) + Flash 2x **CoopMat + persistent KV slots** (`9.17→3.79s` = **`2.38×`**); on RTX 4070 Ti SUPER 16 GB (`1792×1024 73f`), pure GPU drops **`68.05s → 31.0s` (`2.20×`)** and E2E CLI reaches **`~50.5s` (`2.05×` faster than ComfyUI `--sage` `103.46s`)**; also added AMD RDNA3/4 `VK_EXT_subgroup_size_control` Wave32 support, non-CoopMat GPU (Apple Silicon / MoltenVK / Intel) `FP32-FMA SIMT` anti-overflow fix, unified `vk_runtime` device caps/per-device pipeline cache, `QuantGemmRowPatchHook` decoupling, and full Studio API / Cluster / OpenAPI `spark` & `spectral` passthrough
- [x] **Zero-Python Dual-Core Cross-Architecture Face Bank & Generic VLM Visual QC OpenAPI (`SCRFD-10G + LVFace-B ViT + AntelopeV2 glintr100 CNN`)**: Native C++17 `ncnn` engine + closed-form Umeyama 5-point `112×112` alignment + Rust `napi-rs` bindings running CPU-default (`0 MiB VRAM`, `~425 ms` per 2K photo, ONNX parity `cos ≥ 0.99992`); exposes OpenAPI 3.1 `/v1/faces/*` (register, patch, delete, detect, dual-core verify, search, with transparent cluster worker dispatch) and reference-driven, zero-hardcoded `/v1/vision/extract-contract` & `/v1/vision/verify`, plus the Studio `/faces` Face Bank & live verifier UI
- [x] **Ideogram 4.6 Zero-Python Full Stack & H3 Direct `Q8_SQ` / Paged Weight Retention (`ideogram-ncnn-vulkan` + `tools/ideogram-convert` + `h3-ncnn-vulkan`)**: Shipped standalone [ideogram-ncnn-vulkan](https://github.com/HeiSir2014/ideogram-ncnn-vulkan) submodule (34-layer `Q8_SQ` DiT `8.08 GB` 100% resident on 16 GB GPUs + Qwen3-VL-8B 13-layer tap `Q4_SQ` + Flux2 VAE + pure-C++17 `Diff Snapback` + wire-compatible `qi_*` C ABI `ideogram_c.dll`), plus native minified JSON caption schemas (`compositional_deconstruction` / `instruction_caption`) in DeepSeek Flash replacing the 840 MB Magic Prompt LoRA (zero-gibberish 80-char bilingual posters & pixel-locked relighting edits); upgraded `tools/{h3video,h3image}-convert` for direct genuine-INT8 → `Q8_SQ`/`Q4_SQ` export (eliminating legacy `18.5%` double-quantization error), added per-block paged weight retention in `h3-ncnn-vulkan` (`5.79→4.86 s/step` `-16%` on 540P 56f `Q8_SQ`, bit-exact `PSNR=inf`), and onboarded dual-mode 8-step LoRAs (`fl2va v1.2 + ref2va v1.1`)
- [ ] **Kandinsky-ImageSR-2.0 (4B) Dual-Model Mode**: Extend the same engine with 50-block full-width tiled 4B mode for optional switching between Flash 2B (fast refinement) and Standard 4B (maximum micro-texture fidelity)
- [ ] **Minute-Scale Interactive Preview & Multi-GPU GOP Pipelining**: Vulkan compute shader latent optical flow, multi-GPU pipeline-parallel GOP decoding across cluster workers (target: 2-minute HD in under 10 minutes), and per-shot chunk caches so `--reroll-wins` only re-decodes / re-upscales the edited shots (today editing one shot still re-runs the full VAE + RelayVSR, ~20 min)
- [ ] **Live Denoising Preview & Mid-Denoise Interactive Steering**:
  - [x] `< 3ms` VAE-free live preview (0-VAE linear `Latent2RGB` projection): shipped across all 4 native engines (`h3` / `h3image` / `qwenimage` / `zimage`, atomic writes) + Studio WebUI 1.2s live polling
  - [ ] **Level 1 Early Abort & Latent Branching**: cancel bad seeds at Step 1 or fork multiple endings from a Step 2 `x_t` snapshot
  - [ ] **Level 2 Live Prompt Hot-Swap**: steer lighting, props, and acting mid-denoise while preserving macro camera motion
  - [ ] **Level 3 Spatio-Temporal Mask Locking & Inpainting**: freeze good time/space regions and re-noise only flawed segments
- [ ] **Automated SmoothQuant Calibration Pipeline for H3-Image & H3-Video**: Publish pre-calibrated DiT-only `Q4_SQ` weights for **1.5×–1.66× speedup** with **PSNR 30+ dB** lossless quality
- [ ] **Wan2.2-5B Causal Streaming Video Engine & `WearAct-480p` Virtual Try-On (Zero-Python `ncnn-vulkan`)**: Port `Q4_SQ (W4A8-INT8)` + `window_chunk_sink` $O(1)$ rolling KV cache + 48-ch 3D Causal VAE (`~2–3.2 FPS`) and optional lightweight `TAEW2.2` (`11–16 FPS` near-real-time streaming on 16 GB GPU; weights under `CC-BY-NC-ND-4.0` non-commercial research only — see [Feasibility & FPS Report](docs/wearact-480p-ncnn-feasibility.md))

---

## 📚 Technical Docs, Citations, Credits & Licenses

### 1. In-Depth Technical Documentation

- **[Codec-Native DiT Technical Paper ($O(1)$-VRAM Minute-Scale Video)](docs/codec-native-h3/README.en.md)** · **[🌐 Interactive Visualizer](docs/codec-native-h3/index.en.html)**
- **[Qwen-Image-2.1 Full-Stack Vulkan Optimization Report (`v0.8.1`)](docs/qwen-image-2.1-engine-optimization/README.md)**
- **[FLUX.3 Image Klein Zero-Python Engine Specification](docs/flux3-spec.md)**
- [System Architecture](docs/architecture.md) · [Docs Index](docs/README.md) · [Changelog](CHANGELOG.md)
- [BF16 / Q8 / Dynamic Q4 / 4-Step LoRA Profiling Report](docs/bf16-profiling-report.md)
- [10-Item SOTA Evaluation Report](docs/sota-evaluation-report.md)
- [sd.cpp (`ggml-vulkan`) vs ncnn-vulkan Research](docs/sdcpp-vs-ncnn-research.md)
- [BiRefNet_dynamic ncnn Vulkan Cutout & Cluster Handoff](docs/birefnet-ncnn-gpu-handoff.md)
- [WearAct-480p (Wan2.2-5B Causal Streaming Try-On) `ncnn-vulkan` Feasibility & FPS Report](docs/wearact-480p-ncnn-feasibility.md)

### 2. Upstream Foundation Models & Weights Acknowledgements

This repository does not redistribute upstream foundation weights. Users obtain weights directly from upstream or convert them locally with our pure-Rust tools in `tools/`, subject to each model's original license:

| Model / Weights | Authors / Repository | License | Role in Studio |
| :--- | :--- | :---: | :--- |
| **Qwen-Image-2.1** & **Qwen3-VL** | [QwenLM / Alibaba](https://github.com/QwenLM/Qwen-Image-2.1) | Apache-2.0 | Flagship T2I, multi-ref editing, bilingual typography & VLM text encoding |
| **Qwen-Image-2.1-Fun-Acc-LoRAs** | [alibaba-pai](https://huggingface.co/alibaba-pai/Qwen-Image-2.1-Fun-Acc-LoRAs) | Apache-2.0 | 4-Step distilled acceleration LoRA |
| **Qwen3-TTS** (`0.6B` / `1.7B`) | [QwenLM / Alibaba](https://github.com/QwenLM/Qwen3-TTS) | Apache-2.0 | Speech synthesis, ICL voice cloning & text-described VoiceDesign |
| **FLUX.3 Image Klein** & **FLUX.1-schnell VAE** | [Black Forest Labs](https://github.com/black-forest-labs/flux) | FLUX / Apache-2.0 | 5.6B photorealistic image/edit backbone & 16ch VAE for Kandinsky-SR |
| **Ideogram 4.6** | Ideogram AI | Ideogram License | 12-step full-page bilingual typography, full-body portraits & multi-ref relighting edits |
| **Kandinsky-ImageSR-2.0-Flash** | [KandinskyLab](https://github.com/kandinskylab/kandinsky-image-sr) · [HuggingFace](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-Flash) | MIT | 2B 1-step native detail refinement (`×1`) & `×2`/`×4` super-resolution |
| **MiniMax H3-Image & H3-Video** | MiniMax | MiniMax License | 2K cinematic stills & 48kHz audio-synced video generation |
| **Z-Image-Turbo** | [Tongyi-MAI / Alibaba](https://github.com/Tongyi-MAI/Z-Image) | Apache-2.0 | Fast lightweight T2I engine (up to 4MP) |
| **RelayVSR 2x** (`LightX2V` INT8 ConvRot) | RelayVSR / [ModelTC LightX2V](https://github.com/ModelTC/LightX2V) | Apache-2.0 | 2× latent/pixel video super-resolution (720P → 1080P) |
| **BiRefNet_dynamic** | [ZhengPeng7 / BiRefNet](https://github.com/ZhengPeng7/BiRefNet) | MIT | Real-time Vulkan foreground segmentation / smart cutout (~165 ms) |

### 3. Core Open-Source Engines & Ecosystem Credits

- **Vulkan Neural Inference Backbone**: Deep gratitude to [Tencent/ncnn](https://github.com/Tencent/ncnn) (BSD-3-Clause) and [nihui](https://github.com/nihui) for pioneering the `*-ncnn-vulkan` ecosystem ([qwenimage-ncnn-vulkan](https://github.com/nihui/qwenimage-ncnn-vulkan), [zimage-ncnn-vulkan](https://github.com/nihui/zimage-ncnn-vulkan), [h3image-ncnn-vulkan](https://github.com/nihui/h3image-ncnn-vulkan), [h3-ncnn-vulkan](https://github.com/nihui/h3-ncnn-vulkan)), and to [Khronos Vulkan](https://www.khronos.org/vulkan/) & [MoltenVK](https://github.com/KhronosGroup/MoltenVK) (Apache-2.0) for enabling cross-vendor GPU and Apple Silicon zero-Python inference.
- **Rust / TypeScript / Desktop Stack**: [HuggingFace Candle](https://github.com/huggingface/candle) (Apache-2.0/MIT, powering `qwen3-tts-candle`), [napi-rs](https://napi.rs/) (MIT), [Bun](https://bun.sh/) (MIT), [Tauri v2](https://v2.tauri.app/) (Apache-2.0/MIT), [Three.js](https://threejs.org/) (MIT, powering the 3D Stage), [libopus](https://opus-codec.org/) (BSD-3-Clause), [LAME](https://lame.sourceforge.io/) (LGPL), and [DeepSeek](https://www.deepseek.com/) for visual prompt engineering and 3D scene composition.

### 4. Academic References

Our quantization, integer/sparse attention, KV caching, and long-horizon video inference architectures build upon the following foundational research works:

1. **SmoothQuant**: Guangxuan Xiao, Ji Lin, Mickael Seznec, Hao Wu, Julien Demouth, Song Han. *SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models*. ICML 2023. ([arXiv:2211.10438](https://arxiv.org/abs/2211.10438))
2. **FlashAttention / FlashAttention-2**: Tri Dao et al. *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness* (NeurIPS 2022) & *FlashAttention-2* (ICLR 2024). ([arXiv:2205.14135](https://arxiv.org/abs/2205.14135) · [arXiv:2307.08691](https://arxiv.org/abs/2307.08691))
3. **SageAttention**: Jintao Zhang, Jia Wei, Pengle Zhang, Jun Zhu, Jianfei Chen. *SageAttention: Accurate 8-Bit Attention for Plug-and-Play Inference Acceleration*. ICLR 2025. ([arXiv:2410.02367](https://arxiv.org/abs/2410.02367))
4. **KIVI**: Zirui Liu, Jiayi Yuan, Hongye Jin, Shaochen Zhong, Zhaozhuo Xu, Vladimir Braverman, Beidi Chen, Xia Hu. *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache*. ICML 2024. ([arXiv:2402.02750](https://arxiv.org/abs/2402.02750))
5. **Neighborhood Attention (NATTEN)**: Ali Hassani, Steven Walton, Jiachen Li, Shen Li, Humphrey Shi. *Neighborhood Attention Transformer*. CVPR 2023. ([arXiv:2204.07143](https://arxiv.org/abs/2204.07143))
6. **TaylorSeer**: Jiacheng Liu, Chang Zou, Yuanhuiyi Lyu, Junjie Chen, Linfeng Zhang. *From Reusing to Forecasting: Accelerating Diffusion Models with TaylorSeers*. 2025. ([arXiv:2503.06923](https://arxiv.org/abs/2503.06923))
7. **Rectified Flow**: Xingchao Liu, Chengyue Gong, Qiang Liu. *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow*. ICLR 2023. ([arXiv:2209.03003](https://arxiv.org/abs/2209.03003))
8. **Diffusion Forcing**: Boyuan Chen, Diego Marti Monso, Yilun Du, Max Simchowitz, Russ Tedrake, Vincent Sitzmann. *Diffusion Forcing: Next-token Prediction Meets Full-Sequence Diffusion*. NeurIPS 2024. ([arXiv:2407.01392](https://arxiv.org/abs/2407.01392))
9. **BiRefNet**: Peng Zheng, Dehong Gao, Deng-Ping Fan, Li Liu, Jorma Laaksonen, Wanli Ouyang, Nicu Sebe. *Bilateral Reference for High-Resolution Dichotomous Image Segmentation*. CAAI Artificial Intelligence Research, 2024. ([arXiv:2401.03407](https://arxiv.org/abs/2401.03407))

### 5. Citation

If you use `ncnn-image-studio` or the **Codec-Native DiT** architecture in your research, software, or writing, please consider citing:

```bibtex
@misc{ncnn_image_studio_2026,
  title        = {ncnn-image-studio: Zero-Python Full-Stack AI Image, Super-Resolution, Voice, and Codec-Native O(1)-VRAM Video Studio for Consumer Vulkan GPUs},
  author       = {HeiSir2014 and Contributors},
  year         = {2026},
  howpublished = {\url{https://github.com/HeiSir2014/ncnn-image-studio}}
}
```

### 6. License Notice

- Studio server, WebUI, Tauri desktop client, pure-Rust conversion/quantization tools, and documentation follow the repository license; individual C++/Rust submodules follow their respective upstream licenses (BSD-3-Clause / MIT / Apache-2.0).
- All third-party pretrained model weights remain the property of their respective authors and are governed by their original model licenses.
