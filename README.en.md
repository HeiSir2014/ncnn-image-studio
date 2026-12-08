# ncnn-image-studio

[简体中文](README.md) | **English**

A **zero-Python, full-stack local AI Image & Audio-Synced Video Studio + Heterogeneous Distributed Inference Cluster** for consumer Vulkan GPUs (**NVIDIA / AMD / Intel / Apple Silicon**).

Built end-to-end on **C++17 (`ncnn-vulkan` + extended `QuantGemm` / `INT8 16×16×32` CoopMat Tensor Core kernels) + Rust (`napi-rs` + native model converter & SmoothQuant quantizer) + Bun (TypeScript)** — driving 4 generative engines and dual-mode smart cutout under one unified Studio WebUI, Tauri v2 Desktop App, and OpenAI-compatible API. On a single **16 GB consumer GPU**, generate **2K cinematic stills** and **1344×768 48kHz audio-synced short films** completely offline.

> **Open-Source Engine Matrix (100% Pure C++17 / Vulkan, Zero Python)**:
> - **Studio Monorepo**: [HeiSir2014/ncnn-image-studio](https://github.com/HeiSir2014/ncnn-image-studio)
> - **MiniMax H3 Video Engine**: [HeiSir2014/h3-ncnn-vulkan](https://github.com/HeiSir2014/h3-ncnn-vulkan)
> - **MiniMax H3-Image Engine**: [HeiSir2014/h3image-ncnn-vulkan](https://github.com/HeiSir2014/h3image-ncnn-vulkan)
> - **Qwen-Image-2.1 Engine**: [HeiSir2014/qwenimage-ncnn-vulkan](https://github.com/HeiSir2014/qwenimage-ncnn-vulkan)
> - **Z-Image-Turbo Engine**: [HeiSir2014/zimage-ncnn-vulkan](https://github.com/HeiSir2014/zimage-ncnn-vulkan)

<p align="center">
  <img src="docs/showcase/qwen_02_studio_poster.webp" alt="NCNN IMAGE STUDIO — Zero-Python Consumer-GPU Image & Video Studio" width="100%" />
</p>

---

## 🎬 Showcase (100% Local on a Single RTX 4070 Ti SUPER 16 GB)

> Every still image and audio-synced video below was generated **100% locally with zero Python** on a single **16 GB consumer GPU** (`0 MiB` disk paging). All prompts, seeds, and parameters are archived in [docs/showcase/manifest.json](docs/showcase/manifest.json) and [docs/showcase/xianxia_60s.json](docs/showcase/xianxia_60s.json).

### 1. MiniMax H3-Video Quantization Tech Vlog, Short Film & 4-Genre Showreel (YouTube & Bilibili)

> **🔥 Featured Showcase Vlog (100% Local Zero-Python · 206GB → 24GB + 5-Outfit Snap Transformation & Code-Motion)**

<p align="center">
  <a href="https://youtu.be/rISsFNBH56E">
    <img src="docs/showcase/vlog_3min/cover_16x9.webp" alt="206GB to 24GB! Local Zero-Python ncnn H3 Vulkan Quantization + 5-Outfit Snap Vlog" width="88%" />
  </a>
</p>

<p align="center">
  <b>Watch Full 1080P Video</b>:
  <a href="https://youtu.be/rISsFNBH56E">▶️ YouTube (rISsFNBH56E)</a> ·
  <a href="https://www.bilibili.com/video/BV1VmkZzyEfQ/">📺 Bilibili (BV1VmkZzyEfQ)</a> ·
  <a href="docs/showcase/vlog_3min/README.md">📂 Full Open-Source Scripts & Storyboard</a>
</p>

| *Snowy Night Sword Duel* — 20-Shot 60s Xianxia Short Film | 4-Genre 24s Cinematic Showreel (8 Shots) |
| :---: | :---: |
| [![Watch on YouTube — Snowy Night Sword Duel 60s](docs/showcase/xianxia_60s_cover_16x9.webp)](https://youtu.be/KaniSNNxAP8) | [![Watch on YouTube — 4-Genre 24s Showreel](docs/showcase/showreel_grid.webp)](https://youtu.be/Yehbt8oLFCQ) |
| **Watch Full Video**: [▶️ YouTube](https://youtu.be/KaniSNNxAP8) · [📺 Bilibili](https://www.bilibili.com/video/BV1H8kdzEEFx/) | **Watch Full Video**: [▶️ YouTube](https://youtu.be/Yehbt8oLFCQ) · [📺 Bilibili](https://www.bilibili.com/video/BV1JYkdzjEU7/) |
| 20-shot chained `FL2VA` · native synced Chinese dialogue & pentatonic score · Qwen-Image-2.1 2-ref locked cover · [Script](docs/showcase/xianxia_60s.json) | Noir Detective / Xianxia / Rainy Drama / Hard Sci-Fi · 48kHz stereo audio-video sync · [Manifest](docs/showcase/manifest.json) |

### 2. MiniMax H3-Image (2K `1920×1088` Coarse-to-Fine + 2D Latent Upscaler)

| Noir Detective (`seed=101`) | Xianxia Swordswoman (`seed=202`) |
| :---: | :---: |
| ![Noir Detective](docs/showcase/h3img_01_noir.webp) | ![Xianxia Swordswoman](docs/showcase/h3img_02_xianxia.webp) |
| **Rainy Emotional Drama (`seed=303`)** | **Hard Sci-Fi Explorer (`seed=404`)** |
| ![Emotional Drama](docs/showcase/h3img_03_drama.webp) | ![Hard Sci-Fi](docs/showcase/h3img_04_scifi.webp) |

### 3. Qwen-Image-2.1 (Bilingual Typography) & Z-Image-Turbo (Fast Concept Art)

| Qwen-Image-2.1 Calligraphy Poster (`896×1280`) | Z-Image-Turbo Cyber Rain (`1024×1024`) | Z-Image-Turbo Immortal Peaks (`1024×1024`) |
| :---: | :---: | :---: |
| ![Xianxia Poster](docs/showcase/qwen_01_xianxia_poster.webp) | ![Cyber Alley](docs/showcase/zimg_01_cyber_alley.webp) | ![Immortal Peaks](docs/showcase/zimg_02_immortal_peaks.webp) |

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
2. Extract all native files (`qwenimage_c.dll`, `zimage_c.dll`, `h3image_c.dll`, `h3-ncnn-vulkan.exe`, `qwenimage_native.node`, etc.) into `bin/`.
3. Place converted models under `models/` and run `bun start`.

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
| **Qwen-Image-2.1** (1024×1024, 4-step LoRA) | `Q8_SQ` | `6.51 GB` | **`~4.3 s`** | **1.68×** vs Q4_1 | Crisp details & hands |
| **Qwen-Image-2.1** (1024×1024, 8-step) | `Dynamic Q4_SQ` (4.26 bpw) | `3.84 GB` | **`12.11 s`** | **1.45×** vs Q4_1 | PSNR `26.77 dB` (> Q4_1 `25.54 dB`) |
| **MiniMax H3-Video** (960×544, 56f, 8-step) | `Q4_SQ` (default) | `9.99 GB` | **`59.93 s`** | **1.43×–1.51×** | **DiT VRAM -2.34 GB** (`14.0 → 11.7 GB`) |
| **MiniMax H3-Image** (2K `1920×1088`, 6-step) | `Q4_SQ` | `9.99 GB` | **`10.54–11.16 s`** | **1.57×–1.66×** | Zero load overhead |
| **Z-Image-Turbo** (1024×1024, 8-step) | `W8A8-INT8` + SQ | — | **~2× faster** | **~2.0×** | SSIM `0.9205` |

### Pure-Rust Offline `repack-q4-sq` (Zero Extra Downloads)

Convert existing local `11.72 GB` `Q4_1` H3-Video / H3-Image weights to `9.99 GB` `Q4_SQ` in ~20 seconds:

```bash
cargo run --release --manifest-path tools/qwenimage-quantize/Cargo.toml -- \
  repack-q4-sq \
  --in  models/h3/transformer \
  --out models/h3/transformer_q4sq
```

---

## 🎛️ GPU VRAM Tuning Matrix

| GPU Tier | Recommended Image Models | Recommended Video Settings (MiniMax H3) |
| :--- | :--- | :--- |
| **8 GB VRAM** | `Qwen-Image-2.1 Dynamic Q4_SQ` (`3.84 GB`) · `Z-Image-Turbo` | `640×384` · 32–40 frames · `Q4_SQ` + low-VRAM streaming |
| **12 GB VRAM** | `Qwen-Image-2.1 Q8_SQ` (`6.51 GB`) · `H3-Image Q4_SQ` | `768×448` · 40–56 frames · `Q4_SQ` |
| **16 GB VRAM** | All 4 image engines (`Q8_SQ` / `Q4_SQ`, 2K H3-Image) | `960×544` 56f `Q4_SQ` (~60s DiT) or `1344×768` via double 3D Latent Upscaler |
| **24 GB+ VRAM / Apple Silicon Unified** | Full resident multi-engine (`Q8_SQ` / BF16) | `1280×720`+ native 80–120f + 2× 3D Latent Upscaler |

---

## 🌐 Distributed Gateway / Worker Cluster

Connect multiple Windows / Linux / macOS GPUs behind NAT via outbound reverse WebSockets (`WSS`):

```bash
# Gateway (lightweight CPU server)
cp .env.example .env   # Set QI_ROLE=gateway, QI_API_KEYS, QI_WORKER_TOKENS
bun run setup:gateway && bun run gateway

# GPU Worker (run one per GPU with QI_GPU_ID=0, 1, ...)
cp .env.example server/.env.worker   # Set QI_ROLE=worker, QI_GATEWAY_URL, QI_WORKER_TOKENS
bun run worker
```

---

## 🔌 API Endpoints & Changelog

| Endpoint | Method | Description |
| :--- | :---: | :--- |
| `/v1/images/generations` | `POST` | Multi-engine text-to-image, multi-ref edit, ControlNet, SSE progress |
| `/v1/images/edits` | `POST` | Multipart 1–10 reference image editing |
| `/v1/videos/generations` | `POST` | MiniMax H3-Video (`t2va` / `fl2va` / `ref2va`, 48kHz audio sync) |
| `/v1/videos/concat` | `POST` | FFmpeg multi-shot concatenation into `+faststart` MP4 |
| `/v1/images/cutout` | `POST` | BiRefNet_dynamic Vulkan smart cutout (~165 ms) |
| `/api/3dbox/generate-scene` | `POST` | DeepSeek natural-language → Three.js 3D Box scene graph |
| `/api/settings` | `GET` / `POST` | Read/update local LLM settings (persisted to `server/.env`) |
| `/health` / `/v1/models` / `/openapi.json` | `GET` | Cluster telemetry, capabilities matrix, and OpenAPI 3.1 spec |

See [CHANGELOG.md](CHANGELOG.md) for full version history and per-release notes.

---

## 📚 Technical Docs & Credits

- [System Architecture](docs/architecture.md) · [Docs Index](docs/README.md)
- [BF16 / Q8 / Dynamic Q4 / 4-Step LoRA Profiling Report](docs/bf16-profiling-report.md)
- [10-Item SOTA Evaluation Report](docs/sota-evaluation-report.md)
- [sd.cpp (`ggml-vulkan`) vs ncnn-vulkan Research](docs/sdcpp-vs-ncnn-research.md)

## 🗺️ Roadmap

- [x] **16GB Single-GPU 25–30s Long Video (100% VRAM Resident)**: CoopMat `pack1` Radial block-sparse attention + RIFLEx long-video RoPE + BF16 CoopMat Video VAE (2.4× faster) + `.raw.mkv` fast uncompressed output + `--strict-vram` zero-PCIe guard
- [ ] **Live Denoising Preview & Mid-Denoise Interactive Steering**:
  - [ ] `<2ms` VAE-free live preview via fitted H3 `24×3 Latent2RGB` projection streamed per DiT step to Studio UI
  - [ ] **Level 1 Early Abort & Latent Branching**: cancel bad seeds at Step 1 or fork multiple endings from a Step 2 `x_t` snapshot
  - [ ] **Level 2 Live Prompt Hot-Swap**: steer lighting, props, and acting mid-denoise while preserving macro camera motion
  - [ ] **Level 3 Spatio-Temporal Mask Locking & Inpainting**: freeze good time/space regions and re-noise only flawed segments

---

**Credits**: [Qwen-Image-2.1](https://github.com/QwenLM/Qwen-Image-2.1), Z-Image-Turbo, MiniMax H3, BiRefNet, [nihui](https://github.com/nihui) (`*-ncnn-vulkan`), and [Tencent/ncnn](https://github.com/Tencent/ncnn).
