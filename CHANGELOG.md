# Changelog

All notable changes to **ncnn-image-studio** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

---

## [0.5.2] - 2026-12-10

### Added
- **Zero-Dependency Native Tauri v2 Desktop Client (`desktop/`)**:
  - Bundles standalone `studio-server` Sidecar (`bun build --compile`) + embedded HTML/CSS/JS + native Vulkan engines for true double-click launch without installing Bun.
  - Dynamic loopback port + per-launch one-time desktop token authentication, read-only resource vs writable user-data directory split, system tray hide/restore, macOS Reopen, native notifications, and GitHub Releases signed auto-updater (with persisted startup auto-check toggle).
- **Resumable Local Model Manager (`server/src/model_manager.ts`)**:
  - Full-page model manager with custom storage directory picker, mirror selector (`hf-mirror.com` / `huggingface.co`), HTTP Range resumable downloads, live SSE progress, disk space checks, and zero-restart engine hot-reload.
- **Full-Page Desktop & WebUI Redesign (`server/ui/index.html`)**:
  - Collapsible icon-rail sidebar (`80px` symmetric rail on macOS / `68px` on WebUI), full-page Assets / Models / Settings / Logs / About views (zero ugly modal popups), museum-grade Gallery Lightbox with floating glass dock & sticky inspector header, unified SVG close buttons, and browser/mobile back-gesture modal exit.
  - Multi-prompt async generation queue with real-time shimmering placeholder cards (reconciled with server `running` SSE & `0-VAE` live DiT preview), 8-second duplicate-submission guard, and fixed header/footer action slots.
- **Asset Library (`server/src/assets_catalog.ts`)**:
  - Standalone manifest support (Polyfork CC BY 4.0 3D models + curated reference images & prompt recipes) with zero-Referer direct browser loading (`referrerPolicy="no-referrer"`) and automatic proxy fallback.
- **Auto-Saved Persistent Workspace Drafts (Desktop + WebUI + Mobile)**:
  - Dual-layer persistence (`localStorage` for Create & Video storyboard/timeline parameters + `IndexedDB` for full-resolution reference images and ControlNet files) with explicit one-click Clear Draft buttons.

---

## [0.5.1] - 2026-12-10

### Added
- **H3-Video `H3HeadGroupAttention` (Head-Grouped Zero-Copy QKV Slicing + Fused Vulkan Compute Shaders)** (`h3-ncnn-vulkan`):
  - Zero-copy `n_offset` row-sliced `W4A8` / `W8A8` INT8 Cooperative Matrix QKV projection in `QuantGemm`, adaptively grouping the 56 attention heads into `G=8` (short sequences) or `G=4` (`>24K` tokens) with single-`act_i8` reuse on long sequences.
  - Three fused Vulkan compute shaders (`RMSNorm + RoPE + HeadPermute`, `V-Permute`, and `ScatterOut`) eliminating 11 intermediate memory-bound layers per DiT block and preserving full FP32 precision between Q/K RMSNorm and RoPE.
  - Direct `pack1` CoopMat FlashAttention dispatch (`run_direct_attention_group`) and exact `shape_memory` workspace budget accounting (`--strict-vram` / `plan_memory`).
  - **Benchmarks (RTX 4070 Ti SUPER 16 GB · `h3-turbo8-q4sq`)**:
    - `896×512 · 73f` (3s): DiT workspace drops **`1,915 → 1,499 MiB` (-416 MiB / -21.7%)** while steady-state DiT speeds up **`+2.9%`** (`8.56–8.58 → 8.31–8.32 s/step`).
    - `896×512 · 243f` (**10.1s single-window**, no sliding window): DiT workspace drops **`5,958 → 4,399 MiB` (-1,559 MiB / -26.2%)**, turning 10s single-window generation on 16 GB GPUs from PCIe-paged (`3,304 MiB` RAM) into **100% VRAM resident (`0 MiB` paging)**.
    - `1344×768 · 121f` (5s 768p): DiT workspace drops **`6,798 → 5,249 MiB` (-1,549 MiB)**, cutting paged weights by **82%**.
  - Optional debug toggle `H3_NO_HEADGROUP_QKV=1` for A/B comparison; automatic graceful fallback for LoRA and rough-mode graphs.
- **FL2VA First-Frame Conditioning in MultiDiffusion Sliding Window**: `--md-window` (`pin` / `warmup`) now supports single first-frame keyframe conditioning (`-t fl2va -i keyframe.png`).

---

## [0.4.1] - 2026-12-08

### Added
- **Standalone Tauri v2 Desktop Client (`desktop/`)**: Native Rust shell reusing `server/ui/` (zero duplicate frontend), with automatic local Bun server lifecycle management, live GPU VRAM/temperature/utilization telemetry bar (`nvidia-smi` with Vulkan fallback), and one-click local `outputs/` folder access.
- **Interactive 3D Box Stage (`🧊 3D 舞台`)**:
  - Three.js viewport with `OrbitControls` & `TransformControls` (`W`/`E`/`R`/`Del`), 10 procedural primitives, and 4 offline cinematic presets.
  - Free `.glb` / `.gltf` 3D model drag-and-drop & file picker (`GLTFLoader` with automatic 1.75m height normalization and `y=0` floor alignment).
  - **DeepSeek Natural-Language 3D Scene Builder** (`POST /api/3dbox/generate-scene`): turns Chinese/English descriptions into editable 3D layouts, camera framing, lighting, and suggested generation prompts.
  - Shaded / auto-fitted Linear Depth Map / Wireframe render modes with one-click **Send to ControlNet Depth**, **Send to Edit Reference**, and **Download PNG**.
- **Custom Studio App Icon**: Multi-round designed app icon generated locally with Qwen-Image-2.1 Vulkan (`server/ui/logo.png`, `desktop/src-tauri/icons/icon.png` & `icon.ico`).
- **Automated Release Notes**: `.github/workflows/release.yml` now extracts per-version release notes directly from `CHANGELOG.md`.

### Fixed
- **Linux Shared Library Linking (`-fPIC`)**: Enabled `CMAKE_POSITION_INDEPENDENT_CODE=ON` in `zimage-ncnn-vulkan` and `h3image-ncnn-vulkan` codec dependencies (`libjpeg-turbo`, `zlib-ng`, `libpng`, `libwebp`) so `libzimage_c.so` and `libh3image_c.so` link cleanly on `ubuntu-22.04`.

---

## [0.4.0] - 2026-12-08

### Added
- **INT8 `16×16×32 → INT32` Cooperative Matrix + SmoothQuant (`Q8_SQ` / `Q4_SQ`) across all 4 engines**:
  - **Qwen-Image-2.1**: `q8-sq` (`6.51 GB`) achieves **2.04× faster DiT** (`20.13 s → 9.88 s`, SSIM `0.9834`, PSNR `34.54 dB`); `dynamic-q4-sq` (`3.84 GB`) achieves **1.45× faster DiT** than `Q4_1` with higher PSNR (`26.77 dB` vs `25.54 dB`); 4-step LoRA warm DiT drops to **~4.3 s**.
  - **MiniMax H3-Video (`Q4_SQ` default)**: DiT VRAM drops **`14,386 MiB → 11,993 MiB` (-2.34 GB)** and 8-step `960×544 56f` DiT speeds up **1.43×–1.51×** (`85.78 s → 59.93 s`).
  - **MiniMax H3-Image (`Q4_SQ`)**: 2K (`1920×1088` 6-step) DiT speeds up **1.57×–1.66×** (`17.54 s → 10.54–11.16 s`).
  - **Z-Image-Turbo**: `W8A8-INT8` + SmoothQuant (~2× faster warm DiT, SSIM `0.9205`).
- **Pure-Rust `repack-q4-sq` Tool**: Zero-download multithreaded repacker in `tools/qwenimage-quantize` converting local `11.72 GB` `Q4_1` DiT weights to `9.99 GB` `Q4_SQ` (`min_cos = 0.9925`).
- **Documentation & Showcases**: Overhauled `README.md` with 3-step quick start, Bilibili + YouTube video showcases, per-model conversion & SmoothQuant guides, 8/12/16/24 GB & Apple Silicon tuning table, and 16 GB `1344×768` double 3D latent upscaler recipe.

---

## [0.3.0] - 2026-12-06

### Added
- Multi-engine prebuilt native binaries for Windows x64, Linux x64, and macOS arm64:
  - `qwenimage_c` (Qwen-Image-2.1 + BiRefNet_dynamic cutout)
  - `zimage_c` (Z-Image-Turbo)
  - `h3image_c` (MiniMax H3-Image with BF16 CoopMat Flash-SDPA)
  - `h3-ncnn-vulkan` (MiniMax H3-Video T2VA / FL2VA / Ref2VA + 48 kHz stereo audio)
  - `qwenimage_native.node` (Rust `napi-rs` zero-Python binding)

---

## [0.2.0] - 2026-12-04

### Added
- Distributed Gateway / Worker WebSocket cluster with VRAM-aware scheduling.
- ControlNet Depth / Canny / Pose conditioning and BiRefNet background cutout.
- DeepSeek structured prompt optimizer and technical architecture documentation.

---

## [0.1.2] - 2026-12-03

### Added
- L1/L2 Disk LRU Cache for Qwen-Image-2.1 conditioning & prompt reuse.
