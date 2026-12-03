# ncnn-image-studio

A **zero-Python**, high-performance local AI Image Generation & Multi-Reference Editing Studio built with **Bun + TypeScript + Rust (`napi-rs`) + C ABI (`ncnn-vulkan`)**.

Designed with a **pluggable multi-engine driver architecture** and optional **Gateway + GPU Worker Cluster** mode, allowing you to seamlessly run locally on a single GPU or connect multiple heterogeneous GPU nodes over reverse WebSocket.

---

## Highlights

- **Zero Python Stack**: Pure `Bun.serve` HTTP server + Rust `napi-rs` native addon + persistent C ABI shared library (`qwenimage_c.{dll,so,dylib}`).
- **Prebuilt Releases + Quantized Model Pack**: No local C++ / Rust compilation required—`bun run setup` downloads prebuilt native binaries from GitHub Releases and pre-quantized Dynamic-Q4 weights from [`heisir/qwen-image-2.1-ncnn-q4`](https://huggingface.co/heisir/qwen-image-2.1-ncnn-q4) with resumable downloads and zero-copy shared component linking.
- **Fast on 16 GB Consumer Vulkan GPUs**:
  - **Dynamic Q4 Quantization + 4-Step LoRA** (`tools/qwenimage-quantize`): 29.04 GB BF16 → **11.56 GB** (`min_cos ≥ 0.995`), keeping Text Encoder, Transformer, ControlNet, and VAE resident simultaneously.
  - **Autotuned `64×128×32` `VK_KHR_cooperative_matrix` Tensor Core Shader** (in submodule [`HeiSir2014/qwenimage-ncnn-vulkan`](https://github.com/HeiSir2014/qwenimage-ncnn-vulkan/tree/develop)):
    - `512×512` T2I (Hot): **~2.9 s** end-to-end HTTP
    - `1024×1024` T2I (Hot): **~12.3 s** end-to-end HTTP
    - `1024×1024` Image Edit (Hot): **~28.2 s** end-to-end HTTP
    - `1920×1080` 16:9 Wide: Seamless tiled VAE decode with **0 OOM**
- **Unified OpenAI-Standard API**:
  - `POST /v1/images/generations` — Text-to-Image, JSON Multi-Reference Editing (`images: string[]`, 1–10 images), ControlNet, Native RGBA Transparent Output, & SSE Streaming
  - `POST /v1/images/edits` — Multipart Multi-Reference Editing (1–10 images)
  - `GET /v1/models`, `GET /openapi.json`, `GET /health`, `POST /api/unload`, `POST /api/optimize-prompt`
- **Modern Studio WebUI** (`server/ui/index.html`):
  - Before / After Split Comparison Slider, Zoom/Pan Lightbox & Filmstrip
  - DeepSeek Vision Prompt Optimizer (`deepseek-flash`) with 1-click Undo
  - Style Presets, 1-Click Remix, Favorites, Cluster Monitor, & Interactive API Docs

---

## Quick Start (Zero Compile, Zero Python)

### 1. Install Bun
Install [Bun](https://bun.sh/) `>= 1.1` (the only runtime dependency).

### 2. Clone & Auto-Setup
```bash
git clone https://github.com/HeiSir2014/ncnn-image-studio.git
cd ncnn-image-studio/server
bun install

# Download prebuilt native binaries (GitHub Release) + Dynamic-Q4 models (~19.1 GB)
bun run setup

# Or download the lighter 4-Step + ControlNet pack (~14.4 GB):
# bun run setup:4step

# Optional: use HuggingFace mirror for faster downloads
# HF_ENDPOINT=https://hf-mirror.com bun run setup
```

### 3. Start Studio
```bash
# macOS / Linux
./start.sh

# Windows (PowerShell)
.\start.ps1
```
Open **http://127.0.0.1:8787** in your browser.

---

## Deployment Modes (Standalone / Gateway / Worker)

- **Standalone (default)**: Single machine running both WebUI/API and local GPU inference (`QI_ROLE=standalone`).
- **Gateway (CPU VPS)**: Lightweight public entrypoint with API Key auth & WebUI, no GPU/models needed:
  ```bash
  cd server && bun install && bun run setup:gateway
  # Configure QI_ROLE=gateway, QI_API_KEYS, QI_WORKER_TOKENS in .env, then run ./start.sh
  ```
- **GPU Worker**: Connects outbound via WebSocket (`wss://`) to a Gateway node:
  ```bash
  # Configure QI_GATEWAY_URL, QI_WORKER_ID, QI_WORKER_TOKEN in server/.env.worker
  ./start-worker.sh      # or .\start-worker.ps1 on Windows
  ```

---

## Build from Source (Optional)

If you want to compile the C++ engine and Rust N-API addon yourself:

```bash
git submodule update --init --recursive

# 1. Build C++ engine (qwenimage_c.{dll,so,dylib})
cmake -S qwenimage-ncnn-vulkan/src -B qwenimage-ncnn-vulkan/build -DCMAKE_BUILD_TYPE=Release
cmake --build qwenimage-ncnn-vulkan/build --config Release -j

# 2. Build Rust napi-rs addon
cd server
bun run build:native
bun run start
```

---

## Pre-Quantized Models

Official pre-quantized Dynamic-Q4 ncnn-vulkan model pack:
- **HuggingFace**: [`heisir/qwen-image-2.1-ncnn-q4`](https://huggingface.co/heisir/qwen-image-2.1-ncnn-q4)
- `bun run setup` automatically downloads all required files with Range resume and creates zero-copy symlinks/junctions for shared components (`processor`, `vae`, `vision`, `text_encoder`, `controlnet`).

---

## Documentation & Benchmarks

- [BF16 / Q8 / Dynamic Q4 / 4-Step LoRA / Shader Autotuning Report](docs/bf16-profiling-report.md)
- [10-Case SOTA Studio Evaluation Report (T2I & Multi-Ref Editing)](docs/sota-evaluation-report.md)
- [Quantization & Zero-Python API Design Plan](docs/quantization-and-api-plan.md)
- [sd.cpp vs ncnn-vulkan Deep Dive](docs/sdcpp-vs-ncnn-research.md)
