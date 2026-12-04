# ncnn-image-studio

[简体中文](README.md) | **English**

A **zero-Python, zero-compile** local AI Image Generation & Multi-Reference Editing Studio powered by **Bun + TypeScript + Rust (`napi-rs`) + C ABI (`ncnn-vulkan`)**.

Runs on **NVIDIA / AMD / Intel / Apple Silicon (MoltenVK)** GPUs via Vulkan, featuring an **OpenAI-compatible Images API**, **native RGBA transparent image generation**, **Unified ControlNet**, **Dual-Mode Smart Cutout (Server BiRefNet Vulkan GPU + Browser-Local ncnn WASM)**, **DeepSeek Vision Prompt Optimizer**, and a **Gateway + Heterogeneous GPU Worker Cluster** with **Encode → Denoise pipeline disaggregation & direct LAN transfer**.

---

## Highlights

- **Zero Python Stack**: [Bun](https://bun.sh/) `>= 1.1` is the only runtime dependency—no Python, PyTorch, CUDA, or Conda.
- **Zero-Compile Deployment (Prebuilt Releases + Quantized Model Pack)**:
  - GitHub Releases ship prebuilt native binaries for Windows (x64), Linux (x64), and macOS (Apple Silicon arm64) (`qwenimage_c.{dll,so,dylib}` + `qwenimage_native.node`).
  - Official pre-quantized Dynamic-Q4 model pack at [`heisir/qwen-image-2.1-ncnn-q4`](https://huggingface.co/heisir/qwen-image-2.1-ncnn-q4). A single `bun run setup` command handles resumable downloads, mirror overrides (`HF_ENDPOINT`), and zero-copy symlinks/junctions for shared components.
- **Full-Pipeline VRAM Residency on 16 GB Consumer Vulkan GPUs**:
  - **Dynamic Q4 Quantization** (`tools/qwenimage-quantize`): 29.04 GB BF16 → **11.56 GB** (`min_cos ≥ 0.995`), keeping Text Encoder, Transformer, ControlNet, and VAE resident simultaneously with automatic idle VRAM unload (`QI_IDLE_UNLOAD_SEC`).
  - **Autotuned `64×128×32` `VK_KHR_cooperative_matrix` Tensor Core Shader** (in submodule [`HeiSir2014/qwenimage-ncnn-vulkan`](https://github.com/HeiSir2014/qwenimage-ncnn-vulkan/tree/develop)):
    - `512×512` T2I (Hot, 4-Step): **~2.9 s** end-to-end HTTP
    - `1024×1024` T2I (Hot, 4-Step): **~12.3 s** end-to-end HTTP
    - `1024×1024` Image Edit (Hot, 4-Step): **~28.2 s** end-to-end HTTP (KV Cache 100% in VRAM)
    - `1920×1080` 16:9 Wide: Seamless tiled VAE decode with **0 OOM**
- **Unified OpenAI-Compatible API + Advanced Extensions**:
  - `POST /v1/images/generations` — Text-to-Image, JSON Multi-Reference Editing (`images: string[]`, 1–10 images), ControlNet (`control_image` + `control_scale`), native RGBA transparent output, SSE streaming progress & cancellation.
  - `POST /v1/images/edits` — Multipart Multi-Reference Editing (1–10 images).
  - `POST /v1/images/cutout` — High-precision background removal powered by `BiRefNet_dynamic` with custom Vulkan `MatMul` / `ExpandDims` / `DeformableConv2D` ops + BF16/FP16 CoopMat (**~165 ms** pure inference / **~211 ms** end-to-end on RTX 4070 Ti SUPER), supporting explicit `response_format` (`binary` / `b64_json`) + HTTP `Accept` content negotiation and optional grayscale mask output.
  - `GET /v1/models`, `GET /openapi.json`, `GET /health`, `POST /api/unload`, `POST /api/optimize-prompt`.
- **Modern Studio WebUI** (`server/ui/index.html` + `server/ui/wasm/`):
  - History API SPA routing (`/`, `/works`, `/tasks`, `/cutout`, `/nodes`, `/docs`) with full reload and back/forward support;
  - **Smart Cutout Studio (`/cutout`)**: Seamlessly switches between server-side `BiRefNet_dynamic` Vulkan GPU and **browser-local `BiRefNet_lite` ncnn WASM** (SIMD128 + pthreads with mobile single-thread zero-copy fallback, Cache Storage persistence, proxy downscale + full-resolution alpha compositing, backdrop swatches, gesture-aware split slider, and send-to-create);
  - Before / After split comparison slider, full-original Lightbox with per-image node/seed/timings attribution, DeepSeek Vision Prompt Optimizer with 1-click Undo, Style Presets, 1-Click Remix, Favorites, Dark/Light themes, interactive API Docs, and Cluster Monitor.
- **Pluggable Multi-Engine & Disaggregated Heterogeneous GPU Cluster**:
  - Clean `EngineDriver` + `EngineRegistry` abstraction (`server/src/engines/`) with **L1 Vision/VAE & L2 Condition Disk LRU Cache** (`QI_DISK_CACHE_MB`) for fast reference-image and repeated-prompt reuse;
  - Supports **Standalone**, **Gateway (CPU VPS, no GPU required)**, and **Worker (outbound WSS GPU nodes with ETA-aware scheduling & parallel batch fan-out)**;
  - **Encode → Denoise Pipeline Disaggregation (`QI_WORKER_ROLES`)**: Run high-memory/unified-memory nodes as `encode` and 12 GB discrete GPUs as `denoise` (or `denoise,full`), transferring `QIC1` condition blobs directly over LAN HTTP (`QI_WORKER_LAN_PORT`) with cross-node KV cache affinity fast paths and pipeline overlap.

---

## Architecture

> See the full technical architecture, `QIC1` disaggregated pipeline sequence, and browser WASM design in [docs/architecture.md](docs/architecture.md).

```mermaid
flowchart LR
    UI["Studio WebUI (SPA)<br/>Create · Works · Cutout · Nodes · Docs"] --> API["Bun HTTP/WS Server<br/>OpenAI API · Auth · SQLite · SSE · COOP/COEP"]
    UI -.->|"Zero-Server-Load Cutout"| WASM["Browser ncnn WASM<br/>BiRefNet_lite SIMD128+pthreads"]
    Client["OpenAI SDK / curl"] --> API
    API -->|"Standalone"| Reg["EngineRegistry<br/>Resident VRAM · L1/L2 Disk LRU · Idle Unload"]
    API -.->|"Gateway Cluster (WSS)"| Hub["WorkerHub<br/>ETA Planner · Encode→Denoise · Batch Fan-Out"]
    Hub -.-> WFull["Full GPU Worker<br/>(16GB+ Full Pipeline)"]
    Hub -.-> WEnc["Encode Worker<br/>(Text/Vision/VAE Enc)"]
    Hub -.-> WDen["Denoise Worker<br/>(12GB+ DiT+VAE Dec)"]
    WEnc -.->|"Same-LAN QIC1 HTTP Direct"| WDen
    Reg --> Qwen["QwenDriver & Cutout<br/>qwenimage_native.node -> libqwenimage_c"]
```

---

## Quick Start (Zero Compile, Zero Python)

Identical commands on Windows, macOS, and Linux—only [Bun](https://bun.sh/) `>= 1.1` is required:

```bash
# 1. Clone (no --recursive needed for prebuilt deployment)
git clone https://github.com/HeiSir2014/ncnn-image-studio.git
cd ncnn-image-studio

# 2. Download prebuilt native binaries + Dynamic-Q4 model pack (~19.1 GB, resumable)
bun run setup

# (Optional) Lighter 4-Step + ControlNet pack (~14.4 GB, skips 8-Step Turbo):
# bun run setup:4step

# (Optional) Use a HuggingFace mirror:
# HF_ENDPOINT=https://hf-mirror.com bun run setup

# 3. Start Studio (default: http://127.0.0.1:8787)
bun start
```

> **Tip**: Running `bun start` automatically checks for dependencies, prebuilt native binaries, and models, invoking `bun run setup` if anything is missing.

Open **http://127.0.0.1:8787** in your browser.

---

## Pre-Quantized Model Pack (`heisir/qwen-image-2.1-ncnn-q4`)

Hosted on HuggingFace: [`https://huggingface.co/heisir/qwen-image-2.1-ncnn-q4`](https://huggingface.co/heisir/qwen-image-2.1-ncnn-q4)

| Path | Precision | Size | Notes |
| :--- | :---: | ---: | :--- |
| `qwenimage21/processor/` | — | 3 MB | BPE tokenizer (`vocab.txt`, `merges.txt`) |
| `qwenimage21/vae/` | BF16 | 0.62 GB | Native 4-channel RGBA VAE (transparent PNG/WebP) |
| `qwenimage21/vision/` | BF16 | 1.08 GB | Multi-reference vision encoder (up to 10 images) |
| `qwenimage21/text_encoder/` | Dynamic-Q4 | 5.20 GB | Quantized Qwen text encoder |
| `qwenimage21/controlnet/` | Dynamic-Q4 | 2.56 GB | Unified ControlNet (Clay/Grayscale, Depth, Canny, Lineart, HED, MLSD, Pose, Scribble) |
| `qwenimage21-q4-base-4step/transformer/` | Dynamic-Q4 | 4.67 GB | Base 4-Step Transformer (paired with 4-Step LoRA, default) |
| `qwenimage21-q4-turbo/transformer/` | Dynamic-Q4 | 4.67 GB | 8-Step Turbo Transformer (recommended for crisp RGBA transparent images) |
| `loras/Qwen-Image-2.1-Fun-Acc-4Step.safetensors` | BF16 | 0.32 GB | Official 4-step acceleration LoRA |

- **Full pack (`bun run setup`)**: ~**19.1 GB** (4-Step Base + 8-Step Turbo + ControlNet).
- **Compact pack (`bun run setup:4step`)**: ~**14.4 GB** (skips 8-Step Turbo).
- **Zero-copy linking**: `bun run setup` automatically links shared components (`processor`, `vae`, `vision`, `text_encoder`, `controlnet`) via symlinks (or unprivileged Junctions on Windows).

### `bun run setup` Options

```bash
bun run setup -- --help                        # Show all options
bun run setup -- --preset 4step                # Download compact 14.4 GB pack
bun run setup -- --role gateway                # Gateway setup (skips binaries & models)
bun run setup -- --release v0.2.0              # Pin a specific GitHub Release tag
bun run setup -- --skip-models                 # Update prebuilt native binaries only
bun run setup -- --skip-binaries               # Download/verify model weights only
bun run setup -- --hf-endpoint https://hf-mirror.com
```

---

## Deployment Modes (Standalone / Gateway / Worker)

### 1. Standalone (Default)
Single machine with a Vulkan GPU serving both the WebUI/API and local inference:
```bash
bun run setup
bun start
```

### 2. Gateway (Lightweight CPU VPS, No GPU Required)
Public entrypoint with API Key authentication and WebUI, dispatching jobs to remote GPU workers:
```bash
bun run setup:gateway
```
Configure `.env`:
```env
QI_ROLE=gateway
HOST=0.0.0.0
PORT=8787
QI_AUTH_REQUIRED=1
QI_API_KEYS=sk-your-api-key-1,sk-your-api-key-2
QI_WORKER_TOKENS=wk-your-worker-token
QI_PUBLIC_BASE_URL=https://your-studio.example.com
```
Start the gateway:
```bash
bun run gateway
```

### 3. GPU Worker (Outbound WebSocket, No Public IP Needed)
Run on one or more GPU machines (heterogeneous GPUs supported):
```bash
bun run setup -- --role worker
```
Create `server/.env.worker`:
```env
QI_ROLE=worker
QI_GATEWAY_URL=wss://your-studio.example.com/ws/worker
QI_WORKER_ID=gpu-node-01
QI_WORKER_TOKEN=wk-your-worker-token
QI_IDLE_UNLOAD_SEC=300
```
Start the worker:
```bash
bun run worker
```

> **Heterogeneous Pipeline Disaggregation (Optional)**: If your LAN has both a high-memory encoder node (e.g., Apple Silicon) and a 12 GB discrete GPU, set `QI_WORKER_ROLES=encode` and `QI_WORKER_ROLES=denoise,full` respectively. Workers auto-detect their private IPv4 `/24` LAN group and serve `QIC1` condition blobs directly over LAN HTTP (`QI_WORKER_LAN_PORT`, default `18790`) for overlapped encode/denoise execution.

---

## Environment Variables (`.env.example`)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `QI_ROLE` | `standalone` | Server role: `standalone` / `gateway` / `worker` |
| `HOST` / `PORT` | `127.0.0.1` / `8787` | HTTP bind host & port |
| `QI_BACKEND` | `c_api` | Inference backend: `c_api` (resident shared lib, recommended) or `cli` |
| `QI_IDLE_UNLOAD_SEC` | `300` | Auto-unload VRAM after N idle seconds (`0` = never unload) |
| `QI_GPU_ID` | auto | Vulkan GPU device index (`-1` = CPU) |
| `QI_DLL_PATH` | auto | Override `qwenimage_c.{dll,so,dylib}` path (auto-searches `bin/` → `server/native/` → build dir) |
| `QI_MODEL_DIR` | auto | Override custom model directory |
| `QI_CUTOUT_MODEL_DIR` | `models/birefnet-dynamic` | BiRefNet_dynamic cutout model directory (cutout auto-disables if absent) |
| `HF_ENDPOINT` | `https://huggingface.co` | HuggingFace endpoint/mirror URL |
| `HF_TOKEN` | empty | Optional HuggingFace access token |
| `DEEPSEEK_API_KEY` | empty | Enables Studio AI Prompt Optimization |
| `DEEPSEEK_API_BASEURL` | `https://api.deepseek.com` | DeepSeek API base URL |
| `DEEPSEEK_MODEL` | `deepseek-flash` | Prompt optimizer model name |
| `QI_AUTH_REQUIRED` | `0` (`1` in gateway) | Require API Key / Session Cookie authentication |
| `QI_API_KEYS` | empty | Comma-separated client API keys |
| `QI_WORKER_TOKENS` | empty | Comma-separated worker authentication tokens |
| `QI_PUBLIC_BASE_URL` | `http://$HOST:$PORT` | Public base URL for `response_format=url` outputs |
| `QI_GATEWAY_URL` | `ws://127.0.0.1:8787/ws/worker` | Gateway WebSocket endpoint for workers |
| `QI_WORKER_ID` | hostname | Display ID for this worker node |
| `QI_WORKER_TOKEN` | empty | Worker token matching gateway's `QI_WORKER_TOKENS` |
| `QI_WORKER_ROLES` | `full` | Pipeline stage roles (comma-separated): `full` / `encode` / `denoise` |
| `QI_WORKER_LAN_GROUP` | auto | LAN group label for direct transfer (auto-inferred from private IPv4 `/24`) |
| `QI_WORKER_LAN_PORT` | `18790` | Encoder LAN HTTP port for direct `QIC1` transfer (`0` disables & uses WS fallback) |
| `QI_WORKER_LAN_URL` | auto | Override encoder advertised LAN HTTP base URL |
| `QI_DISK_CACHE_MB` | `2048` | L1/L2 Disk LRU cache size limit in MB (`0` to disable) |
| `QI_DISK_CACHE_DIR` | auto | Custom disk cache directory path |

---

## API Quick Reference

Full OpenAPI 3.1 schema is served at `GET /openapi.json` alongside interactive docs in the WebUI.

```bash
curl -X POST http://127.0.0.1:8787/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen-image-2.1-4step",
    "prompt": "A cozy sunlit ceramic studio with handmade pottery on a wooden table, 35mm film photography",
    "size": "1024x1024",
    "response_format": "url"
  }'

# Background removal (binary white-background JPEG by default)
curl -X POST http://127.0.0.1:8787/v1/images/cutout \
  -F "image=@input.jpg" -F "bg=white" -o cutout_white.jpg

# Background removal (transparent PNG + grayscale mask via response_format=b64_json or Accept: application/json)
curl -X POST http://127.0.0.1:8787/v1/images/cutout \
  -H "Accept: application/json" \
  -F "image=@input.jpg" -F "bg=transparent" -F "response_format=b64_json" -F "return_mask=1"
```

---

## Build from Source (Optional)

Prerequisites: [Bun](https://bun.sh/) `>= 1.1`, [Rust](https://rustup.rs/) `>= 1.80`, CMake `>= 3.18`, C++17 compiler (Vulkan SDK / MoltenVK on macOS).

```bash
# 1. Initialize C++ engine submodule & nested deps
git submodule update --init --recursive

# 2. Build C++ C ABI library (qwenimage_c.{dll,so,dylib})
cmake -S qwenimage-ncnn-vulkan/src -B qwenimage-ncnn-vulkan/build -DCMAKE_BUILD_TYPE=Release
cmake --build qwenimage-ncnn-vulkan/build --config Release -j

# 3. Build Rust napi-rs addon
bun run build:native

# 4. Start Studio
bun start
```

Pushing a `v*` tag triggers [.github/workflows/release.yml](.github/workflows/release.yml) to build and publish Windows x64, Linux x64, and macOS arm64 prebuilt native packages automatically.

---

## Documentation & Benchmarks

- [**System & Technical Architecture (v0.2.0)**](docs/architecture.md)
- [BF16 / Q8 / Dynamic Q4 / 4-Step LoRA / Shader Autotuning Report](docs/bf16-profiling-report.md)
- [10-Case SOTA Studio Evaluation Report (T2I & Multi-Ref Editing)](docs/sota-evaluation-report.md)
- [Quantization & Zero-Python API Design Plan](docs/quantization-and-api-plan.md)
- [sd.cpp vs ncnn-vulkan Deep Dive](docs/sdcpp-vs-ncnn-research.md)
- [BiRefNet_dynamic ncnn Vulkan Cutout & Cluster Handoff](docs/birefnet-ncnn-gpu-handoff.md)
- [HuggingFace Model Card](docs/huggingface-model-card.md)

---

## Credits & License

- Base model: [Qwen/Qwen-Image-2.1](https://github.com/QwenLM/Qwen-Image-2.1) (Apache-2.0)
- Inference engine upstream: [nihui/qwenimage-ncnn-vulkan](https://github.com/nihui/qwenimage-ncnn-vulkan) & [Tencent/ncnn](https://github.com/Tencent/ncnn)
- 4-Step LoRA: [alibaba-pai/Qwen-Image-2.1-Fun-Acc-LoRAs](https://huggingface.co/alibaba-pai/Qwen-Image-2.1-Fun-Acc-LoRAs)
