# ncnn-image-studio

[简体中文](README.md) | **English**

An all-in-one **Multi-Model AI Image & Synchronized Audio-Video Studio and Heterogeneous GPU Inference Cluster** built for consumer Vulkan GPUs (**NVIDIA / AMD / Intel / Apple Silicon**).

Powered by **C++17 (`ncnn-vulkan` + custom quantized/CoopMat shaders) + Rust (`napi-rs` + native model converters) + Bun (TypeScript)**, it unifies four generative model families and dual-mode matting behind one Studio WebUI and OpenAI-compatible API—allowing a single **16 GB consumer GPU** to run multi-modal image and audio-video foundation models smoothly with **0 MiB disk paging**.

---

## 1. Capabilities Overview

| Engine / Module | Positioning & Strengths | Key Specs |
| :--- | :--- | :--- |
| **Qwen-Image-2.1** | All-round image engine: T2I, multi-reference edit, ControlNet, transparency | 4-Step / 8-Step, 1–10 reference images, Unified ControlNet (Clay/Depth/Canny/Pose), native 4-channel RGBA |
| **Z-Image-Turbo** | Ultra-fast photorealistic T2I | 9-Step fast generation, resident on 16 GB VRAM up to **4MP (`2048×2048`)** |
| **MiniMax H3-Image** | Cinematic T2I & complex multi-subject editing | 6-Step PDD, up to 10 reference images (`<Picture {n}>`), pixel-aligned with official BF16 at 4MP |
| **MiniMax H3-Video** | Synchronized audio-video generation (48kHz stereo) + storyboard studio | T2VA / FL2VA / Ref2VA, Video Studio (`/video`) storyboard, last-frame chaining & FFmpeg timeline concat |
| **BiRefNet Cutout** | Dual-mode high-precision matting | Server `BiRefNet_dynamic` Vulkan GPU (~165 ms) + browser-local `BiRefNet_lite` WASM |
| **Studio & API** | End-to-end creation & production delivery | Capability-aware UI, split slider, DeepSeek Vision Prompt Optimizer, OpenAI API + SSE + Cluster Monitor |

---

## 2. Core Technical Differentiators

### 1. Full-Pipeline 16 GB VRAM Residency (`0 MiB` Disk Paging)
- **Custom `QuantGemm` Mixed-Precision Quantization (`Q4_1` / `Q8_0` / `Q2_1`) + Offline LoRA Fusion**: Compresses 93–201 GB foundation models by **55%–87%** while preserving pixel-level fidelity (Q4_1 Video VAE PSNR **42.74 dB**, Qwen Dynamic-Q4 `min_cos ≥ 0.995`).
- **Autotuned Vulkan `VK_KHR_cooperative_matrix` Tensor Core Shaders**: Custom `64×128×32` GEMM and CoopMat SDPA shaders paired with adaptive Tiled VAE eliminate OOM and paging stalls on 16 GB cards.

### 2. Direct Local ComfyUI Weight Conversion & Zero-Copy Sharing
- Ships four native Rust converters (`tools/{qwenimage,zimage,h3image,h3video}-convert`) plus `tools/qwenimage-quantize` that read local ComfyUI `safetensors` directly (`nvfp4 + AWQ`, `asym_w4a8_int8 + convrot`, `int8_tensorwise`, `BF16/FP32`)—no need to re-download 100+ GB BF16 model packs.
- Shared components link zero-copy across models (e.g., H3-Video reuses `models/h3image/` Text Encoder & Vision with **+0 GB** overhead).

### 3. Production-Grade Heterogeneous Multi-Model GPU Cluster
- **Mix Heterogeneous GPUs & Model Inventories**: Workers connect outbound over WebSocket (no public IP needed). Lightweight Qwen-only nodes (Apple Silicon / 12 GB GPUs) coexist seamlessly with full-model 16 GB+ nodes (Qwen + Z-Image + H3-Image + H3-Video).
- **Smart Scheduling (`WorkerHub`)**:
  - Per-model EWMA speed tracking;
  - Cross-family switch penalty & exclusive-model scarcity bias (keeps 16 GB+ nodes hot on H3/Z-Image while routing Qwen traffic to Qwen-only nodes);
  - Isolated subprocess execution for H3-Video (unloads image VRAM before start, guarantees 100% VRAM reclamation on exit/cancel, and steers concurrent image jobs away during video rendering);
  - `Qwen-Image-2.1` **Encode → Denoise pipeline disaggregation (`QIC1` + LAN HTTP direct transfer)** and L1/L2 disk LRU caching.

### 4. End-to-End Creation Workflow
- Capability-aware Studio UI dynamically adapts controls and node-count badges per model family; generated images attach to Video Studio shots (First/Last/Ref) in one click; video shots stream real-time SSE progress, scrub smoothly via HTTP Range (`206 Partial Content`), and stitch into `+faststart` MP4 movies via FFmpeg.

---

## 3. Quantization & Performance Benchmarks (vs `stable-diffusion.cpp` & Upstream `nihui` ncnn)

| Engine / Model | Upstream BF16/FP32 Size | Quantized Size (Local Direct Convert) | Compression | 16 GB VRAM Runtime |
| :--- | :---: | :---: | :---: | :--- |
| **Qwen-Image-2.1** | ~29.0 GB | **11.56 GB** (Dynamic-Q4) | **-60%** | 100% resident (`0 MiB` paging) · `512` **~2.9 s** / `1024` **~12.3 s** |
| **Z-Image-Turbo** | ~20.6 GB | **9.19 GB** (Q4_1 / Q8_0) | **-55%** | 100% resident up to **4MP (`2048×2048`)** |
| **MiniMax H3-Image** | **93.46–119.57 GB** | **31.67 GB** (TE Q4_1 + DiT Q4_1) | **-66% ~ -74%** | **`1.86 s/it`** (`1024×1024`, 6 steps = **11.17 s**, peak VRAM 14.79 GB, `0 MiB` paging) |
| **MiniMax H3-Video** | **~206 GB** (complete folder; modulators `26.11 GB`) | **27.54 GB delta** (`h3-turbo8`: **24.29 GB**; **Q4_1 Video VAE 1.47 GB**; modulators **`92.5 MB`**) | **-87%** | FL2VA `832×480×56f`: **`13.15 s/it`**; 8-Step Turbo + Q4_1 VAE: **`11.55 s/it`** (~3 min end-to-end HD + 48kHz stereo, `0 MiB` paging) |
| **BiRefNet_dynamic** | — | **474 MB** (Shared-Backbone FP16) | — | **~165 ms** inference / **~211 ms** HTTP E2E |

> Measured on RTX 4070 Ti SUPER 16 GB (Windows 11 + Vulkan CoopMat + `QuantGemm Q4_1`). Full side-by-side comparison tables against `stable-diffusion.cpp` and upstream `nihui` ncnn are in [README.md](README.md) and [docs/](docs/README.md).

---

## 4. System Architecture

> Full layered architecture, multi-model cluster routing, `QIC1` disaggregation, and browser WASM design: [docs/architecture.md](docs/architecture.md).

```mermaid
flowchart LR
    UI["Studio WebUI (SPA)<br/>Create · Video · Cutout · Works · Nodes · Docs"] --> API["Bun HTTP/WS Server<br/>Images/Videos API · Auth · SQLite · SSE · Range"]
    UI -.->|"Zero-Server-Load Cutout"| WASM["Browser ncnn WASM<br/>BiRefNet_lite SIMD128+pthreads"]
    Client["OpenAI SDK / curl"] --> API
    API -->|"Standalone"| Reg["EngineRegistry + H3VideoRunner<br/>Resident VRAM · L1/L2 Disk LRU · Idle Unload"]
    API -.->|"Gateway Cluster (WSS)"| Hub["WorkerHub Multi-Model Planner<br/>Model Routing · Switch Avoidance · Video Dispatch"]
    Hub -.-> WFull["Full-Model GPU Worker (16GB+)<br/>Qwen · Z-Image · H3-Image · H3-Video"]
    Hub -.-> WQwen["Qwen-Only GPU Worker<br/>(Apple Silicon / 12GB GPU)"]
    Reg --> Drivers["Qwen / Z-Image / H3-Image / Cutout<br/>napi-rs -> bin/*_c.{dll,so,dylib}"]
    Reg --> H3V["H3VideoRunner (Isolated Process)<br/>bin/h3-ncnn-vulkan"]
```

---

## 5. Quick Start & Model Setup

Requires [Bun](https://bun.sh/) `>= 1.1` on Windows, macOS, or Linux:

```bash
git clone https://github.com/HeiSir2014/ncnn-image-studio.git
cd ncnn-image-studio

# Download prebuilt native libraries + Qwen-Image-2.1 base quantized pack (~19.1 GB, resumable)
bun run setup
# Optional compact 4-Step pack (~14.4 GB): bun run setup:4step

# Start Studio (default: http://127.0.0.1:8787)
bun start
```

To add **Z-Image-Turbo**, **MiniMax H3-Image**, or **MiniMax H3-Video**, convert your local ComfyUI `safetensors` weights with `tools/{zimage,h3image,h3video}-convert` into `models/` and place the runtime binaries in `bin/` (`qwenimage_c`, `zimage_c`, `h3image_c`, `h3-ncnn-vulkan`). They are auto-detected on startup.

---

## 6. Deployment Modes & API Quick Reference

- **Standalone**: `bun start` (single Vulkan GPU machine).
- **Gateway**: `bun run setup:gateway`, configure `.env` (`QI_ROLE=gateway`, `QI_API_KEYS`, `QI_WORKER_TOKENS`), then `bun run gateway`.
- **GPU Worker**: configure `server/.env.worker` (`QI_ROLE=worker`, `QI_GATEWAY_URL`, `QI_WORKER_TOKEN`), then `bun run worker`.

| Endpoint | Method | Purpose |
| :--- | :---: | :--- |
| `/v1/images/generations` | `POST` | Multi-model T2I (`qwen-image-2.1-*`, `z-image-turbo`, `minimax-h3-image`), JSON multi-ref editing, ControlNet, SSE |
| `/v1/images/edits` | `POST` | Multipart 1–10 reference image editing |
| `/v1/videos/generations` | `POST` | MiniMax H3-Video audio-video generation (`t2va` / `fl2va` / `ref2va`, SSE progress & cancel) |
| `/v1/videos/concat` | `POST` | FFmpeg timeline stitching into a `+faststart` MP4 movie |
| `/v1/images/cutout` | `POST` | `BiRefNet_dynamic` cutout (`response_format=binary\|b64_json` & `Accept` negotiation) |
| `/api/optimize-prompt` & `/api/optimize-video-prompt` | `POST` | DeepSeek Vision Prompt Optimization (image composition & video motion/camera/48kHz audio) |
| `/health` & `/openapi.json` | `GET` | Cluster health, per-model `onlineWorkers` & `capabilities`, `videoAvailable`, OpenAPI 3.1 schema |

---

## 7. Documentation & Credits

- [**System & Technical Architecture (v0.3.0)**](docs/architecture.md) · [Docs Index](docs/README.md)
- [BF16 / Q8 / Dynamic Q4 / 4-Step LoRA / Shader Autotuning Report](docs/bf16-profiling-report.md)
- [10-Case SOTA Studio Evaluation Report](docs/sota-evaluation-report.md)
- [sd.cpp vs ncnn-vulkan Deep Dive](docs/sdcpp-vs-ncnn-research.md)
- [BiRefNet_dynamic ncnn Vulkan Cutout & Cluster Handoff](docs/birefnet-ncnn-gpu-handoff.md)

**Credits**:
- Base models: [Qwen/Qwen-Image-2.1](https://github.com/QwenLM/Qwen-Image-2.1) (Apache-2.0), Z-Image-Turbo, MiniMax H3-Image / H3-Video, BiRefNet
- Upstream engines: [nihui/qwenimage-ncnn-vulkan](https://github.com/nihui/qwenimage-ncnn-vulkan), [nihui/zimage-ncnn-vulkan](https://github.com/nihui/zimage-ncnn-vulkan), [nihui/h3image-ncnn-vulkan](https://github.com/nihui/h3image-ncnn-vulkan), [nihui/h3-ncnn-vulkan](https://github.com/nihui/h3-ncnn-vulkan) & [Tencent/ncnn](https://github.com/Tencent/ncnn)
- 4-Step LoRA: [alibaba-pai/Qwen-Image-2.1-Fun-Acc-LoRAs](https://huggingface.co/alibaba-pai/Qwen-Image-2.1-Fun-Acc-LoRAs)
