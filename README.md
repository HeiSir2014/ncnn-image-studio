# ncnn-image-studio

A **zero-Python**, high-performance local AI Image Generation & Multi-Reference Editing Studio built with **Bun + TypeScript + Rust (`napi-rs`) + C ABI (`ncnn-vulkan`)**.

Designed with a **pluggable multi-engine driver architecture**, allowing you to seamlessly switch between `qwenimage-ncnn-vulkan`, `h3image-ncnn-vulkan`, `zimage-ncnn-vulkan`, and future `ncnn-vulkan` backends simply by registering a driver—without touching HTTP routes, SQLite history, the DeepSeek prompt optimizer, or the WebUI.

---

## Highlights

- **Zero Python Stack**: Pure `Bun.serve` HTTP server + Rust `napi-rs` native addon + persistent C ABI shared library (`qwenimage_c.dll`).
- **Pluggable Multi-Engine Architecture**: Clean `EngineDriver` + `EngineRegistry` abstraction (`server/src/engines/`) supporting single-GPU resident model switching with automatic VRAM unload on switch or idle timeout (`QI_IDLE_UNLOAD_SEC`).
- **Blazing Fast on 16 GB Consumer GPUs (RTX 4070 Ti SUPER)**:
  - **Dynamic Q4 Quantization + Offline 4-Step LoRA Fusion** (`tools/qwenimage-quantize`): 29.04 GB BF16 → **11.56 GB** (`min_cos ≥ 0.995`).
  - **Autotuned `64×128×32` `VK_KHR_cooperative_matrix` Tensor Core Shader** (in companion fork [`HeiSir2014/qwenimage-ncnn-vulkan`](https://github.com/HeiSir2014/qwenimage-ncnn-vulkan/tree/develop)):
    - `512×512` T2I (Hot): **2.93 s** end-to-end HTTP (`2.13 s` DiT)
    - `1024×1024` T2I (Hot): **12.3 s** end-to-end HTTP (`10.1 s` DiT)
    - `1024×1024` Image Edit (Hot): **28.2 s** end-to-end HTTP (`17.0 s` DiT, 2.07 GB KV cache 100% in VRAM)
    - `1920×1080` 16:9 Wide: Seamless tiled VAE decode with **0 OOM**
- **Unified OpenAI-Standard API**:
  - `POST /v1/images/generations` — Text-to-Image & JSON Multi-Reference Editing (`images: string[]`, 1–10 images)
  - `POST /v1/images/edits` — Multipart Multi-Reference Editing (1–10 images)
  - `GET /v1/models`, `GET /health`, `POST /api/unload`, `POST /api/optimize-prompt`
- **Modern Studio WebUI** (`server/ui/index.html`):
  - **Before / After Split Comparison Slider** in Lightbox (persisted reference images in SQLite history + multi-reference switcher)
  - **DeepSeek Vision Prompt Optimizer** (`deepseek-flash` thinking mode + structured tool-call output + 1-click Undo)
  - **Style Presets** (Film Portrait, Commercial Product, Bilingual Poster, Makoto Shinkai Anime, Chinese Ink Wash, Cyberpunk Night, 16:9 Architecture, Minimalist Still Life)
  - **1-Click Remix** (restore Prompt, Negative Prompt, Model, Size, Seed) & **Favorites** filter
  - Dark / Light theme, drag-and-drop & clipboard paste, keyboard shortcuts (`←` / `→` / `Esc` / `Ctrl+Enter`)

---

## Architecture

```mermaid
flowchart LR
    UI["Studio WebUI<br/>(Before/After Slider · Presets · DeepSeek)"] --> API["Bun HTTP Server<br/>(OpenAI /v1/images/* · SQLite · Optimizer)"]
    Client["OpenAI SDK / curl"] --> API
    API --> Reg["EngineRegistry<br/>(Single-GPU Resident Manager)"]
    Reg --> Qwen["QwenDriver<br/>(qwenimage_native.node -> qwenimage_c.dll)"]
    Reg -.-> H3["H3ImageDriver (Pluggable)"]
    Reg -.-> ZImg["ZImageDriver (Pluggable)"]
```

### Repository Layout

```text
ncnn-image-studio/
├── server/
│   ├── src/
│   │   ├── engines/
│   │   │   ├── driver.ts          # Pluggable EngineDriver & EngineCapabilities contract
│   │   │   ├── qwen_driver.ts     # qwenimage-ncnn-vulkan native driver implementation
│   │   │   └── registry.ts        # Single-GPU resident EngineRegistry (auto-unload on switch)
│   │   ├── routes/openai.ts       # OpenAI /v1/images/generations & /v1/images/edits
│   │   ├── optimizer.ts           # DeepSeek vision-aware prompt optimizer
│   │   ├── history.ts             # SQLite history + reference image persistence + favorites
│   │   ├── config.ts              # Model presets & environment configuration
│   │   └── index.ts               # Bun.serve entrypoint
│   ├── native/                    # Rust napi-rs addon wrapping C ABI DLL
│   └── ui/index.html              # Zero-build modern Studio WebUI
├── tools/
│   └── qwenimage-quantize/        # Rust streaming offline quantizer (Q8_0 / Dynamic Q4) + LoRA fuser
├── docs/                          # Profiling benchmarks, quantization notes & SOTA evaluation report
└── .env.example                   # Environment template (HF_TOKEN, DEEPSEEK_API_KEY)
```

---

## Quick Start

### 1. Prerequisites
- [Bun](https://bun.sh/) `>= 1.1`
- [Rust](https://rustup.rs/) `>= 1.80` (to build `server/native` addon and `tools/qwenimage-quantize`)
- Companion native C++ engine DLL (`qwenimage_c.dll`) built from [`HeiSir2014/qwenimage-ncnn-vulkan`](https://github.com/HeiSir2014/qwenimage-ncnn-vulkan/tree/develop) (`develop` branch)

### 2. Configure Environment
```bash
cp .env.example .env
# Edit .env and fill in DEEPSEEK_API_KEY (optional, for AI prompt optimization)
```

### 3. Build Native Addon & Start Studio
```bash
# Build Rust napi-rs addon
cd server/native
cargo build --release
cp target/release/qwenimage_native.dll ../qwenimage_native.node

# Install JS deps & start Studio + OpenAI API
cd ..
bun install
bun run start
```
Open **http://127.0.0.1:8787** in your browser.

---

## Adding a New Engine (`h3image-ncnn-vulkan` / `zimage-ncnn-vulkan`)

1. Implement `EngineDriverFactory` in `server/src/engines/<engine>_driver.ts` (4 methods: `capabilities`, `status`, `unload`, `generate`).
2. Register the factory in `server/src/index.ts`:
   ```ts
   registry.registerDriver("h3image", createH3ImageDriverFactory(...));
   ```
3. Add preset entries with `family: "h3image"` in `server/src/config.ts`. The Studio WebUI dropdown, `/v1/models`, `/health`, SQLite history, and Before/After comparison slider automatically pick it up.

---

## Documentation & Benchmarks

- [BF16 / Q8 / Dynamic Q4 / 4-Step LoRA / Shader Autotuning Report](docs/bf16-profiling-report.md)
- [10-Case SOTA Studio Evaluation Report (T2I & Multi-Ref Editing)](docs/sota-evaluation-report.md)
- [Quantization & Zero-Python API Design Plan](docs/quantization-and-api-plan.md)
- [sd.cpp vs ncnn-vulkan Deep Dive](docs/sdcpp-vs-ncnn-research.md)
