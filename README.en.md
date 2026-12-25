<div align="center">

# ncnn-image-studio

[简体中文](README.md) | **English**

**Zero-Python Full-Stack Local AI Image & Audio-Synced Video Studio for Consumer Vulkan GPUs**

`C++17 (ncnn-vulkan · INT8 CoopMat)` · `Rust (napi-rs · SmoothQuant)` · `Bun (TypeScript)` · `Tauri v2`

[Studio Monorepo](https://github.com/HeiSir2014/ncnn-image-studio) ·
[h3-ncnn-vulkan](https://github.com/HeiSir2014/h3-ncnn-vulkan) ·
[h3image-ncnn-vulkan](https://github.com/HeiSir2014/h3image-ncnn-vulkan) ·
[qwenimage-ncnn-vulkan](https://github.com/HeiSir2014/qwenimage-ncnn-vulkan) ·
[zimage-ncnn-vulkan](https://github.com/HeiSir2014/zimage-ncnn-vulkan) ·
[Codec-Native H3 Paper](docs/codec-native-h3/README.en.md) ·
[Latest Releases](https://github.com/HeiSir2014/ncnn-image-studio/releases)

<img src="docs/showcase/qwen_02_studio_poster.webp" alt="NCNN IMAGE STUDIO — Zero-Python Consumer-GPU Image & Video Studio" width="92%" />

</div>

> On a single **16 GB consumer GPU** with **0 MiB RAM/PCIe paging**, generate **2K cinematic stills**, **single-take 20s true 1080P (`1920×1088`) up to 2-minute (2,895f) $O(1)$-VRAM 48kHz audio-synced videos**, and **`< 3ms` live denoising previews** completely offline.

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

- **MiniMax H3-Video Quantization Tech Vlog (3m · 5-Outfit Snap Transformation)**: [▶️ YouTube](https://youtu.be/rISsFNBH56E) · [📺 Bilibili](https://www.bilibili.com/video/BV1VmkZzyEfQ/) · [📂 Open-Source Scripts & Storyboard](docs/showcase/vlog_3min/README.md)
- ***Snowy Night Sword Duel* (20-Shot 60s Xianxia Short Film)**: [▶️ YouTube](https://youtu.be/KaniSNNxAP8) · [📺 Bilibili](https://www.bilibili.com/video/BV1H8kdzEEFx/) · [📂 Script](docs/showcase/xianxia_60s.json)
- **4-Genre Cinematic Showreel (24s · 8 Shots)**: [▶️ YouTube](https://youtu.be/Yehbt8oLFCQ) · [📺 Bilibili](https://www.bilibili.com/video/BV1JYkdzjEU7/) · [📂 Manifest](docs/showcase/manifest.json)

<details>
<summary><b>🖼️ Expand Image Engine Gallery (H3-Image 2K / Qwen-Image-2.1 / Z-Image-Turbo)</b></summary>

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
2. Extract all native files (`qwenimage_c.dll`, `zimage_c.dll`, `h3image_c.dll`, `h3-ncnn-vulkan.exe`, `qwenimage_native.node`, etc.) into `bin/`.
3. Place converted models under `models/` and run `bun start`.

### Option C: 🤖 One-Click AI Agent Setup & Original `.safetensors` Conversion Prompt

> Using **Claude Code / Antigravity / Cursor / Codex**? Paste the prompt below directly into your AI Agent (replace `<LOCAL_SAFETENSORS_DIR>` with your ComfyUI / HuggingFace raw weights folder, or leave blank to pull the starter pack):

```text
Please set up ncnn-image-studio on this machine (strictly zero-Python Vulkan stack), convert my original-precision safetensors weights if present, and run a smoke test:
1. Environment check: verify GPU/VRAM (nvidia-smi or Vulkan 1.3 info), Bun (>=1.2), and Rust/Cargo (only needed for local safetensors conversion). Do NOT install Python, PyTorch, or Conda.
2. Clone & fetch prebuilt binaries: if not already in the repo, run `git clone https://github.com/HeiSir2014/ncnn-image-studio.git && cd ncnn-image-studio`, then run `bun run setup` to populate `bin/` and starter weights.
3. Convert raw safetensors (optional, my local raw weights dir: <LOCAL_SAFETENSORS_DIR>):
   - If Qwen-Image-2.1 raw safetensors exist (DiT / VAE / Qwen3-VL-8B), run `cargo run --release --manifest-path tools/qwenimage-convert/Cargo.toml -- --dit <dit> --vae <vae> --text-encoder <te> --dit-quant q4 --te-quant q4 --out models/qwenimage21-q4` (append `--lora <lora>:1.0` if merging a 4-Step LoRA).
   - If MiniMax H3-Video raw safetensors exist (FL2VA / Ref2VA / Video VAE / Audio VAE), run `cargo run --release --manifest-path tools/h3video-convert/Cargo.toml -- --fl2va <fl2va> --ref2va <ref2va> --video-vae <vvae> --audio-vae <avae> --h3image-dir models/h3image-q4sq --dit-quant q4 --vae-quant q4 --out models/h3-turbo8` (append `--fl2va-lora` / `--ref2va-lora` for Turbo/Pika LoRAs), then offline-bake native Q4_SQ (0=5) via `bin/h3-ncnn-vulkan -m models/h3-turbo8 --export-q4sq models/h3-turbo8-q4sq`.
   - If RelayVSR 2x safetensors exist (`relayvsr_x2_lightx2v_int8_convrot.safetensors` & `relayvsr_flash_vae_x2_fp32.safetensors`), copy them directly into `models/relayvsr/` (no conversion needed).
4. Start & verify: launch `bun start` (http://127.0.0.1:8787), check `GET /v1/models` to confirm all engines are online, and if H3-Video is ready run `bin/h3-ncnn-vulkan -m models/h3-turbo8-q4sq -p "smoke test" -s 768,448 -f 73 -l 9 --estimate-memory` to confirm 100% VRAM residency.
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

# 2) MiniMax H3-Video (raw safetensors -> ncnn -> native Q4_SQ (0=5) offline bake)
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
| **MiniMax H3-Video** (960×544, 56f, 8-step) | `Q4_SQ` (default) | `9.99 GB` | **`59.93 s`** | **1.43×–1.51×** | **DiT VRAM -2.34 GB** (`14.0 → 11.7 GB`) |
| **MiniMax H3-Video 1080P** (`1792×1024`, 73f, Pika 6-step + RelayVSR 2x) | Native `Q4_SQ` + `15 KB` 3-WG/SM + `H3AdaLN` + `VaeFused` | `10.1 GB` DiT | **`81.92 s`** (`~74.4s` warm serve) | **Beats ComfyUI `103.46s` (-21%–28%)** | **`11.0 GiB` DiT VRAM (0 PCIe swap)** · 124f `11.5 GiB` |
| **Codec-Native H3 CTU / GOP I/B** (`768×448`, 90f, 8-step) | Variance-Preserving CTU (`0.70`) / GOP-4 + 24-ch MV Warp | Zero extra weights | **`35.64 s`** (CTU) / **`34.41 s`** (GOP-4) | **`1.86×` / `2.11×` step** · **`1.40×` total** | Zero seams, zero extra limbs on fast tracking action (`24.4 ms` MV warp) |
| **Codec-Native H3 Minute-Scale 1080P** (`20s` / `2m 1920×1088`) | Dual-Slot DPB + A3 Lock + Timed `Ns:` + GOP-4 + Chunked Audio/VSR | `270` LTP tokens | `38.2 s/GOP` (20s) · `33.3–36.0 s/GOP` (2m, 85 GOPs) | **VRAM $O(T^2) \to O(1)$** | **`11,170 MiB` DiT VRAM** · 0 Loops · 100% Sharp Faces · Chunked VSR `~6.8 GB` |
| **MiniMax H3-Image** (2K `1920×1088`, 6-step) | `Q4_SQ` | `9.99 GB` | **`10.54–11.16 s`** | **1.57×–1.66×** | Zero load overhead |
| **FLUX.3 Klein 5.6B** (`1024×1024`, 12-step, RTX 3060) | `Q4_SQ` + SageINT8 + TaylorSeer | `3.8 GB` DiT | **`9.60 s`** | **11.67×** vs baseline | PSNR `24.69 dB` · 2K/4K pixel-space pyramid |
| **Z-Image-Turbo** (1024×1024, 8-step) | `W8A8-INT8` + SQ | — | **~2× faster** | **~2.0×** | SSIM `0.9205` |

### `h3-ncnn-vulkan` vs `ComfyUI --sage` Apples-to-Apples 1080P Benchmark (RTX 4070 Ti SUPER 16 GB)

> Identical hardware (`RTX 4070 Ti SUPER 16 GB`, Windows WDDM), identical weights (`MiniMax H3` + `Pika 6-Step Ref2VA` + `RelayVSR 2x`), identical 3D-anchored first frame + reference voice audio + seed (`193711`), identical `896×512 → 1792×1024 (1080P)` output.

| Metric | `ComfyUI --sage` (PyTorch 2.14 + CUDA 13.0) | **`h3-ncnn-vulkan` (Native `Q4_SQ` + Vulkan CoopMat)** | Delta |
| :--- | :---: | :---: | :--- |
| **Runtime & Stack** | Python + PyTorch + CUDA + SageAttention | **Zero Python, Zero CUDA, single `37 MB` binary** | Cross-vendor (NVIDIA / AMD / Apple) |
| **73f (3.0s · 1792×1024) Total Time** | `103.46 s` (with async PCIe offload) | **`81.92 s`** (`--serve` warm **`~74.4 s`**) | **Beats ComfyUI by `-21% ~ -28%`** |
| **73f DiT Peak VRAM** | `~15.2 GiB` (PCIe offloading active) | **`11.0 GiB`** (`0 MiB` PCIe swap) | **`~4.2 GiB` lower VRAM** |
| **124f (5.2s · 1792×1024) Batch Production** | Heavy PCIe thrashing on 16 GB GPUs | **DiT `11.5–11.99 GiB` (`0 PCIe` swap)**; 12-shot 62s 1080P short film `BATCH_RUN`: **`24m 52s` (`124.4 s/shot`)** | Full 60s 1080P short film on a single 16 GB GPU |
| **Key Subsystem Gains** | — | `H3AdaLN` zero-workspace **`-2.3 GB`**; 4-in-1 `VaeFused` (`2,139 → 1,095` nodes) 73f GPU decode **`16.21s → 7.91s` (2.05×)**; `15.0 KB` SMEM (`2 → 3 WG/SM`) pushes RelayVSR Wan 1-step **`10.21s → 6.54s` (1.56×, bit-exact `PSNR inf`)**; `AsyncFrameWriter` + merged uploads cut 73f Flash 2x **`15.84s → 8.79s`** | Pixel-identical quality, zero watermark hallucinations |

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

## 🎛️ GPU VRAM Tuning Matrix

| GPU Tier | Recommended Image Models | Recommended Video Settings (MiniMax H3) |
| :--- | :--- | :--- |
| **8 GB VRAM** | `Qwen-Image-2.1 Dynamic Q4_SQ` (`3.84 GB`) · `Z-Image-Turbo` | `640×384` · 32–40 frames · `Q4_SQ` + low-VRAM streaming |
| **12 GB VRAM** | `Qwen-Image-2.1 Q8_SQ` (`6.51 GB`) · `FLUX.3 Klein Q4_SQ` (`9.60s` 1K / 2K / 4K) · `H3-Image Q4_SQ` | `768×448` · 40–56 frames · `Q4_SQ` |
| **16 GB VRAM** | All 5 image engines (`Q8_SQ` / `Q4_SQ`, FLUX.3 1K–4K, 2K H3-Image) | **1080P Direct (`896×512 → 1792×1024`)**: `Pika 6-Step` (`~74.4s` warm 73f / `124s` 124f batch, `11.0–11.5 GiB`, 0 PCIe swap) or `Native 8-Step` + `RelayVSR 2x` |
| **24 GB+ VRAM / Apple Silicon Unified** | Full resident multi-engine (`Q8_SQ` / BF16) | `1280×704`+ native 80–120f + `RelayVSR 2x` / Codec-Native DPB long takes |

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
| `/v1/videos/generations` | `POST` | MiniMax H3-Video dual-model (`minimax-h3-video` Native 8-Step / `minimax-h3-video-pika6` Pika 6-Step, `vsr_2x: true` 1080P direct, `ref_audio_url` voice clone; `/openapi.json` includes Agent presets, ETAs & 6-section prompt paradigm) |
| `/v1/videos/concat` | `POST` | FFmpeg multi-shot concatenation into `+faststart` MP4 |
| `/v1/audio/speech` | `POST` | OpenAI-compatible Qwen3-TTS (`0.6b`/`1.7b`, 9 presets + saved `voice_id`, `instruct`, `{display\|spoken}`, native `opus`/`mp3`/`wav`) |
| `/v1/audio/voice-design` / `voice-clone` / `extract-embedding` / `voices` | `POST` / `GET` / `DELETE` | 1.7B VoiceDesign, zero-reupload VoiceClone, `.bin` speaker embedding extraction & persistent Voice Bank |
| `/v1/files` | `POST` | SHA-256 deduplicated reference image/audio upload (`/files/refs/...` zero-reupload reuse across shots) |
| `/v1/images/upscale` | `POST` | Kandinsky-ImageSR-2.0-Flash (2B `Q8_SQ`) 1-step native detail refinement (`×1`) & HD upscaling (`×2`/`×4`), model-agnostic with automatic Before/After linkage |
| `/v1/images/cutout` | `POST` | BiRefNet_dynamic Vulkan smart cutout (~165 ms) |
| `/api/3dbox/generate-scene` | `POST` | DeepSeek natural-language → Three.js 3D Box scene graph |
| `/api/settings` | `GET` / `POST` | Read/update local LLM settings (persisted to `server/.env`) |
| `/health` / `/v1/models` / `/openapi.json` | `GET` | Cluster telemetry, capabilities matrix, and OpenAPI 3.1 spec |

See [CHANGELOG.md](CHANGELOG.md) for full version history and per-release notes.

---

## 🗺️ Roadmap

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

## 📚 Technical Docs & Credits

- **[Codec-Native DiT Technical Paper ($O(1)$-VRAM Minute-Scale Video)](docs/codec-native-h3/README.en.md)** · **[🌐 Interactive Visualizer](docs/codec-native-h3/index.en.html)**
- [System Architecture](docs/architecture.md) · [Docs Index](docs/README.md)
- [BF16 / Q8 / Dynamic Q4 / 4-Step LoRA Profiling Report](docs/bf16-profiling-report.md)
- [10-Item SOTA Evaluation Report](docs/sota-evaluation-report.md)
- [sd.cpp (`ggml-vulkan`) vs ncnn-vulkan Research](docs/sdcpp-vs-ncnn-research.md)
- [WearAct-480p (Wan2.2-5B Causal Streaming Try-On) `ncnn-vulkan` Feasibility & FPS Report](docs/wearact-480p-ncnn-feasibility.md)

**Credits**: [Qwen-Image-2.1](https://github.com/QwenLM/Qwen-Image-2.1), FLUX.3 Image Klein, Z-Image-Turbo, MiniMax H3, BiRefNet, [nihui](https://github.com/nihui) (`*-ncnn-vulkan`), and [Tencent/ncnn](https://github.com/Tencent/ncnn).
