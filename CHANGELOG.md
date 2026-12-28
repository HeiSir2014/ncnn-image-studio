# Changelog

All notable changes to **ncnn-image-studio** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

---

## [0.11.0] - 2026-12-29

### Added
- **Ideogram 4.6 Zero-Python Full Stack (`ideogram-ncnn-vulkan` + `tools/ideogram-convert` + Studio `ideogram` Driver)**:
  - Added standalone C++17 / Vulkan submodule [`ideogram-ncnn-vulkan`](https://github.com/HeiSir2014/ideogram-ncnn-vulkan) packaging Ideogram 4.6's 34-layer `Q8_SQ` DiT (**`8.08 GB` 100% resident on 16 GB GPUs, 0 paging**, with zero-copy 6-layer periodic Vulkan submits eliminating Windows WDDM TDR on `1248×1664`+ edits), Qwen3-VL-8B 13-layer multi-depth tap (`Q4_SQ` `5.86 GB`), Flux2 16× VAE (`0.32 GB`, 4× token density for crisp small text), pure-C++17 `Diff Snapback` pixel-preserving edit blend (`--snapback` / `IDEOGRAM_SNAPBACK=1`), Windows UTF-8 CJK CLI support, and wire-compatible `qi_*` C ABI (`ideogram_c.dll` / `libideogram_c.so` / `libideogram_c.dylib`).
  - Added pure-Rust streaming converter `tools/ideogram-convert` (`~33.1 GB` BF16 → `14.26 GB` `-57%` with zero Python).
  - Integrated automatic native minified JSON caption conversion via DeepSeek Flash (`compositional_deconstruction` for T2I, `instruction_caption` with `image 1`/`image 2` tags for edits, concise `≤350`-token limit, East-Asian cool-neutral skin tone & `image 1` white-balance lock preventing warm orange/red blush drift, plus automatic stripping of `aspect_ratio`/`target_canvas`/`bbox`) — replacing the 840 MB Magic Prompt LoRA with zero extra VRAM.
  - Verified on RTX 4070 Ti SUPER 16 GB: 12-step `832×1248` fashion cover `40.1 s` DiT (`3.21 s/step`, VAE `1.36 s`), `896×1344` 80-character bilingual Chinese/English tech poster `70.4 s` with **100% zero typos / zero blur / zero gibberish**, and `768×1344` reference-image relighting edit `81.5 s` via `ideogram_c.dll` FFI; added 4 bilingual showcase images (`docs/showcase/ideogram_01..04.webp`).
- **Agent-Ready `GET /v1/tasks/:id`, 1-Click Task ID & Unique Image URL Copy (`server/src/`, `server/ui-app/`)**:
  - Added `GET /v1/tasks/:id` (and `/api/history/:id`) returning full task metadata plus permanent absolute `image_urls[]`, `ref_urls[]`, and per-item `url` for autonomous Agent pipelines.
  - Upgraded Lightbox to display complete generation parameters (`Steps` with low-step warning, `Negative Prompt`, `Worker/Backend`, `Batch/Refs`, `Source/Timestamp`, `ms/step` DiT breakdown) plus 1-click Copy `Task ID` and `Unique Image URL` across Lightbox and Queue cards.
- **MiniMax H3-Video & H3-Image Direct Genuine-INT8 → `Q8_SQ` / `Q4_SQ` & Paged Weight Retention (`h3-ncnn-vulkan`, `h3image-ncnn-vulkan`, `tools/{h3video,h3image}-convert`)**:
  - Upgraded `tools/h3video-convert` and `tools/h3image-convert` to quantize directly from genuine INT8 source weights into `Pure Q8_SQ` (`18.74 GB`) or `Direct Q4_SQ` (`9.99 GB`), eliminating the legacy `18.5%` double-quantization error (`Q4_1 → Q4_SQ`) and resolving 4-bit FFN small-face/eye distortion on H3-Image 2K (`11.66–13.76 s` @ `1088×1344`/`1088×1920`).
  - Implemented per-block **Paged Weight Retention** in `h3-ncnn-vulkan`, accelerating 540P 56f `Q8_SQ` DiT by **`-16%`** (`5.79 → 4.86 s/step`, bit-exact `PSNR = inf`) with full dual-mode 8-Step LoRA (`fl2va v1.2` + `ref2va v1.1`) support.
- **Zero-Python Dual-Core Cross-Architecture Face Bank & Generic VLM Visual QC OpenAPI (`SCRFD-10G + LVFace-B ViT + AntelopeV2 glintr100 CNN`)**:
  - Native C++17 `ncnn` + closed-form Umeyama 5-point `112×112` alignment + Rust `napi-rs` bindings running CPU-default (`0 MiB VRAM`, `~425 ms` per 2K photo, ONNX parity `cos ≥ 0.99992`).
  - Added `/v1/faces/*` OpenAPI 3.1 endpoints (register, patch, delete, detect, dual-core verify & search with `best`/`centroid`/`max_anchor` paired per-anchor anti-spoof modes, cluster worker routing), reference-driven `/v1/vision/extract-contract` & `/v1/vision/verify`, and the Studio `/faces` workbench.
- **Zero-Bun Standalone Compiled Worker Binary (`ncnn-studio-worker`) & Native Rust `@napi-rs/image` Thumbnails**:
  - Shipped single-file compiled `ncnn-studio-worker` executables across Windows x64, Linux x64, and macOS arm64 with embedded `@napi-rs/image` for fast Worker-side thumbnail pre-generation and zero external Bun runtime dependency.
- **Studio Workbench & Navigation Overhaul (`server/ui-app/`)**:
  - Redesigned workspace layout, left navigation rail, progressive media loading, lightbox curtain zoom, background queue UX, and Ideogram 4.6 workflow advice (`image {n}` ref tags + AI JSON caption hint).

### Fixed
- Fixed stale `steps=1` leaking from 1-step Kandinsky-SR history reuse or cross-model switches (`workbenchStore`), added backend `steps >= 4` validation for Ideogram 4.6 (`utils.ts`), and added Worker-side self-healing step/ref-tag normalization (`ideogram_driver.ts`).
- Fixed mobile Lightbox vertical scroll blocked on the image stage (`touch-pan-y` at 1× zoom without eager touch pointer capture) and fixed Queue hover-zoom getting trapped behind blurred thumbnails on cached 2nd hovers (`ThumbnailHoverZoom.tsx`).
- Fixed swapped `h3image` (`<Picture {n}>`) / `flux3` (`<ref_image_{n-1}>`) reference tag formatting in Studio UI `advice.ts` and wired `ideogram` (`image {n}`) across Gateway `WorkerHub`, `/v1/images/generations`, `advice.ts`, and `server/ui/index.html`.
- Hardened video FFmpeg invocation and added unit test coverage for Ideogram 4.6 model profiles and Face Bank anti-spoof modes.

### Changed
- Bumped Tauri v2 desktop client version to `0.11.0`; updated `.github/workflows/release.yml` to build, package, and ship `ideogram_c` across Windows x64, Linux x64, macOS arm64, and Tauri v2 Desktop installers.
- Added upstream main-repository header references and GitHub Topics across all 7 native engine submodules.

---

## [0.10.0] - 2026-12-26

### Added
- **MiniMax H3-Video + RelayVSR 2× Full-Stack Vulkan Acceleration — `2.05×` Faster Than ComfyUI at 1080P (`h3-ncnn-vulkan`)**:
  - **Lossless Core Kernels (Enabled by Default · 5-Round Bit-Exact Bisect `PSNR = inf`, `max_diff = 0`)**:
    - **5-in-1 `H3QuantFFN` + `SageAttention` `exp2` / HeadGroup Fusion**: Eliminates intermediate BF16 VRAM round-trips across FFN norm/up-proj/activation/quantization/down-proj.
    - **`QuantGemm` Peak-Throughput Upgrades**: 8-warp `128×128` Cooperative Matrix tiles (`BM128`), `GROUP_M = 8` L2 cache tile swizzling, and bit-exact `2×16b` SWAR W4A8 unpack.
    - **Async Zero-Copy `RelayVSR 2×` Pipeline (`Wan 9.91s → 2.66s` [`3.70×`], `Flash 2x 9.17s → 3.79s` [`2.38×`])**: GPU `k_im2col_3x3_s2_hwc` replacing CPU flattening, single-pass shared-memory `ConvRot256` rotation+quantization, 2-slot async `VkTransfer` DMA double buffering overlapped with compute, NVMe weight prefetch, and persistent Flash KV slot reuse.
  - **Optional Speedup Tiers (Default OFF · User Opt-In via CLI / API / Studio)**:
    - **`Spark` Dynamic Content-Adaptive Top-20% Sparse Routing (`--spark 0.2`)**: Embedded natively inside Vulkan INT8 `SageAttention` with automatic STR/text protection; cuts 720P single-step latency from `13.44s → 7.38s` (**`1.81×`**) with steady visual fidelity.
    - **Orthogonal `2D-DCT` Spectral Tracing (`--spectral on`)**: Coarse-to-fine two-stage latent denoising (with 6-step LCM coarse-step alignment and clean spatial bilinear transition preventing high-frequency chalk ringing); cuts 6-step DiT from `40.79s → 16.76s` (**`2.43×`**).
  - **Verified Single-GPU 16 GB 1080P Benchmark (RTX 4070 Ti SUPER, `896×512 → 1792×1024`, 73f Pika 6-step + RelayVSR 2×)**:
    - **ComfyUI `--sage` (PyTorch + CUDA)**: `103.46 s`, `~15.2 GiB` VRAM (with PCIe offload).
    - **`h3-ncnn-vulkan` (Zero-Python Vulkan)**: **`~50.5 s` E2E (`2.05×` faster)** / **`31.0 s` pure GPU** (`2.20×` vs previous `68.05 s`), constant **`11.0 GiB` VRAM with 0 paging**.
  - **Bilibili Flagship Engineering Retrospective**: Full 1080P showcase produced end-to-end with zero-Python local engines ([📺 Bilibili `BV1XdSjzkEJy`](https://www.bilibili.com/video/BV1XdSjzkEJy/)) + reproducible scripts in `docs/showcase/h3_2x_comfyui/`.
- **Kandinsky-ImageSR-2.0-Flash (2B) Zero-Python Super-Resolution & 1-Step Refinement (`kandinsky-sr-ncnn-vulkan`)**:
  - Added full C++17 / Vulkan engine (`Q8_SQ` `2.3 GB`, `avg_cos = 0.99994`, `31×31` NA2D FlashAttention, Hann tiled VAE, wavelet color matching) supporting $O(N)$ linear VRAM up to `8MP` zero OOM for model-agnostic `×1` detail refinement and `×2`/`×4` upscaling.
  - Wired `/v1/images/upscale` API, cluster routing, per-MP EWMA timing, and in-place Studio gallery/lightbox SR UI (split curtain + `2×` magnifier); packaged `kandinsky-sr-ncnn-vulkan` across Windows, Linux, and macOS arm64 releases.
- **Modular React 19 Studio UI v2 & Agent OpenAPI (`server/ui-app/`, `server/src/`)**:
  - Shipped redesigned darkroom React 19 Studio UI v2 with full mobile & iPad touch responsiveness (lightbox pinch-zoom / swipe, single-line workspace toolbar, queue hover preview, drag-and-drop reference injection, MediaPipe 1-click safe face crop, and clipboard paste).
  - Opened Studio Asset Cards & Storyboard Project OpenAPI endpoints (`/v1/assets`, `/v1/storyboards`) with automatic `asset_ids` injection for autonomous Agent workflows.
  - Added live WebM MSE streaming, `h3_eval` metrics, and SSE auto-fallback to background polling on transient network blips.
- **FLUX.3 Klein 5.6B & Qwen-Image-2.1 Ecosystem Upgrades**:
  - **FLUX.3**: Default `Q8_SQ` 16-step exact-SDPA, LAN decoupled TE+DiT split cluster pipeline, GPU instance lifecycle guard, and East-Asian film portrait anti-comic profile.
  - **Qwen-Image-2.1**: Runtime & offline LoRA hot-swap with fused `img_mlp.gate_up` + `QuantGemm`, `/v1/loras` catalog & Studio LoRA slider, plus `repack-sq` `Q8_SQ` upgrade and `--shared-smooth` 2-pass SmoothQuant calibration.

### Fixed
- **Cross-Vendor Hardware Hardening & `vk_runtime` P0 Layering (`h3-ncnn-vulkan`)**:
  - Fixed non-finite (`NaN`) video decoder output on non-CoopMat SIMT fallback GPUs (`H3_QUANT_GEMM_NO_COOPMAT=1`) caused by FP16 accumulation overflow (`76,800 > 65,504`): upgraded `Q4_SQ`/`Q8_SQ` SIMT shaders to pure GLSL 450 `FP32-FMA` (zero `fp16_arithmetic` requirement, `SSIM 0.9832` vs CoopMat), added `VK_EXT_subgroup_size_control` for AMD RDNA3/4 Wave32, and chunked `H3QuantFFN` fallback to eliminate `VkCompute` races.
  - Unified 5 scattered static Vulkan pipeline caches under per-device `vk_runtime` lifecycle cleanup, decoupled `QuantGemm` from H3 via `QuantGemmRowPatchHook`, and separated immutable `AttentionKernels` from per-step `AttentionRuntimeConfig`.
- **Multi-Window DPB & 6-Step LCM Spectral Stability (`h3-ncnn-vulkan`)**:
  - Aligned Diffusion Forcing STR noise (`kDpbPrefixNoiseAug = 0.08f`) with exact `ModulationBank`/`Transformer` AdaLN `t_pin`, locked immutable Slot-0 LTP in single-slot DPB, protected pinned STR rows inside Spark sparse routing, and fixed 6-step LCM `--spectral on` double-edge ringing (`coarse_steps = 2` + clean spatial bilinear resize).
- **Studio & Cluster Reliability (`server/`)**:
  - Fixed 10+ cross-page UX issues (video continuation/concat 400, storyboard debounce & false offline banner, cutout drag-drop, PNGInfo stale state, rolling-deploy chunk auto-recovery, full VRAM GC before cross-family engine switches, and WDDM VRAM budget jitter on LoRA switch).

### Changed
- Bumped Tauri v2 desktop client version to `0.10.0`; updated `.github/workflows/release.yml` and `server/src/setup.ts` to build, package, and install `kandinsky-sr-ncnn-vulkan` and all native Vulkan engines out of the box.

---

## [0.9.1] - 2026-12-17

### Added
- **Codec-Native H3 Video Generation Architecture + Anti-Loop Fixes + Pure-C++17/Vulkan CodecOPSD (`h3-ncnn-vulkan`)**:
  - **Dual-Slot DPB + A3 Post-Action Scene-LTP Lock + Timed `Ns:`/`Nw:` Beat Scheduler + `--dpb-id-image`**: Replaces naive sliding windows with an $O(1)$-VRAM streaming GOP loop maintaining an immutable **Slot-0 ID-LTP** + beat-refreshed & post-action-locked **Slot-1 Scene-LTP** (`w == beat_start_win + 1` from non-extrapolated clean latent `win_lat - 2`) + clean **STR** pinning. Eliminates both long-horizon identity drift AND multi-GOP punctual action loops (door opening, tea pouring).
  - **4 Pure-C++17 / Vulkan CodecOPSD Capabilities (Zero Python)**:
    - `--codec-ref-prune VALUE` (`codec_pruner.{h,cpp}`): H.264-style `16×16` Intra (DC/V/H/Planar) + Inter block-matching luma residual/MV pruner compacting `condition_video_rows` after deterministic noise while preserving exact 3D RoPE.
    - `--vlm-drop` (`text_encoder.{h,cpp}`): Jointly compacts Qwen3-VL 32B embeddings, M-RoPE positions, attention mask, and deepstack additions.
    - `--ref-lora PATH --ref-lora-scale VALUE` (`ref_lora.{h,cpp}`, `quant_gemm.{h,cpp}`): Loads diffusers safetensors and dynamically compiles race-free PACK4 BF16/FP16 Vulkan Compute Shaders applied exclusively to reference rows across all 6 projections.
    - `--taeh3 PATH` (`taeh3.{h,cpp}`): Pure-C++17 24-ch `TAEH3` (`TAEHV` MemBlock + TPool + pixel_unshuffle) ultra-fast preview codec.
  - **Variance-Preserving CTU Dynamic Skip (`--codec-skip`)**: Retains 1 unaveraged representative token per static $64\times 64$ CTU ($\text{Var}(\epsilon)\equiv 1.0$) while skipped siblings reuse cached per-token Rectified Flow velocities + damped first-order drift compensation, $\sigma$-aware motion ceiling guardrail (`0.22 + 0.32σ`), 4-neighbor halo dilation, and midpoint P-Refresh calibration (**`1.86×` per-step speedup**, `45.62s → 35.64s`).
  - **GOP I/B Temporal Pyramid & 24-ch Latent Bidirectional MV Warping (`--codec-gop`, `latent_motion.{h,cpp}`)**: Half-rate I-anchor denoising (**`2.11×` Stage-1**), **`24.4 ms`** 24-ch bidirectional MV warping onto uniform `sigma_join`, and full-FPS residual refinement (**`1.40×` end-to-end speedup** on high-speed tracking action).
  - **Minute-Scale Streaming Infrastructure**: **Chunked Audio VAE** (`284 MiB`), **Chunked RelayVSR 2×** (`361f` / 25 keyframes, `~6.8 GB` live VRAM), DWD RAM guardrail, and atomic **GOP Checkpointing** (`--checkpoint-dir`).
  - **Verified Single-GPU 16 GB Benchmarks (RTX 4070 Ti SUPER, `h3-turbo8-q4sq`)**:
    - **True 2-Minute 1080P Flagship (`960×544 → 1920×1088`, `120.625s` / 2,895f / 85 GOPs / Timed `Ns:` Beats + A3 Lock)**: Constant **`11,170 MiB`** DiT VRAM (0 PCIe swap), `33.3–36.0s/GOP`, end-to-end `4,255.34s` (`167.4 MB` synchronized WebM), **0 action loops, 100% sharp cinema faces across all 120s**, 100% identity & kimono closure.
    - **20s True 1080P (`960×544 → 1920×1088`, 481f, 14 GOPs)**: Constant **`11,163 MiB`** DiT VRAM (0 PCIe swap), `38.2s/GOP`.
- **Studio Backend, Cluster Protocol, OpenAPI & WebUI (`server/`)**:
  - Wired `md_window`, `md_overlap`, `md_blend`, `dpb_refresh_beat`, `dpb_id_image_url`, `codec_gop`, `codec_skip`, `codec_ref_prune`, and `vlm_drop` across `h3video_driver.ts`, `routes/video.ts`, `cluster/`, and `openapi.ts`.
- **Bilingual Technical Paper, Interactive Visualizers & Astra 6.3 Technical Showcase (`docs/codec-native-h3/`, `docs/showcase/codec_native_h3/`)**:
  - Published 1:1 aligned bilingual paper + offline interactive HTML visualizers and a full 1080P technical deep-dive Showcase MP4 featuring PolyHaven PBR Blender 3D animations, 30fps Headless Edge CDP Coding Motion, BiRefNet transparent Host PiP, and verified True 2-Minute 1080P flagship footage.

---

## [0.8.1] - 2026-12-16

### Added
- **Qwen-Image 2.1 Full-Stack Vulkan Acceleration (`qwenimage-ncnn-vulkan`)**:
  - **`QuantGemm` Peak-Throughput Trio (Bit-Exact `PSNR = inf`)**: Shrunk W4A8/W8A8 INT8 CoopMat SMEM from `19.5 KB → 15.0 KB` (`2 → 3 WG/SM` occupancy), ported bit-exact W4A8 2-lane SWAR unpack + `GROUP_M = 8` L2 cache tile swizzling for both W4A8 and W8A8, synced `Q4_1` `f16vec2` SIMD dequantization, and added a thread-safe global pipeline cache (`g_quant_pipe_cache`) cutting transformer cold load by **4×**.
  - **Zero-Weight-Change Runtime Graph Fusion (`qwen_ops.{h,cpp}`, `vae_ops.{h,cpp}`)**:
    - **DiT (`1,293 → 877` layers, `-416` layers)**: Fused `QwenAdaLNAffine` (64) & `QwenAdaLNGate` (64) with `[4096, 1]` single-row broadcast (eliminating `256–534 MB/step` CPU modulation copies and PCIe uploads), `QwenSwiGLU` (32), `QwenPrepV` (32), `QwenAttnUnpack` (32), and `QwenPermuteRope` (64).
    - **Full INT8 `16×16×32` `QwenSageAttention` (32 layers)**: Smooth-K + INT8 `Q@K^T` + INT8 `P@V` (`kv_tile=64`) with zero-copy two-segment Prefix KV Cache (`S_p + S_q`) and `1×1` unmasked Denoise sentinel (skipping `202–270 MB` zero `target_mask` reads), with automatic fallback to standard `SDPA` for Prefill, ControlNet, or `QWEN_NO_SAGE=1`.
    - **Text Encoder (`1,101 → 1,029` layers)** & **3-in-1 VAE (`QwenVaeNormScaleSwish`, `209 → 138` / `159 → 108` layers)**: Fused `SwiGLU` + `AttnUnpack` in Text Encoder and `Normalize + Scale + Swish` in VAE Encoder/Decoder (100% weight-stream compatible).
  - **CPU Preprocessing & Scheduling**: Precomputed Lanczos axis taps + OpenMP parallel resize + process-level `tokenizer` / `vision_pos_embed` cache in `edit_input.cpp` (`~1.05s → <50ms`), eliminated `1.08 GB` temporary Prefill edit mask allocation, and batched GPU-resident Decode submissions (4 blocks per `VkCompute`).
  - **Upgraded `ncnn` Submodule (`f8cd618 → 3c87e84`)**: Brought in upstream `#7304` (BF16 GEMM via FP16 Cooperative Matrices) and `#7390` (exclusive weight buffers).

### Fixed
- **16GB GPU Text Encoder Residency & Eviction Thrashing (`pipeline.cpp`, `edit_pipeline.cpp`)**:
  - Fixed T2I unloading `text_encoder` on `1088×1920` even when its weights already lived in Host RAM (`0 MB` VRAM).
  - Replaced the hardcoded `< 18 GiB` edit `text_encoder` unload threshold with dynamic `DiT + TE + KV + headroom <= budget` accounting so a `4.61 GB Q4_SQ` Text Encoder stays 100% resident alongside DiT on 16GB GPUs.
  - **Measured RTX 4070 Ti SUPER 16GB (8-Step Edit `1024×1024`)**: Prefill `2.20s → 1.05s` (**2.10×**), 8-step Denoise `12.81s → 9.32s` (**1.38×**), cold end-to-end `64.54s → 29.71s` (**2.17×**), warm L1-hit end-to-end **`13.36s`** (**4.0×** vs previous thrashing), 2K `1088×1920` VAE decode `4.8–5.9s → 3.37s` (**1.45×–1.76×**), dark-scene brightness & quality verified (`PSNR 28.58 dB / SSIM 0.868`, `ΔYAVG < 0.6%`).

---

## [0.8.0] - 2026-12-16

### Added
- **Qwen3-TTS Voice Studio (`qwen3-tts-candle`, `/v1/audio/*`, `/tts`)**:
  - Integrated the pure-Rust `qwen3-tts-candle` submodule under the Worker's unified single-GPU `GpuScheduler` (**Image / Cutout ↔ H3-Video ↔ Qwen3-TTS** deterministic VRAM handoff), with 0.6B/1.7B Base / CustomVoice / VoiceDesign switching and on-demand lazy model loading.
  - Added native Rust-embedded RFC 7845 Ogg Opus (32 kbps) and LAME MP3 (64 kbps) codecs plus Opus-to-WAV decoding (zero FFmpeg) in `server/native`.
  - Gateway exposes OpenAI-compatible `POST /v1/audio/speech` (with `{display|spoken}` polyphone overrides, `pronunciations`, `instruct`, `return_url`), `/v1/audio/voice-design`, `/v1/audio/voice-clone`, `/v1/audio/extract-embedding`, and persistent custom voice registry (`/v1/audio/voices`); OpenAPI schemas and `/docs` guide synced, Studio adds Voice Studio UI with live recorder/teleprompter and Emotion Bank workflow.
  - Added `tts-server` to GitHub Release native packages and Tauri desktop installers: **Windows CUDA 13 (sm_80 PTX)**, **Linux CPU**, and **macOS arm64 Metal**; `setup.ts` installs `tts-server` into `bin/`.
- **Server / Worker Improvements**:
  - Added zero-reupload `/v1/files`, unified GPU scheduler, stateless H3 prompt optimizer, and video thumbnail cache.
  - Added native OS working-set trim, eager GC on unload/switch, capped LAN condition cache, and 10-minute idle unload.
- **Mobile WebUI**: 5-tab bottom navigation bar + More drawer, live voice recorder with teleprompter, swipe up/down video details sheet, and 1-tap return-to-video.

### Changed
- Bumped desktop app version to `0.8.0`; synced `README.md` / `README.en.md` TTS documentation and release workflow packaging for all three platforms.

### Fixed
- **H3-Video (`h3-ncnn-vulkan`)**: Added 180s stall watchdog, Windows `>=100f --serve` VRAM recycle, upstream `--serve` pipeline UAF root-cause fix, RelayVSR `1.56×` speedup, and upstream #48 sync.
- **UI**: Fixed mobile More bottom sheet binding, `.nav-btn[data-view]` exclusion, opaque surface-1, and mobile video details visibility / double-tap zoom / reference preview UX.

---

## [0.7.0] - 2026-12-15

### Added
- **MiniMax H3-Video End-to-End 1080P Faster Than ComfyUI (`h3-ncnn-vulkan`)**:
  - **Native Zero-Python Vulkan `RelayVSR 2x`** (`--vsr-2x`, `--vsr-vae`, `--vsr-detail`): 4-subgroup CoopMat Wan 1-step + GPU-resident Flash VAE 2x + 4-slot bounded `AsyncFrameWriter` overlapping disk/encoding with GPU decode (73f Flash 2x `15.84s → 8.98s`, 124f `24.62s → 15.47s`), plus `< 5ms` pre-flight VSR file existence validation before DiT starts.
  - **`H3AdaLN` Zero-Workspace Fusion** (`h3_adaln.{h,cpp}`): Fuses all 50 DiT blocks' AdaLN affine/gate ops + final norm directly from the `~380 KB` `adaln_raw` table, eliminating **`~2.3 GB`** peak VRAM (`124f` workspace `3,681 → 2,273 MiB`).
  - **4-in-1 Video VAE Fusion (`VaeFused`)**: Fuses 36-layer H3 Video VAE (`VaePrepQK`, `VaePrepV`, `VaeBiasScaleAdd`, `VaeBiasSwiGLU`), cutting nodes from `2,139 → 1,095` per tile and halving 73f GPU decode time from **`16.21s → 8.33s`** (`1.95×`, `PSNR 39.57 dB` pixel-identical).
  - **Zero-Python Offline Baker `--export-q4sq`** & **Lossless `.raw.mkv` Direct Output**: Streams `transformer-core` + optional LoRA + `vae/decoder` directly into native `Q4_SQ (0=5)` weights (`models/h3-pika6-q4sq`) with zero runtime conversion overhead.
  - **Apples-to-Apples 1080P Benchmark (RTX 4070 Ti SUPER 16GB, Pika 6-Step `ref2va`, `896×512 → 1792×1024`)**: `h3-ncnn-vulkan` hits **`87.97s`** (`--serve` warm **`~81.3s`**) vs `ComfyUI --sage` **`103.46s`** (**`-15% ~ -21%` faster**) at only **`11.0 GiB` DiT VRAM (`0 PCIe` swap)** vs `~15.2 GiB` + PCIe offload; 12-shot 62s 1080P batch production (`124f` each) finishes in **`24m 52s` (`124.4s/shot`, `11.5–11.99 GiB` VRAM, 0 PCIe swap)**.
- **Dual-Model Online Video Service & Agent-First OpenAPI Spec (`server/`, `server/ui/index.html`)**:
  - Auto-discovers and exposes both **`minimax-h3-video`** (Native 8-Step Q4_SQ `T2VA/FL2VA/Ref2VA` + `RelayVSR 2x 1080P`) and **`minimax-h3-video-pika6`** (Pika 6-Step Q4_SQ `Ref2VA` + auto `lcm`/`ManualSigmas` + `RelayVSR 2x 1080P`) across API, cluster gateway/worker routing, and WebUI Video Workbench.
  - Upgraded `GET /openapi.json` (`POST /v1/videos/generations`) with complete 18-field schema (`model`, `vsr_2x`, `vsr_detail`, `sampler`, `sigmas`, `ref_audio_url`, etc.), machine-readable `x-recommended-presets` with measured ETAs, 3-layer 1080P keyframe paradigm, and official 6-section H3 Ref2VA prompt rules for AI Agents.

### Changed
- **Documentation & Tuning Guides (`README.md`, `README.en.md`, `AGENTS.md`)**:
  - Added full `h3-ncnn-vulkan` vs `ComfyUI --sage` 1080P comparison table, upgraded 16GB GPU video recipe to `896×512 → 1792×1024` (`RelayVSR 2x`), and synced bilingual Roadmaps.

---

## [0.6.0] - 2026-12-12

### Added
- **FLUX.3 Image Klein 5.6B Zero-Python Engine (`flux3-ncnn-vulkan` + `tools/flux3-convert` + Studio `flux3` Driver)**:
  - Integrated Black Forest Labs FLUX.3 Klein 5.6B across Windows, Linux, and macOS CI release builds (`flux3_c`).
  - Pure-Rust offline `Q4_SQ` converter, fused Qwen3-VL-4B text encoder (`86ms` compute), 12-in-1 `Flux3QkvRopeSwiGLU`, `Flux3SageAttention` INT8 `16×16×32`, full-DiT `TaylorSeer` (`9.60s` warm DiT @ `1024×1024` 12-step on RTX 3060 12 GB), progressive 2K/4K pixel-space pyramid, and up to 10-image multi-reference editing.
- **Modular DeepSeek Visual Director Prompt Skills & Web Search (`server/src/prompt_skills/`, `server/src/optimizer.ts`)**:
  - Added `aesthetics_skill.ts` (7-Layer Visual Architecture, Midjourney/editorial composition & lighting recipes, multi-reference anti-contamination & seamless relighting) and `physics_logic_skill.ts` (optical/climate/gravity/anatomy causal consistency audit with explicit sci-fi/surreal exemption).
  - Added per-model prompt profiles (`model_profiles.ts`) with exact reference tag conventions: Qwen-Image-2.1 (`<image1>`), MiniMax H3-Image (`<Picture 1>`), FLUX.3 Klein (0-based `<ref_image_0>` + Full Scene Caption), and Z-Image-Turbo (T2I).
  - Integrated DeepSeek server-side Web Search (`deepseek_web_search`) with a frontend `🌐 联网常识` toggle (on by default, auto-triggered only when visual world-knowledge verification is needed), raised `MAX_TOKENS` to `32K`, and expanded detailed image & video storyboard prompt guidance.
- **Reference Image Drag-and-Drop Reordering & Dynamic Model Tags (`server/ui/index.html`)**:
  - Reference thumbnails now dynamically render and insert model-appropriate tags on model switch and support smooth drag-and-drop reordering with insertion indicators without colliding with external file drops.
- **Qwen-Image 2.1 KIVI INT8 KV Cache & Async Transfer Queue Prefetch (`qwenimage-ncnn-vulkan`)**:
  - Added KIVI INT8 prefix KV cache compression, async Transfer Queue prefetch, and static target RoPE/mask reuse.

### Fixed
- **16GB GPU Multi-Turn Edit VRAM OOM & Allocator Safety (`qwenimage-ncnn-vulkan`)**:
  - Isolated transformer workspace `VkBlobAllocator` from resident model weights to eliminate `unlocked VkBlobAllocator get wild` and `VK_ERROR_DEVICE_LOST (-4)` crashes.
  - Added dynamic weight-aware eviction before loading edit `text_encoder` (fixing `vkAllocateMemory failed -2` on consecutive `Q8_SQ` 1088×1920 edits on 16GB GPUs), fixed T2I ↔ Edit `gpu_memory_budget` initialization when sharing `QwenModelSet`, and added automatic `prefill_cache` / `transformer` fallback retry for high-resolution CFG=2.0 VAE decode.
- **Native Addon Vulkan ICD Deadlock & Log Callback Refcount (`server/native/`)**:
  - Pinned loaded Vulkan engine DLLs to prevent `FreeLibrary` ICD deadlocks and tracked `qi_set_log_callback` refcounts per loaded DLL.
- **FLUX.3 Multi-Ref Concatenation (`flux3-ncnn-vulkan`)**:
  - Fixed multi-reference latent concatenation stability in multi-image editing.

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
