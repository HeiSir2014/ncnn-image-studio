# Codec-Native DiT: Training-Free Neural Video Codec Architecture for $O(1)$-VRAM, 20s 1080P & Minute-Scale HD Audio-Video Generation on Consumer Vulkan GPUs

> **Language**: **English** | [简体中文](./README.md) · **Interactive Visualizer**: [index.en.html](./index.en.html) (1:1 aligned with this paper, featuring interactive Dual-Slot DPB timeline & full-res lightbox)  
> **Inference Engine**: `h3-ncnn-vulkan` (Pure C++17 / ncnn-vulkan, Strictly Zero Python, Native Q4_SQ W4A8-INT8 Tensor Core + Vulkan SageAttention)  
> **Benchmark Hardware**: Single NVIDIA GeForce RTX 4070 Ti SUPER (16 GB VRAM, Windows WDDM, `--vram-budget 13200–14000`)  
> **Base Model**: MiniMax H3-Video (50-layer Joint Audio-Video DiT, $D=5376$, 56 heads, 3D RoPE, $4\times$ Temporal 3D VAE, Rectified Flow)

---

## Abstract

Modern Diffusion Transformers (DiTs) for video generation—even when paired with $4\times$ temporally compressed 3D VAEs—still behave in latent space like **high-bitrate MJPEG**: every latent frame is uniformly denoised from pure Gaussian noise over rigid patch grids, ignoring $>90\%$ spatiotemporal redundancy while suffering from $O(T^2)$ VRAM/attention explosion and severe identity drift beyond 10 seconds.

We present **Codec-Native H3**, a **100% training-free** architectural refactoring of the pure-C++17 Vulkan engine `h3-ncnn-vulkan` that neuralizes four foundational primitives of modern video codecs (H.265/HEVC and AV1) directly inside the continuous latent space of pretrained Rectified Flow video DiTs—requiring **zero weight retraining and zero Python dependencies**:

1. **Dual-Slot Decoded Picture Buffer (DPB)**: Replaces drifting sliding windows with an $O(1)$-VRAM streaming GOP decoder maintaining an immutable **Slot-0 Identity Anchor (ID-LTP)** and a beat-refreshed **Slot-1 Scene Anchor (Scene-LTP)** (~270 tokens combined) plus clean **Short-Term Reference (STR)** pinning via bounded native `ref2va` 3D RoPE, eliminating both long-horizon identity drift and cross-scene prop persistence.
2. **Variance-Preserving CTU Dynamic Skip**: Identifies and solves the **Noise-Variance Collapse Theorem** of naive $2\times 2$ token pooling ($\text{Var}=1/4$ causing SNR/AdaLN mismatch and blocky residual noise). Each static $64\times 64$ CTU retains 1 unaveraged representative token ($\sigma^2 \equiv 1.0$) while its 3 skipped siblings reuse cached per-token Rectified Flow velocities with damped first-order drift compensation, a $\sigma$-aware motion ceiling guardrail, and midpoint P-Refresh—delivering **$1.86\times$ per-step speedup** on static/dialogue shots with zero seams.
3. **GOP I/B Temporal Pyramid with 24-ch Latent Bidirectional MV Warping**: Stage 1 denoises half-rate I-anchors at exact native 3D RoPE timestamps (**$2.11\times$ step speedup**); Stage 2 synthesizes missing B-frames in **24.4 ms** via 24-channel $2\times 2$ macroblock bidirectional block matching, $3\times 3$ median filtering, and disocclusion-aware blending, re-noised onto the uniform `sigma_join` trajectory; Stage 3 performs full-FPS residual refinement—achieving **$1.40\times$ end-to-end DiT speedup** even on high-speed lateral tracking action shots.
4. **Minute-Scale Streaming Infrastructure**: Eliminates post-DiT OOM cliffs via **Chunked Audio VAE** (15s chunks + 0.6s crossfade, constant `284 MiB` VRAM), **Chunked RelayVSR $2\times$** (361-frame / 25-keyframe streaming super-resolution, `~6.8 GB` live VRAM), DWD RAM guardrails, and atomic **GOP-level Checkpointing**.

On a single 16 GB RTX 4070 Ti SUPER, Codec-Native H3 produces **20-second true 1080P (`1920×1088`)** and **True 2-Minute 1080P (`120.625s`, 2,895 frames, 85 GOPs, timed `Ns:` beats) `1920×1088` synchronized audio-video single-take flagship films** at a strictly constant **`11,170 MiB` (`10.91 GiB`) DiT VRAM** (100% GPU-resident, zero PCIe paging), with the **A3 Post-Action Scene-LTP Lock** eliminating action loops and keeping faces sharp across the 2-minute arc of that dialogue-free Kyoto scene (the scope of this result and later multi-shot dialogue failures are documented in §5).

---

## 1. Introduction & Motivation

Video generation and video compression are information-theoretic duals, yet current video DiTs have not absorbed decades of codec engineering from H.265 and AV1:

| Traditional Video Codec (H.265 / AV1) | Conventional Video DiT Bottleneck | Codec-Native H3 Paradigm (Training-Free) |
| :--- | :--- | :--- |
| **Inter-Frame Prediction (I/P/B + MV + Residual)** | Full-rate denoising from pure noise on every frame | **GOP I/B Temporal Pyramid + 24-ch Latent Bidirectional MV Warping** |
| **CTU Quadtree Partitioning + Skip Mode** | Uniform dense patch grid for flat skies and detailed faces | **Variance-Preserving CTU Dynamic Skip + Rectified Flow Velocity Reuse** |
| **Decoded Picture Buffer (DPB)** | $O(T^2)$ global attention or sliding windows drifting past 10s | **Dual-Slot DPB (Immutable Slot-0 ID + Dynamic Slot-1 Scene + STR)** |
| **Streaming Bitstream Decoding** | Monolithic Audio VAE / VSR keyframe OOM on $>30$s clips | **Chunked Audio VAE + Chunked RelayVSR $2\times$ + GOP Checkpoints** |

Generating raw H.264/AV1 bitstreams directly fails due to rigid block-motion fragility under non-rigid deformations (water, fire, hair) and hardware-decoder error avalanche. The viable breakthrough is **neuralizing codec structures inside continuous latent space** while strictly respecting pretrained DiT and 3D VAE distributions.

---

## 2. Negative Results & Physical Boundary Analysis

Before converging on our final architecture, mathematical analysis and empirical ablations uncovered **three critical pitfalls**:

### 2.1 The 50-Layer Video KV-Cache Memory Wall
Caching static video K/V projections across steps via `ReferenceKVCache` hits a hard memory wall on H3 ($L=50$ blocks, $H=56$ heads, $d=128$, FP16 K+V):

$$\text{VRAM}_{\text{KV}}(N) = N \times 50 \times (2 \times 56 \times 128 \times 2\text{ bytes}) \approx 1.367\text{ MiB/token}$$

Caching 6,000 static tokens consumes **8.2 GiB**, overflowing a 16 GB GPU, while bidirectional self-attention causes stale K/V caches to drift semantically.  
**Design Rule 1**: *Never cache 50-layer K/V for active/static video bodies; cut compute by removing redundant tokens directly from the 50-layer sequence, reserving persistent context only for compact anchors ($\le 288$ tokens).*

### 2.2 Noise-Variance Collapse in Naive CTU Mean Pooling
Our first CTU prototype averaged each static $2\times 2$ token block ($64\times 64$ px) into 1 pooled token $\bar{x}_\sigma = \frac{1}{4}\sum_{m=1}^{4} x_\sigma^{(m)}$ and broadcast its velocity $\bar{v}$ back to all 4 tokens, causing severe $64\times 64$ blocky noise:

$$\bar{x}_\sigma = (1 - \sigma)\bar{x}_0 + \sigma \underbrace{\left(\frac{1}{4}\sum_{m=1}^{4}\epsilon^{(m)}\right)}_{\text{Var} = \mathbf{1/4},\ \text{Std} = \mathbf{0.5}}$$

1. **SNR / AdaLN Mismatch**: Averaging 4 independent Gaussian noises halves noise standard deviation while AdaLN still conditions on full global $\sigma$.
2. **Uncanceled Orthogonal Noise**: Broadcasting $\bar{v}$ leaves each token's individual component $\epsilon^{(m)} - \bar{\epsilon}$ permanently uncanceled.

**Design Rule 2**: *Never spatially average noisy tokens fed into a pretrained DiT. Every token entering DiT must retain unit noise variance ($\text{Var}(\epsilon) \equiv 1.0$), and skipped tokens must subtract velocities matched to their own independent noise trajectories.*

### 2.3 Spatial Non-Uniform Timesteps & Facial Token Budget
* **Uniform-$t$ Rule**: Pretrained weights lack token-wise $t$ training; mixing timesteps within a frame causes AdaLN scale/shift discontinuities and block seams. All free tokens stay strictly uniform $t$, using Rectified Flow re-noising $x_\sigma = (1-\sigma)x_0 + \sigma\epsilon$.
* **Facial Token Budget**: Under $16\times$ spatial VAE + $2\times 2$ patchify, a full-body wide shot at `768×448` gives a face only `~35 px` width ($\approx 1$ DiT token), insufficient for crisp eyes/lips regardless of $2\times$ VSR. Raising base resolution to `960×544` (made $O(1)$-VRAM feasible via DPB) plus medium close-up framing completely resolves facial clarity.

---

## 3. Architecture: Codec-Native H3

```mermaid
flowchart TD
    In["Multi-Beat '||' Script + Optional Image/Audio Refs"] --> TE["Text / Vision Encoder"]
    TE --> DPB["Dual-Slot DPB Streaming GOP Controller (O(1) VRAM)"]

    subgraph GOP["Per-GOP Denoising Loop (56–73 Frames)"]
        direction TB
        LTP["Slot-0 Immutable ID-LTP + Slot-1 Dynamic Scene-LTP + STR Pinned History"]
        LTP --> S1["Stage 1: GOP-I Half-FPS Anchor Pass (Native 3D RoPE, 2.11x/step)"]
        S1 --> MV["Stage 2: 24-ch Latent Bidirectional MV Warping (24ms) -> Uniform sigma_join"]
        MV --> S3["Stage 3: Full-FPS Residual Refinement + Variance-Preserving CTU Skip"]
        S3 --> CKPT["Atomic GOP Checkpoint (dpb_state.bin)"]
    end

    DPB --> GOP
    GOP --> AVAE["Chunked Audio VAE (15s chunks + 0.6s Crossfade, 284 MiB)"]
    GOP --> VVAE["Streaming Video VAE (17-frame chunks, 1,995 MiB)"]
    VVAE --> VSR["Chunked RelayVSR 2x (361f / 25 Wan Keyframes, ~6.8 GB)"]
    AVAE --> MUX["WebM / MKV Muxer (Synchronized 24fps + 48kHz Stereo)"]
    VSR --> MUX
```

### 3.1 Dual-Slot DPB Streaming GOP Decoder (`--md-blend dpb --dpb-refresh-beat`)
Implemented in `src/pipeline.cpp`:
* **Slot-0 Immutable Identity Anchor (`ID-LTP`)**: Extracted from Shot frame 0, resized to short edge $\le 18$ latent px (`30×18` $\rightarrow$ `135` tokens), permanently locked across all GOPs to prevent 20-generation recursive "photocopier drift."
* **Slot-1 Dynamic Scene Anchor (`Scene-LTP`)**: `135` tokens (`270` tokens combined). Refreshed in-place from the trailing clean latent of the previous GOP on each `||` beat shift—allowing exited props (e.g., an opened umbrella) to disappear cleanly when entering an indoor teahouse.
* **Short-Term Reference (`STR`)**: Pins the last `13–17` clean video frames ($t=0.999$) via `pin_video_rows` for seamless motion and lighting continuity.
* **Bounded In-Distribution 3D RoPE**: Both slots are injected via native `ReferenceKind::Image` (`reference=true`) immediately preceding each GOP's temporal origin, staying 100% inside pretrained `ref2va` RoPE bounds.

### 3.2 Variance-Preserving CTU Dynamic Skip (`--codec-skip`)
Implemented in `CtuPlan` (`src/pipeline.cpp`) and `Transformer::predict_packed` (`src/transformer.cpp`):
1. **Dense Bookends & Midpoint P-Refresh**: Steps `0, 1` and `N-1` always run 100% dense; for $N \ge 7$, a midpoint full-density P-Refresh recalibrates global lighting and velocity caches.
2. **$\sigma$-Aware Motion Guardrail & 4-Neighbor Halo**: Normalized inter-frame $\hat{x}_0$ L1 motion energy $E_{\text{rel}}$ is clamped by $\tau_{\text{skip}} = \min(Q_q(E_{\text{rel}}),\ 0.22 + 0.32\sigma)$ with 1-CTU 4-neighbor halo dilation, automatically throttling skip rates to `<5%` during fast zooms/pans.
3. **Representative Token & First-Order Drift Calibration**: Each static CTU keeps **1 unaveraged native token $r_0$** ($\text{Var}(\epsilon) \equiv 1.0$); the 3 skipped siblings reuse cached per-token Rectified Flow velocities with damped drift from $r_0$:
   $$v_{\text{out}}(r_m) = v_{\text{cached}}(r_m) + 0.5 \cdot \big(v_{\text{new}}(r_0) - v_{\text{cached}}(r_0)\big), \quad m \in \{1, 2, 3\}$$

### 3.3 GOP I/B Temporal Pyramid & 24-ch Bidirectional MV Warping (`--codec-gop N`)
Implemented in `src/latent_motion.h` / `src/latent_motion.cpp` and fused into both single-shot and DPB loops:
* **Stage 1 (Half-FPS I-Anchors)**: Subsamples active latent frames $2\times$ at exact native 3D RoPE timestamps (**$2.11\times$/step speedup**).
* **Stage 2 (24-ch Latent Bidirectional MV Warping)**: Estimates symmetric $2\times 2$ macroblock MVs $(d_y, d_x) \in [-3, 3]^2$ ($\pm 48$ px) minimizing 24-ch L1 SAD, applies $3\times 3$ median filtering + disocclusion confidence blending, and projects $\hat{x}_0^B$ onto uniform `sigma_join` reusing original initial noise $\epsilon_B$.
* **Stage 3 (Full-FPS Residual Refinement)**: Runs $\ge 2$ full-FPS steps to restore disoccluded details and exact 3D VAE temporal consistency.

### 3.4 Minute-Scale Streaming Infrastructure
* **Chunked Audio VAE** (`src/audio_vae.cpp`): $>15$s audio decodes in `600`-latent chunks with `24`-latent (`0.6s`) crossfade (`284 MiB` constant VRAM).
* **Chunked RelayVSR $2\times$** (`src/pipeline.cpp`): $>481$ frames super-resolve in `361`-frame (`25`-keyframe) chunks sharing 1 boundary keyframe with immediate LQ frame release, eliminating 193-keyframe OOM.
* **DWD RAM Guardrail & Atomic GOP Checkpoints** (`--checkpoint-dir`): Auto-bypasses monolithic `dwd_hidden` above 120K tokens and persists atomic `dpb_state.bin` checkpoints per GOP for instant resume.

### 3.5 A3 Post-Action Scene-LTP Lock, Timed `Ns:` Beat Scheduler & `--dpb-id-image` (Eliminating Action Looping)
Earlier equal-split 2-minute runs stretched punctual actions (e.g., opening a shoji door, pouring tea) across 15-second beats, causing multi-GOP **action loops**. We fixed all three root causes in `h3-ncnn-vulkan`:
* **A3 Post-Action Scene-LTP Lock**: Refreshes Slot-1 both on beat transition (`b_idx != prev_beat`) AND once 1 GOP after beat start (`w == beat_start_win + 1`) from non-extrapolated clean latent `win_lat - 2`, locking the post-action state so completed actions never replay;
* **Timed `Ns:` / `Nw:` Beat Scheduler**: Parses explicit duration prefixes in `||` prompts (e.g., `2.5s: slide open shoji door || 15s: sit peacefully sipping tea`) using exact `stride_sec = stride_lat * kVaeClipFrames / (kVaeClipLatents * kVideoFps)`, assigning surplus frames to the final beat without shifting earlier boundaries;
* **`--dpb-id-image PATH`**: Locks a clean, prop-free portrait into immutable Slot-0 ID-LTP without constraining Frame 0 (auto-budgeted in `plan_memory`).

### 3.6 Pure-C++17 / Vulkan CodecOPSD Reference Compression & Fast Decoder (Zero Python)
Inspired by [CodecOPSD](https://github.com/Kiteretsu77/CodecOPSD), we natively implemented four production capabilities in pure C++17 + Vulkan:
* **`--codec-ref-prune VALUE`** (`src/codec_pruner.{h,cpp}`): H.264-style `16×16` Intra (DC/V/H/Planar) + Inter block-matching luma residual/MV pruner that compacts `condition_video_rows` after deterministic noise while preserving exact 3D RoPE;
* **`--vlm-drop`** (`src/text_encoder.{h,cpp}`): Jointly compacts Qwen3-VL 32B embeddings, M-RoPE positions, attention mask, and deepstack additions;
* **`--ref-lora PATH --ref-lora-scale VALUE`** (`src/ref_lora.{h,cpp}`): Loads diffusers safetensors and dynamically compiles race-free PACK4 BF16/FP16 Vulkan Compute Shaders applied exclusively to reference rows across all 6 projections;
* **`--taeh3 PATH`** (`src/taeh3.{h,cpp}`): Pure-C++17 `TAEH3` (`TAEHV` 24-ch MemBlock + TPool + pixel_unshuffle) ultra-fast preview codec.

---

## 4. Experiments & Visual Evidence

Executed on a single **NVIDIA GeForce RTX 4070 Ti SUPER (16 GB)** using `models/h3-turbo8-q4sq` (8-step `res_multistep`, Q4_SQ 4.26 bpw, Vulkan SageAttention, zero Python).

### 4.1 Experiment 1: CTU Dynamic Skip Ablation (`768×448`, 90f, Static Tea Room, Seed `42`)

| Variant | Video Tokens (Mid-Steps) | Mid-Step Time | Total DiT Time | Visual Inspection |
| :--- | :---: | :---: | :---: | :--- |
| Baseline (`--codec-skip 0`) | 9,072 | `5.44 s` | `45.62 s` (1.00×) | Full-density reference |
| Naive 2×2 Mean Pooling (v1) | 5,115 (-43.6%) | `2.94 s` (1.85×) | `32.96 s` (1.38×) | **FAIL** — 64×64 blocky noise (variance collapse) |
| Variance-Preserving CTU (v2) | 5,115 (-43.6%) | `2.93 s` (1.86×) | `32.84 s` (1.39×) | **PASS** — Crisp textures, zero seams |
| **+ $\sigma$-Guardrail + Midpoint P-Refresh (v4)** | **5,115 (-43.6%)** | **`2.92 s` (1.86×)** | **`35.64 s` (1.28×)** | **PASS** — Near-identical lighting & composition |

*Left: Dense Baseline (`45.62 s`). Right: Variance-Preserving CTU v4 + Midpoint P-Refresh (`35.64 s`, `1.86×` per skipped step):*

![Experiment 1: CTU v4 vs Dense Baseline](./assets/exp1_ctu_compare_v4.png)

> **Fast-Motion Guardrail Stress Test**: Under a 175-frame aggressive camera push-in (`--codec-skip 0.70`), the $\sigma$-aware guardrail automatically throttled skip rates to `0.1%–4.4%`, eliminating all facial/lantern ghosting (see `exp0_dpb_7s_grid.png`).

---

### 4.2 Experiment 2: GOP I/B Temporal Pyramid on High-Speed Action (`768×448`, 90f, Seed `42`)

| Method | Stage-1 Tokens | Stage-1 Step | 13-Frame MV Warp | Total DiT Time | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline (`--codec-gop 0`) | 9,072 | `5.71 s` | — | `48.00 s` | `1.00×` |
| **GOP I/B (`--codec-gop 4`)** | **4,704 (-48.1%)** | **`2.70 s` (2.11×)** | **`24.41 ms`** (avg MV `0.86` lat-px) | **`34.41 s`** | **`1.40×`** |

*Left: Dense Baseline (`48.00 s`). Right: GOP I/B + 24-ch Bidirectional MV Warping (`34.41 s`, `1.40×` faster)—accurate horse leg anatomy, crisp mane/spray, and synchronized wet-sand reflections:*

![Experiment 2: GOP I/B High-Speed Action Comparison](./assets/exp2_gop_compare.png)

---

### 4.3 Experiment 3: 20-Second True 1080P (`1920×1088`) Single-Take with Dynamic LTP Refresh ([🎬 Full WebM](https://github.com/HeiSir2014/ncnn-image-studio/releases/download/v0.9.1/kyoto_20s_1920x1088.webm))
Native `960×544` $\times$ `481 frames (20.04s)` + `--md-window 56 --md-overlap 13 --md-blend dpb --dpb-refresh-beat --codec-gop 4` + `RelayVSR 2x` $\rightarrow$ **`1920×1088`**:
* **Constant VRAM**: **`11,163 MiB`** DiT VRAM (100% resident across all 14 GOPs, `38.22–38.41 s/GOP`).
* **Clean Prop Exit & Sharp Faces**: Across 3 beat refreshes (latent frames `46 / 76 / 116`), the umbrella completely exits upon entering the teahouse (frames 4–6) while facial details remain razor-sharp at 19.4s:

![Experiment 3: 20s 1920x1088 True 1080P 6-Frame Grid](./assets/exp3_kyoto_20s_1080p_grid.png)

---

### 4.4 Experiment 4: True 2-Minute 1080P (`1920×1088`, `120.625s`, 2,895 Frames) Flagship Single-Take ([🎬 Full WebM](https://github.com/HeiSir2014/ncnn-image-studio/releases/download/v0.9.1/kyoto_2min_1920x1088_flagship.webm))
Native `960×544` $\times$ `2,895 frames (120.625s)` + `--md-window 56 --md-overlap 13` (85 GOPs) + timed `Ns:` narrative beats + `Dual-Slot DPB` + **A3 Post-Action Lock** + `GOP-4` + `Chunked Audio VAE` + `Chunked RelayVSR 2x` $\rightarrow$ **True 1080P `1920×1088`** (`167.4 MB` WebM with synchronized stereo Opus audio) + 85 atomic GOP Checkpoints:

| Pipeline Stage | True 2-Min 1080P (2,895f) Measured Metrics | Memory Profile |
| :--- | :--- | :--- |
| **DiT (85 GOP Windows)** | Constant **`33.3–36.0 s / GOP`** across all 85 windows | **`11,170 MiB` VRAM** ($O(1)$ resident, 0 swap) |
| **Dual-Slot DPB + A3 Lock** | Immutable Slot-0 ID-LTP + Beat & Post-Action Slot-1 Lock | `270 tokens` (**0 door/tea action loops**) |
| **Chunked Audio VAE** | 120.625s 48kHz stereo decoded cleanly (`ffprobe` verified) | **`284 MiB` VRAM** ($O(1)$) |
| **Streaming Video VAE** | 170 chunks, `608.04 s` GPU decode | **`1,995 MiB` VRAM** ($O(1)$) |
| **Chunked RelayVSR $2\times$** | **9 chunks** (`361f` / 25 keyframes, `~74 s/chunk` $\rightarrow$ `1920×1088`) | **`~6.8 GB` live VRAM** (0 OOM) |
| **End-to-End Total** | **`4,255.34 s` (70.9 min)** for 2.01-min True 1080P film | **0 errors, 0 OOM, 100% sharp faces** |

*12-Frame Chronological Inspection (`t=0s → t=110s`, True 1080P): Row 1 Kyoto lantern eaves opening & single clean shoji door entry (**0 door loops**); Row 2 indoor close-up sipping & misty garden veranda (**0 tea loops, zero face collapse**); Row 3 golden-screen calligraphy desk admiring a bamboo scroll & serene lantern corridor finale with **100% identity, hair ornament, floral kimono, and world closure** back to `t=0s`:*

![Experiment 4: True 2-Minute 1080P 2895-Frame 12-Frame Chronological Grid](./assets/exp4_kyoto_2min_12grid.png)

---

## 5. Limitations & Future Work

1. **Beat-Boundary Occlusion Sensitivity**: If a GOP boundary frame right before a `||` beat shift captures heavy occlusion or a turned back, Slot-1 Scene-LTP offers weaker spatial framing guidance (mitigated by immutable Slot-0 ID-LTP).
2. **Ultra-Short 4-Step Distilled Models**: Only 1 intermediate step exists between bookends, limiting CTU skip gains (while GOP I/B remains effective at 4–6 steps).
3. **Reproducibility and generalization scope (correction)**: Experiments 3 and 4 (Kyoto, landscape, no dialogue) were measured on the `v0.9.1` engine with `--md-window 56 --codec-gop 4`; "0 loops, faces never collapse" holds only for that scenario and should not be extrapolated. Later, using a similar configuration for a 2-minute portrait `544×960` multi-shot comedy with Chinese dialogue, we hit: `16×16` background blocks after ~60 s; scene bleed and missing heads at shot cuts; the same action prompt replayed when one shot was split over 2 windows; face drift across shots without `--dpb-id-image`; lip-sync mismatch; and occasional burned-in hard subtitles. The bleed / replay / drift cases came from our own multi-shot logic (hard cuts still pinned a 13-frame STR overlap; Slot-0 was disabled without an explicit ID image; several windows shared one prompt), and the lip-sync issue came from audio and video using different sampler orders (an engine bug). For the block artifact, one change set altered the sampler order, GOP and moment anchoring together, so its **root cause was not isolated**.
4. **The engine now differs from this paper**: in the current code (a) the A3 post-action lock was replaced by AV1 `GOLDEN_FRAME` rolling refresh (Slot-1 refreshed on beat changes and every 2 windows); (b) `--codec-gop` anchor steps inside DPB windows are capped at 2; (c) `--dpb-idr-beat` (IDR hard cuts between shots), `--reroll-wins` (in-place re-roll), `--live-webm` (zero-FFmpeg live stream), an HEVC-SAO-style high-frequency cap and `σ_hist=0.03` history noise were added. The numbers in Experiments 3 and 4 therefore cannot be reproduced bit-for-bit with the current engine.
5. **Thin evaluation**: the new mechanisms have only been compared on 15-second, single-seed pairs (`scripts/h3_eval.ts`: block-boundary ratio, high-frequency drift, luma drift). There is no multi-seed ablation or significance test, no objective lip-sync metric after the audio fix, and "23 of 24 shots free of hard subtitles" is one generation judged by eye.
6. **Hard subtitles in portrait Chinese dialogue**: the MiniMax H3 base model occasionally burns in subtitles on portrait + Chinese-dialogue shots (the community reports the same). The official `<d>[Chinese] …</d>` format lowers the rate but does not zero it; the fallback is to regenerate the shot from its clean first frame + original audio with `fl2va + --drive-audio` and an English-only prompt.
7. **Minute-Scale Interactive Latency**: Future work targets Vulkan compute shader latent optical flow, multi-GPU pipeline-parallel GOP decoding across our cluster hub, and per-shot chunk caches so editing one shot no longer re-runs the full VAE + RelayVSR pass (~20 min today).
