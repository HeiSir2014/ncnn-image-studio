# ncnn-image-studio

**简体中文** | [English](README.en.md)

**零 Python、零本地编译**的高性能本地 **多模型 AI 图像与音画同步视频创作工作台**，基于 **Bun + TypeScript + Rust (`napi-rs`) + C ABI (`ncnn-vulkan`)** 构建。

支持 **NVIDIA / AMD / Intel / Apple Silicon (MoltenVK)** 跨平台 Vulkan GPU 推理，现已统一集成四大生成模型家族与双模智能抠图：
- **Qwen-Image-2.1**：4-Step / 8-Step 文生图、1–10 张多图参考编辑、Unified ControlNet（白模/深度/线稿/姿态）与原生 RGBA 透明图；
- **Z-Image-Turbo**：9-Step 极速写实文生图，单卡常驻支持至 4MP (`2048×2048`)；
- **MiniMax H3-Image**：6-Step 电影质感文生图与最多 10 张参考图编辑（`<Picture {n}>`）；
- **MiniMax H3-Video**：Q4_1 音画同步视频生成（T2VA / FL2VA 首尾帧 / Ref2VA 主体参考 + 48kHz 立体声），内置 **LibTV 风格「🎬 视频工坊」** 分镜画布与 FFmpeg 时间轴成片拼接；
- **BiRefNet 双模智能抠图**：服务端 `BiRefNet_dynamic` Vulkan GPU + 浏览器本地 `BiRefNet_lite` ncnn WASM。

同时内置 **OpenAI 标准兼容接口**、**DeepSeek 视觉提示词优化**，以及支持 **异构多模型节点共存（如 Qwen-only 节点与全模型节点混跑）**、**跨家族切模避让** 与 **Encode → Denoise 流水线拆解** 的反向 WebSocket GPU 集群调度。

---

## 核心亮点

- **真正零 Python 栈**：唯一运行依赖仅为 [Bun](https://bun.sh/) `>= 1.1`——无需 Python、PyTorch、CUDA 或 Conda。
- **开箱即用（预编译 Release + 预量化模型包）**：
  - GitHub Release 自动提供 Windows (x64) / Linux (x64) / macOS (Apple Silicon arm64) 三端预编译原生库（`qwenimage_c.{dll,so,dylib}` + `qwenimage_native.node`）；
  - 配套官方预量化模型包 [`heisir/qwen-image-2.1-ncnn-q4`](https://huggingface.co/heisir/qwen-image-2.1-ncnn-q4)，一条 `bun run setup` 即可断点续传下载并自动建立共享组件零拷贝软链/Junction（支持国内 `HF_ENDPOINT=https://hf-mirror.com` 镜像加速）。
- **16 GB 消费级 Vulkan 显卡全链路常驻**：
  - **Dynamic Q4 混合精度量化**（`tools/qwenimage-quantize`）：BF16 29.04 GB → **11.56 GB**（`min_cos ≥ 0.995`），Text Encoder、Transformer、ControlNet、VAE 可同时常驻显存，空闲超时（`QI_IDLE_UNLOAD_SEC`）自动释放显存。
  - **深度调优 `64×128×32` `VK_KHR_cooperative_matrix` Tensor Core Shader**（位于 submodule [`HeiSir2014/qwenimage-ncnn-vulkan`](https://github.com/HeiSir2014/qwenimage-ncnn-vulkan/tree/develop)）：
    - `512×512` 文生图（热态 4-Step）：**~2.9 s** 端到端 HTTP
    - `1024×1024` 文生图（热态 4-Step）：**~12.3 s** 端到端 HTTP
    - `1024×1024` 图像编辑（热态 4-Step）：**~28.2 s** 端到端 HTTP（KV Cache 100% 驻留显存）
    - `1920×1080` 16:9 宽屏：常驻模式自动无缝分块 VAE 解码，**0 OOM**
- **完整 OpenAI Images API + 视频生成/拼接 API**：
  - `POST /v1/images/generations`：支持 `qwen-image-2.1-*`、`z-image-turbo`、`minimax-h3-image` 多引擎统一下发，支持 JSON 多图参考编辑（1–10 张）、ControlNet（`control_image` + `control_scale`）、原生 RGBA 透明背景图、SSE 实时进度与取消；
  - `POST /v1/images/edits`：标准 Multipart 多参考图编辑（1–10 张）；
  - `POST /v1/videos/generations`：MiniMax H3-Video 音画同步视频生成（`t2va` / `fl2va` / `ref2va`，支持复用 `/files/*` 图片作为首尾帧或参考图、SSE 实时步进/VAE/混流进度与实时取消）；
  - `POST /v1/videos/concat`：基于 FFmpeg 将多段分镜视频无损或转码拼接为带 `+faststart` 的完整 MP4 成片；
  - `POST /v1/images/cutout`：高精度 `BiRefNet_dynamic` ncnn Vulkan 智能抠图（RTX 4070 Ti SUPER 实测 **~165 ms** 纯推理 / **~211 ms** 端到端，支持白底/透明、显式 `response_format` + `Accept` 内容协商直出二进制或 JSON + 灰度 Mask）；
  - `GET /v1/models`、`GET /openapi.json`、`GET /health`（含各模型在线节点数、`capabilities` 与 `videoAvailable`）、`POST /api/unload`、`POST /api/optimize-prompt`。
- **现代 Studio WebUI**（`server/ui/index.html` + `server/ui/wasm/`）：
  - History API 多页面路由（`/`、`/video`、`/cutout`、`/works`、`/tasks`、`/dashboard`、`/nodes`、`/docs`），支持刷新与前进/后退；
  - **模型能力联动创作页（`/`）**：自动过滤在线图像模型并展示各模型在线节点数，切换 `Qwen-Image-2.1` / `Z-Image-Turbo` / `MiniMax H3-Image` 时按模型 `capabilities` 动态调整参考图、负面词与 ControlNet 提示；
  - **🎬 视频工坊（`/video`）**：参考 LibTV 三区工作台设计——左侧作品素材托盘（一键绑定首帧/尾帧/参考图）、中间分镜画布（T2VA/FL2VA/Ref2VA、SSE 实时进度条与内嵌播放）、底部时间轴轨道（顺序调整 + FFmpeg 一键拼接成片，`/files/*` 原生支持 HTTP Range 拖拽播放）；
  - **Smart Cutout Studio（`/cutout`）**：服务端 `BiRefNet_dynamic` Vulkan GPU + **浏览器本地 `BiRefNet_lite` ncnn WASM**（SIMD128 + pthreads / 移动端单线程回退、Cache Storage 缓存、代理缩图推理 + 全分辨率原图合成）；
  - 原图 / 成图分屏对比滑块、全原图 Lightbox、单图节点/Seed/耗时精准归属与一键同款（Remix）、DeepSeek 视觉提示词优化与一键撤回、运营看板与集群监控。
- **可插拔多引擎 + 异构多模型分布式集群**：
  - 抽象 `EngineDriver` + `EngineRegistry`（`server/src/engines/`），统一纳管 `QwenDriver`、`ZImageDriver`、`H3ImageDriver` 与独立子进程隔离的 `H3VideoRunner`（跑视频前自动释放常驻图像显存、任务结束 100% 回收 VRAM、支持毫秒级 `kill` 取消）；
  - **异构多模型调度（`WorkerHub`）**：支持仅部署 Qwen 的轻节点（如 Apple Silicon / 12 GB 显卡）与部署全模型（Qwen + Z-Image + H3-Image + H3-Video）的 16 GB+ 主节点无缝混跑——按模型隔离 EWMA 速度统计、跨家族切模惩罚、独占模型节点保护偏置、视频渲染期间显存占用避让，以及 `Qwen-Image-2.1` 专属的 **Encode → Denoise 流水线拆解（`QIC1` + 局域网直传）**。

---

## 多引擎量化实测对比（vs nihui 官方原版 ncnn）

本仓库在 **严格零 Python 栈** 下提供纯 Rust 本地模型转换工具（`tools/qwenimage-convert`、`tools/zimage-convert`、`tools/h3image-convert`、`tools/h3video-convert`），可直接复用本地 ComfyUI 的 `safetensors` 权重（含 `nvfp4 + AWQ`、`asym_w4a8_int8 + convrot`、`int8_tensorwise + convrot`、`BF16/FP32`），**无需重复下载上百 GB 的官方 BF16 ncnn 模型包**，并配合自研 `QuantGemm`（`Q8_0` / `Q4_1` / `Q2_1`）与 Vulkan `VK_KHR_cooperative_matrix` Tensor Core 加速，在 **单张 16 GB 消费级显卡（RTX 4070 Ti SUPER）** 上实现全链路常驻、**0 MiB 磁盘分页**。

### 1. 磁盘体积与显存 / 内存占用对比

| 引擎 / 模型 | 官方原版 ncnn 体积（BF16/FP32） | 本项目量化体积（本地 ComfyUI 直转） | 体积缩减 | 16 GB VRAM 运行态（磁盘分页） | 共享组件复用 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Qwen-Image-2.1** | ~29.0 GB | **11.56 GB**（Dynamic-Q4） | **-60%** | 100% 显存常驻（`0 MiB` 分页） | 4-Step / 8-Step 共享 TE/Vision/VAE |
| **Z-Image-Turbo** (`nihui/zimage-ncnn-vulkan`) | ~20.6 GB（FP16/BF16） | **9.19 GB**（Q4_1 / Q8_0） | **-55%** | 100% 显存常驻，支持至 **4MP (2048×2048)** | 纯 Rust `tools/zimage-convert` 直转 |
| **MiniMax H3-Image** (`nihui/h3image-ncnn-vulkan`) | **93.46 GB**（含 `fixed-build` 达 **119.57 GB**） | **31.67 GB**（TE Q4_1 + DiT Q4_1） | **-66% ~ -74%** | 100% 显存常驻（峰值 VRAM 14.79 GB / RAM 0.6 GB，`0 MiB` 分页） | 离线烘焙 6-Step `H3FIXED` 调制表 |
| **MiniMax H3-Video** (`nihui/h3-ncnn-vulkan`，FL2VA + Ref2VA + 音视频 VAE) | **~201 GB**（T2VA 128 GB + FL2VA 2.9 GB + Ref2VA 70 GB；调制器 `26.11 GB`） | **26.97 GB 增量**（FL2VA 12.0 GB + Ref2VA 12.0 GB + **Q4_1 Video VAE 1.47 GB** + 编码器/Audio VAE 1.5 GB；调制器仅 **`92.5 MB`**） | **-87%**（调制器 **282×**，Video VAE **6.29×**） | **T2VA / FL2VA / Ref2VA 均 `0 MiB` 磁盘分页**（Video VAE 显存 **9.77 → 1.99 GB**，峰值 RAM 0.64 ~ 2.9 GB） | `processor / text_encoder / vision` 零拷贝目录联接复用 `models/h3image/`（**+0 GB**） |

### 2. 推理速度实测对比（与官方 README 同规格）

> 注：官方 README 基准测试硬件为 `RX 9060 XT` / `RTX 3060`（BF16 + 权重分页）；本项目实测硬件为 `RTX 4070 Ti SUPER 16 GB`（Windows 11 + Vulkan CoopMat + `QuantGemm Q4_1`，`0 MiB` 磁盘分页）。不同显卡架构存在绝对算力差异，下表同时列出硬件与规格以便客观参考。

| 任务与官方同规格场景 | `stable-diffusion.cpp` (Vulkan) | `nihui` 官方原版 ncnn (BF16) | 本项目 `QuantGemm Q4_1` + CoopMat (RTX 4070 Ti SUPER 16 GB) |
| :--- | :---: | :---: | :---: |
| **H3-Image T2I `1024×1024`**（6-Step PDD） | 9.24 s/it (9060XT) / 11.83 s/it (3060) | 4.57 s/it (9060XT) / 10.03 s/it (3060) | **`1.86 s/it`**（DiT 6 步共 **11.17 s**，100% 显存常驻；4MP `2048×2048` 画质像素级对齐官方 BF16） |
| **H3-Video T2VA `832×480, 124 frames`**（14,865 tokens，2nd step） | 83.81 s/it (9060XT) / 375.59 s/it (3060) | 51.15 s/it (9060XT) / 101.46 s/it (3060) | **`42.29 s/it`**（峰值 RAM **1.71 GB**，`0 MiB` 磁盘分页；开启 CoopMat SDPA 较无 CoopMat 提速 **2.52×**） |
| **H3-Video FL2VA `832×480, 56 frames`**（`rough-mode 0`） | 46.19 s/it (9060XT) | 25.50 s/it (9060XT) | **`13.15 s/it`**（DiT 100% 显存常驻 14.1 GB，峰值 RAM **1.19 GB**，`0 MiB` 磁盘分页） |
| **H3-Video FL2VA `832×480, 56 frames`**（`rough-mode 1 / 2 / 3`） | — | 23.54 / 22.53 / 19.43 s/it (9060XT) | **`13.18 / 11.75 / 11.91 s/it`**（K/V 复用步，全链路 `0 MiB` 磁盘分页） |
| **H3-Video T2VA `832×480, 56 frames`（8-Step Turbo 离线融合 + Q4_1 VAE）** | — | — | **`11.55 s/it`**（DiT 8 步共 **93.8 s** + Q4_1 VAE 解码 **37.8 s**（较 FP32 提速 **2.87×**，PSNR **42.74 dB**）= 端到端 **~3 分钟**直出 HD 视频+立体声！） |
| **H3-Video T2VA `384×256, 56 frames`**（含 48kHz 立体声 Opus 音轨） | — | — | **`3.25 s/it`**（DiT 24 步共 78.6 s，100% 常驻，音频 Peak `-1.67 dB` / Flat `0.000`） |
| **H3-Video Ref2VA `384×256, 39 frames`**（多模态参考图 + 立体声） | — | — | **`3.24 s/it`**（DiT 14 步共 46.5 s，100% 常驻，音频 Peak `-1.79 dB` / Flat `0.000`） |

### 3. 本地 ComfyUI 权重直转命令（零下载）

```bash
# 1. Qwen-Image-2.1（ComfyUI safetensors -> models/qwenimage21-q4-turbo，全套 DiT + 4ch RGBA VAE + Qwen3-VL-8B TE/Vision + Fun-ControlNet-Union，支持 --lora 离线融合）
cargo run --release --manifest-path tools/qwenimage-convert/Cargo.toml -- \
  --dit <comfyui>/models/diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors \
  --vae <comfyui>/models/vae/qwen_image_2.1_vae_bf16.safetensors \
  --text-encoder <comfyui>/models/text_encoders/qwen3vl_8b_int8_convrot.safetensors \
  --controlnet <comfyui>/models/model_patches/Qwen-Image-2.1-Fun-Controlnet-Union/Qwen-Image-2.1-Fun-Controlnet-Union.safetensors \
  --dit-quant q4 --te-quant q4 --controlnet-quant q4 \
  --out models/qwenimage21-q4-turbo

# 2. Z-Image-Turbo（ComfyUI safetensors -> models/z-image-turbo）
cargo run --release --manifest-path tools/zimage-convert/Cargo.toml -- --help

# 3. MiniMax H3-Image（ComfyUI safetensors -> models/h3image）
cargo run --release --manifest-path tools/h3image-convert/Cargo.toml -- --help

# 4. MiniMax H3-Video（ComfyUI safetensors -> models/h3，默认 Q4_1 DiT + Q4_1 Video VAE，支持 --fl2va-lora / --ref2va-lora 离线融合 4/8-Step Turbo）
cargo run --release --manifest-path tools/h3video-convert/Cargo.toml -- \
  --out models/h3 \
  --h3image-dir models/h3image \
  --audio-vae <comfyui>/models/vae/minimax_h3_audio_vae_fp32.safetensors \
  --video-vae <comfyui>/models/vae/minimax_h3_video_vae_int8_convrot.safetensors \
  --fl2va <comfyui>/models/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  --ref2va <comfyui>/models/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --dit-quant q4 --vae-quant q4
```

---

## 系统架构

> 完整分层设计、QIC1 分布式流水线拆解时序与 WASM 抠图原理详见 [技术架构文档 (docs/architecture.md)](docs/architecture.md)。

```mermaid
flowchart LR
    UI["Studio WebUI (SPA)<br/>创作 · 视频工坊 · 抠图 · 作品 · 看板 · 节点"] --> API["Bun HTTP/WS Server<br/>Images/Videos API · Auth · SQLite · SSE · Range"]
    UI -.->|"本地零负载抠图"| WASM["Browser ncnn WASM<br/>BiRefNet_lite SIMD128+pthreads"]
    Client["OpenAI SDK / curl"] --> API
    API -->|"Standalone 本地"| Reg["EngineRegistry + H3VideoRunner<br/>常驻显存 · L1/L2 Disk LRU · 空闲卸载"]
    API -.->|"Gateway 集群 (反向 WSS)"| Hub["WorkerHub 异构多模型调度<br/>模型路由 · 切模避让 · Encode→Denoise · 视频专派"]
    Hub -.-> WFull["全模型 GPU Worker (16GB+)<br/>Qwen · Z-Image · H3-Image · H3-Video"]
    Hub -.-> WQwen["Qwen-only GPU Worker<br/>(Apple Silicon / 12GB 独显)"]
    Reg --> Drivers["Qwen / Z-Image / H3-Image / Cutout<br/>napi-rs -> bin/*_c.{dll,so,dylib}"]
    Reg --> H3V["H3VideoRunner (隔离进程)<br/>bin/h3-ncnn-vulkan"]
```

---

## 极速上手（零编译 · 零 Python）

全平台（Windows / macOS / Linux）命令完全一致，只需安装 [Bun](https://bun.sh/) `>= 1.1`：

```bash
# 1. 克隆仓库（无需 --recursive，不拉取 C++ 源码）
git clone https://github.com/HeiSir2014/ncnn-image-studio.git
cd ncnn-image-studio

# 2. 自动下载当前平台预编译二进制 + 预量化 Dynamic-Q4 模型包（~19.1 GB，支持断点续传）
bun run setup

# （可选）仅下载 4-Step + ControlNet 精简包（~14.4 GB，跳过 8-Step Turbo）：
# bun run setup:4step

# （可选）国内加速：使用 HuggingFace 镜像
# HF_ENDPOINT=https://hf-mirror.com bun run setup

# 3. 启动 Studio（默认监听 http://127.0.0.1:8787）
bun start
```

> **提示**：直接运行 `bun start` 时，启动器也会自动检查 `server/node_modules`、预编译原生库与模型权重，如有缺失会自动引导执行 `bun run setup`。

浏览器打开 **http://127.0.0.1:8787** 即可开始创作。

---

## 预量化模型包说明（`heisir/qwen-image-2.1-ncnn-q4`）

模型托管在 HuggingFace：[`https://huggingface.co/heisir/qwen-image-2.1-ncnn-q4`](https://huggingface.co/heisir/qwen-image-2.1-ncnn-q4)

| 组件路径 | 精度 | 体积 | 说明 |
| :--- | :---: | ---: | :--- |
| `qwenimage21/processor/` | — | 3 MB | BPE 分词器（`vocab.txt`, `merges.txt`） |
| `qwenimage21/vae/` | BF16 | 0.62 GB | 原生 4 通道 RGBA VAE（支持透明背景 PNG/WebP） |
| `qwenimage21/vision/` | BF16 | 1.08 GB | 多参考图视觉编码器（最多支持 10 张参考图） |
| `qwenimage21/text_encoder/` | Dynamic-Q4 | 5.20 GB | 量化 Qwen 文本编码器 |
| `qwenimage21/controlnet/` | Dynamic-Q4 | 2.56 GB | Unified ControlNet（白模/灰度、Depth、Canny、Lineart、HED、MLSD、Pose、Scribble） |
| `qwenimage21-q4-base-4step/transformer/` | Dynamic-Q4 | 4.67 GB | Base 4-Step 极速模型（搭配下方 4-Step LoRA，默认推荐） |
| `qwenimage21-q4-turbo/transformer/` | Dynamic-Q4 | 4.67 GB | 8-Step Turbo 模型（推荐用于高质量原生 RGBA 透明图生成） |
| `loras/Qwen-Image-2.1-Fun-Acc-4Step.safetensors` | BF16 | 0.32 GB | 官方 4 步加速 LoRA |

- **全量包（`bun run setup`）**：约 **19.1 GB**（同时包含 4-Step Base、8-Step Turbo 与 ControlNet）。
- **精简包（`bun run setup:4step`）**：约 **14.4 GB**（跳过 8-Step Turbo，完整保留 4-Step 文生图、多图编辑与 ControlNet）。
- **零拷贝共享链接**：`bun run setup` 下载完成后会自动为各模型预设创建指向 `models/qwenimage21/{processor,vae,vision,text_encoder,controlnet}` 的软链接（Windows 下使用无需管理员权限的 Junction）。

### `bun run setup` 常用参数

```bash
bun run setup -- --help                        # 查看全部选项
bun run setup -- --preset 4step                # 仅下载 14.4 GB 精简包
bun run setup -- --role gateway                # 网关模式（跳过二进制与模型下载）
bun run setup -- --release v0.2.0              # 指定 GitHub Release 版本号
bun run setup -- --skip-models                 # 仅更新预编译原生二进制
bun run setup -- --skip-binaries               # 仅下载/校验模型权重
bun run setup -- --hf-endpoint https://hf-mirror.com
```

---

## 三种部署模式（单机 / 网关 / GPU 集群）

### 1. Standalone 单机模式（默认）
单台装有 Vulkan GPU 的机器同时提供 WebUI、OpenAI API 与本地推理：
```bash
bun run setup
bun start
```

### 2. Gateway 公网网关模式（轻量 CPU 服务器，无需 GPU）
将公网入口部署在普通 CPU VPS 上，开启 API Key 鉴权与 WebUI，由后端内网/家用 GPU 节点通过出站 WebSocket 接入算力：
```bash
bun run setup:gateway
```
编辑根目录 `.env`：
```env
QI_ROLE=gateway
HOST=0.0.0.0
PORT=8787
QI_AUTH_REQUIRED=1
QI_API_KEYS=sk-your-api-key-1,sk-your-api-key-2
QI_WORKER_TOKENS=wk-your-worker-token
QI_PUBLIC_BASE_URL=https://your-studio.example.com
```
启动网关：
```bash
bun run gateway
```

### 3. GPU Worker 算力节点模式（支持多台异构 GPU）
在任意装有 GPU 的主机（无需公网 IP / 端口映射）上运行：
```bash
bun run setup -- --role worker
```
创建 `server/.env.worker`：
```env
QI_ROLE=worker
QI_GATEWAY_URL=wss://your-studio.example.com/ws/worker
QI_WORKER_ID=gpu-node-01
QI_WORKER_TOKEN=wk-your-worker-token
QI_IDLE_UNLOAD_SEC=300
```
启动 Worker（自动重连 + 断线宽限续传）：
```bash
bun run worker
```

> **异构流水线拆解（可选）**：若同一局域网内同时拥有大内存编码节点（如 Apple Silicon）与 12 GB 独显，可分别设置 `QI_WORKER_ROLES=encode` 与 `QI_WORKER_ROLES=denoise,full`。节点会自动探测内网 `/24` 分组并开启 `QI_WORKER_LAN_PORT`（默认 `18790`）进行 `QIC1` 条件包局域网直传，实现编码与去噪流水线重叠加速。

---

## 环境变量说明（`.env.example`）

| 变量名 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `QI_ROLE` | `standalone` | 运行角色：`standalone` / `gateway` / `worker` |
| `HOST` / `PORT` | `127.0.0.1` / `8787` | HTTP 服务监听地址与端口 |
| `QI_BACKEND` | `c_api` | 推理后端：`c_api`（常驻动态库，推荐）或 `cli` |
| `QI_IDLE_UNLOAD_SEC` | `300` | 空闲自动释放显存秒数（`0` 表示永不卸载） |
| `QI_GPU_ID` | 自动选择 | 指定 Vulkan GPU 设备索引（`-1` 为 CPU） |
| `QI_DLL_PATH` | 自动查找 | 手动指定 `qwenimage_c.{dll,so,dylib}` 路径（`bin/` 统一存放 `qwenimage_c` / `zimage_c` / `h3image_c` / `h3-ncnn-vulkan`） |
| `QI_MODEL_DIR` | 自动探测 | 手动指定自定义 Qwen 模型目录 |
| `H3VIDEO_BIN_PATH` | 自动查找 | 手动指定 `h3-ncnn-vulkan` 可执行文件路径（默认优先 `bin/`） |
| `H3VIDEO_MODEL_DIR` | 自动探测 | 手动指定 MiniMax H3-Video 模型目录（默认依次探测 `models/h3-turbo8` → `models/h3`） |
| `QI_CUTOUT_MODEL_DIR` | `models/birefnet-dynamic` | BiRefNet_dynamic 智能抠图模型目录（缺件时自动禁用抠图，不影响生图） |
| `HF_ENDPOINT` | `https://huggingface.co` | 模型下载镜像源（如 `https://hf-mirror.com`） |
| `HF_TOKEN` | 空 | HuggingFace Access Token（可选） |
| `DEEPSEEK_API_KEY` | 空 | 填入后开启 Studio AI 提示词优化（支持视觉理解） |
| `DEEPSEEK_API_BASEURL` | `https://api.deepseek.com` | DeepSeek API Base URL |
| `DEEPSEEK_MODEL` | `deepseek-flash` | 提示词优化模型名称 |
| `QI_AUTH_REQUIRED` | `0`（gateway 默认 `1`） | 是否强制 API Key / Session Cookie 鉴权 |
| `QI_API_KEYS` | 空 | 逗号分隔的客户端 API Key 列表 |
| `QI_WORKER_TOKENS` | 空 | 逗号分隔的 Worker 接入 Token 列表 |
| `QI_PUBLIC_BASE_URL` | `http://$HOST:$PORT` | 对外返回的 `response_format=url` 图片地址前缀 |
| `QI_GATEWAY_URL` | `ws://127.0.0.1:8787/ws/worker` | Worker 连接 Gateway 的 WebSocket 地址 |
| `QI_WORKER_ID` | 主机名 | Worker 在集群监控中显示的节点 ID |
| `QI_WORKER_TOKEN` | 空 | Worker 鉴权 Token（需匹配 Gateway 的 `QI_WORKER_TOKENS`） |
| `QI_WORKER_ROLES` | `full` | 流水线阶段角色（逗号分隔）：`full` / `encode` / `denoise` |
| `QI_WORKER_LAN_GROUP` | 自动推导 | 局域网直传分组标识（默认根据私有 IPv4 `/24` 网段自动推断） |
| `QI_WORKER_LAN_PORT` | `18790` | Encoder 节点内网直传 `QIC1` 条件包的 HTTP 端口（`0` 表示禁用直传并走 WS 回退） |
| `QI_WORKER_LAN_URL` | 自动推导 | 手动覆盖 Encoder 对外宣告的局域网 HTTP 地址（如 `http://<lan-ip>:18790`） |
| `QI_DISK_CACHE_MB` | `2048` | L1/L2 磁盘 LRU 缓存容量上限（MB，`0` 表示关闭） |
| `QI_DISK_CACHE_DIR` | 自动推导 | 自定义磁盘缓存目录（默认位于模型目录同级 `.cache/qwenimage_disk_cache`） |

---

## API 速查与调用示例

服务内置完整 OpenAPI 3.1 规范（`GET /openapi.json`）及 WebUI 在线调试文档。

| 端点 | 方法 | 用途 |
| :--- | :---: | :--- |
| `/v1/images/generations` | `POST` | 多模型文生图（`qwen-image-2.1-*` / `z-image-turbo` / `minimax-h3-image`） / 多参考图编辑 / ControlNet / SSE 流式进度 |
| `/v1/images/edits` | `POST` | Multipart 上传 1–10 张参考图进行编辑 |
| `/v1/videos/generations` | `POST` | MiniMax H3-Video 音画同步视频生成（`t2va` / `fl2va` / `ref2va`，支持 SSE 实时进度与取消） |
| `/v1/videos/concat` | `POST` | 基于 FFmpeg 拼接时间轴上的多段视频为完整 MP4 成片 |
| `/v1/images/cutout` | `POST` | BiRefNet_dynamic 高精度智能抠图（支持 `response_format=binary\|b64_json` 与 `Accept` 协商） |
| `/v1/models` | `GET` | 查询当前已就绪的模型预设列表 |
| `/api/optimize-prompt` | `POST` | DeepSeek 视觉提示词润色 |
| `/api/unload` | `POST` | 手动立即释放 GPU 显存 |
| `/health` | `GET` | 健康检查、模型在线节点数、能力矩阵、`videoAvailable` 与集群状态 |
| `/openapi.json` | `GET` | 导出 OpenAPI 3.1 JSON 规范 |

### cURL 快速调用示例

```bash
curl -X POST http://127.0.0.1:8787/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen-image-2.1-4step",
    "prompt": "A cozy sunlit ceramic studio with handmade pottery on a wooden table, 35mm film photography",
    "size": "1024x1024",
    "response_format": "url"
  }'

# 智能抠图（默认二进制直出白底 JPEG）
curl -X POST http://127.0.0.1:8787/v1/images/cutout \
  -F "image=@input.jpg" -F "bg=white" -o cutout_white.jpg

# 智能抠图（透明 PNG + 灰度 Mask，通过 response_format=b64_json 或 Accept: application/json 返回 JSON）
curl -X POST http://127.0.0.1:8787/v1/images/cutout \
  -H "Accept: application/json" \
  -F "image=@input.jpg" -F "bg=transparent" -F "response_format=b64_json" -F "return_mask=1"

# MiniMax H3-Video 音画同步视频生成（T2VA / FL2VA / Ref2VA）
curl -X POST http://127.0.0.1:8787/v1/videos/generations \
  -H "Content-Type: application/json" \
  -d '{
    "mode": "t2va",
    "prompt": "雨夜霓虹街头，撑透明雨伞的女孩缓缓抬头看向镜头，轻声说好久不见，背景细密雨声",
    "width": 384,
    "height": 256,
    "frames": 56,
    "steps": 16
  }'
```

---

## 从源码编译（开发者可选）

如需修改 C++ 引擎（`qwenimage-ncnn-vulkan`）或 Rust N-API 绑定（`server/native`），需要先拉取 submodule：

- 编译前提：[Bun](https://bun.sh/) `>= 1.1`、[Rust](https://rustup.rs/) `>= 1.80`、CMake `>= 3.18`、C++17 编译器（macOS 需 Vulkan SDK / MoltenVK）。

```bash
# 1. 拉取 C++ 引擎 submodule 及嵌套依赖（ncnn、libpng、libjpeg-turbo、libwebp 等）
git submodule update --init --recursive

# 2. 编译 C++ C ABI 动态库（qwenimage_c.dll / libqwenimage_c.so / libqwenimage_c.dylib）
cmake -S qwenimage-ncnn-vulkan/src -B qwenimage-ncnn-vulkan/build -DCMAKE_BUILD_TYPE=Release
cmake --build qwenimage-ncnn-vulkan/build --config Release -j

# 3. 编译 Rust napi-rs 插件并生成 server/native/qwenimage_native.node
bun run build:native

# 4. 启动服务
bun start
```

> **自动发版 CI**：仓库已配置 [.github/workflows/release.yml](.github/workflows/release.yml)，推送 `v*` tag（如 `git tag v0.1.0 && git push origin v0.1.0`）会自动编译 Windows / Linux / macOS arm64 三端原生库并发布到 GitHub Release。

---

## 仓库目录结构

```text
ncnn-image-studio/
├── package.json                    # 根目录统一命令入口（bun run setup / start / worker / gateway）
├── .env.example                    # 环境变量配置模板
├── .github/workflows/release.yml   # Windows / Linux / macOS arm64 三端自动编译发布 CI
├── qwenimage-ncnn-vulkan/          # Git Submodule：伴生 C++ Vulkan 引擎（develop 分支）
├── server/
│   ├── src/
│   │   ├── start.ts                # 跨平台 Bun 启动器（自动加载 env & 缺件引导安装）
│   │   ├── setup.ts                # 零 Python 安装器（GitHub Release 二进制 + HF 模型断点续传 + 软链）
│   │   ├── index.ts                # Bun.serve HTTP / WebSocket 入口
│   │   ├── config.ts               # 模型预设、原生库自动定位与运行配置
│   │   ├── auth.ts                 # API Key / Session Cookie / Worker Token 鉴权
│   │   ├── openapi.ts              # OpenAI 兼容 OpenAPI 3.1 规范生成
│   │   ├── optimizer.ts            # DeepSeek 视觉提示词优化器
│   │   ├── history.ts              # SQLite 历史记录、参考图持久化与收藏
│   │   ├── engines/                # 可插拔多引擎：QwenDriver / ZImageDriver / H3ImageDriver / H3VideoRunner / EngineRegistry
│   │   ├── cluster/                # Gateway WorkerHub + WorkerAgent（异构多模型调度、视频协议、Encode→Denoise）
│   │   ├── routes/openai.ts        # /v1/images/generations & /v1/images/edits（含 SSE 流式）
│   │   ├── routes/video.ts         # /v1/videos/generations & /v1/videos/concat（H3-Video SSE + FFmpeg 拼接）
│   │   └── routes/cutout.ts        # /v1/images/cutout（BiRefNet 智能抠图，binary / b64_json 协商）
│   ├── native/                     # Rust napi-rs 原生插件（封装 C ABI 动态库）
│   └── ui/                         # 零构建 Studio WebUI（index.html + wasm/ 浏览器本地 BiRefNet_lite 抠图）
├── tools/
│   ├── qwenimage-convert/          # Rust 零 Python ComfyUI -> ncnn 转换器（Qwen-Image-2.1 全套 DiT / VAE / TE / Vision / ControlNet）
│   ├── qwenimage-quantize/         # Rust 流式离线量化工具（Q8_0 / Dynamic Q4 + 离线 LoRA 融合）
│   ├── zimage-convert/             # Rust 零 Python ComfyUI -> ncnn 转换器（Z-Image-Turbo）
│   ├── h3image-convert/            # Rust 零 Python ComfyUI -> ncnn 转换器（MiniMax H3-Image）
│   └── h3video-convert/            # Rust 零 Python ComfyUI -> ncnn 转换器（MiniMax H3-Video）
└── docs/                           # 量化方案、基准测试与工程技术文档
```

---

## 技术文档与评测报告

- [**最新系统技术架构总览（v0.3.0）**](docs/architecture.md)
- [BF16 / Q8 / Dynamic Q4 / 4-Step LoRA / Shader 调优基准报告](docs/bf16-profiling-report.md)
- [10 项 SOTA 文生图与多图编辑综合评测报告](docs/sota-evaluation-report.md)
- [量化加速与零 Python API 架构设计计划](docs/quantization-and-api-plan.md)
- [sd.cpp (`ggml-vulkan`) vs ncnn-vulkan 深度对比调研](docs/sdcpp-vs-ncnn-research.md)
- [BiRefNet_dynamic ncnn Vulkan 智能抠图调研与集群交接文档](docs/birefnet-ncnn-gpu-handoff.md)
- [HuggingFace 量化模型包说明（Model Card）](docs/huggingface-model-card.md)

---

## 致谢与许可

- 基础模型：[Qwen/Qwen-Image-2.1](https://github.com/QwenLM/Qwen-Image-2.1)（Apache-2.0）、Z-Image-Turbo、MiniMax H3-Image / H3-Video、BiRefNet
- 推理引擎上游：[nihui/qwenimage-ncnn-vulkan](https://github.com/nihui/qwenimage-ncnn-vulkan)、[nihui/zimage-ncnn-vulkan](https://github.com/nihui/zimage-ncnn-vulkan)、[nihui/h3image-ncnn-vulkan](https://github.com/nihui/h3image-ncnn-vulkan)、[nihui/h3-ncnn-vulkan](https://github.com/nihui/h3-ncnn-vulkan) & [Tencent/ncnn](https://github.com/Tencent/ncnn)
- 4-Step 加速 LoRA：[alibaba-pai/Qwen-Image-2.1-Fun-Acc-LoRAs](https://huggingface.co/alibaba-pai/Qwen-Image-2.1-Fun-Acc-LoRAs)
