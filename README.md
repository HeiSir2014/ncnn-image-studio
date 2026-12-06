# ncnn-image-studio

**简体中文** | [English](README.en.md)

面向消费级 Vulkan GPU（**NVIDIA / AMD / Intel / Apple Silicon**）的**一站式多模态 AI 图像与音画同步视频工作台及异构分布式推理集群**。

基于 **C++17 (`ncnn-vulkan` + 自研量化/CoopMat 算子) + Rust (`napi-rs` + 原生模型转换器) + Bun (TypeScript)** 打造，在一套统一的 Studio WebUI 与 OpenAI 兼容接口下，原生支持四大生成模型家族与双模智能抠图，让单张 **16 GB 消费级显卡**即可流畅驾驭原本需要百 GB 级存储与大显存的多模态图像/视频大模型。

---

## 一、核心能力全景

| 引擎 / 能力模块 | 核心定位与特色 | 关键规格 |
| :--- | :--- | :--- |
| **Qwen-Image-2.1** | 全能主力图像引擎：文生图、多图参考编辑、控图、透明图 | 4-Step / 8-Step、1–10 张参考图、Unified ControlNet（白模/深度/线稿/姿态）、原生 4 通道 RGBA 透明输出 |
| **Z-Image-Turbo** | 极速写实文生图引擎 | 9-Step 极速直出，16 GB 单卡常驻支持至 **4MP (`2048×2048`)** |
| **MiniMax H3-Image** | 电影质感生图与复杂多图主体编辑 | 6-Step PDD、支持最多 10 张参考图（`<Picture {n}>`）、4MP 像素级对齐 BF16 |
| **MiniMax H3-Video** | 音画同步视频生成（48kHz 立体声）+ 分镜成片工作台 | T2VA / FL2VA 首尾帧 / Ref2VA 主体参考、LibTV 风格「🎬 视频工坊」与 FFmpeg 时间轴拼接 |
| **BiRefNet 智能抠图** | 双模高精度主体抠图 | 服务端 `BiRefNet_dynamic` Vulkan GPU（~165 ms）+ 浏览器本地 `BiRefNet_lite` WASM |
| **Studio 工作台 & API** | 创作、调试、生产一体化交付 | 模型能力联动 UI、分屏对比、DeepSeek 视觉提示词优化、OpenAI API + SSE 流式 + 运营看板与集群监控 |

---

## 二、核心技术壁垒

### 1. 16 GB 消费级显卡全链路显存常驻（`0 MiB` 磁盘分页）
- **自研 `QuantGemm` 混合精度量化（`Q4_1` / `Q8_0` / `Q2_1`）与离线 LoRA 融合**：按层敏感度精细量化，在保持与官方 BF16 像素级一致（Q4_1 Video VAE PSNR **42.74 dB**、Qwen Dynamic-Q4 `min_cos ≥ 0.995`）的前提下，将磁盘体积压缩 **55% ~ 87%**。
- **深度调优 Vulkan `VK_KHR_cooperative_matrix` Tensor Core Shader**：针对 `64×128×32` Tile 与 SDPA 算子深度优化，配合自适应分块解码（Tiled VAE），消除高分辨率与长视频推理时的显存溢出与磁盘分页抖动。

### 2. 本地 ComfyUI 权重直转与跨模型零拷贝复用
- 提供全套 4 个原生 Rust 模型转换器（`tools/{qwenimage,zimage,h3image,h3video}-convert`）与量化工具（`tools/qwenimage-quantize`），可直接读取本地 ComfyUI `safetensors`（兼容 `nvfp4 + AWQ`、`asym_w4a8_int8 + convrot`、`int8_tensorwise`、`BF16/FP32`），无需重复下载上百 GB 的官方 BF16 模型包。
- 同家族共享组件通过软链/Junction 零拷贝复用（例如 H3-Video 直接复用 `models/h3image/` 的 Text Encoder 与 Vision，增量 **+0 GB**）。

### 3. 面向生产的多引擎异构 GPU 集群调度
- **异构硬件 + 异构模型混跑**：通过出站反向 WebSocket（内网 GPU 无需公网 IP）统一接入 Gateway。仅部署 Qwen 的轻节点（如 Apple Silicon / 12 GB 显卡）与部署全模型（Qwen + Z-Image + H3-Image + H3-Video）的 16 GB+ 主节点可无缝协同。
- **精细化调度策略（`WorkerHub`）**：
  - 按模型独立追踪 EWMA 速度，避免快模型速度污染慢模型估算；
  - 跨家族切模避让（保护 16 GB+ 主节点留在 H3 / Z-Image 热态，普通 Qwen 流量自动落到 Qwen-only 节点）；
  - 视频任务以独立子进程隔离执行（启动前自动释放常驻图像 VRAM，退出/取消 100% 回收显存），渲染期间自动为该节点施加图像避让权重防止 OOM；
  - 针对 `Qwen-Image-2.1` 支持 **Encode → Denoise 流水线拆解（`QIC1` + 同局域网直传）** 与 **L1/L2 磁盘 LRU 缓存**，让 12 GB 显卡也能高效协同。

### 4. 从底层算子到创作交付的端到端闭环
- 不仅提供底层推理加速，更将多模型能力直接映射到创作流：创作页按模型能力动态适配 UI（节点数、参考图上限、负面词与 ControlNet 支持度）；作品库图片一键绑定为视频工坊首尾帧/参考图；生成分镜支持 SSE 实时进度、HTTP Range 拖拽播放与 FFmpeg 一键拼接成片。

---

## 三、量化压缩与推理性能实测（vs `stable-diffusion.cpp` & `nihui` 官方 ncnn）

### 1. 磁盘体积与显存占用对比

| 引擎 / 模型 | 官方原版 ncnn 体积（BF16/FP32） | 本项目量化体积（本地直转） | 体积缩减 | 16 GB VRAM 运行态（磁盘分页） | 共享组件复用 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Qwen-Image-2.1** | ~29.0 GB | **11.56 GB**（Dynamic-Q4） | **-60%** | 100% 显存常驻（`0 MiB` 分页） | 4-Step / 8-Step 共享 TE / Vision / VAE |
| **Z-Image-Turbo** | ~20.6 GB（FP16/BF16） | **9.19 GB**（Q4_1 / Q8_0） | **-55%** | 100% 显存常驻，支持至 **4MP (2048×2048)** | `tools/zimage-convert` 直转 |
| **MiniMax H3-Image** | **93.46 GB**（含 `fixed-build` 达 **119.57 GB**） | **31.67 GB**（TE Q4_1 + DiT Q4_1） | **-66% ~ -74%** | 100% 显存常驻（峰值 VRAM 14.79 GB / RAM 0.6 GB，`0 MiB` 分页） | 离线烘焙 6-Step `H3FIXED` 调制表 |
| **MiniMax H3-Video**（FL2VA + Ref2VA + 音视频 VAE） | **~206 GB**（完整目录；T2VA 128 GB + FL2VA 2.9 GB + Ref2VA 70 GB；调制器 `26.11 GB`） | **27.54 GB 增量**（`h3-turbo8` 仅 **24.29 GB**；含 **Q4_1 Video VAE 1.47 GB**，调制器 **`92.5 MB`**） | **-87%**（调制器 **282×**，Video VAE **6.29×**） | **T2VA / FL2VA / Ref2VA 均 `0 MiB` 磁盘分页**（Video VAE 显存 **9.77 → 1.99 GB**，峰值 RAM 0.64 ~ 2.9 GB） | `processor / text_encoder / vision` 零拷贝复用 `models/h3image/`（**+0 GB**） |

### 2. 推理速度实测对比

> 注：官方 README 基准测试硬件为 `RX 9060 XT` / `RTX 3060`（BF16 + 权重分页，H3-Video 官方测试设 `14 GiB RAM budget`）；本项目实测硬件为 `RTX 4070 Ti SUPER 16 GB`（Windows 11 + Vulkan CoopMat + `QuantGemm Q4_1`，`0 MiB` 磁盘分页）。不同显卡架构存在绝对算力差异，下表严格按官方 README 原文数据逐项对齐以便客观参考。

| 任务场景 | `stable-diffusion.cpp` (Vulkan) | `nihui` 官方原版 ncnn (BF16) | 本项目 `QuantGemm Q4_1` + CoopMat (RTX 4070 Ti SUPER 16 GB) |
| :--- | :---: | :---: | :---: |
| **Qwen-Image-2.1 T2I `1024×1024`**（DiT step / 4-Step 端到端） | 5.31 s/it (9060XT) | 4.17 s/it (9060XT) | **`~2.7 s/it`**（4-Step 端到端 **~12.3 s**，`512×512` **~2.9 s**，100% 常驻） |
| **Qwen-Image-2.1 Edit `1024×1024`**（热态 4-Step） | — | — | **~28.2 s**（端到端 HTTP，Edit KV Cache 100% 常驻） |
| **H3-Image T2I `1024×1024`**（6-Step PDD） | 9.24 s/it (9060XT) / 11.83 s/it (3060) | 4.57 s/it (9060XT) / 10.03 s/it (3060) | **`1.86 s/it`**（DiT 6 步共 **11.17 s**，100% 显存常驻） |
| **H3-Video T2VA `832×480, 124 frames`**（2nd step, 14GiB RAM） | 83.81 s/it (9060XT) / 375.59 s/it (3060) | 51.15 s/it (9060XT) / 101.46 s/it (3060) | **`42.29 s/it`**（峰值 RAM **1.71 GB**，`0 MiB` 分页；CoopMat SDPA 提速 **2.52×**） |
| **H3-Video FL2VA `832×480, 56 frames`**（`rough-mode 0`, 14GiB RAM） | 46.19 s/it (9060XT) | 25.50 s/it (9060XT) | **`13.15 s/it`**（DiT 100% 常驻 14.1 GB，峰值 RAM **1.19 GB**） |
| **H3-Video FL2VA `832×480, 56 frames`**（`rough-mode 1 / 2 / 3`） | — | 23.54 / 22.53 / 19.43 s/it (9060XT) | **`13.18 / 11.75 / 11.91 s/it`**（K/V 复用步，`0 MiB` 分页） |
| **H3-Video T2VA `832×480, 56 frames`**（8-Step Turbo 融合 + Q4_1 VAE） | — | — | **`11.55 s/it`**（DiT 8 步 **93.8 s** + Q4_1 VAE **37.8 s**，端到端 **~3 分钟**直出 HD 音画视频） |
| **H3-Video T2VA `384×256, 56 frames`**（48kHz 立体声 Opus） | — | — | **`3.25 s/it`**（24 步共 78.6 s，音频 Peak `-1.67 dB` / Flat `0.000`） |
| **BiRefNet_dynamic 智能抠图** | — | — | **~165 ms** 纯推理 / **~211 ms** 端到端 HTTP |

---

## 四、系统架构

> 完整分层设计、异构多模型调度策略、`QIC1` 流水线拆解与浏览器 WASM 原理详见 [技术架构文档 (docs/architecture.md)](docs/architecture.md)。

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

## 五、快速上手与模型准备

全平台（Windows / macOS / Linux）只需安装 [Bun](https://bun.sh/) `>= 1.1`：

```bash
# 1. 克隆仓库
git clone https://github.com/HeiSir2014/ncnn-image-studio.git
cd ncnn-image-studio

# 2. 一键拉取当前平台预编译原生库 + Qwen-Image-2.1 预量化基础包（~19.1 GB，支持断点续传）
bun run setup
# 可选：仅下载 4-Step + ControlNet 精简包（~14.4 GB）：bun run setup:4step
# 可选：国内镜像加速：HF_ENDPOINT=https://hf-mirror.com bun run setup

# 3. 启动 Studio（默认 http://127.0.0.1:8787）
bun start
```

### 扩展更多模型（本地 ComfyUI 权重直转）

服务启动时会自动扫描 `bin/` 与 `models/` 目录，按需启用已就绪的模型引擎（无需修改代码）：

```bash
# 1. Qwen-Image-2.1（支持 --lora 离线融合）
cargo run --release --manifest-path tools/qwenimage-convert/Cargo.toml -- \
  --dit <comfyui>/models/diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors \
  --vae <comfyui>/models/vae/qwen_image_2.1_vae_bf16.safetensors \
  --text-encoder <comfyui>/models/text_encoders/qwen3vl_8b_int8_convrot.safetensors \
  --controlnet <comfyui>/models/model_patches/Qwen-Image-2.1-Fun-Controlnet-Union/Qwen-Image-2.1-Fun-Controlnet-Union.safetensors \
  --dit-quant q4 --te-quant q4 --controlnet-quant q4 \
  --out models/qwenimage21-q4-turbo

# 2. Z-Image-Turbo -> models/z-image-turbo
cargo run --release --manifest-path tools/zimage-convert/Cargo.toml -- --help

# 3. MiniMax H3-Image -> models/h3image
cargo run --release --manifest-path tools/h3image-convert/Cargo.toml -- --help

# 4. MiniMax H3-Video -> models/h3（默认 Q4_1 DiT + Q4_1 Video VAE，支持 --fl2va-lora / --ref2va-lora 融合 8-Step Turbo）
cargo run --release --manifest-path tools/h3video-convert/Cargo.toml -- \
  --out models/h3 \
  --h3image-dir models/h3image \
  --audio-vae <comfyui>/models/vae/minimax_h3_audio_vae_fp32.safetensors \
  --video-vae <comfyui>/models/vae/minimax_h3_video_vae_int8_convrot.safetensors \
  --fl2va <comfyui>/models/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  --ref2va <comfyui>/models/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --dit-quant q4 --vae-quant q4
```

> 预编译原生二进制统一放置在 `bin/` 目录：`qwenimage_c.{dll,so,dylib}`、`zimage_c.{dll,so,dylib}`、`h3image_c.{dll,so,dylib}`、`h3-ncnn-vulkan[.exe]`。

<details>
<summary>查看官方预量化基础包（<code>heisir/qwen-image-2.1-ncnn-q4</code>）组件清单与 <code>bun run setup</code> 参数</summary>

模型托管在 HuggingFace：[`https://huggingface.co/heisir/qwen-image-2.1-ncnn-q4`](https://huggingface.co/heisir/qwen-image-2.1-ncnn-q4)

| 组件路径 | 精度 | 体积 | 说明 |
| :--- | :---: | ---: | :--- |
| `qwenimage21/processor/` | — | 3 MB | BPE 分词器（`vocab.txt`, `merges.txt`） |
| `qwenimage21/vae/` | BF16 | 0.62 GB | 原生 4 通道 RGBA VAE（支持透明背景 PNG/WebP） |
| `qwenimage21/vision/` | BF16 | 1.08 GB | 多参考图视觉编码器（最多支持 10 张参考图） |
| `qwenimage21/text_encoder/` | Dynamic-Q4 | 5.20 GB | 量化 Qwen 文本编码器 |
| `qwenimage21/controlnet/` | Dynamic-Q4 | 2.56 GB | Unified ControlNet（白模/灰度、Depth、Canny、Lineart、Pose 等） |
| `qwenimage21-q4-base-4step/transformer/` | Dynamic-Q4 | 4.67 GB | Base 4-Step 极速模型（搭配 4-Step LoRA，默认推荐） |
| `qwenimage21-q4-turbo/transformer/` | Dynamic-Q4 | 4.67 GB | 8-Step Turbo 模型（高质量原生 RGBA 透明图） |
| `loras/Qwen-Image-2.1-Fun-Acc-4Step.safetensors` | BF16 | 0.32 GB | 官方 4 步加速 LoRA |

```bash
bun run setup -- --help                        # 查看全部选项
bun run setup -- --preset 4step                # 仅下载 14.4 GB 精简包
bun run setup -- --role gateway                # 网关模式（跳过二进制与模型下载）
bun run setup -- --skip-models                 # 仅更新预编译原生二进制
bun run setup -- --skip-binaries               # 仅下载/校验模型权重
bun run setup -- --hf-endpoint https://hf-mirror.com
```
</details>

---

## 六、三种部署模式（单机 / 网关 / 异构 GPU 集群）

### 1. Standalone 单机模式（默认）
单台装有 Vulkan GPU 的机器同时提供 WebUI、OpenAI API 与本地多引擎推理：
```bash
bun start
```

### 2. Gateway 公网网关模式（轻量 CPU 服务器，无需 GPU）
在公网 CPU 服务器上提供统一入口、鉴权、Studio UI 与 FFmpeg 成片拼接，后端由任意数量的内网 GPU 节点通过出站 WebSocket 接入算力：
```bash
bun run setup:gateway
```
配置根目录 `.env` 后执行 `bun run gateway`：
```env
QI_ROLE=gateway
HOST=0.0.0.0
PORT=8787
QI_AUTH_REQUIRED=1
QI_API_KEYS=sk-your-api-key-1,sk-your-api-key-2
QI_WORKER_TOKENS=wk-your-worker-token
QI_PUBLIC_BASE_URL=https://your-studio.example.com
```

### 3. GPU Worker 算力节点模式（支持异构硬件 & 异构模型混跑）
在任意 GPU 主机（无需公网 IP）创建 `server/.env.worker` 后执行 `bun run worker`：
```env
QI_ROLE=worker
QI_GATEWAY_URL=wss://your-studio.example.com/ws/worker
QI_WORKER_ID=gpu-node-01
QI_WORKER_TOKEN=wk-your-worker-token
QI_IDLE_UNLOAD_SEC=300
```
- **异构模型自动协同**：各节点启动时自动探测本机就绪的模型并上报 Gateway；请求按模型自动路由，仅某台机器拥有的模型（如 H3-Image / H3-Video / Z-Image）不会误派到 Qwen-only 节点。
- **Encode → Denoise 流水线拆解（可选）**：对 `Qwen-Image-2.1` 可将大内存节点设为 `QI_WORKER_ROLES=encode`、12 GB 独显设为 `QI_WORKER_ROLES=denoise,full`，同局域网自动直传 `QIC1` 条件包。

---

## 七、API 速查与环境变量

服务内置完整 OpenAPI 3.1 规范（`GET /openapi.json`）及 WebUI 在线调试文档。

| 端点 | 方法 | 用途 |
| :--- | :---: | :--- |
| `/v1/images/generations` | `POST` | 多模型文生图（`qwen-image-2.1-*` / `z-image-turbo` / `minimax-h3-image`） / 多参考图编辑 / ControlNet / SSE 流式进度 |
| `/v1/images/edits` | `POST` | Multipart 上传 1–10 张参考图进行编辑 |
| `/v1/videos/generations` | `POST` | MiniMax H3-Video 音画同步视频生成（`t2va` / `fl2va` / `ref2va`，支持 SSE 实时进度与取消） |
| `/v1/videos/concat` | `POST` | 基于 FFmpeg 将时间轴上的多段视频拼接为带 `+faststart` 的完整 MP4 成片 |
| `/v1/images/cutout` | `POST` | BiRefNet_dynamic 高精度智能抠图（支持 `response_format=binary\|b64_json` 与 `Accept` 协商） |
| `/v1/models` | `GET` | 查询当前已就绪的模型预设列表 |
| `/api/optimize-prompt` | `POST` | DeepSeek 图像视觉提示词优化 |
| `/api/optimize-video-prompt` | `POST` | DeepSeek 视频专属视听提示词优化（动作节奏、运镜、48kHz 声景与首尾帧/参考图看图） |
| `/api/unload` | `POST` | 手动立即释放 GPU 显存 |
| `/health` | `GET` | 健康检查、模型在线节点数、能力矩阵、`videoAvailable` 与集群状态 |

```bash
# 多模型文生图（model 可切换 qwen-image-2.1-4step / z-image-turbo / minimax-h3-image）
curl -X POST http://127.0.0.1:8787/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{
    "model": "minimax-h3-image",
    "prompt": "A cozy sunlit ceramic studio with handmade pottery on a wooden table, 35mm film photography",
    "size": "1024x1024",
    "response_format": "url"
  }'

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

# 智能抠图（默认二进制直出白底 JPEG；传 bg=transparent&response_format=b64_json&return_mask=1 可取透明 PNG + Mask）
curl -X POST http://127.0.0.1:8787/v1/images/cutout \
  -F "image=@input.jpg" -F "bg=white" -o cutout_white.jpg
```

<details>
<summary>查看完整环境变量说明（<code>.env.example</code>）</summary>

| 变量名 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `QI_ROLE` | `standalone` | 运行角色：`standalone` / `gateway` / `worker` |
| `HOST` / `PORT` | `127.0.0.1` / `8787` | HTTP 服务监听地址与端口 |
| `QI_BACKEND` | `c_api` | 推理后端：`c_api`（常驻动态库，推荐）或 `cli` |
| `QI_IDLE_UNLOAD_SEC` | `300` | 空闲自动释放显存秒数（`0` 表示永不卸载） |
| `QI_GPU_ID` | 自动选择 | 指定 Vulkan GPU 设备索引（`-1` 为 CPU） |
| `QI_DLL_PATH` | 自动查找 | 覆盖 `qwenimage_c.{dll,so,dylib}` 路径（`bin/` 统一存放各引擎原生二进制） |
| `QI_MODEL_DIR` | 自动探测 | 手动指定自定义 Qwen 模型目录 |
| `H3VIDEO_BIN_PATH` | 自动查找 | 手动指定 `h3-ncnn-vulkan` 路径（默认优先 `bin/`） |
| `H3VIDEO_MODEL_DIR` | 自动探测 | 手动指定 MiniMax H3-Video 模型目录（依次探测 `models/h3-turbo8` → `models/h3`） |
| `QI_CUTOUT_MODEL_DIR` | `models/birefnet-dynamic` | BiRefNet_dynamic 智能抠图模型目录 |
| `HF_ENDPOINT` / `HF_TOKEN` | `https://huggingface.co` / 空 | 模型下载镜像源与可选 Token |
| `DEEPSEEK_API_KEY` / `DEEPSEEK_MODEL` | 空 / `deepseek-flash` | 开启 Studio AI 视觉提示词优化 |
| `QI_AUTH_REQUIRED` / `QI_API_KEYS` | `0`（gateway 默认 `1`） | 客户端 API Key / Session Cookie 鉴权 |
| `QI_WORKER_TOKENS` / `QI_WORKER_TOKEN` | 空 | Gateway 与 Worker 之间的双向接入鉴权 Token |
| `QI_GATEWAY_URL` / `QI_WORKER_ID` | `ws://127.0.0.1:8787/ws/worker` / 主机名 | Worker 连接 Gateway 的 WSS 地址与节点标识 |
| `QI_WORKER_ROLES` | `full` | 流水线角色：`full` / `encode` / `denoise` |
| `QI_WORKER_LAN_GROUP` / `QI_WORKER_LAN_PORT` | 自动 / `18790` | 同局域网 `QIC1` 条件包直传分组与端口 |
| `QI_DISK_CACHE_MB` / `QI_DISK_CACHE_DIR` | `2048` / 自动 | L1/L2 磁盘 LRU 缓存容量上限与路径 |
</details>

---

## 八、从源码编译与仓库结构

编译前提：[Bun](https://bun.sh/) `>= 1.1`、[Rust](https://rustup.rs/) `>= 1.80`、CMake `>= 3.18`、C++17 编译器（macOS 需 Vulkan SDK / MoltenVK）。

```bash
git submodule update --init --recursive
cmake -S qwenimage-ncnn-vulkan/src -B qwenimage-ncnn-vulkan/build -DCMAKE_BUILD_TYPE=Release
cmake --build qwenimage-ncnn-vulkan/build --config Release -j
bun run build:native
bun start
```

```text
ncnn-image-studio/
├── bin/                            # 统一运行时引擎目录（qwenimage_c / zimage_c / h3image_c / h3-ncnn-vulkan）
├── server/
│   ├── src/
│   │   ├── engines/                # QwenDriver / ZImageDriver / H3ImageDriver / H3VideoRunner / EngineRegistry
│   │   ├── cluster/                # WorkerHub + WorkerAgent（异构多模型调度、视频协议、Encode→Denoise）
│   │   ├── routes/                 # openai.ts (/v1/images/*) · video.ts (/v1/videos/*) · cutout.ts
│   │   └── index.ts / config.ts / auth.ts / optimizer.ts / history.ts / openapi.ts
│   ├── native/                     # Rust napi-rs 原生绑定层
│   └── ui/                         # 零构建 Studio WebUI（创作 + 视频工坊 + 抠图 + 看板 + 节点监控）
├── tools/
│   ├── qwenimage-convert/          # ComfyUI -> ncnn 转换器（Qwen-Image-2.1）
│   ├── qwenimage-quantize/         # 流式离线量化工具（Q8_0 / Dynamic Q4 + 离线 LoRA 融合）
│   ├── zimage-convert/             # ComfyUI -> ncnn 转换器（Z-Image-Turbo）
│   ├── h3image-convert/            # ComfyUI -> ncnn 转换器（MiniMax H3-Image）
│   └── h3video-convert/            # ComfyUI -> ncnn 转换器（MiniMax H3-Video）
└── docs/                           # 技术架构、量化方案与基准评测文档
```

---

## 九、技术文档与致谢

- [**系统技术架构总览（v0.3.0）**](docs/architecture.md) · [文档总索引](docs/README.md)
- [BF16 / Q8 / Dynamic Q4 / 4-Step LoRA / Shader 调优基准报告](docs/bf16-profiling-report.md)
- [10 项 SOTA 文生图与多图编辑综合评测报告](docs/sota-evaluation-report.md)
- [sd.cpp (`ggml-vulkan`) vs ncnn-vulkan 深度对比调研](docs/sdcpp-vs-ncnn-research.md)
- [BiRefNet_dynamic ncnn Vulkan 智能抠图与集群交接文档](docs/birefnet-ncnn-gpu-handoff.md)

**致谢**：
- 基础模型：[Qwen/Qwen-Image-2.1](https://github.com/QwenLM/Qwen-Image-2.1)（Apache-2.0）、Z-Image-Turbo、MiniMax H3-Image / H3-Video、BiRefNet
- 推理引擎上游：[nihui/qwenimage-ncnn-vulkan](https://github.com/nihui/qwenimage-ncnn-vulkan)、[nihui/zimage-ncnn-vulkan](https://github.com/nihui/zimage-ncnn-vulkan)、[nihui/h3image-ncnn-vulkan](https://github.com/nihui/h3image-ncnn-vulkan)、[nihui/h3-ncnn-vulkan](https://github.com/nihui/h3-ncnn-vulkan) & [Tencent/ncnn](https://github.com/Tencent/ncnn)
- 4-Step 加速 LoRA：[alibaba-pai/Qwen-Image-2.1-Fun-Acc-LoRAs](https://huggingface.co/alibaba-pai/Qwen-Image-2.1-Fun-Acc-LoRAs)
