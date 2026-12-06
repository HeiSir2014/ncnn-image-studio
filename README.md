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
| **MiniMax H3-Video** | 音画同步视频生成（48kHz 立体声）+ 分镜成片工作台 | T2VA / FL2VA 首尾帧 / Ref2VA 主体参考、分镜画布「🎬 视频工坊」、尾帧续拍与 FFmpeg 时间轴拼接 |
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
| **H3-Video Ref2VA `512×512, 124 frames`**（4-Step Turbo 纯 Q4_1 + Q4_1 VAE） | — | — | **`23.85 s/it`**（DiT 4 步共 **95.4 s**，5.2s 音画同步 Ref2VA 端到端 **3m47s**，`0 MiB` 分页） |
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

## 五、快速部署与模型转换

```bash
# 单机开箱：拉取当前平台预编译库 + Qwen-Image-2.1 预量化基础包并启动（支持 HF_ENDPOINT=https://hf-mirror.com）
bun run setup && bun start

# 网关模式（CPU 服务器）与 GPU Worker 节点（分别读取 .env 与 server/.env.worker）
bun run setup:gateway && bun run gateway
bun run worker
```

服务启动时自动探测 `bin/`（`qwenimage_c`、`zimage_c`、`h3image_c`、`h3-ncnn-vulkan`）与 `models/`，按需注册可用引擎；已有本地 ComfyUI `safetensors` 可直接用纯 Rust 转换器就地量化（无需重复下载）：

```bash
# Qwen-Image-2.1 / Z-Image-Turbo / MiniMax H3-Image / MiniMax H3-Video（支持 --fl2va-lora / --ref2va-lora 融合 4/8-Step）
cargo run --release --manifest-path tools/qwenimage-convert/Cargo.toml -- --help
cargo run --release --manifest-path tools/zimage-convert/Cargo.toml -- --help
cargo run --release --manifest-path tools/h3image-convert/Cargo.toml -- --help
cargo run --release --manifest-path tools/h3video-convert/Cargo.toml -- --help
```

- **异构多模型协同**：仅部署 Qwen 的轻节点与部署全模型的 16 GB+ 主节点直接接入同一 Gateway，调度器按模型能力自动路由并保护独占模型热态；对 `Qwen-Image-2.1` 可选配 `QI_WORKER_ROLES=encode` / `denoise,full` 开启同局域网 `QIC1` 流水线拆解。

---

## 六、核心 API 速查（完整 OpenAPI 3.1：`GET /openapi.json`）

| 端点 | 方法 | 用途 |
| :--- | :---: | :--- |
| `/v1/images/generations` | `POST` | 多模型文生图（`qwen-image-2.1-*` / `z-image-turbo` / `minimax-h3-image`） / JSON 多图编辑 / ControlNet / SSE |
| `/v1/images/edits` | `POST` | Multipart 上传 1–10 张参考图进行编辑 |
| `/v1/videos/generations` | `POST` | MiniMax H3-Video 音画同步视频生成（`t2va` / `fl2va` / `ref2va`，SSE 实时进度，断线不中止后台渲染） |
| `/v1/videos/concat` | `POST` | 基于 FFmpeg 将时间轴多段视频拼接为 `+faststart` MP4 成片 |
| `/v1/images/cutout` | `POST` | BiRefNet_dynamic 智能抠图（`binary` / `b64_json` 内容协商 + 灰度 Mask） |
| `/api/optimize-prompt` / `/api/optimize-video-prompt` | `POST` | DeepSeek 图像构图 / 视频视听（动作、运镜、48kHz 声景）看图提示词优化 |
| `/health` / `/v1/models` / `/api/unload` | `GET/POST` | 集群节点与模型能力矩阵查询、模型列表与显存释放 |

<details>
<summary>查看环境变量（<code>.env.example</code>）与源码编译命令</summary>

核心环境变量：`QI_ROLE`（`standalone|gateway|worker`）、`QI_GATEWAY_URL`、`QI_API_KEYS`、`QI_WORKER_TOKENS`、`QI_IDLE_UNLOAD_SEC`、`QI_WORKER_ROLES`、`H3VIDEO_BIN_PATH`、`H3VIDEO_MODEL_DIR`、`H3VIDEO_VRAM_BUDGET_MB`、`H3IMAGE_ROUGH_MODE`（`0..3`，默认 `2`）、`DEEPSEEK_API_KEY`。完整说明见 [.env.example](.env.example)。

```bash
git submodule update --init --recursive
cmake -S qwenimage-ncnn-vulkan/src -B qwenimage-ncnn-vulkan/build -DCMAKE_BUILD_TYPE=Release
cmake --build qwenimage-ncnn-vulkan/build --config Release -j
bun run build:native
```
</details>

---

## 七、仓库结构、文档与致谢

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

- [**系统技术架构总览（v0.3.0）**](docs/architecture.md) · [文档总索引](docs/README.md)
- [BF16 / Q8 / Dynamic Q4 / 4-Step LoRA / Shader 调优基准报告](docs/bf16-profiling-report.md)
- [10 项 SOTA 文生图与多图编辑综合评测报告](docs/sota-evaluation-report.md)
- [sd.cpp (`ggml-vulkan`) vs ncnn-vulkan 深度对比调研](docs/sdcpp-vs-ncnn-research.md)
- [BiRefNet_dynamic ncnn Vulkan 智能抠图与集群交接文档](docs/birefnet-ncnn-gpu-handoff.md)

**致谢**：
- 基础模型：[Qwen/Qwen-Image-2.1](https://github.com/QwenLM/Qwen-Image-2.1)（Apache-2.0）、Z-Image-Turbo、MiniMax H3-Image / H3-Video、BiRefNet
- 推理引擎上游：[nihui/qwenimage-ncnn-vulkan](https://github.com/nihui/qwenimage-ncnn-vulkan)、[nihui/zimage-ncnn-vulkan](https://github.com/nihui/zimage-ncnn-vulkan)、[nihui/h3image-ncnn-vulkan](https://github.com/nihui/h3image-ncnn-vulkan)、[nihui/h3-ncnn-vulkan](https://github.com/nihui/h3-ncnn-vulkan) & [Tencent/ncnn](https://github.com/Tencent/ncnn)
- 4-Step 加速 LoRA：[alibaba-pai/Qwen-Image-2.1-Fun-Acc-LoRAs](https://huggingface.co/alibaba-pai/Qwen-Image-2.1-Fun-Acc-LoRAs)
