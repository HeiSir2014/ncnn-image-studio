# ncnn-image-studio 工程与技术文档索引

本目录记录了 `ncnn-image-studio` 多模型图像、超分、音画同步视频与语音工作台（Qwen-Image-2.1 / Ideogram 4.6 / FLUX.3 Klein / Z-Image-Turbo / MiniMax H3-Image / MiniMax H3-Video / Kandinsky-SR / Qwen3-TTS / BiRefNet）的系统架构、量化加速方案、异构多模型集群调度、基准测试与综合评测报告。

## 文档导航

| 文档 | 内容摘要 | 状态 |
| :--- | :--- | :---: |
| [codec-native-h3/README.md](codec-native-h3/README.md) · [可视化页](codec-native-h3/index.html) | **Codec-Native DiT 技术论文与交互式可视化**：Dual-Slot DPB、方差守恒 CTU 动态跳过（`1.86×`）、GOP I/B 双向 MV Warping（`1.40×`）、Chunked Audio/RelayVSR 2× 与 20s 真 1080P / 2 分钟真机实测 | 最新 |
| [architecture.md](architecture.md) | **系统技术架构总览**：四层原生多引擎架构（Qwen / Z-Image / H3-Image / H3-Video / BiRefNet）、异构多模型集群调度、Encode→Denoise 拆解（QIC1 + LAN 直传）、视频工坊与浏览器 WASM 抠图 | 已落地 |
| [bf16-profiling-report.md](bf16-profiling-report.md) | 16 GB 消费级 Vulkan GPU 上 BF16 / Q8 / Dynamic-Q4 / 4-Step LoRA / Shader 调优全量基准测试（T2I、Edit、VRAM/KV Cache 溢出与硬件 CoopMat 探测） | 已完成 |
| [sota-evaluation-report.md](sota-evaluation-report.md) | 10 项 SOTA 文生图与多图参考编辑综合评测报告 | 已完成 |
| [quantization-and-api-plan.md](quantization-and-api-plan.md) | Qwen-Image-2.1 真实 `.ncnn.param` 图结构分析、W8A16 / Dynamic W4A16 量化方案、Vulkan Shader 演进与零 Python API 设计里程碑 | 已落地 |
| [birefnet-ncnn-gpu-handoff.md](birefnet-ncnn-gpu-handoff.md) | `BiRefNet_dynamic` 共享骨干 FP16（474 MB）ncnn Vulkan 高精度智能抠图调研、自定义 Vulkan 算子转换流程与 `/v1/images/cutout` 集群服务化规范 | 已落地 |
| [sdcpp-vs-ncnn-research.md](sdcpp-vs-ncnn-research.md) | `stable-diffusion.cpp`（`ggml-vulkan`）量化加速调研、`Int8 Cooperative Matrix (MMQ)` 原理分析及与 `qwenimage-ncnn-vulkan` 的深度对比 | 已完成 |
| [environment-and-model-audit.md](environment-and-model-audit.md) | 16 GB VRAM 环境/编译工具链检查、现有模型复用审计与 ncnn 模型清单 | 已完成 |
| [huggingface-model-card.md](huggingface-model-card.md) | HuggingFace 官方预量化模型包（`heisir/qwen-image-2.1-ncnn-q4`）Model Card 说明 | 已发布 |

## 仓库目录结构

```text
ncnn-image-studio/
├── package.json                    # 根目录统一命令入口（setup / start / worker / gateway / build:native）
├── .env.example                    # 环境变量配置模板（单机 / 网关 / Worker / Encode→Denoise / 缓存 / 抠图）
├── .github/workflows/release.yml   # Windows / Linux / macOS arm64 三端原生库自动编译发布 CI
├── docs/                           # 架构设计、量化方案、评测报告与工程技术文档
├── bin/                            # 统一运行时原生引擎目录（qwenimage_c / flux3_c / ideogram_c / zimage_c / h3image_c / kandinsky-sr / h3-ncnn-vulkan / tts-server）
├── qwenimage-ncnn-vulkan/          # Git Submodule：Qwen-Image-2.1 + BiRefNet C++ Vulkan 引擎
├── flux3-ncnn-vulkan/              # Git Submodule：FLUX.3 Klein 5.6B C++ Vulkan 引擎
├── ideogram-ncnn-vulkan/           # Git Submodule：Ideogram 4.6 Q8_SQ C++ Vulkan 引擎
├── h3image-ncnn-vulkan/            # Git Submodule：MiniMax H3-Image 2K C++ Vulkan 引擎
├── h3-ncnn-vulkan/                 # Git Submodule：MiniMax H3-Video + RelayVSR 2x C++ Vulkan 引擎
├── zimage-ncnn-vulkan/             # Git Submodule：Z-Image-Turbo C++ Vulkan 引擎
├── kandinsky-sr-ncnn-vulkan/       # Kandinsky-ImageSR-2.0-Flash 2B 1 步超分 C++ Vulkan 引擎
├── qwen3-tts-candle/               # Git Submodule：纯 Rust Qwen3-TTS 语音合成与克隆引擎
├── server/                         # 服务层：Bun + TypeScript + Rust (napi-rs) + Studio WebUI
│   ├── native/                     # Rust napi-rs 插件（统一封装 Qwen / FLUX.3 / Ideogram / Z-Image / H3-Image / Cutout C ABI 与静态 Opus/MP3）
│   ├── src/
│   │   ├── cluster/                # Gateway WorkerHub + WorkerAgent（异构多模型调度、视频协议、Encode→Denoise）
│   │   ├── engines/                # Qwen / FLUX.3 / Ideogram / ZImage / H3Image / Kandinsky-SR / H3Video / Qwen3-TTS 驱动
│   │   └── routes/                 # /v1/images/*、/v1/videos/*、/v1/audio/*、/v1/faces/*、/v1/vision/*
│   └── ui/                         # Studio WebUI（创作 + 视频工坊 + 语音工坊 + 人脸库 + 抠图 + 节点监控）
└── tools/
    ├── qwenimage-convert/          # 原生 Rust ComfyUI -> ncnn 转换器（Qwen-Image-2.1）
    ├── qwenimage-quantize/         # 流式离线量化工具（Q8_SQ / Dynamic Q4_SQ + 离线 LoRA 融合）
    ├── flux3-convert/              # 原生 Rust safetensors -> ncnn 转换器（FLUX.3 Klein）
    ├── ideogram-convert/           # 原生 Rust safetensors -> ncnn 转换器（Ideogram 4.6 Q8_SQ）
    ├── kandinsky-sr-convert/       # 原生 Rust safetensors -> ncnn 转换器（Kandinsky-ImageSR-2.0-Flash）
    ├── zimage-convert/             # 原生 Rust ComfyUI -> ncnn 转换器（Z-Image-Turbo）
    ├── h3image-convert/            # 原生 Rust ComfyUI -> ncnn 转换器（MiniMax H3-Image Pure Q8_SQ / Q4_SQ）
    └── h3video-convert/            # 原生 Rust ComfyUI -> ncnn 转换器（MiniMax H3-Video Direct Q8_SQ / Q4_SQ）
```

## 核心设计原则
1. **16 GB 消费级显卡全链路显存常驻**：通过自研 `QuantGemm` 混合精度量化、Vulkan `VK_KHR_cooperative_matrix` Tensor Core Shader 与自适应 Tiled VAE，让百 GB 级图像/视频大模型以 `0 MiB` 磁盘分页稳定运行。
2. **原生端到端性能与轻量部署**：C++17 (`ncnn-vulkan`) + Rust (`napi-rs` / 转换器) + Bun 单运行时架构，预编译分发开箱即用，本地 ComfyUI 权重直接转换与零拷贝复用。
3. **异构硬件与异构模型最大化协同**：通过按模型隔离的 ETA 调度、跨家族切模避让、视频进程隔离、`Encode → Denoise` 流水线拆解与浏览器本地 WASM，让 12 GB/16 GB 显卡、统一内存设备与普通浏览器高效协作。
