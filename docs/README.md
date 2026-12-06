# ncnn-image-studio 工程与技术文档索引

本目录记录了 `ncnn-image-studio` 多模型图像与音画同步视频工作台（Qwen-Image-2.1 / Z-Image-Turbo / MiniMax H3-Image / MiniMax H3-Video / BiRefNet）的系统架构、量化加速方案、异构多模型集群调度、基准测试与综合评测报告。

## 文档导航

| 文档 | 内容摘要 | 状态 |
| :--- | :--- | :---: |
| [architecture.md](architecture.md) | **最新系统技术架构总览**：四层零 Python 多引擎栈（Qwen / Z-Image / H3-Image / H3-Video / BiRefNet）、异构多模型集群调度、Encode→Denoise 拆解（QIC1 + LAN 直传）、视频工坊与浏览器 WASM 抠图 | 最新 (v0.3.0) |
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
├── bin/                            # 统一运行时原生引擎目录（qwenimage_c / zimage_c / h3image_c / h3-ncnn-vulkan）
├── qwenimage-ncnn-vulkan/          # Git Submodule：Qwen-Image-2.1 + BiRefNet C++ Vulkan 引擎
├── server/                         # 零 Python 服务层：Bun + TypeScript + Rust (napi-rs) + Studio WebUI
│   ├── native/                     # Rust napi-rs 插件（统一封装 Qwen / Z-Image / H3-Image / Cutout C ABI）
│   ├── src/
│   │   ├── cluster/                # Gateway WorkerHub + WorkerAgent（异构多模型调度、视频协议、Encode→Denoise）
│   │   ├── engines/                # QwenDriver / ZImageDriver / H3ImageDriver / H3VideoRunner / EngineRegistry
│   │   └── routes/                 # /v1/images/generations、/v1/images/edits、/v1/videos/*、/v1/images/cutout
│   └── ui/                         # 零构建 Studio WebUI（创作 + 视频工坊 + 抠图 + 看板 + 节点监控）
└── tools/
    ├── qwenimage-convert/          # Rust 零 Python ComfyUI -> ncnn 转换器（Qwen-Image-2.1）
    ├── qwenimage-quantize/         # Rust 流式离线量化工具（Q8_0 / Dynamic Q4 + 离线 LoRA 融合）
    ├── zimage-convert/             # Rust 零 Python ComfyUI -> ncnn 转换器（Z-Image-Turbo）
    ├── h3image-convert/            # Rust 零 Python ComfyUI -> ncnn 转换器（MiniMax H3-Image）
    └── h3video-convert/            # Rust 零 Python ComfyUI -> ncnn 转换器（MiniMax H3-Video）
```

## 核心设计原则
1. **严格零 Python 栈**：推理与服务全链路基于 **C++17 (`ncnn-vulkan` C ABI) + Rust (`napi-rs`) + Bun (`Bun.serve`)**，无 Python / PyTorch / CUDA 依赖。
2. **开箱即用与零编译优先**：普通用户仅需安装 Bun，通过 `bun run setup` 自动获取三端 GitHub Release 预编译原生库与 HuggingFace 预量化模型包。
3. **异构硬件最大化利用**：通过 Dynamic-Q4、Tiled VAE、L1/L2 Disk LRU 缓存、Encode→Denoise 流水线拆解与浏览器本地 WASM，让 12 GB / 16 GB 消费级显卡、统一内存设备与普通浏览器都能高效参与协同。
