# Qwen-Image-2.1 ncnn-vulkan 工程文档索引

本目录记录了 `ncnn-image-studio` 项目从环境审计、模型复用调研、竞品引擎分析、量化加速方案设计到零 Python（C++ + Rust Addon + Bun）本地生图 API 落地的全部技术文档与实测数据。

## 文档导航

| 文档 | 内容摘要 | 状态 |
| :--- | :--- | :---: |
| [environment-and-model-audit.md](environment-and-model-audit.md) | 16 GB VRAM 环境/编译工具链检查、ComfyUI 现有模型复用审计、ncnn Turbo 精简模型清单 | 已完成 |
| [sdcpp-vs-ncnn-research.md](sdcpp-vs-ncnn-research.md) | `stable-diffusion.cpp`（`ggml-vulkan`）量化加速调研、`Int8 Cooperative Matrix (MMQ)` 原理分析及与 `qwenimage-ncnn-vulkan` 的深度对比 | 已完成 |
| [quantization-and-api-plan.md](quantization-and-api-plan.md) | Qwen-Image-2.1 真实 `.ncnn.param` 图结构分析、W8A16 / Dynamic W4A16 量化方案、Vulkan Shader 演进、C++ + Rust (`napi-rs`) + Bun 零 Python API 架构与里程碑 | 已更新实测基线 |
| [bf16-profiling-report.md](bf16-profiling-report.md) | 16 GB 消费级 Vulkan GPU 上 Turbo BF16 全量基准测试（T2I 1024/512、Edit 1024、LoRA、VRAM/KV Cache 溢出与硬件 CoopMat 探测） | 已完成 |
| [birefnet-ncnn-gpu-handoff.md](birefnet-ncnn-gpu-handoff.md) | `BiRefNet_dynamic` 共享骨干 FP16（474 MB）ncnn Vulkan 高精度智能抠图调研、转换流程与 `/v1/images/cutout` 集群服务化规范 | 已落地 |

## 工作目录结构

```text
ncnn-image-studio/
├── docs\                         # 全部架构、调研与测试文档
├── qwenimage-ncnn-vulkan\        # 通过 git@github.com SSH 克隆的上游仓库（feat/c-api 分支含 src/c_api.h）
├── server\                       # 零 Python 生图服务：Rust (napi-rs) Addon + Bun OpenAI 标准 API + Studio WebUI
│   ├── native\                   # Rust napi-rs 插件（双后端：cli 预编译 & c_api 常驻 DLL）
│   ├── ui\                       # Studio WebUI 后台（创作 / 作品库 / 任务日志）
│   └── src\                      # Bun.serve HTTP 路由（/v1/images/generations 含多图编辑、/v1/images/edits）
├── bin\                          # 官方预编译 Windows Release (20261010)
├── models\                       # ncnn BF16 模型目录（qwenimage21/ 共享组件 + qwenimage21-turbo/）
└── outputs\                      # 基准测试与 Profiling 生成样本（测试阶段创建）
```

## 既定技术约束（不可违背）
1. **代码仓库管理**：所有源码修改均基于 SSH 克隆的 `qwenimage-ncnn-vulkan/` 仓库，按最佳实践分支/Fork 开发。
2. **零 Python 推理与服务栈**：OpenAI / MiniMax 兼容生图 API **严格采用 C++ C ABI + Rust (`napi-rs`) Addon + Bun (`Bun.serve`)** 实现，**不实现 Python Binding**。
3. **数据驱动优化**：先完成 BF16 基线 Profiling（对比 ComfyUI ~40s 历史基线），再依据实测瓶颈推进常驻引擎与 Q8/Dynamic Q4 量化改造。
