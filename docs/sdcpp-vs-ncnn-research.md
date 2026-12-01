# 竞品与底层优化调研：`stable-diffusion.cpp` (`ggml-vulkan`) vs `qwenimage-ncnn-vulkan`

> **调研日期**：2026-12-01  
> **调研目的**：评估 `stable-diffusion.cpp` 在 Qwen-Image-2.1 量化（Q4/Q8 GGUF）及 Vulkan 加速上的现有优化方案，提炼可借鉴到 `qwenimage-ncnn-vulkan` Fork 的关键技术与差异化创新点。

---

## 1. `stable-diffusion.cpp` 对 Qwen-Image-2.1 与量化的支持现状

`leejet/stable-diffusion.cpp` 基于 `ggml` 推理引擎，已原生支持 **Qwen-Image-2.1** 与 **Qwen-Image-2.1-Turbo**，并支持通过 `-DSD_VULKAN=ON` 启用跨平台 Vulkan 后端（同时支持 CUDA）：

- **组件化加载与 GGUF 量化**：
  - Diffusion 主干：支持社区/Unsloth 发布的 GGUF 量化模型（如 `unsloth/Qwen-Image-2.1-Turbo-GGUF`、`leejet/Qwen-Image-2.1-GGUF`），涵盖 `Q4_0`、`Q4_1`、`Q4_K`、`Q5_K`、`Q6_K`、`Q8_0` 等完整量化谱系。
  - Text Encoder：支持加载 GGUF 量化的 `Qwen3-VL-8B-Instruct-Q4_K_M.gguf`（或动态量化变体）。
  - VAE：可直接读取 `.safetensors`（例如本机 ComfyUI 目录中已有的 `qwen_image_2.1_vae_bf16.safetensors`）。
- **显存控制**：提供 `--offload-to-cpu` 在文本编码阶段卸载至内存以适配 8–12 GB 显卡。
- **服务化接口**：自带纯 C API（`stable-diffusion.h`），便于直接通过 FFI 接入 Rust / Bun。

---

## 2. `ggml-vulkan` 量化加速的核心技术拆解

`stable-diffusion.cpp` 的 Vulkan 量化性能主要来自 `llama.cpp` 上游持续演进的 **`ggml-vulkan`** 后端，其中最值得我们借鉴的核心优化如下：

### 2.1 `MMQ + Int8 Cooperative Matrix`（`mul_mmq_cm1_funcs.glsl`）
传统的朴素 Weight-Only 量化 Shader 是“把 Q4/Q8 权重反量化为 FP16 → 走普通 FMA 或 FP16 矩阵乘”。而 `ggml-vulkan` 在支持 `VK_KHR_cooperative_matrix` 的显卡（NVIDIA Turing/Ampere/Ada、AMD RDNA3/RDNA4 等）上实现了更激进的 **`cm1`（Int8 Cooperative Matrix）MMQ 管线**：

1. **激活在线块量化**：对于大 `M` 的矩阵乘（`C[M, N] = A[M, K] × B[N, K]^T`），先将激活矩阵 `A` 按 `K` 方向分组（如 32 元素一块）在线量化为 `int8` + `scale_a`。
2. **权重寄存器/Shared-Memory 解包为 `int8`**：对于 `Q8_0` 直接读取 `int8`；对于 `Q4_0` / `Q4_1` / `Q4_K` 等 4-bit 权重，在 Shared Memory / 寄存器中用极少位运算直接解包成 `int8` tile（配合子块 scale）。
3. **走 INT8 Tensor Core (`coopMatMulAdd`)**：调用 `gl_MatrixUseA` / `gl_MatrixUseB` 的 **INT8 Cooperative Matrix** 乘加到 `int32` 累加器（在 RTX 4070 Ti SUPER 等 Ada 架构上，**INT8 Tensor Core 算力是 FP16 Tensor Core 的 2 倍**），最后在输出阶段乘以 `scale_a * scale_b` 还原为 `fp32`。
4. **为什么这项技术对 Diffusion DiT 是天作之合？**
   - 在 LLM 中，Token Decode 阶段 `M = 1`（内存带宽受限），`cm1` 收益有限；真正吃满 `cm1` 红利的是长上下文 **Prefill** 阶段（大 `M`）。
   - 而在 Qwen-Image-2.1 的 DiT 推理中，1024×1024 分辨率对应 **`M = 4096` 个 image tokens**——**每一步去噪的每一层 `Gemm` 全都是超大 `M` 的计算密集型 Prefill 形态！** 因此 `Int8 CoopMat MMQ` 在 DiT 上能同时获得 **显存压缩 2×–3.5×** 与 **Tensor Core 算力翻倍** 的双重红利。

### 2.2 Padding 消除内循环边界分支
- `ggml-vulkan` 在 `mul_mmq` 中对 `B` 矩阵的 `N` 维和 `K` 维块步长（`BK * BK_STEP`）做对齐 Padding，以消除内循环的越界检查分支并防止读取子块 scale 越界。
- **Qwen-Image-2.1 的天然优势**：实测其 `.ncnn.param` 中全部 224 层 DiT `Gemm` 和 252 层 Text Encoder `Gemm` 的 `(N, K)` 维度全为 `1024`、`4096`、`12288`（**100% 是 128 的整数倍**），在我们的 Fork 实现中天然免 Padding、零分支开销。

---

## 3. 综合对比与我们的差异化路线

| 对比维度 | `qwenimage-ncnn-vulkan`（上游 BF16） | `stable-diffusion.cpp` (`ggml-vulkan`) | 我们的 Fork 目标方案 |
| :--- | :--- | :--- | :--- |
| **同等 BF16 推理速度** | **更快（RX9060XT 实测 `4.17 s/it`）** | 较慢（同卡实测 `5.31 s/it`，慢 ~27%） | 保留 ncnn 架构速度优势 |
| **DiT 专属图优化** | **Prefix KV Caching**（文本/参考图前缀只算一次，去噪每步复用 KV）+ 轻量图融合 | 通用计算图，未做针对性 Prefix KV Cache 极致裁剪 | 完整保留 Prefix KV Cache |
| **量化支持** | 无（仅 BF16，总权重 ~29 GB） | 完整 GGUF（`Q4_K`/`Q8_0` 等，含 Unsloth Dynamic） | **新增 `QuantGemm`（`Q8_0` + Diffusion-Aware Dynamic `Q4_1/Q4_0`）** |
| **Vulkan 量化算子** | 无 | `MMQ + Int8 Cooperative Matrix (cm1)` | Stage 1 Shared-Mem 反量化 → **Stage 2 融合 FP16/Int8 CoopMat** |
| **16 GB 显卡全链路常驻** | 不可行（需反复卸载/加载） | Q4 模式下可行 | **Dynamic Q4 压至 ≤ 11 GB，全链路常驻不卸载** |
| **零 Python API 栈** | 仅 CLI | C API（可接 Rust/Bun） | **C ABI 常驻库 + Rust `napi-rs` + Bun OpenAI/MiniMax API** |

---

## 4. 后续横向 Benchmark 规划

在完成当前 `qwenimage-ncnn-vulkan` BF16 基线 Profiling 后，可按需增加以下横向对标，用于论文级/开源级数据支撑：
1. `ComfyUI`（历史记录：编辑生成约 ~40s）
2. `qwenimage-ncnn-vulkan`（上游 BF16，冷启动 vs 热缓存）
3. `stable-diffusion.cpp`（Vulkan `Q4_K` / `Q8_0` GGUF，以及可选 CUDA 参照）
4. **自研 Fork `qwenimage-ncnn-vulkan-quant`**（常驻显存 + `Q8_0` / `Dynamic Q4` + CoopMat）
