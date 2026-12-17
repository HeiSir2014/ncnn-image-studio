# WearAct-480p（Wan2.2-5B 因果流式视频试穿）接入 `ncnn-vulkan` 调研与性能评估

> **目标模型**：[`TaobaoTmall-AlgorithmProducts/WearAct-480p`](https://huggingface.co/TaobaoTmall-AlgorithmProducts/WearAct-480p)（`arXiv:2612.13700`）  
> **底座架构**：`Wan-AI/Wan2.2-TI2V-5B`（30 层因果流式 DiT，`4.999B` 参数，`BF16 9.31 GiB`）+ `Wan2.2` 48 通道 3D Causal VAE + `umt5-xxl`  
> **评估平台**：单卡 NVIDIA GeForce RTX 4070 Ti SUPER（16 GB GDDR6X，672 GB/s，~176 TFLOPS FP16 / ~352 TOPS INT8 Tensor Core）  
> **结论**：**高可行性接入纯 C++17 / `ncnn-vulkan` 零 Python 栈**；使用原版 48-ch 3D Causal VAE 稳态约 **`2.0–3.2 FPS`**（瓶颈在 VAE），接入轻量 `TAEW2.2`（`TAEHV` 架构）后可提升至 **`11–16 FPS`** 准实时流式换装。

---

## 1. 官方模型架构与流式配置（实测拉取 `config.json`）

| 字段 | 官方值 | 工程含义 |
| :--- | :---: | :--- |
| `base_model` | `Wan-AI/Wan2.2-TI2V-5B` | 30 层 Wan DiT，`d=3072`、`ffn=14336`，`825` 个平铺 BF16 Tensor（`9.31 GiB`） |
| `enable_tokencat` / `patch_input_channels` | `true` / `48` | 共享 48 通道因果 `TokenCat` Patch Embedding，拼接源视频块 + 目标噪声块 + 服装参考图 + 首块 Sink |
| `num_frame_per_block` | `2` | 每流式块 `2` 个潜帧（首块 `5` 帧 RGB，后续每块 **`8` 帧 RGB**） |
| `rope_mode` / `local_attn_size` | `window_chunk_sink` / `4` | 滚动窗口相对 3D RoPE + 服装参考与首块 Sink 钉住（$O(1)$ 滚动 KV Cache） |
| **去噪调度** | `4` → **`2` 步** | 首块 4 步（`[1000, 750, 500, 250]`），后续每 8 帧流式块仅需 **2 步**（`[1000, 500]`） |
| **分辨率桶** | `480×832` / `832×480` 等 | 潜空间 `30×52` → `2×2` patchify = `390 tokens / 潜帧` |

---

## 2. 零 Python `ncnn-vulkan` 移植所需 3 大核心组件

可高度复用本仓库 `h3-ncnn-vulkan` 与 `RelayVSR` 已验证的 `QuantGemm W4A8-INT8 16×16×32 CoopMat`、`Vulkan SageAttention` 与 `TAEH3` 纯 C++ 基础设施，仅需补齐以下 3 块：

1. **Wan2.2-5B Causal DiT + `TokenCat` + 滚动 KV Cache**：
   - 离线纯 Rust 转换工具（`safetensors → Q4_SQ 4.26 bpw`，权重从 `9.31 GiB` 压至 **`~2.66 GiB`**）；
   - 实现 `segment_layout_version = 1` 的 `TokenCat` 拼接顺序、`window_chunk_sink` 分段 3D RoPE 与 `local_attn_size = 4` 的 $O(1)$ 滚动块 KV Cache（FP16 约 `~2.7–4.4 GiB`）；
   - 复用 `Vulkan SageAttention` 处理 `L ≈ 7.4k` 因果自注意力。
2. **48 通道 3D Causal VAE（空间 `16×` × 时间 `4×`）**：
   - 编码输入源视频块（8 帧 RGB）与解码输出目标块（8 帧 RGB），需实现跨块因果时间 Cache（时间 tap + 2D Conv/im2col GEMM，FP16 保画质）；
   - **高速可选路径**：参考本仓库已实现的纯 C++17 `src/taeh3.{h,cpp}`，接入轻量 48-ch `TAEW2.2`（`TAEHV` 架构）以消灭 3D VAE 耗时墙。
3. **`umt5-xxl` 文本编码器离线缓存**：
   - WearAct 主打 **prompt-free 物理交互试穿**，文本嵌入仅在开播前编码一次（或直接加载离线预计算缓存），流式推理期间 **0 ms、0 VRAM 占用**。

---

## 3. RTX 4070 Ti SUPER（16 GB）算力与真实 FPS 测算（经 `claude -p` 交叉复核）

以 `480×832`（每块 **8 帧 RGB** = `2` 潜帧 = `780` 目标 tokens，`TokenCat` 全序列 `2,730 tokens`，窗口 KV `L ≈ 7.4k`）为基准：

- **DiT 算力**：单 token 约 `13.1 GFLOPs`（线性/FFN `10.19G` + Cross-Attn `0.19G` + Self-Attn `2.73G`）；缓存 source/sink/garment KV 后每块 2 步约 **`45–50 TFLOPs`**；
  - 在 `ncnn-vulkan` W4A8-INT8 CoopMat 实测有效效率（`90–140 TOPS`）下，DiT 仅需 **`0.40 – 0.65 s / chunk`**（且带宽流量仅 `10–12 GB`，在 `672 GB/s` 下非带宽受限）。
- **官方 48-ch 3D Causal VAE（FP16）算力**：8 帧 `480×832` 的编+解高达 **`0.23–0.25 PFLOPs / chunk`**（Decode `~0.17–0.18P` + Encode `~0.065–0.07P`），按 FP16 有效 `60–90 TFLOPS` 需 **`2.0 – 3.5 s / chunk`**，是全链路绝对主瓶颈。

| 配置方案（`480×832`，每块 8 帧 RGB） | DiT（2 步） | VAE（编+解） | 每块合计 | **真实稳态 FPS** | 显存占用 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **原版 48-ch 3D Causal VAE + `BF16`** | `0.6–0.9 s` | `2.0–3.5 s` | `2.7–4.4 s` | **`~1.8 – 3.0 FPS`** | 含 KV 易逼近 16 GB 上限 |
| **原版 48-ch 3D Causal VAE + `Q4_SQ` (W4A8)** | `0.4–0.65 s` | `2.0–3.5 s` | `2.5–4.1 s` | **`~2.0 – 3.2 FPS`** | **`~7–9 GiB`**（安全常驻） |
| **轻量 `TAEW2.2`（`TAEHV`）+ `Q4_SQ` (W4A8)** | `0.4–0.65 s` | **`~0.05 s`** | **`~0.5–0.7 s`** | **`~11 – 16 FPS`** | **`~5–7 GiB`**（准实时流式） |

---

## 4. 关键工程风险与协议红线

1. **对齐精度要求极高**：`TokenCat` 顺序、`segment_layout_version = 1` 分段 RoPE、Sink 掩码、48 通道 latent mean/std 归一化与 Causal VAE 首帧因果 padding 错一处即静默降质，需编写逐层数值比对单测对齐官方实现。
2. **W4A8 服装纹理敏感度**：服装上的小字、格子与精细褶皱对 4-bit 量化敏感，需结合 SmoothQuant 校准与肉眼抽帧质检。
3. **开源许可红线（`CC-BY-NC-ND-4.0`）**：`WearAct-480p` 权重仅限**非商业研究与评估**，且禁止二次分发衍生权重（NoDerivatives）；本仓库仅提供纯 C++17/Rust 开源推理与转换引擎，用户需自行从官方渠道下载权重并遵守协议。
