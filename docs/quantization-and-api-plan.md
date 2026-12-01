# Qwen-Image-2.1 ncnn-vulkan 量化加速与本地生图 API 架构计划

> **文档状态**：Draft v1（BF16 基线 Profiling 进行中，实测数据完成后将补齐第 7 节基线表）  
> **工作目录**：`D:\project\qwen-image-ncnn`  
> **上游仓库**：`git@github.com:nihui/qwenimage-ncnn-vulkan.git`（已克隆至 `qwenimage-ncnn-vulkan/`）  
> **目标硬件**：NVIDIA GeForce RTX 4070 Ti SUPER（16 GB VRAM）+ 24 GB RAM（Windows / Vulkan）

---

## 1. 背景与核心目标

### 1.1 当前 BF16 架构的瓶颈
通过分析上游源码（[runtime.cpp](../qwenimage-ncnn-vulkan/src/runtime.cpp)、[models.cpp](../qwenimage-ncnn-vulkan/src/models.cpp)）与已下载的 `.ncnn.param` 图结构，当前上游实现存在三个核心制约：

1. **全 BF16 权重体积过大**：`text_encoder`（14.10 GB）+ `qwenimage21-turbo/transformer`（13.25 GB）+ `vision`（1.08 GB）+ `vae`（0.61 GB）≈ **29.04 GB**。
2. **16 GB 显卡无法全链路常驻显存**：上游目前采用“按阶段加载 → 推理 → 卸载”的串行策略（`text_encoder` → `transformer` → `vae`），且单跑 13.00 GB 的 `blocks.ncnn.bin` 时，叠加 KV Cache 与工作区内存，在 Windows WDDM 下极易触发 `use_weights_in_host_memory = true`，导致权重通过 PCIe 流式读取（带宽从 ~672 GB/s 跌至 ~25 GB/s）。
3. **纯 CLI 单次进程模式**：每次生图都需要冷启动进程并重新映射/上传权重，无法直接作为低延迟 LLM 生图 API 服务运行。

### 1.2 项目总体目标
1. **创新核心 — ncnn Vulkan Weight-Only 量化加速（W8A16 / Dynamic W4A16）**：在 Fork 仓库中实现面向 Diffusion DiT + Qwen3 Text Encoder 的组量化线性层（`QuantGemm`）与 Vulkan Compute Shader（最终融合 `VK_KHR_cooperative_matrix` Tensor Core），并引入类 Unsloth 的 **Diffusion-Aware Dynamic Quantization** 混合精度策略。
2. **零 Python 高性能服务栈 — C++ + Rust Addon + Bun**：严格不使用 Python Binding，将 `qwenimage-ncnn-vulkan` 封装为常驻内存的 C ABI 动态库，由 **Rust (`napi-rs`) Addon** 管理异步 GPU 任务队列与内存安全边界，由 **Bun (`Bun.serve`)** 提供兼容 **OpenAI** 与 **MiniMax** 标准的本地生图 / 图像编辑 HTTP API。

---

## 2. Qwen-Image-2.1 真实图结构分析

对实际 `.ncnn.param` 文件的算子统计表明，模型中 **99%+ 的权重参数集中在极少数规整的 `Gemm` 层**，非常利于自定义量化算子精确切入：

| 模块 | 文件 | BF16 体积 | 核心权重算子 | 典型维度 `(N × K)` | 量化策略 |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **DiT Blocks** | `transformer/blocks.ncnn.param` | **13.00 GB** | **224 × `Gemm`**（32 块 × 7 层/块） | QKV/O: `4096×4096`<br>SwiGLU: `12288×4096` / `4096×12288` | **核心量化目标**（Q8 / Dynamic Q4） |
| **Text Encoder** | `text_encoder/text_encoder.ncnn.param` | **14.10 GB** | **252 × `Gemm`** + 1 × `Embed` | `4096×4096` / `1024×4096` / `12288×4096` | **核心量化目标**（Q8 / Q4） |
| **DiT Input** | `transformer/input.ncnn.param` | 0.22 GB | 6 × `Gemm`（含时间步调制/patchify） | `4096×64`, `16384×4096` 等 | **保持 BF16**（极敏感、体积小） |
| **DiT Output** | `transformer/output.ncnn.param` | 0.03 GB | 2 × `Gemm`（最终输出头） | `4096×4096`, `64×4096` | **保持 BF16**（极敏感、体积小） |
| **Vision / VAE** | `vision/`、`vae/` | 1.69 GB | Conv / Attention | — | **保持 BF16**（对图像细节影响大、体积小） |

**关键工程利好**：
- 所有目标 `Gemm` 层的参数形式统一为 `Gemm <name> 1 1 <in> <out> 3=1 5=1 6=1 8=N 9=K 10=-1`（`constantB=1, transB=1, constantC=1`）。
- 所有 `N` 和 `K` 维度均为 `1024`、`4096`、`12288`——**全部是 128 的整数倍**！这意味着 `group_size = 32 / 64 / 128` 以及 `16×16×16` Cooperative Matrix 分块均**无需边界填充（Zero Padding）**，大幅降低 Shader 实现复杂度与分支开销。

---

## 3. 量化方案设计

### 3.1 为什么选择 Weight-Only（W8A16 / W4A16）而非 W8A8？
- ncnn 内置的 `use_int8_inference` 属于静态激活量化（W8A8），需要校准数据集，在 Diffusion DiT（长程残差 + AdaLN 调制 + RoPE）上极易产生显著的色彩偏移、细节模糊和文字乱码。
- **Weight-Only 量化（W8A16 / W4A16）**仅压缩权重，激活保持 **BF16 / FP16**，在 GPU Shader 的 Shared Memory / 寄存器中实时反量化权重后与 BF16/FP16 激活相乘：
  - **无需校准数据集**（支持 Data-Free 离线转换）。
  - **直接解决显存容量与显存/PCIe 带宽瓶颈**（DiT 推理与短序列 Text Encoder 在 16 GB 卡上高度受限于权重容量与带宽）。
  - **画质损失极小**，尤其是配合动态分层精度策略。

### 3.2 量化格式与内存布局

#### 档位 A：`Q8_0`（W8A16，第一阶段优先落地）
- **分组大小**：`group_size = 32`（每 32 个连续 `K` 方向权重为一组，对称量化）。
- **单组布局（34 Bytes）**：
  - `scale`: `fp16`（2 Bytes，`max(|w|) / 127.0`）
  - `qs[32]`: `int8[32]`（32 Bytes）
- **压缩率**：约 **1.88×**（~8.5 bit/weight）。
  - `blocks.ncnn.bin`: 13.00 GB → **~6.9 GB**
  - `text_encoder.ncnn.bin`: 14.10 GB → **~7.5 GB**
  - 全链路总权重：29.04 GB → **~16.3 GB**（单个网络可 100% 稳驻 16 GB 显存，彻底杜绝 `low_vram` PCIe 溢出）。

#### 档位 B：`Q4_0` / `Q4_1`（W4A16，第二阶段）
- **分组大小**：`group_size = 32`（或 `64`）。
- **单组布局（`Q4_0`, 18 Bytes / `Q4_1`, 20 Bytes）**：
  - `Q4_0`（对称）：`scale`（`fp16`, 2B）+ `qs[16]`（32 个 4-bit 权重打包为 16 个 `uint8`，低 4 位与高 4 位各存 1 个）。
  - `Q4_1`（非对称，含 `min`）：`scale`（`fp16`, 2B）+ `min`（`fp16`, 2B）+ `qs[16]`（16B）——对分布不对称的 DiT 权重精度更高。
- **压缩率**：约 **3.2×–3.5×**（~4.5–5.0 bit/weight）。
  - `blocks.ncnn.bin`: 13.00 GB → **~3.9 GB**
  - `text_encoder.ncnn.bin`: 14.10 GB → **~4.3 GB**
  - 全链路总权重：29.04 GB → **~10.1 GB**（**Text Encoder + Transformer + Vision + VAE 可全部同时常驻 16 GB 显存不卸载！**）。

### 3.3 创新点：Diffusion-Aware Dynamic Quantization（类 Unsloth 动态混合精度）
参考 Unsloth Dynamic 2.0 思路，针对 Qwen-Image-2.1 的 Single-Stream DiT 架构设计分层敏感度策略（支持通过 JSON 配置文件灵活调整）：

| 层类别 | 对应 `.ncnn.param` 命名 | 推荐精度（Dynamic Q4 档） | 依据 |
| :--- | :--- | :---: | :--- |
| Input / Timestep / Output Head | `input.ncnn` / `output.ncnn` | **BF16** | 参数仅 0.25 GB，直接决定构图与像素重建精度 |
| 首尾 2 个 DiT Block | `b00_*`, `b01_*`, `b30_*`, `b31_*` | **Q8_0** | 首尾块对高频细节、文字渲染清晰度高度敏感 |
| 中间块 Attention Q/K/V/O | `b02..b29_gemm_{0,1,2,3}` | **Q4_1**（或关键层 Q8_0） | 空间与图文对齐注意力 |
| 中间块 SwiGLU FFN | `b02..b29_gemm_{4,5,6}` | **Q4_0 / Q4_1** | 占总参数 **69%**，冗余度最高，量化收益最大 |
| Text Encoder 全部线性层 | `te00..te35_gemm_*` | **Q4_1 / Q8_0** | 文本表征抗量化能力强，Q4 即可大幅压缩 14.1 GB 体积 |

### 3.4 现成 LoRA（含 4 步加速 LoRA）与 ControlNet 协同策略

1. **现成 `.safetensors` LoRA 原生支持（直接复用生态）**：
   - 上游已完整支持 `--lora <path.safetensors> --lora-scale <val>`（含 PEFT `lora_A`/`lora_B` 权重），包括：
     - **普通风格/一致性 LoRA**（如本机 ComfyUI 已有的 `qwen-image-2.1-consistency.safetensors`）：可与 Turbo、图像编辑（`-i`）、ControlNet（`-c`）自由叠加。
     - **4 步极速加速 LoRA**（`alibaba-pai/Qwen-Image-2.1-Fun-Acc-4Step.safetensors`，`-l 4`）：可将去噪步数从 40 步直接压到 **4 步**（比 Turbo 8 步再少一半步数）；注意 PDD 加速 LoRA 自带固定 4 步 schedule，**需搭配 Base 模型（`qwenimage21`）使用，不能与 `qwenimage21-turbo` 叠加**。
   - **与自研 `QuantGemm` 协同**：LoRA 低秩旁路（`x @ A @ B * scale`）保持 FP16/BF16 计算并与 `QuantGemm` 主路输出相加，**无需重新量化 LoRA**，且在常驻 API 引擎中支持 **按请求热切换 LoRA**（无需重载主干大模型）。

2. **ControlNet 支持与性能权衡**：
   - 上游已原生支持 `-c <control.png> --control-scale <val>`（支持 Canny、Depth、Pose、Lineart、Scribble、HED、MLSD、Grayscale），可与 `-i` 编辑及 LoRA 叠加。
   - **注意**：ControlNet 用于**构图/姿态精准控制**而非加速——启用后会额外加载约 7.03 GB 的 `controlnet.ncnn.bin`，且按 [models.cpp](../qwenimage-ncnn-vulkan/src/models.cpp#L226-L240) 会自动关闭 Transformer Prefix KV Cache，单步开销会有所上升；后续同样可对 ControlNet 内的 `Gemm` 层应用 `QuantGemm` 压缩其显存占用。

3. **远期扩展：直接兼容 ComfyUI 现有 `int8_convrot.safetensors`**
   - 本机 `D:\project\comfyui\data\models` 已存在 `qwen_image_2.1_turbo_int8_convrot.safetensors` 与 `qwen3.5_9b_qwen_image_2.1_pe_i2i.int8_convrot.safetensors`。
   - 后续可在离线转换器中增加 `safetensors → ncnn QuantGemm` 直接转换路径（支持解析 `convrot` 旋转缩放或直接反量化再重打包），实现与 ComfyUI 生态的模型复用。

---

## 4. ncnn Vulkan 算子与 Shader 架构设计

### 4.1 自定义算子 `QuantGemm` 接入方式
不破坏上游 `ncnn` 子模块的核心代码，采用仓库现有的自定义 Layer 模式（参考 [dupup3d.cpp](../qwenimage-ncnn-vulkan/src/dupup3d.cpp) 与 [lora.cpp](../qwenimage-ncnn-vulkan/src/lora.cpp)）：

1. **Layer 注册**：在 `load_net()` 与 `load_transformer_blocks_net()` 中调用 `net.register_custom_layer("QuantGemm", ...)`。
2. **参数格式**：沿用 `Gemm` 的拓扑连接，仅在 `.ncnn.param` 中将目标层类型替换为 `QuantGemm`，附加量化元数据参数（`qtype`：`1=Q8_0, 2=Q4_0, 3=Q4_1`；`group_size=32`；`N`；`K`；`has_bias`）。
3. **权重加载**：利用 ncnn 的 `ModelBin` 配合 `use_mapped_model_loading = true`，直接零拷贝 mmap 读取打包后的量化权重与 scale 到 GPU `VkMat`（`storage_buffer`），极大缩短冷启动时间。
4. **与 LoRA 的协同**：LoRA 旁路（`x @ A @ B * scale`）保持 BF16/FP16 计算，与 `QuantGemm` 主路输出相加，**无需修改现有 LoRA safetensors 权重即可直接叠加**。

### 4.2 Vulkan Compute Shader 两阶段演进

#### Stage 1：Shared-Memory / Subgroup 反量化 GEMM（优先验证正确性与显存收益）
- **输入**：`A`（`M × K`, BF16/FP16 激活），`B_q`（`N × (K / G)` 分组量化权重，按 `uint32` 对齐打包读取以最大化合并访存）。
- **执行流程**：
  1. Workgroup 分块读取 `A` tile 到 Shared Memory。
  2. 线程按 `uint32` 一次读取 4 个 `int8`（`Q8_0`）或 8 个 `int4`（`Q4_0/Q4_1`），在寄存器内用位运算解包并乘以 `scale`（FP16/FP32）。
  3. 使用 Subgroup 规约 / 寄存器累加器完成 `M_tile × N_tile` 矩阵乘并写回 `C`。
- **预期效果**：在 `M` 较小（如 Text Encoder）或原本受限于 PCIe 溢出的场景，立竿见影实现显存减半/减到 1/3 与速度提升。

#### Stage 2：`VK_KHR_cooperative_matrix`（Tensor Core）融合反量化 GEMM（极致算力）
- 针对 RTX 4070 Ti SUPER（Ada Lovelace Tensor Core）及其他支持 `VK_KHR_cooperative_matrix` 的现代 GPU，提供两条演进路径：
  1. **FP16/BF16 CoopMat 反量化（W4A16/W8A16）**：从 Global Memory 协作加载压缩权重 `B_q` 到 Shared Memory，实时反量化为 `float16_t`/`bfloat16_t` `16×16` Tile，调用 `coopMatMulAdd`（FP32 累加）。
  2. **借鉴 `ggml-vulkan` 的 Int8 CoopMat MMQ（动态块量化激活 + Int8 Tensor Core）**：由于 DiT 推理属于大 `M`（1024×1024 下 `image_tokens = 4096`，等同于 LLM 长上下文 Prefill），可先将激活按 `K=32` 分组在线量化为 `Q8_1`（`int8` + `fp16 scale`），`Q4` 权重在寄存器/Shared Memory 中直接解包为 `int8`，喂入 **INT8 `VK_KHR_cooperative_matrix`（吞吐为 FP16 Tensor Core 的 2×）**，在 `int32` 累加器中乘以 `scale_a * scale_b` 还原为 `fp32`。

---

## 4.5 竞品调研：`stable-diffusion.cpp`（`ggml-vulkan`）的量化与优化方案

调研显示，`leejet/stable-diffusion.cpp` 已原生支持 **Qwen-Image-2.1 / Turbo**（以及 Unsloth 发布的 `Qwen-Image-2.1-Turbo-GGUF`），其底层复用 `llama.cpp` 的 **`ggml-vulkan`** 后端，在量化加速上有以下关键方案值得借鉴与对标：

| 维度 | `stable-diffusion.cpp` (`ggml-vulkan`) | `qwenimage-ncnn-vulkan`（当前上游） | 我们 Fork 后的差异化目标 |
| :--- | :--- | :--- | :--- |
| **量化格式** | 原生支持完整 GGUF 谱系（`Q4_0/Q4_1/Q8_0/Q4_K/Q5_K/Q6_K`），含 Unsloth Dynamic GGUF | 仅 BF16 | 新增 `Q8_0` + Diffusion-Aware Dynamic `Q4_1/Q4_0` |
| **Vulkan 量化加速核心** | **MMQ + Int8 Cooperative Matrix (`mul_mmq_cm1_funcs.glsl`)**：将 `Q4_K`/`Q8_0` 直接解包为 `int8` 走 Tensor Core，大 `M`（Prefill / DiT）提速显著，并对 `N` 维做 padding 消除内循环越界分支 | 仅 BF16 `cooperative_matrix` | 引入 `QuantGemm` + Stage 2 Int8/FP16 CoopMat 融合（且 Qwen 2.1 所有维度天然是 128 倍数，免 padding） |
| **DiT 架构级优化** | 通用计算图，同等 BF16 下比 ncnn 慢约 27%（RX9060XT：`5.31 s/it` vs `4.17 s/it`） | 深度定制 **Prefix KV Caching**（文本/参考图前缀只算一次，去噪步复用）+ 轻量图融合 | **保留 Prefix KV Cache 优势 + 叠加 Q4/Q8 CoopMat 量化**，力争做到 Vulkan 下综合速度与显存最优 |
| **服务化能力** | 自带 C API（`stable-diffusion.h`），支持 Vulkan/CUDA | 仅 CLI 单次进程 | 封装常驻显存 C ABI + Rust `napi-rs` + Bun API |

> **关键结论**：`ggml-vulkan` 的 `mul_mmq_cm1_funcs.glsl`（Int8 Cooperative Matrix MMQ）证明了在 Vulkan 上跑 Q4/Q8 量化 DiT 不仅能省显存，还能在大 `M` 矩阵乘上拿到接近 2× 的 Tensor Core 算力红利。把这套 **Int8 CoopMat 量化算子** 嫁接到 `qwenimage-ncnn-vulkan` 现有的 **Prefix KV Cache** 架构上，将是我们 Fork 方案最具含金量的技术组合。

---

## 5. 离线量化工具链设计

为坚持“零 Python 运行时依赖”原则，离线量化工具可选用 **Rust CLI**（位于独立工具目录 `tools/qwenimage-quantize/`，编译成单文件可执行程序，处理 14 GB 文件只需数秒且内存占用极低）：

- **输入**：原始 BF16 模型目录（`.ncnn.param` + `.ncnn.bin`）+ 量化策略配置（`q8_0` / `dynamic_q4`）。
- **处理流程**：
  1. 解析 `.ncnn.param` 与 `.ncnn.bin` 的二进制权重偏移（支持流式逐层处理，峰值内存 < 1 GB）。
  2. 按策略对目标 `Gemm` 层的 BF16 权重执行分组量化并按 Vulkan 友好的内存布局重排（如 `K` 维 tile 交错排布以优化 Shader 访存）。
  3. 同步计算每层量化前后的 **Cosine Similarity** 与 **SQNR / RMSE**，输出量化质量报告。
  4. 输出新的 `.ncnn.param` 与量化后的 `.ncnn.bin` 到 `models/qwenimage21-turbo-q8/` 或 `models/qwenimage21-turbo-q4/`。

---

## 6. 本地生图服务架构（C++ + Rust Addon + Bun，零 Python）

```mermaid
flowchart LR
    Client["LLM / Client\n(OpenAI / MiniMax SDK)"] -->|HTTP JSON / Multipart| Bun["Bun HTTP Server\n(Bun.serve)\nOpenAI & MiniMax 路由"]
    Bun -->|napi-rs AsyncTask| Rust["Rust Native Addon\n(napi-rs)\n任务队列 / 并发控制 / 零拷贝 Buffer"]
    Rust -->|C ABI FFI| Cpp["libqwenimage.dll\n(C++ 常驻引擎)\n模型常驻显存 / Vulkan 推理"]
    Cpp --> GPU["RTX 4070 Ti SUPER\n(Vulkan + QuantGemm)"]
```

### 6.1 C++ 核心层（`libqwenimage` C ABI）
在 `qwenimage-ncnn-vulkan/src/` 中新增 `c_api.h` / `c_api.cpp`，并将 CMake 拆分为核心静态/动态库 `qwenimage_core` + 现有 CLI `qwenimage-ncnn-vulkan`：
- **引擎常驻**：`qi_engine_create(const qi_config_t* cfg)` 一次性完成 Vulkan 初始化与模型常驻加载（支持按显存预算配置常驻策略：Q4 下全常驻，BF16 下按需 LRU 缓存）。
- **推理接口**：
  - `qi_generate(qi_engine_t*, const qi_gen_req_t*, qi_image_buf_t* out, qi_progress_cb)`
  - `qi_edit(qi_engine_t*, const qi_edit_req_t*, qi_image_buf_t* out, qi_progress_cb)`
- **内存输出**：直接返回内存中的 PNG / JPEG / WebP 字节数组（不再强制写临时磁盘文件），并提供 `qi_image_buf_free()`。
- **阶段耗时回传**：结构体返回 `text_encoder_ms` / `vision_ms` / `vae_encoder_ms` / `transformer_ms` / `vae_decoder_ms` / `total_ms`，供 API 响应头与监控日志使用。

### 6.2 Rust Addon 层（`napi-rs`）
- 使用 `napi-rs` 编译为 `.node` 原生插件，由 Bun 直接 `import`。
- **单 GPU 串行/优先级队列**：在 Rust 侧维护专用推理工作线程（`tokio::sync::mpsc` / dedicated OS thread），避免多线程同时争抢 Vulkan Context 导致 OOM，同时保证 **完全不阻塞 Bun 事件循环**。
- **零拷贝返回**：将 C++ 返回的编码后图像字节封装为 JS `Buffer` 返回给 Bun。

### 6.3 Bun HTTP API 层（`Bun.serve`）
严格遵循国际标准 **OpenAI Images API**（统一单套协议，支持纯文生图与 1–10 张多参考图编辑），并提供内置 Studio WebUI 后台：

| 标准 | 端点 | 核心能力映射 |
| :--- | :--- | :--- |
| **OpenAI Images API（统一 JSON）** | `POST /v1/images/generations` | `prompt`、`size`、`n`、`response_format`（`b64_json` / `url`）、`output_format`（`png`/`jpeg`/`webp`）、以及可选 **`images: string[]`（1–10 张 Base64 / Data URL / HTTP URL 多图引用编辑）** |
| **OpenAI Images Edit（Multipart）** | `POST /v1/images/edits` | 标准 Multipart 上传 1–10 张参考图（`image` / `image[]`）+ `prompt` + `size` |
| **Studio WebUI 与运维** | `GET /`、`GET /api/history`、`GET /health`、`GET /v1/models` | 可视化创作、作品库（Prompt/耗时/Seed 检索）、队列深度与健康检查 |

---

## 7. 分阶段里程碑与验收指标

| 阶段 | 核心交付物 | 验收指标 |
| :--- | :--- | :--- |
| **Phase 0：BF16 基线 Profiling**（当前） | 实测 Turbo 文生图（512 / 1024）与图像编辑（1024）耗时、显存峰值、`low_vram` 触发情况、LoRA 兼容性 | 产出一份完整基线报告，明确对比 ComfyUI（~40s）的瓶颈所在 |
| **Phase 1：C ABI + Rust Addon + Bun API** | 拆分 `libqwenimage` 常驻库 + `napi-rs` 插件 + OpenAI/MiniMax 接口 | 连续 10 次请求无冷启动开销、无显存泄漏、OpenAI/MiniMax SDK 直接调通 |
| **Phase 2：W8A16 (`Q8_0`) 量化上线** | Rust 离线量化工具 + `QuantGemm` Layer + Stage 1 Vulkan Shader | 体积缩减至 ~16 GB；单模型 100% 驻留显存不走 PCIe；SSIM/视觉画质与 BF16 几乎无肉眼差异 |
| **Phase 3：Dynamic Q4 + CoopMat 融合优化** | 分层动态 Q4（`Q4_1`/`Q4_0` + 首尾 Q8 + Input/Output BF16）+ `VK_KHR_cooperative_matrix` Shader | 总显存压至 **≤ 11 GB（全链路常驻）**；1024×1024 Turbo 8 步推理速度显著超越 BF16 基线 |
| **Phase 4：生态扩展（可选）** | 直接转换/加载 ComfyUI `int8_convrot.safetensors`、多模型热切换（Turbo / Base / LoRA） | 免重复下载大权重，支持 API 按请求动态挂载 LoRA |

---

## 8. 附录：BF16 基线实测记录（2026-12-01 完成）

完整实测日志与硬件探测报告详见 [bf16-profiling-report.md](bf16-profiling-report.md)。核心基线数据如下（RTX 4070 Ti SUPER 16 GB / 24 GB RAM / Turbo 8 步）：

| 场景 | 分辨率 | 纯 GPU 计算合计 | 端到端 WallTime | 模型加载/卸载开销 | Peak VRAM | 关键瓶颈 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 文生图（冷） | 1024×1024 | **28.42 s** *(DiT 2.98 s/it)* | 172.43 s | 144.01 s (83.5%) | 15,604 MiB | 27 GB BF16 权重反复加载 |
| 文生图（热） | 1024×1024 | **28.73 s** *(DiT 2.96 s/it)* | 149.26 s | 120.53 s (80.7%) | 15,476 MiB | 27 GB > 24 GB RAM，OS 缓存无法共驻 |
| 文生图 | 512×512 | **10.13 s** *(DiT 0.85 s/it)* | 130.85 s | 120.72 s (92.3%) | 14,906 MiB | 92% 时间耗在冷加载 |
| 图像编辑 | 1024×1024 | **48.16 s** *(DiT 5.16 s/it)* | 185.52 s | 137.36 s (74.0%) | 15,844 MiB | **2071 MB Prefix KV Cache 溢出到 Host RAM** |
| ComfyUI LoRA | 512×512 | — | 0.56 s (Exit 2) | — | 963 MiB | 键名不匹配 `lora.cpp` 目标层，需扩展映射 |

> **硬件确认**：RTX 4070 Ti SUPER 在 Vulkan 下原生支持 `int8-cm=16x16x32` 与 `fp8-cm=16x16x32`（2× `bf16-cm=16x16x16`），实测彻底验证了 **Dynamic Q4/Q8 量化 + 常驻 C ABI 引擎** 的最高优先级。
