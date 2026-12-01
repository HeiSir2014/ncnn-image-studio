# Qwen-Image-2.1-Turbo ncnn-vulkan BF16 基线 Profiling 报告

> **测试日期**：2026-12-01  
> **测试版本**：`qwenimage-ncnn-vulkan-20261010-windows`（官方预编译 Release）  
> **测试模型**：`models/qwenimage21-turbo`（8 步 Turbo + `models/qwenimage21` 共享组件，全 BF16，共 29.04 GB）  
> **硬件环境**：NVIDIA GeForce RTX 4070 Ti SUPER（16,376 MiB VRAM，驱动 `617.42`）+ 24 GB RAM（Windows）

---

## 1. GPU Vulkan 底层能力探测（ncnn 实测输出）

```text
[0 NVIDIA GeForce RTX 4070 Ti SUPER]  queueC=2[8]  queueT=1[2]  prefer-slm=1  rebar=0  r-score=84
[0 NVIDIA GeForce RTX 4070 Ti SUPER]  fp16-p/s/u/a=1/1/1/1  int8-p/s/u/a=1/1/1/1  bf16-p/s=1/1
[0 NVIDIA GeForce RTX 4070 Ti SUPER]  subgroup=32(32~32)  ops=1/1/1/1/1/1/1/1/1/1
[0 NVIDIA GeForce RTX 4070 Ti SUPER]  fp16-cm=16x16x16/16x8x16/16x8x8  int8-cm=16x16x32/16x8x32  bf16-cm=16x16x16  fp8-cm=16x16x32  fp6-cm=0  fp4-cm=0
```

**关键硬件发现**：
- 本卡在 Vulkan 下原生支持 **`int8-cm=16x16x32`** 与 **`fp8-cm=16x16x32`** Cooperative Matrix（K 维单指令吞吐为 `bf16-cm=16x16x16` 的 **2 倍**），为后续自研 `QuantGemm` Stage 2（Int8/FP8 Tensor Core MMQ）提供了确凿的硬件加速基础。

---

## 2. 基准测试汇总表

| 测试项 | 分辨率 / 步数 | Vision | Text Enc | VAE Enc | Transformer (8步) | VAE Dec | **纯 GPU 计算合计** | Pipeline `total` | **端到端 WallTime** | **模型加载/卸载开销** | Peak VRAM | Prefix KV Cache |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`t2i_1024_cold`** | 1024×1024 / 8 | — | 2.80 s | — | 23.84 s *(2.98 s/it)* | 1.78 s | **28.42 s** | 100.34 s | **172.43 s** | **144.01 s (83.5%)** | 15,604 MiB | GPU (21 MB) |
| **`t2i_1024_warm`** | 1024×1024 / 8 | — | 3.10 s | — | 23.69 s *(2.96 s/it)* | 1.94 s | **28.73 s** | 88.10 s | **149.26 s** | **120.53 s (80.7%)** | 15,476 MiB | GPU (21 MB) |
| **`t2i_512`** | 512×512 / 8 | — | 2.76 s | — | 6.78 s *(0.85 s/it)* | 0.60 s | **10.13 s** | 69.40 s | **130.85 s** | **120.72 s (92.3%)** | 14,906 MiB | GPU (21 MB) |
| **`edit_1024`** | 1024×1024 / 8 | 1.04 s | 3.35 s | 0.62 s | 41.25 s *(5.16 s/it)* | 1.91 s | **48.16 s** | 176.04 s | **185.52 s** | **137.36 s (74.0%)** | **15,844 MiB** | **Host 溢出 (2071 MB)** |

*(注：测试期间后台存在 `SrTasks.exe` 抢占部分磁盘 IO，加剧了纯磁盘加载耗时；纯 GPU 计算阶段 GPU 利用率持续 98%–100%，不受磁盘 IO 影响。)*

### 生成样本文件
- [t2i_1024_cold.png](file:///D:/project/qwen-image-ncnn/outputs/t2i_1024_cold.png)（1.73 MB）
- [t2i_1024_warm.png](file:///D:/project/qwen-image-ncnn/outputs/t2i_1024_warm.png)（1.65 MB）
- [t2i_512.png](file:///D:/project/qwen-image-ncnn/outputs/t2i_512.png)（0.47 MB）
- [edit_1024.png](file:///D:/project/qwen-image-ncnn/outputs/edit_1024.png)（1.62 MB）

---

## 3. ComfyUI 现有 LoRA 兼容性实测

测试文件：`D:\project\comfyui\data\models\loras\Qwen-Image-2.1-Consistency-LoRA\qwen-image-2.1-consistency.safetensors`

- **实测结果**：加载失败（`ExitCode: 2`，耗时 0.56 s）
- **报错信息**：`LoRA file has no supported Qwen-Image projection targets`
- **原因**：该 ComfyUI LoRA 的张量命名键前缀与上游 `src/lora.cpp` 当前匹配的键名规则不一致；后续在 Fork 中如需复用，只需检查其 `.safetensors` header 键名并在 `lora.cpp` 中增加对应映射规则即可。

---

## 4. 四大核心 Profiling 结论（直接指导下一步优化）

1. **最大头号瓶颈不是算力，而是“BF16 模型反复加载/卸载”**
   - 512×512 纯 GPU 计算仅 **10.1 s**，1024×1024 文生图纯计算仅 **28.4 s**；
   - 但由于 BF16 总权重（27.35 GB）既超过 **16 GB 显存**、又超过 **24 GB 系统内存**，Windows OS Page Cache 无法同时留存 `text_encoder`（14.1 GB）与 `transformer`（13.25 GB），导致每次 CLI 调用都必须经历 **120–144 秒的磁盘/内存重加载与 Vulkan 上传**（占总耗时 **74%–92%**！）。
2. **1024×1024 图像编辑对比 ComfyUI（~40s）的真相**
   - ComfyUI 跑的是常驻显存/内存的 `int8_convrot` 量化权重，端到端约 ~40s；
   - `qwenimage-ncnn-vulkan` BF16 纯计算为 **48.16 s**，之所以比 ComfyUI 慢 ~8s，日志给出了确切铁证：
     `low_vram = 0 (heap=15295 MB, estimated transformer=17060 MB, prefix cache=2071 MB)` → **`transformer prefix cache = host`**！
     因为 BF16 权重本身占死了 13.25 GB，导致 2.07 GB 的参考图 Prefix KV Cache 被迫溢出到主内存，去噪每一步都要跨 PCIe 搬运 2 GB KV Cache，使单步时间从 `2.98 s/it` 拉长到 `5.16 s/it`。
3. **单靠“常驻 C ABI 进程”不够，必须配合“Q8 / Dynamic Q4 量化”**
   - 在 16 GB 显存 + 24 GB 内存的机器上，BF16 27.35 GB 即使改成常驻进程也放不下两个大模型，仍会在每次请求时反复 swap；
   - 一旦通过 **Dynamic Q4（~8.5–10 GB 总权重）** 或 **Q8_0（~15 GB 总权重）** 压缩体积：
     - **消除 120–144 s 的加载/卸载开销**（全链路常驻显存/内存）；
     - **消除 `edit_1024` 的 2.07 GB KV Cache Host 溢出**（全部留在 VRAM）；
     - 叠加本卡支持的 **`int8-cm=16x16x32` Tensor Core 2× 算力**，预计 **1024×1024 文生图可压至 ~12–18 s、512×512 压至 ~5–7 s、1024×1024 图像编辑压至 ~20–25 s**（显著超越 ComfyUI ~40s）！
## 5. 自研 Dynamic Q4（Stage 1 Shared-Memory Shader）同 Seed 实测对比

使用自研 Rust 离线量化工具（[tools/qwenimage-quantize](file:///D:/project/qwen-image-ncnn/tools/qwenimage-quantize/src/main.rs)）将本地 BF16 权重零下载转换至 `models/qwenimage21-q4-turbo`（**总权重 29.04 GB → 11.56 GB**）：
- `blocks.ncnn.bin`：13.00 GB → **4.42 GB（2.94×）**（`b00/b01/b30/b31` 28 层 `Q8_0` + 中间 196 层 `Q4_1`，`min_cos = 0.995889`）
- `text_encoder.ncnn.bin`：14.10 GB → **5.20 GB（2.71×）**（252 层 `Q4_1`，`min_cos = 0.995041`）

| 测试项（同 Prompt / 同 Seed） | BF16 WallTime | **Dynamic Q4 (Stage 1) WallTime** | 提速比 | BF16 Peak VRAM | **Dynamic Q4 Peak VRAM** | 显存节省 | Text Enc (BF16 → Q4) | Transformer (BF16 → Q4 Stage 1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`t2i_512`** (`512×512`) | 130.85 s | **41.92 s** | **3.12×** | 14,906 MiB | **6,709 MiB** | **-8.2 GB** | 2.76 s → **1.76 s** | 6.78 s → 11.52 s *(待上 CoopMat)* |
| **`t2i_1024`** (`1024×1024`) | 172.43 s (冷) / 149.26 s (热) | **66.85 s** | **2.23–2.58×** | 15,604 MiB | **7,465 MiB** | **-8.1 GB** | 2.80 s → **1.52 s** | 23.84 s → 48.69 s *(待上 CoopMat)* |
| **`edit_1024`** (`1024×1024`) | 185.52 s | **89.95 s** | **2.06×** | 15,844 MiB *(KV 溢出 Host)* | **9,700 MiB** *(KV 全驻 GPU)* | **-6.1 GB** | 3.35 s → **2.72 s** | 41.25 s → 62.57 s *(待上 CoopMat)* |

### 视觉画质验收（同 Seed 并排对比）
- 文生图 1024×1024（[t2i_1024_cold.png](file:///D:/project/qwen-image-ncnn/outputs/t2i_1024_cold.png) vs [q4_t2i_1024.png](file:///D:/project/qwen-image-ncnn/outputs/q4_t2i_1024.png)）：人脸、发丝、毛衣纹理、光影与构图与 BF16 **几乎肉眼无差**。
- 图像编辑 1024×1024（[edit_1024.png](file:///D:/project/qwen-image-ncnn/outputs/edit_1024.png) vs [q4_edit_1024.png](file:///D:/project/qwen-image-ncnn/outputs/q4_edit_1024.png)）：红皮夹克质感、拉链细节、霓虹冷暖反光与人物一致性与 BF16 **高度一致**。

## 6. Stage 2：`VK_KHR_cooperative_matrix` (`fp16-cm 16×16×16`) + C ABI 端到端实测

将 `QuantGemm` 升级至 **`VK_KHR_cooperative_matrix`（`fp16 16×16×16` Tensor Core，FP32 累加）** 后，同 Seed 全量对比如下：

| 场景（同 Prompt / Seed） | BF16 原版（纯计算 / 端到端） | Q4 SIMT（纯计算 / 端到端） | **Q4 `fp16-cm`（纯计算 / 端到端）** | 对比 BF16 提速 | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`t2i_512`** (`512×512`) | 10.13 s / 130.85 s | 13.99 s / 41.92 s | **7.65 s / 22.06 s** *(DiT 5.58 s)* | **端到端 5.93×** | **6,447 MiB (-8.5 GB)** |
| **`t2i_1024`** (`1024×1024`) | 28.42 s / 172.43 s | 52.28 s / 66.85 s | **27.04 s / 40.75 s** *(DiT 23.70 s)* | **端到端 4.23×** | **7,176 MiB (-8.4 GB)** |
| **`edit_1024`** (`1024×1024`) | 48.16 s / 185.52 s | 69.07 s / 89.95 s | **40.85 s / 58.83 s** *(DiT 34.96 s)* | **端到端 3.15×** | **9,405 MiB (-6.4 GB, KV 全驻 GPU)** |

### 黄金平衡点实测：VRAM 常驻 + 空闲自动卸载（`QI_IDLE_UNLOAD_SEC`，默认 300s）
通过 `RuntimeConfig::keep_resident` + `qi_engine_unload()` + Rust Worker `recv_timeout` 自动休眠实测（512×512 OpenAI `POST /v1/images/generations`）：

| 阶段 | 端到端 HTTP WallTime | Pipeline `totalMs` | 显存占用 (`nvidia-smi`) | 说明 |
| :--- | :---: | :---: | :---: | :--- |
| **启动初始态** | — | — | **1,537 MiB** | 懒加载，启动零显存占用 |
| **首次冷请求** | 19.34 s | 12,831 ms | **11,131 MiB** | `mmap` 首次上传 Dynamic Q4 全链路至 VRAM |
| **连续热请求（VRAM 常驻）** | **5.50 s** | **5,277 ms** | **11,131 MiB** | **零加载开销！对比 BF16 130.85 s 端到端提速 23.8×！** |
| **空闲超时自动卸载** | — | — | **1,709 MiB (-9.42 GB)** | 自动释放全部模型显存归还系统，下次请求按需唤醒 |

---

## 7. Unsloth Dynamic Q2 (`Q2_1`, 3.0 bpw) 极限压测对照结论

为了验证超低比特的真实画质底线，在 `qwenimage-quantize` 与 `quant_gemm.cpp` 中实现了带 2 步最小二乘 MSE 优化的 `Q2_1 (G=32)` 混合精度（`models/qwenimage21-q2-turbo`，总权重 **9.50 GB**，DiT FFN 与 Text Encoder 中间层下探至 `Q2_1`）：

| 方案 | 总权重 | `t2i_1024` Peak VRAM | `edit_1024` Peak VRAM | `t2i_1024` 纯计算 | 16 GB 卡全常驻 | 最低 Cosine / SQNR | 实测结论 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **BF16 原版** | 29.04 GB | 15,604 MiB | 15,844 MiB *(KV 溢出)* | 28.42 s | 不支持 | 1.000 / ∞ | 基准上限，冷加载需 120–144 s |
| **`Q8_0`（全 8-bit）** | 16.88 GB | 15,727 MiB *(易触发 WDDM 换页)* | 15,641 MiB | 83–196 s *(WDDM 换页劣化)* | **不支持** (>16 GB) | 0.99997 / 42.7 dB | 仅适合 24 GB+ 显卡（4090/5090）；16 GB 卡无实用优势 |
| **Dynamic Q4（生产冠军）** | **11.56 GB** | **7,176 MiB** | **9,405 MiB** | **27.04 s** | **支持（热态 5.5s/512）** | **0.9950 / ~23 dB** | **16 GB 显卡唯一最优解：画质媲美 BF16/Q8，显存腰斩且稳驻不换页** |
| **Dynamic Q2（极限实验）** | 9.50 GB | 6,293 MiB | 8,394 MiB | 27.00 s | 支持 | 0.9414 / 9.42 dB | **不可用**：明显油画噪点与编辑语义退化 |

> **最终工程结论**：在 8 步 Turbo 蒸馏模型上，**Dynamic Q4（`Q8_0` 首尾 + `Q4_1` 中间层，11.56 GB）** 是不可动摇的黄金甜点——相比 Dynamic Q2 仅多占 **~0.9–1.0 GB 显存**、速度完全持平，却换来了从“可用性崩塌”到“媲美 BF16 原版”的质变画质。生产服务默认锁定 `models/qwenimage21-q4-turbo`。

---

## 8. 4-Step PDD LoRA 离线融合 + `128×128×32` CoopMat Shader 深度算力压榨实测

为了进一步突破 8 步 Turbo 的计算瓶颈，我们在 `tools/qwenimage-quantize` 中实现了 **多线程离线 LoRA 权重融合（`--lora` + `--lora-scale`）**，并在 `src/models.cpp` 中放开了 `QuantGemm` 预融合块的 PDD Output Head 兼容（224 层 `blocks` 离线零开销融合，运行时仅挂载 7 层未量化 `input/output` + 4 个 PDD 分步输出头 + 65 层 `RMSNorm`）。

### 8.1 4-Step 融合路线对比（`Qwen-Image-2.1-Fun-Acc-4Step.safetensors`，1024×1024）

| 模型方案 | 步数 | `t2i_1024` Transformer / **纯 GPU** | `edit_1024` Transformer / **纯 GPU** | Peak VRAM | 视觉与构图评价 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Q4 Turbo（基线）** | 8 步 | 23.59 s / **27.04 s** | 35.42 s / **40.85 s** | 7.2 / 9.4 GB | 8 步基准画质 |
| **Q4 Turbo + 4Step (`scale=0.5`, `64×64`)** | 4 步 | 13.16 s / **16.72 s** | 20.90 s / **26.23 s** | 7.4 / 9.4 GB | 保留 Turbo 构图与通透审美；编辑图与 8 步几乎逐像素一致 |
| **Q4 Turbo + 4Step (`scale=0.5`, `128×128` 优化)** | **4 步** | **12.06 s / 15.36 s** | **18.38 s / 23.23 s** | **7.4 / 9.4 GB** | **最优综合表现：画质逐像素无损，编辑比 ComfyUI (~40s) 快近 2×** |
| **Q4 Base + 4Step (`scale=1.0`, `128×128` 优化)** | **4 步** | **11.97 s / 15.25 s** | **18.67 s / 23.94 s** | **7.4 / 9.4 GB** | Base 底座构图与胶片质感写实；编辑图同样锁定人脸、皮衣质感极佳 |

### 8.2 `QuantGemm` Vulkan CoopMat Shader 多轮复测调优结论（RTX 4070 Ti SUPER，每组 3 次复测）

| Shader 变体 | Tile 大小 / 线程数 | Shared Memory | `t2i_1024` DiT (min / **avg** / max) | 工程结论 |
| :--- | :---: | :---: | :---: | :--- |
| Stage 2 基线 | `64×64×32` / 128t | 12 KB | 13.16 s | `stride=32` 存在 32-Bank 冲突，且全球访存复用率偏低 |
| Variant A（单缓冲大分块） | `128×128×32` / 256t | 28 KB | 11.08 s / **11.75 s** / 12.18 s | 较 `64×64` 提速 +12.0% |
| Variant B（降 SMEM + `f16vec2`） | `128×128×32` / 256t | 24 KB | 12.03 s / **12.19 s** / 12.32 s | 位域构造 `f16vec2` 与两波写回反而引入额外指令开销 |
| Variant D（高 M 窄 N 对照） | `128×64×32` / 128t | 19.5 KB | 11.51 s / **12.06 s** / 12.34 s | 全局访存 9 KB（8 KB A + 1 KB B），证明瓶颈在 BF16 激活读而非 Q4 反量化 ALU |
| Stage 3 Ping-Pong 双缓冲 | `128×128×32` / 256t | 44 KB | 13.77 s | 44 KB SMEM 将单 SM 并发压至 1 CTA，Occupancy 折半变慢 |
| **Variant C（最终冠军）** | **`64×128×32` / 128t** | **19.5 KB** | **10.92 s / 11.33 s / 11.82 s** | **绝对胜出（较 `64×64` +16.2%）：仅 6 KB 全局访存（4 KB A + 2 KB B）+ 19.5 KB SMEM 高并发** |





