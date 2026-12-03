# BiRefNet_dynamic ncnn Vulkan GPU 推理调研与集群交接文档

> **目标读者**：`ncnn-image-studio` GPU 算力集群开发 / 集成团队  
> **日期**：2026-12-03  
> **推荐落地规格**：`ZhengPeng7/BiRefNet_dynamic` · **共享单份骨干 FP16（总计 474 MB）** · `ncnn` Vulkan GPU 原生推理（含自研 `VulkanMatMul` / `VulkanExpandDims` / `VulkanDeformableConv2D` + BF16/FP16 Cooperative Matrix）  
> **ncnn 版本要求**：**直接使用原版 `Tencent/ncnn`（`master` ≥ `bc047d88c`），零源码改动**

---

## 1. 背景与技术选型结论

### 1.1 为什么放弃浏览器端 ONNX/WASM 与轻量模型？

在对复杂背景实拍图（含杂乱货架、纸箱、塑料袋背景及细密毛绒边缘）的实测中，我们对比了 4 条路线：

| 路线 | 模型 | 体积 | 抠图质量（复杂货架背景） | 速度 / 问题 | 结论 |
| :--- | :--- | ---: | :--- | :--- | :--- |
| 浏览器 `onnxruntime-web` | `ORMBG` INT8 | 45 MB | 差（背景大片灰斑残留） | WASM 慢且画质不可用 | 废弃 |
| 浏览器 `onnxruntime-web` | `BiRefNet_lite` FP16 | 214 MB + 25 MB ORT | 中（底部纸箱误保留为前景） | 弱 GPU/无 WebGPU 体验差 | 已从线上移除 |
| `ncnn WASM SIMD128` | `BiRefNet_lite` FP16 | 154 MB + 3.2 MB wasm | 中（底部纸箱误保留） | 单线程 8.08 s（无 COOP/COEP） | 仅保留调研结论，不集成前端 |
| **GPU 集群 `ncnn Vulkan`** | **`BiRefNet_dynamic`（共享骨干 FP16）** | **474 MB（417M + 57M）** | **优（复杂背景 100% 干净去除，细密绒边/发丝完整）** | **RTX 4070 Ti SUPER 165 ms 纯推理 / 211 ms 端到端（自研 3 个 Vulkan 算子 + CoopMat）；Apple M4 1.99 s** | **最终选型** |

### 1.2 为什么只保留「共享骨干 FP16（474 MB）」而非 INT8？

- **原始 `BiRefNet_dynamic` 为什么有 1.6 GB（FP32）/ 855 MB（FP16）？**  
  `BiRefNet.forward_enc()` 对同一张输入图调用了两次 `self.bb`（原分辨率 `512×768` + 半分辨率 `256×384`）。直接 `torch.jit.trace` 会把 215M 的 Swin-Large 骨干权重在 `.bin` 中重复写两遍。
- **共享骨干拆分后**：
  - 将 Swin 4 个 stage 的 `attn_mask` 外置为输入，使 `bb_full`（`512×768`）与 `bb_half`（`256×384`）生成的权重 `.bin` **逐字节 100% 一致（`cmp` 通过）**。
  - 磁盘与内存只存 **1 份共享骨干权重（417 MB）+ 1 份原生解码器权重（57 MB）= 474 MB**，PyTorch 数值误差 `max_abs_diff = 0.00e+00`。
- **为什么在 GPU 上选 FP16 而不是 INT8？**
  - 实测 Apple M4 Vulkan GPU 上：共享骨干 **FP16（474 MB）为 `1,995 ms`（1.99 s）**，比 **INT8 骨干 + FP16 解码（279 MB，`2,679 ms`）更快 ~26%**（GPU 上 FP16 吞吐原生最高，无反量化开销），且无量化精度漂移（与 CPU FP32 的 `mean_abs_diff` 仅 `0.0506`）。

---

## 2. `ncnn` 依赖与编译指南

- **零源码改动**：修复 `birefnet.py` 单窗口 `B_ == 1` 的 3D+3D 广播后，`BiRefNet_dynamic` 在**原版上游 `Tencent/ncnn`（`master` ≥ `bc047d88c`）**上即可 100% 原生无损跑通，无需维护自定义 `ncnn` fork。
- **Linux / Windows x86_64 独立 GPU 集群（全链路 100% GPU，无 CPU 回退）**：
  - 上游原版 `ncnn` 缺失 `MatMul`（Swin 骨干 48+48=96 层）、`DeformableConv2D`（解码器 20 层）与 `ExpandDims`（7 层）的 Vulkan Shader，直接运行会触发 **116 次 GPU↔CPU 往返同步**（RTX 4070 Ti SUPER 上需 `2,358 ms`）。
  - 本项目在应用层 [birefnet_vulkan_ops.cpp](../qwenimage-ncnn-vulkan/src/birefnet_vulkan_ops.cpp) 中通过 `register_custom_layer` 零侵入覆写了上述 3 个 Vulkan 算子（`16×16` Shared-Memory 分块 `VulkanMatMul`、零拷贝 `VulkanExpandDims`、2-Pass GPU `VulkanDeformableConv2D` + 全局 SPIR-V 缓存），并结合 **Swin 骨干 BF16 存储 + `VK_KHR_cooperative_matrix`**（消除 FP16 激活溢出）与 **解码器 FP16 存储 + Cooperative Matrix**，将纯推理耗时从 `2,358 ms` 压降至 **`165.4 ms`（提速 14.3×）**，全程**零改动上游 `ncnn` 源码**。
- **ARM64 / Apple Silicon 本机开发与边缘部署**：上游暂缺 `arm/deformableconv2d_arm.cpp`，已在参考实现 `birefnet_split_cli.cpp` 中通过应用层 `net_dec.register_custom_layer("DeformableConv2D", FastDeformableConv2D_layer_creator)`（受 `#if defined(__aarch64__) || defined(__arm__)` 保护）直接覆盖内置算子——macOS 走 Apple Accelerate AMX `cblas_sgemm`（解码器耗时从 916 ms 降至 **479.5 ms**），Linux/Android ARM64 走分块 im2col + OpenMP SGEMM，x86_64 自动跳过走内置 AVX2/FMA，全程**零改动 `ncnn` 源码**。

### 2.1 Linux GPU 集群（NVIDIA / AMD Vulkan）编译命令

```bash
git clone https://github.com/Tencent/ncnn.git
cd ncnn
git submodule update --init

mkdir -p build-vulkan && cd build-vulkan
cmake .. \
  -DCMAKE_BUILD_TYPE=Release \
  -DNCNN_VULKAN=ON \
  -DNCNN_OPENMP=ON \
  -DNCNN_BUILD_TOOLS=ON \
  -DNCNN_BUILD_EXAMPLES=OFF \
  -DNCNN_BUILD_BENCHMARK=OFF \
  -DNCNN_BUILD_TESTS=OFF
cmake --build . --target ncnn -j$(nproc)
```

> **macOS（Apple Silicon）编译补充**：需先 `brew install libomp`，并传入 `-DOpenMP_C_FLAGS="-Xpreprocessor -fopenmp -I/opt/homebrew/opt/libomp/include"`、`-DOpenMP_CXX_FLAGS=...`、`-DOpenMP_omp_LIBRARY=/opt/homebrew/opt/libomp/lib/libomp.dylib` 与 MoltenVK 路径。

---

## 3. 模型转换全流程（PyTorch → `pnnx` → `ncnn` 共享骨干 FP16）

### 3.1 核心避坑清单（必读）

1. **禁止走 ONNX → pnnx**：ONNX 导出会把 `torchvision.ops.deform_conv2d` 拆解为 80 个 `GatherND` 节点，`pnnx`/`ncnn` 均不支持。必须直接 **PyTorch `torch.jit.trace` → `pnnx`**，保留 `torchvision::deform_conv2d` 节点。
2. **禁止直接从 HuggingFace 缓存路径 import `birefnet.py`**：HF 缓存目录名含纯数字前缀的 git SHA（如 `28030604...`），会导致 `torch.jit.load` 报 `expected newline but found 'number'`。需先将 `birefnet.py` 和 `BiRefNet_config.py` 复制到纯英文包目录（如 `birefnet_pkg/`）再 import。
3. **加载权重后必须 `model.float().eval()`**：`ZhengPeng7/BiRefNet_dynamic` 的 `model.safetensors` 权重为 FP16，CPU trace 时不转 FP32 会报 `Input type (float) and bias type (c10::Half)`。
4. **`ncnn` 4D 张量上限适配（`birefnet.py` 必打补丁，零权重改动、`B=1` 逐位等价）**：
   - `window_partition` / `window_reverse`：将 6D `view(B, H//ws, ws, W//ws, ws, C)` 改写为严格 `<= 4D` 的 `reshape + permute`；
   - `WindowAttention`：将 5D `qkv.reshape(B_, N, 3, num_heads, C//num_heads)` 改为 4D 拆分；且当单窗口 `B_ == 1`（如 `256×384` Stage 4）时用 `attn + mask`（3D+3D 合法广播）代替 `attn + mask.unsqueeze(1)`，避免 `pnnx` 把 `attn` 压成 3D 而把 `mask` 留成 4D 触发非法 `3D(c=48)+4D(c=1)` Vulkan 崩溃与注意力头截断；
   - `PatchMerging`：用 `Slice` / 4D `reshape` 替代高维索引；
   - `BasicLayer`：将 `attn_mask` 外置为前向输入（`[nW, ws*ws, ws*ws]`），同时避免 `masked_fill_` 动态算子并让双尺度彻底共享 `.bin`；
   - `image2patches`：用 4D `reshape + permute` 替代 `einops.rearrange` 6D 变换。
5. **20 个 `torchvision.deform_conv2d` 转原生 `DeformableConv2D`**：
   - `pnnx` 输出的 `dyn_dec.ncnn.param` 中，20 个可变卷积为自定义节点 `torchvision.deform_conv2d` + 关联的 `MemoryData`（权重与偏置）。
   - 使用 `patch_deform_to_native` 工具将其静态折叠为 `ncnn` 原生 `DeformableConv2D` 层（丢弃 22 个辅助 `MemoryData` 层，合并对应权重字节流），使模型 100% 原生无自定义算子。
6. **关于 `ncnnoptimize` / `ncnn2int8` 的已知坑**：上游工具在重写 `Slice` 层时会丢失 `-23302=...`（axes）属性导致运行时段错误；本方案直接使用 `pnnx`（默认 `fp16=1`）导出的共享骨干与 `patch_deform_to_native` 产出的解码器，**完全不经过 `ncnnoptimize` / `ncnn2int8`**，既免踩坑又保持最高 GPU FP16 速度。

### 3.2 产物清单（474 MB 完整推理包）

模型目录默认位于 `models/birefnet-dynamic/`（可通过环境变量 `QI_CUTOUT_MODEL_DIR` 自定义）：

| 文件 | 大小 | 说明 |
| :--- | ---: | :--- |
| `dyn_bb_full.ncnn.param` | 102 KB | Swin-Large 骨干网络图（`512×768` 输入 + 4 个 `attn_mask`） |
| `dyn_bb_half.ncnn.param` | 100 KB | Swin-Large 骨干网络图（`256×384` 输入 + 4 个 `attn_mask`） |
| **`dyn_bb_shared_fp16.bin`** | **417 MB** | **单份共享 FP16 骨干权重（`bb_full` 与 `bb_half` 共用同一文件/内存块）** |
| `dyn_dec_native_fp32.param` | 21 KB | 融合头 + 原生 `DeformableConv2D` 解码器网络图（240 层） |
| **`dyn_dec_native_fp32.bin`** | **57 MB** | **解码器权重** |

配套复现与 C++ 参考源码（同级 `ncnn_test/` 目录）：
- `birefnet_pkg/birefnet.py`：已打好 4D 补丁的 BiRefNet 源码；
- `export_dynamic_split.py`：从 HF `ZhengPeng7/BiRefNet_dynamic` 一键导出 3 个 TorchScript；
- `patch_deform_to_native.cpp`：`torchvision.deform_conv2d` → 原生 `DeformableConv2D` 转换器；
- `birefnet_split_cli.cpp`：完整的 Vulkan GPU / CPU 共享骨干 C++ 推理参考实现。

### 3.3 从零重导出命令（集群侧如需更换分辨率如 `1024×1024`）

```bash
# 1. 导出 3 个 TorchScript（默认 512x768；改分辨率时同步调整 make_attn_masks 与下述 pnnx inputshape）
uv run --with torch --with torchvision --with timm --with safetensors \
  --with huggingface_hub --with kornia --with einops --with transformers --with numpy \
  python3 export_dynamic_split.py

# 2. pnnx 转换（fp16=1 默认开启）
cd split_dyn
uv run --with pnnx pnnx dyn_bb_full.pt \
  'inputshape=[1,3,512,768],[176,144,144],[48,144,144],[12,144,144],[4,144,144]'
uv run --with pnnx pnnx dyn_bb_half.pt \
  'inputshape=[1,3,256,384],[48,144,144],[12,144,144],[4,144,144],[1,144,144]'
uv run --with pnnx pnnx dyn_dec.pt \
  'inputshape=[1,3,512,768],[1,192,128,192],[1,384,64,96],[1,768,32,48],[1,1536,16,24],[1,192,64,96],[1,384,32,48],[1,768,16,24],[1,1536,8,12]'

# 3. 解码器 20 个 deform_conv2d 转原生 DeformableConv2D
../patch_deform_to_native dyn_dec.ncnn.param dyn_dec.ncnn.bin \
  dyn_dec_native_fp32.param dyn_dec_native_fp32.bin

# 4. 校验双尺度骨干权重逐字节一致，删除重复份
cmp -s dyn_bb_full.ncnn.bin dyn_bb_half.ncnn.bin && mv dyn_bb_full.ncnn.bin dyn_bb_shared_fp16.bin && rm dyn_bb_half.ncnn.bin
```

---

## 4. C++ Vulkan GPU 推理集成规范

参考实现见 `birefnet_split_cli.cpp`，核心要点：

1. **进程启动一次加载（常驻显存/内存）**：
   - 将 `dyn_bb_shared_fp16.bin`（417 MB）整块读入单一 `std::vector<unsigned char>`；
   - `net_bb_full.load_model(bb_bytes.data())` 与 `net_bb_half.load_model(bb_bytes.data())` 共享该缓冲区（**注意：`load_model(const unsigned char*)` 成功时返回已消费字节数 `> 0`，而非 `0`**）；
   - `net_dec` 在 ARM64 平台（macOS / Android / ARM 服务器）通过应用层覆盖 `DeformableConv2D` 加速（x86_64 自动走内置 `DeformableConv2D_x86`）：
     ```cpp
     #if defined(__aarch64__) || defined(__arm__)
     // ncnn officially supports overwriting built-in layers via overwrite_builtin_layer_registry.
     net_dec.register_custom_layer("DeformableConv2D", FastDeformableConv2D_layer_creator);
     #endif
     ```
   - `net_dec.load_model("dyn_dec_native_fp32.bin")`；
   - 三个 `ncnn::Net` 均配置：
     ```cpp
     net.opt.use_vulkan_compute = true;
     net.opt.num_threads = 8; // 给解码器中回退 CPU 的 DeformableConv2D 使用
     net.opt.use_fp16_packed = true;
     net.opt.use_fp16_storage = true;
     net.opt.use_fp16_arithmetic = true;
     ```
   - 8 个 Swin `attn_mask`（`mf0..mf3` 与 `mh0..mh3`，总计仅 ~18 MB）在启动时预计算一次并常驻内存复用。
   - **析构顺序**：必须先 `net_*.clear()`（或让 `ncnn::Net` 在局部作用域析构），再调用 `ncnn::destroy_gpu_instance()`，避免进程退出时 Vulkan allocator 悬空崩溃。

2. **单次请求前处理 / 推理 / 后处理**：
   - **前处理**：输入图按 `RGB` 缩放到 `W=768, H=512`，ImageNet 归一化（`mean = {123.675, 116.28, 103.53}`，`norm = {1/58.395, 1/57.12, 1/57.375}`）得到 `x_full`；用 `align_corners=True` 双线性下采样得到 `x_half`（`W=384, H=256`）。
   - **三段前向**：
     1. `net_bb_full`：输入 `in0=x_full, in1..in4=mf0..mf3` → 提取 `out0..out3`（`f1..f4`）
     2. `net_bb_half`：输入 `in0=x_half, in1..in4=mh0..mh3` → 提取 `out0..out3`（`h1..h4`）
     3. `net_dec`：输入 `in0=x_full, in1..in4=f1..f4, in5..in8=h1..h4` → 提取 `out0`（`1×512×768` logits）
   - **后处理**：`alpha = sigmoid(out0)` → 双线性缩放回原图 `(orig_w, orig_h)` → 按需合成纯白底 JPEG 或保留 Alpha 通道 PNG。

---

## 5. 实测基准数据总览（`512×768`，Apple M4）

| 方案 | 权重总大小 | 设备 | 加载耗时 | 推理耗时（热启动） | 前景比例（参考 `0.4883`） |
| :--- | ---: | :--- | ---: | ---: | :--- |
| 优化前单图 FP32（单核） | 1,646 MB | Apple M4 CPU（1 核） | 587 ms | 100,800 ms | `0.4883`（基准） |
| 优化后单图 FP32（OpenMP） | 1,646 MB | Apple M4 CPU（8 核） | 587 ms | 7,523 ms | `0.4883`（13.4× 提速） |
| 优化后单图 INT8（OpenMP） | 465 MB | Apple M4 CPU（8 核） | 181 ms | 5,353 ms | `0.4886`（18.1× 提速） |
| 单图 FP16 | 855 MB | Apple M4 Vulkan GPU | 3,043 ms | 2,368 ms | `0.4884` |
| 共享骨干 INT8 + FP16 解码 | 279 MB | Apple M4 Vulkan GPU | 734 ms | 2,679 ms | `0.4884` |
| **共享骨干 FP16（原版 ncnn + 应用层 ARM64 加速，最终保留）** | **474 MB** | **Apple M4 Vulkan GPU** | **803 ms** | **1,995 ms** | **`0.48828`（`bb_full 1.12s + bb_half 0.40s + dec 0.48s`，`mean_abs_diff=0.0506`）** |
| 共享骨干 FP16（原版 ncnn + 应用层 ARM64 加速） | 474 MB | Apple M4 CPU（8 核） | 280 ms | 5,998 ms | `0.48829`（`dec 0.90s`） |

| 共享骨干 FP16（原版 ncnn，无自定义 Vulkan 算子） | 474 MB | NVIDIA RTX 4070 Ti SUPER | — | 2,358 ms（端到端 2,511 ms） | `0.4615`（`bb_full 1264.8ms + bb_half 402.7ms + dec 690.7ms`，116 次 CPU 回退） |
| **共享骨干 FP16 + 自研 3 个 Vulkan 算子 + BF16/FP16 CoopMat** | **474 MB** | **NVIDIA RTX 4070 Ti SUPER** | **首次 ~18.5 s（含 CoopMat 管线编译，之后常驻 0 ms）** | **`165.4 ms`（端到端 `211.0 ms`，14.3× 提速）** | **`0.461444` vs CPU `0.461467`（`Δ = 0.000023`，`bb_full 83.8ms + bb_half 33.1ms + dec 48.5ms`）** |

> **精度说明**：在独立 NVIDIA GPU 上对 Swin-Large 骨干直接开启 FP16 存储会导致部分激活溢出（`fg_ratio` 从 `0.4615` 漂移至 `0.5111`）；改为 **骨干 BF16 存储 + CoopMat（保持 FP32 动态范围）+ 解码器 FP16 存储 + CoopMat** 后，既达到 14.3× 极致吞吐，又实现与 CPU FP32 小数点后 4 位逐位一致。

---

## 6. 服务化与集群接入规范

已在 `ncnn-image-studio` 中通过 C++ C ABI + Rust (`napi-rs`) + Bun 封装为常驻推理服务（支持 Standalone 本地与 Gateway + GPU Worker 集群自动调度），并与现有 `/v1/images/*` 复用同一套 Bearer Token / `X-API-Key` / Session 鉴权：

- **接口端点**：`POST /v1/images/cutout`
- **请求**：`multipart/form-data`
  - `image`：原图文件（JPEG/PNG/WebP）
  - `bg`（可选）：`white`（默认，输出白底 JPEG）或 `transparent`（输出带 Alpha 的 PNG）
  - `output_format`（可选）：`jpeg` / `png` / `webp`
  - `response_format`（可选）：`binary`（默认）或 `b64_json`；未传时按 HTTP `Accept` 头协商（`Accept: application/json` 返回 JSON，否则返回二进制），优先级 `response_format` > `Accept` > `binary`
  - `return_mask`（可选）：`1` 时在 JSON 响应中额外返回灰度 mask（`mask_b64`）；需配合 `response_format=b64_json` 或 `Accept: application/json`，与 `binary` 组合将返回 `400`
- **响应**：
  - `binary` 模式：直接返回处理后的图片二进制（`image/jpeg` / `image/png` / `image/webp`）；
  - `b64_json` 模式：返回统一 JSON（含 `b64_json`、`mask_b64`、`width`、`height`、`foreground_ratio`、`inference_ms`、`timings_ms`）；
  - 两种模式均统一附带 `Vary: Accept`、`X-Inference-Ms`、`X-Model: birefnet_dynamic_ncnn_fp16`、`X-Foreground-Ratio`、`X-Cutout-Worker` 与 `Access-Control-Expose-Headers`。
- **业务侧集成建议**：
  - 在上游图片预处理流水线中异步调用 `/v1/images/cutout`（建议超时 15s，失败时静默回退原图），完全由 GPU 集群承载推理，不占用业务主机 CPU 与内存。
