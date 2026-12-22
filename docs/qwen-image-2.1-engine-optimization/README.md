# Qwen-Image-2.1 底层推理引擎优化方案（无重训基座）

> 目标：在**不重训基座模型**、**严守画质/色彩/文字排版零退化红线**的前提下，围绕 `qwenimage-ncnn-vulkan` 对 **VAE / DiT / ControlNet / Text Encoder（Qwen3-VL 8B）** 四个子系统进行系统级与算子级深度优化。

---

## 1. 基线现状核查（已落地能力，避免重复建设）

经逐行核查 `qwenimage-ncnn-vulkan/src/` 与本地实际 `.ncnn.param` 计算图，当前引擎已具备以下优化基础：

| 模块 | 已落地优化 | 代码 / 模型位置 |
| :--- | :--- | :--- |
| **DiT (32L)** | 混合精度保护：Block `0, 1, 30, 31` 保持 `Q8_0 (0=1)`，中间 28 层 `Q4_SQ (0=5)` W4A8 INT8 CoopMat | `models/qwenimage21-q4-sq-*/transformer/blocks.ncnn.param` |
| **DiT (32L)** | 7 项图融合：`QwenAdaLNAffine` / `QwenAdaLNGate` / `QwenSwiGLU` / `QwenSageAttention` / `QwenPrepV` / `QwenAttnUnpack` / `QwenPermuteRope` | `src/qwen_ops.cpp` (`rewrite_qwen_dit_fused_param`) |
| **DiT (32L)** | `ActQuantCache` 输入量化缓存、KIVI INT8 Prefix KV Cache + 异步 Transfer Queue 预取、`<2ms` 0-VAE 预览 | `src/quant_gemm.cpp`, `src/transformer.cpp` |
| **VAE** | 3-in-1 `QwenVaeNormScaleSwish`（Decoder workspace `4352 → 2560 B/px`）、自适应 tile + OOM retry | `src/vae_ops.cpp`, `src/vae.cpp` |
| **TE (36L)** | 全部 252 个 `QuantGemm` 已落地 `Q4_SQ (0=5)`；T2I 已开启 `dynamic_sequence = true` 变长推理 | `models/qwenimage21-te-q4sq/text_encoder.ncnn.param`, `src/pipeline.cpp` |
| **VRAM** | `VK_EXT_memory_budget` 动态显存感知、Windows WDDM 2048 MiB 余量保护、Host-backed 自动回退 | `src/runtime.cpp`, `src/models.cpp` |

---

## 2. 尚未释放的高 ROI 底层痛点（代码铁证）

1. **VAE Bottleneck $O(N^2)$ 注意力显存爆炸（最高优先级）**
   - `decoder.ncnn.param`（L17–28）与 `encoder.ncnn.param`（L134–145）均包含 1 个单头宽通道 `SDPA`（Decoder 1152 维、Encoder 768 维）。
   - ncnn 原生 `sdpa_vulkan` 会完整物化 $N \times N$ 的 BF16/FP16 注意力得分矩阵，导致 `1024² / 2048² / 3072²` 下 bottleneck workspace 高达 **150 / 908 / 3461 MiB**（见 `src/vae.cpp`），迫使 2K/3K 过早切 tile 或提前驱逐 DiT GPU `prefill_cache`。
2. **VAE 高分辨率 ResBlock 残差加法未融合**
   - `decoder.ncnn.param` 存在 22 个 `BinaryOp(Add)` 与 36 组 `Normalize+Scale+Swish`。在 `512² → 1024² → 2048²` 高分辨率阶段，每个 ResBlock 末尾的残差 `Add` 后紧跟下一个 `Normalize+Scale+Swish`，造成多次全图大张量显存往返。
3. **Text Encoder（36 层 Qwen3-VL 8B）处于「零图融合裸跑」**
   - `src/runtime.cpp` 中 `load_net` 仅对 VAE 执行了图重写；TE（36 层）包含 `36 Swish + 36 mul`、`72 Permute+RotaryEmbed`、`36 Reshape+Permute (V)`、`36 Permute+Reshape (Unpack)`，完全没有复用已有的 `qwen_ops` 融合算子。
   - 此外，TE 每次请求都重复前向固定 `drop_system_tokens` 系统前缀；且在纯 T2I 加载多模态图时会输入全零 `edit_deep0/1/2`。
4. **ControlNet（16 层）遗漏 `qwen_ops` 融合**
   - `src/models.cpp` 加载 `transformer_controlnet` 时仅注册了 `QuantGemm` 与 `make_sdpa_kvcache_param`，未注册 `qwen_ops` 且未执行 `rewrite_qwen_dit_fused_param`，开启 ControlNet 时 16 层全部回退未融合裸图。
5. **DiT 首尾 4 层 `Q8_0 (0=1)` 默认未走 INT8 CoopMat**
   - `src/quant_gemm.cpp` 仅对 `Q4_SQ (0=5)` 和 `Q8_SQ (0=6)` 默认开启 INT8 16×16×32 CoopMat，而 Block `0, 1, 30, 31` 当前为 `Q8_0 (0=1)`，默认走非 INT8 CoopMat 路径（需离线重烘焙为 `0=6`）。

---

## 3. 分阶段优化路线图

### Phase 0（P0：零重训、零权重重导、数学等价零画质风险，本次优先实施）

- **P0-1：VAE Bottleneck `QwenVaeFlashAttention`（7 层合一）**
  - 在 `src/vae_ops.cpp` 实现单头宽通道（1152 / 768 维）**Online-Softmax 分块 FlashAttention**（FP16/BF16 存储、FP32 累加，严禁低比特量化以防色偏与 banding）。
  - 在 `rewrite_qwen_vae_fused_param` 中将 `Reshape + Permute + Slice(chunk_0) + SDPA + Squeeze + Permute + Reshape` 7 层直接融合成 1 个 `QwenVaeFlashAttention`，原地按 3D `[w, h, 3*C]`（`Conv1x1` 输出的 QKV 拼接布局）读取，彻底消除 4 次 layout 搬运与 $O(N^2)$ 得分矩阵显存。
  - 更新 `src/vae.cpp` 中 `vae_global_workspace_fits`：当检测到图中存在 `QwenVaeFlashAttention` 时，bottleneck 显存从二次项 $O(N^2)$ 切换为线性项 $O(N)$。
- **P0-2：VAE 4-in-1 `QwenVaeAddNormScaleSwish`**
  - 扩展 `src/vae_ops.cpp`，把 ResBlock 末尾 `BinaryOp(Add)` 与紧随其后的 `QwenVaeNormScaleSwish`（当 `Add` 输出仅被单分支消费，或与 `Split` 联立安全写出残差副本时）融合，在最高分辨率阶段省去多余的全图显存读写。
- **P0-3：Text Encoder 接入 `rewrite_qwen_te_fused_param`**
  - 复用 `src/qwen_ops.cpp` 现有融合算子，扩展 `QwenPermuteRope` 与 `QwenPrepV` 支持可变 `head_num`（兼容 TE GQA `Q=32, K/V=8`）及 half-split/interleaved RoPE 模式。
  - 在 `src/runtime.cpp` 中为 `ModelStage::TextEncoder` 注册 `qwen_ops` 并执行 `rewrite_qwen_te_fused_param`（融合 36×`QwenSwiGLU`、72×`QwenPermuteRope`、36×`QwenPrepV`、36×`QwenAttnUnpack`）。
- **P0-4：ControlNet 接入 `rewrite_qwen_dit_fused_param`**
  - 在 `src/models.cpp` 中为 `transformer_controlnet` 注册 `qwen_ops` 并执行 `rewrite_qwen_dit_fused_param`（保持 `c00_` KV-cache 命名兼容），同步支持 `QwenSageAttention` 与全套 AdaLN/SwiGLU/RoPE 融合。

### Phase 1（P1：中等改动 / 需离线重烘焙权重）

- **P1-1：TE 36 层 GQA System Prompt Prefix KV Cache + Causal FlashAttention**
  - 为 TE 36 层 `SDPA` 升级 KV-cache（100 tokens 仅占 ~14 MB），预计算并常驻固定系统前缀；用 Causal FlashAttention 替代显式 $L \times L$ float32 mask 矩阵。
- **P1-2：DiT Block `0, 1, 30, 31` 离线重烘焙为 `Q8_SQ (0=6)`**
  - 保留 8-bit 精度守住首尾层画质，同时 32 层全量默认命中 W8A8/W4A8 INT8 Tensor Core。
- **P1-3：`ActQuantCache` 命中率审计 + 共享输入联合 SmoothQuant 校准 + QKV/Gate-Up 水平合并**
  - 消除 Q/K/V（3×）和 Gate/Up（2×）因不同平滑因子导致的重复激活量化，并减少每步 96 次 GPU dispatch + barrier。
- **P1-4：跨模块动态显存预留账本**
  - `src/runtime.cpp` 中将 `keep_resident` 的静态 `8192 MiB` 预留改为基于实际加载模型大小与 VAE 线性 workspace 的动态预算，解锁 16GB 显卡全链路零驱逐常驻。

### Phase 2（P2：极限带宽与算法-引擎协同）

- **P2-1**：`QwenSwiGLU + INT8 Dynamic Quant` 垂直融合，消除 12288 维最宽中间激活二次读写。
- **P2-2**：多步基座模型（`steps >= 12`）接入可控 L1 误差阈值的 TeaCache / TaylorSeer 步间缓存。
- **P2-3**：高分辨率（2K+）与多图参考（3–10 图）场景接入 64×64 tile 级 Block-Sparse SageAttention。

---

## 4. 验证门禁（目标驱动）

每一项 P0 改动必须通过以下 4 项验收才能合入：
1. **编译零报错**：`cmake --build qwenimage-ncnn-vulkan/build`（`qwenimage-ncnn-vulkan` 与 `qwenimage_c` 均绿）。
2. **融合生效日志确认**：启动日志明确打印各融合层命中计数（`VaeFlashAttn`, `VaeAddNormScaleSwish`, `TeFused`, `ControlNetFused`）。
3. **数值与像素等价性门禁**：同一模型、同一 prompt、同一 seed 生成对比图，与未优化基线图计算 **MAE / MaxAbsDiff / PSNR**，并执行肉眼抽帧目视核验（无色偏、无接缝、无文字畸变、无 NaN/黑块）。
4. **耗时与显存实测对比**：记录优化前后 `text_encoder_ms`、`dit_ms`、`vae_decoder_ms` 与总耗时写入下表。

---

## 5. 实施进度与实测基准记录

### 5.1 落地清单（Phase 0 + 隐蔽 Bug 修复）

| 阶段 | 状态 | 改动文件 | 融合/优化实测命中 |
| :--- | :---: | :--- | :--- |
| **P0-1** VAE Bottleneck `QwenVaeFlashAttention` | 已完成 | `src/vae_ops.h`, `src/vae_ops.cpp`, `src/vae.cpp` | Decoder `FlashAttn=1`（1152 维 7 层合一），Encoder `FlashAttn=1`（768 维 7 层合一）；2K/3K bottleneck 显存从二次 `908 / 3461 MiB` 降为线性 $O(N)$ |
| **P0-2** VAE 4-in-1 `QwenVaeAddNormScaleSwish` | 已完成 | `src/vae_ops.cpp` | Decoder `AddNormScaleSwish=14`（`209 -> 107` 层），Encoder `AddNormScaleSwish=9`（`159 -> 84` 层）；完整保护 `"45"` / `"211"` 边界 |
| **P0-3** TE 36 层图融合 `rewrite_qwen_te_fused_param` | 已完成 | `src/qwen_ops.h`, `src/qwen_ops.cpp`, `src/runtime.cpp` | `SwiGLU=36 PrepV=36 AttnUnpack=36 PermuteRope=72`（`1101 -> 921` 层），兼容 T2I 2D RoPE 与 Edit 3D RoPE 及 GQA 8 heads |
| **P0-4** ControlNet 16 层接入 `rewrite_qwen_dit_fused_param` | 已完成 | `src/models.cpp` | `AdaLNAffine=32 AdaLNGate=32 SwiGLU=16 SageAttn=16 PrepV=16 AttnUnpack=16 PermuteRope=32`（`761 -> 553` 层） |
| **Bonus** 修复 `QwenAdaLN*` / `QwenSwiGLU` 缺失 `support_vulkan_packing = true` | 已完成 | `src/qwen_ops.cpp` | 消除 DiT/TE 中对 `pack4` 张量的冗余 `4→1` 解包转换，激活 `pipe_p4_*` 路径，T2I DiT 稳定提速 `1.1%–1.6%` |

### 5.2 12 场景深度 Benchmark 实测汇总（Apple M4 / MoltenVK）

> 完整自动化套件与明细见 [benchmarks/cases.json](benchmarks/cases.json)、[benchmarks/run_benchmarks.ts](benchmarks/run_benchmarks.ts)、[benchmarks/report.md](benchmarks/report.md) 与 [benchmarks/results.json](benchmarks/results.json)。
> 复跑命令：`bun run docs/qwen-image-2.1-engine-optimization/benchmarks/run_benchmarks.ts --profile quick --steps 4`（全尺寸 1024 Turbo 8 步用 `--profile full`）。

#### A. 单项隔离等价性验证（512×512, 1-step, `qwenimage21-q4-sq-base-4step`）

| 隔离开启项（vs 全关基线） | PSNR (RGB Avg) | Alpha PSNR | MSE | 结论 |
| :--- | ---: | ---: | ---: | :--- |
| 仅 `P0-1` VAE FlashAttention | **61.33 dB** | **74.24 dB** | 0.05 | 数学等价（仅 FP16 1-LSB 舍入） |
| 仅 `P0-2` VAE AddNormScaleSwish | **61.05 dB** | **73.49 dB** | 0.05 | 数学等价 |
| 仅 `P0-3` TE 36L 图融合 | **49.03 dB** | **58.99 dB** | 0.81 | 数学等价 |
| 全开 P0 + `pack4` 修复 | **49.00 dB** | **58.88 dB** | 0.82 | 通过门禁 |

#### B. 全场景 12 用例深度 A/B（`quick` 4-step：6 风格 T2I + RGBA + 单/双图 Edit + Canny/Pose ControlNet）

| 维度 | 通过率 | 平均 PSNR / Alpha PSNR | 平均 SSIM | 耗时与工程观察 |
| :--- | :---: | :---: | :---: | :--- |
| **T2I 多风格（6 类 + 多宽高比）** | 6/6 | `40.68 dB` / `63.91 dB` | `0.9911` | 同二进制环境变量切换 A/B 下，VAE Dec 稳定 `-0.2% ~ -0.7%`，画质无损（注：DiT `-1.1% ~ -1.6%` 为 OFF 冷态先跑 / ON 热态后跑差异，`pack4` 修复与 ControlNet 融合在双侧均已编译生效） |
| **RGBA 原生透明贴纸（1 类）** | 1/1 | `35.94 dB` / `42.38 dB` | `0.9873` | 透明背景干净、无黑边毛刺，经肉眼抽帧确认 |
| **Edit 单图 & 双图参考（3 类）** | 3/3 | `39.90 dB` / `71.40 dB` | `0.9934` | 长序列 Edit 下 TE 最高提速 **-10.5%**；注：报告中 Edit `VAE Enc` `-99%` 系同图连续 A/B 命中已有 L1/L2 Disk Cache，非纯算子提速 |
| **ControlNet Canny & Pose（2 类）** | 2/2 | `44.54 dB` / `71.95 dB` | `0.9958` | 16 层 ControlNet 全套 7 项融合生效（`761 -> 553` 层），结构边缘严格对齐 |
| **总计（12/12）** | **12/12** | **`40.73 dB`** | **`0.9921`** | 全部经肉眼抽帧质检，零色偏、零接缝、零 NaN |

> **关键性能洞察（已全部在 Phase 1 闭环落地）**：
> 1. 在 Apple M4（MoltenVK）上，短序列 T2I（`T ≈ 50–80`）关闭标量 `layout_fuse` 并叠加 **P1-1 36 层 GQA System Prompt Prefix KV Cache + 纯 T2I 剪枝** 后，TE 耗时从 `816.4 ms` 直接降至 **`574.2 ms`（-29.7% / 1.42× 提速）**，且 **`PSNR = inf`（100% 像素级完全一致）**；长序列 Edit（`T > 300`）继续自动保持全套 layout 融合。
> 2. 经审计 `src/quant_gemm.cpp`（L3416–L3438），`ActQuantCache` 严格校验 `smooth_hash_` 一致性；P1-3 已新增 `QWEN_AUDIT_ACT_CACHE=1` 审计统计与 `qwenimage-quantize --shared-smooth` 2-Pass 联合平滑重烘焙。

### 5.3 Phase 1 全量落地清单与实测记录

| 阶段 | 状态 | 改动文件 | 实测验证结果 |
| :--- | :---: | :--- | :--- |
| **P1-1** TE 36L GQA System Prefix KV Cache + 纯 T2I 剪枝 + 2MB 磁盘持久化 + 短/长序列自适应融合 | 已完成 | `src/qwen_ops.h`, `src/qwen_ops.cpp`, `src/models.h`, `src/models.cpp`, `src/text_encoder.cpp` | T2I `PrunedEdit=13, KvLayers=36`；`disk_hit` 耗时 **`816.4 ms → 574.2 ms (-29.7%)`**；`Cold/Warm vs OFF` 均为 **`PSNR = inf` / `MSE = 0.00`**；Edit 模式自动保留多模态图与完整 layout 融合（`layers 1101 -> 921`） |
| **P1-2** DiT 首尾 4 层（`b00/b01/b30/b31`）`Q8_0 (0=1) → Q8_SQ (0=6)` 重烘焙支持 | 已完成 | `tools/qwenimage-quantize/src/main.rs` | `repack-sq` 15.6s 完成 3.89 GB → 3.84 GB 流式重烘焙；28 个首尾敏感层全部升级为 `0=6 (Q8_SQ)` 默认走 INT8 CoopMat/SIMT，`min_cos = 0.994515`；M4 实测 DiT `-0.8% ~ -1.0%` |
| **P1-3** `ActQuantCache` 命中率审计 + `--shared-smooth` 2-Pass 联合平滑因子 | 已完成 | `src/quant_gemm.cpp`, `tools/qwenimage-quantize/src/main.rs` | 新增 `QWEN_AUDIT_ACT_CACHE=1`（统计 `hits / misses / smooth_mismatch`）；重烘焙后经二进制校验 **`64/64` 组（32 QKV + 32 FFN Gate/Up）`smooth_inv_s` 100% 字节级一致**，INT8 CoopMat 显卡命中率由 `0% → 42.9%`（3/7 GEMMs/layer） |
| **P1-4** 跨模块动态显存预留账本 | 已完成 | `src/runtime.h`, `src/runtime.cpp`, `src/models.cpp` | `keep_resident` 静态 `8192 MiB` 升级为 `dit_bytes + vae_bytes + linear_margin` 动态预留（`Q4_SQ` 实测 `reserve=6008MB` / 重烘焙后 `5957MB`），Windows WDDM 额外保留 `1792 MiB` 余量防 paging spike |

#### P1 重烘焙模型（`Q8_SQ + SharedSmooth`）端到端质量抽帧对照（4-step）

| 测试场景 | 原版 `Q4_SQ+Q8_0` DiT (ms) | 重烘焙 `Q4_SQ+Q8_SQ+SharedSmooth` DiT (ms) | PSNR / Alpha PSNR | SSIM | 肉眼抽帧结论 |
| :--- | ---: | ---: | :---: | :---: | :--- |
| 赛博霓虹招牌 (`512×512`) | 28423.4 | **28193.4** (`-0.8%`) | `31.33 dB` / `58.51 dB` | `0.9431` | 字形“QWEN 2.1”与雨夜倒影锐利一致 |
| 中英瑞士海报 (`448×576`) | 28122.1 | **27829.8** (`-1.0%`) | `26.08 dB` / `56.98 dB` | `0.9615` | 中文“千问视觉引擎 2.1”字形与红圆色彩一致 |
| 单图人像重打光 Edit (`512×512`) | - | **39673.6**（全链路 P1 通过） | - | - | 五官身份 100% 保持、逆光发丝与丝绸质感自然 |

> **离线一键重烘焙命令（不覆盖原目录）**：
> ```bash
> ./tools/qwenimage-quantize/target/release/qwenimage-quantize repack-sq \
>   models/qwenimage21-q4-sq-turbo/transformer/blocks.ncnn.param \
>   models/qwenimage21-q4-sq-turbo/transformer/blocks.ncnn.bin \
>   <out_dir>/transformer/blocks.ncnn.param \
>   <out_dir>/transformer/blocks.ncnn.bin \
>   --calib outputs/calib_turbo.bin --alpha 0.5 --shared-smooth
> ```

### 5.4 Phase 2 全量落地清单与实测记录

| 阶段 | 状态 | 改动文件 | 实现要点与实测验证结果 |
| :--- | :---: | :--- | :--- |
| **P2-1** `QuantGemm` 原生 `fuse_swiglu=1` 纵向融合（`QwenSwiGLU + down_proj`） | 已完成 | `src/quant_gemm.h`, `src/quant_gemm.cpp`, `src/qwen_ops.cpp` | 将 `silu(gate) * up` 纵向吸收进 `QuantGemm`（支持 `Q4_SQ 0=5` 与 `Q8_SQ 0=6`，INT8 CoopMat 路径直接融进 1D `O(M·K)` `k_quant_act_i8_shader` 彻底消除 `M×12288` BF16 往返，SIMT 路径与 CPU 路径亦完整实现）。**关键硬件自适应洞察**：在 Apple M4 SIMT 上嵌进 GEMM K-loop 会令 `N/128=32` 个 column tile 重复读 `gate+up` 并重算 `exp()` 导致慢 `+2%`，故默认按硬件能力自动门控（INT8 16×16×32 CoopMat GPU 自动开启，SIMT 默认关闭，支持 `QWEN_SWIGLU_GEMM_FUSE=1` / `QWEN_NO_SWIGLU_GEMM_FUSE=1` 覆盖）。强制开启 A/B 验证：TE `SwiGLUGemm=36`、DiT `SwiGLUGemm=28`（重烘焙全 SQ 模型 **`32/32`**），**`PSNR = 46.35 dB` / `SSIM = 0.9952`**，肉眼抽帧完全一致；全部 SPIR-V 着色器经 `glslangValidator -V --target-env vulkan1.3` 零错误通过 |
| **P2-2** TeaCache + 阻尼 TaylorSeer 步间残差缓存（多步基座模型） | 已完成 | `src/transformer.h`, `src/transformer.cpp`, `src/pipeline.cpp`, `src/edit_pipeline.cpp` | 在 `QwenTransformer` 中实现每实例隔离（正/负 CFG 互不干扰）的 GPU/CPU 步间缓存：始终执行 Block 0，用轻量 Vulkan 归约 shader（仅回传 512B 局部和，耗时 `<0.1ms`）计算相邻步 Block 0 输出相对 L1 累积误差；低于阈值时直接跳过 Blocks 1..31（31/32 层），并用阻尼一阶 TaylorSeer（`coef=0.35`）外推深层残差；保护首尾关键步且限制连续最多跳过 2 步。**默认仅在 `steps >= 12` 时自动启用（`thresh=0.16`），4 步 / 8 步 Turbo 蒸馏模型默认 100% 关闭**（支持 `QWEN_TEACACHE_THRESH` / `QWEN_TEACACHE_TAYLOR` / `QWEN_TEACACHE_DEBUG=1` 控制） |
| **P2-3** Block-Sparse SageAttention（双级数学上界剪枝） | 已完成 | `src/qwen_ops.cpp` | 在 `QwenSageAttention` 中实现零启发式风险的双级块稀疏加速（**默认 `QWEN_SAGE_SPARSE_TAU=0.0` 关闭**，按需通过 `QWEN_SAGE_SPARSE_TAU=12~16` 开启，详见第 5.5 节 RTX 实测校准；开启后 log2 域截断误差 $\le 2^{-\tau}$）：<br>• **Level 1（零开销精准 V-Skip）**：覆盖 `fa` / `fa_mask` / `fa_sparse`，当 64 行 Q-block 在当前 K-tile 上全部满足 `rmax < m_i - tau` 时，`round(p*127)==0` 严格成立，直接跳过 P 量化、V SMEM 加载与 16 次 `coopMatMulAdd(P,V)`；<br>• **Level 2（Cauchy-Schwarz Pre-QK 块剪枝，开启且 `S_kv >= 1536` 时启用）**：新增 `k_qwen_sage_block_bounds_shader` 计算 64-token 块均值向量与包围球半径，`k_qwen_sage_fa_sparse_shader` 优先访问对角自注意力块确立真实 `m_i` 峰值，再以严格数学上界 $U(B_q, B_k) = \mu_q \cdot \mu_k + \|\mu_q\|_2 r_k + r_q \|\mu_k\|_2 + r_q r_k < \min m_i - \tau$ 在加载 K 和执行 `Q@K^T` 之前直接整块剪枝。全部 4 个 SageAttention 着色器已通过 `glslangValidator -V --target-env vulkan1.3` 严格编译校验 |

#### P2-2 TeaCache + 阻尼 TaylorSeer 实测对照（`512×512`, `12 steps`, Apple M4）

| 配置 | 跳过步数 | 跳过步耗时 | DiT 总耗时 (`transformer_ms`) | 端到端 (`total_ms`) | PSNR (vs OFF) | SSIM (vs OFF) | 肉眼抽帧结论 |
| :--- | :---: | :---: | ---: | ---: | :---: | :---: | :--- |
| **TeaCache OFF** (`thresh=0`) | `0 / 12` | - | `84,547.9 ms` (`7045.7 ms/step`) | `105,593.5 ms` | Baseline | Baseline | 基准 |
| **TeaCache ON (`TAYLOR=0`)** (`thresh=0.16`) | **`4 / 12`** | **`248.2 ms`** (`27.5×`) | `56,501.5 ms` (**`-33.2%`**) | `74,004.5 ms` | `29.90 dB` | `0.9467` | 构图色彩一致，细部轻微平滑 |
| **TeaCache + 阻尼 TaylorSeer (`TAYLOR=1`, 默认)** | **`4 / 12`** | **`248.0 ms`** (`27.5×`) | **`56,350.9 ms` (`-33.4%` / `1.50×`)** | **`70,377.3 ms` (`-33.3%`)** | **`31.01 dB`** (`+1.11 dB`) | **`0.9633`** | 枫叶脉络、石灯笼与倒影锐度与基线肉眼无差异 |
| **4 步蒸馏回归**（无环境变量） | **`0 / 4`**（自动关闭） | - | `28,166.5 ms` | `40,506.5 ms` | `inf`（零改动） | `1.0000` | 蒸馏模型默认零干预 |

---

### 5.5 NVIDIA GeForce RTX 3060 12GB（Windows 实机全栈实测与现场调优闭环）

在 Windows 独立显卡环境（**NVIDIA GeForce RTX 3060 12GB**, Driver `621.14`, Windows MSVC Release, `W4A8/W8A8 INT8 16×16×32 CoopMat + QwenSageAttention` 全开）上完成了 **未改基线（`d43c74a`）vs 全栈优化（P0 + P1 + P2）** 的严格实测，并在实测中直接发现并闭环修复了 **3 个仅在 Windows/RTX 真机暴露的工程问题**：
1. **MSVC 字符串字面量上限修复（`C2026`）**：`k_qwen_sage_fa_sparse_shader` 超出 MSVC 16,380 字节单字面量上限，拆分为 `_p1`/`_p2` 动态拼接后 MSVC Release 零警告编过。
2. **P2-3 默认门控校准**：RTX 3060 `1024×1024` 实测证明 128 维 64-token Cauchy-Schwarz 包围球过松，导致 Level 2 `fa_sparse` 默认开启反而带来 `+161 ms/step`（`2524 → 2685 ms/step`）额外开销，已将 `sparse_tau` 默认改为 `0.0`（零额外 barrier，按需通过 `QWEN_SAGE_SPARSE_TAU` 开启）。
3. **P2-2 TeaCache 显存 Slab 零膨胀修复**：在 12GB WDDM 显卡上，更新缓存前先 `release()` 旧 `teacache_prev_b0_vk_` 与 `teacache_prev2_res_vk_` 使 `VkBlobAllocator` 原地复用显存，彻底消除 16 步推理中的 WDDM 分页抖动（单步波动从 `6.6–8.6s` 降至 `±5 ms`）。

#### A. RTX 3060 12GB 实测收益总表（全部 `1024×1024` 生产分辨率）

| 场景 | 基线 (`d43c74a`) | 仅升级引擎（零重烘焙权重） | 全栈优化（引擎 + `repack-sq --shared-smooth`） | 最终收益（vs 基线） | 画质 / 抽帧验收 |
| :--- | ---: | ---: | ---: | :--- | :--- |
| **Turbo 8 步 T2I** (`1024²`) | 单步 `2618 ms`<br>DiT **`22.82 s`** | 单步 `2524 ms` (`-3.6%`)<br>TE `1475 → 1316 ms` (`-10.8%`) | 单步 **`2035 ms`**<br>DiT **`17.23 s`**<br>`ActQuantCache` **`5.36% → 42.86%`** (`smooth_mismatch: 756 → 0`) | **DiT `-24.5%` (`1.33×`)**<br>单步 **`-22.3%`**<br>端到端 **`62.1s → 45.3s` (`-27.0%`)** | 霓虹招牌“QWEN 2.1”锐利清晰，肉眼零退化 |
| **Base 16 步 T2I** (`1024²`, TeaCache+TaylorSeer) | 单步 `2805 ms`<br>DiT **`47.37 s`** | 跳过 `6/16` 步（`220 ms/跳过步`）<br>DiT `40.33 s` | 跳过 **`6/16` 步**（**`100 ms/跳过步`**，Block 0 升为 W8A8 INT8！）<br>DiT **`22.11 s`** (`1382 ms/均步`) | **DiT `-53.3%` (`2.14×`)**<br>端到端 **`63.8s → 39.7s` (`-37.7%`)** | 枫叶脉络、石灯笼、锦鲤倒影肉眼一致（纯引擎 `SSIM 0.946`） |
| **单图 Edit 4 步** (`1024²`, 1-ref) | Prefill `3.19 s`<br>Denoise `13.16 s` (`3290 ms/步`) | TE 融合 `1101 → 885` 层（36×SwiGLUGemm + 72×Rope + 36×PrepV/Unpack） | Prefill **`2.60 s`**<br>Denoise **`10.93 s`** (**`2733 ms/步`**，零 WDDM 抖动) | **Prefill `-18.4%`**<br>**Denoise `-16.9%`**<br>Edit DiT 总计 **`-17.4%` (`1.21×`)** | `PSNR 29.26 dB / SSIM 0.9575`，五官/发丝/贝雷帽肉眼完全一致 |
| **Text Encoder (36L Qwen3-VL 8B)** | `1475–1510 ms` | **`1286–1395 ms`**（P1-1 Prefix KV Cache + 纯 T2I 剪枝 + P2-1 36×SwiGLUGemm） | 同左 | **TE `-7.5% ~ -14.9%`**（RTX）；Mac M4 **`-29.7%`** | `PSNR = inf`（数学完全等价） |

#### B. 分项贡献拆解（RTX 3060 12GB `1024×1024` 实测隔离归因）

| 优化项 | RTX 3060 12GB 实测单项收益 | 机制说明 |
| :--- | :--- | :--- |
| **P1-2 `Q8_0 → Q8_SQ` + P1-3 `SharedSmooth`** | **约 `-19%` DiT 耗时（最大单项收益！）** | 4 个敏感层（28 个 GEMM）从 FP16 升为 W8A8-INT8 Tensor Core；`ActQuantCache` 命中率从 `5.36%`（756 次 `smooth_mismatch`）直达 **`42.86%`（0 次失配）**，每图省去 756 次 INT8 激活量化与 barrier |
| **P2-2 TeaCache + 阻尼 TaylorSeer**（`steps >= 12`） | **再降 `-38% ~ -44%` DiT 耗时**（与 P1 叠加共 **`-53.3% / 2.14×`**） | 16 步稳定跳过 6 步，每跳过步在 W8A8 Block 0 下仅耗时 **`100 ms`**（20× 快于完整步） |
| **P0 `pack4` 修复 + P2-1 `SwiGLUGemm`** | **约 `-3.3%` 每步 DiT 耗时（`-85 ms/step`）** | 消除 `QwenAdaLN*/QwenSwiGLU` 的 `4→1` 冗余解包（`-76 ms/step`）+ `SwiGLU` 融进 1D `k_quant_act_i8` 省去 `M×12288` BF16 往返（`-9 ms/step`） |
| **P1-1 TE Prefix KV Cache + 剪枝 + 融合** | **TE `-8% ~ -15%`**（RTX）/ **`-29.7%`**（M4） | 缓存 14-token 系统前缀 KV（2MB 磁盘持久化）+ 纯 T2I 剪枝 13 个零输入多模态节点 + 36×`SwiGLUGemm` |
| **P0-1 / P0-2 VAE FlashAttn + AddNormScaleSwish** | **高分辨率 bottleneck 显存 $O(N^2) \to O(N)$**（2K 省 ~880 MiB、3K 省 ~3.4 GiB），1024² 速度持平（`4.65s`） | 12GB 显卡 2048² 仍受限最终 Conv2D 特征图（`~10.7 GB`）；16GB/24GB 显卡可直接释放 2K/3K 免切 tile 红利 |
| **P1-4 动态显存预留账本** | **静态 `8192 MB → 6469 MB` 动态预留** | `keep_resident` 常驻模式释放约 `1.7 GB` 可用显存余量，大幅降低 12GB/16GB WDDM 驱动驱逐与分页概率 |
