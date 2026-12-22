# Qwen-Image-2.1 底层 P0 优化深度 Benchmark 报告

- 生成时间：2026-12-21T14:02:26.107Z
- Profile：`quick`（Model: `models/qwenimage21-q4-sq-base-4step`, Steps: `4`）
- 对照组（OFF）：`QWEN_NO_TE_FUSE=1 QWEN_NO_VAE_FLASH_ATTN=1 QWEN_NO_VAE_ADD_FUSE=1`
- 实验组（ON）：开启上述 3 项可切换 P0 算子（VAE FlashAttention + VAE 4-in-1 AddNormScaleSwish + TE 36L 图融合；ControlNet 16L 融合与 `pack4` 修复在同二进制双侧均已编译生效；注：Edit 组 `VAE Enc -99%` 系同图 A/B 命中既有磁盘缓存，现已在 `run_benchmarks.ts` 中默认注入 `QI_DISK_CACHE_MB=0` 隔离）

## 1. 汇总指标（跨全部风格 / Edit / ControlNet）

| 指标 | Baseline (OFF) 均值 | Optimized (ON) 均值 | 变化 |
| :--- | ---: | ---: | ---: |
| 通过用例数 | 12/12 | 12/12 | - |
| Text Encoder (ms) | 1261.2 | 1339.6 | +6.2% |
| VAE Encoder (ms) | 913.2 | 9.3 | -99.0% |
| DiT Transformer (ms) | 36338.9 | 36071.7 | -0.7% |
| VAE Decoder (ms) | 2628.1 | 2624.6 | -0.1% |
| 画质等价性（平均 PSNR / SSIM） | Ref | 40.73 dB / 0.9921 | 无损门禁 |

## 2. 全场景逐项明细

| Case ID | 类别 | 分辨率 | TE OFF→ON (ms) | VAE Enc OFF→ON (ms) | VAE Dec OFF→ON (ms) | DiT OFF→ON (ms) | PSNR | Alpha PSNR | SSIM |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `t2i_portrait_photoreal` | T2I-Portrait | 448x576 | 906.4 → 1061.5 (+17.1%) | - | 2614.1 → 2603.3 (-0.4%) | 28219.0 → 27803.5 (-1.5%) | 47.03 dB | 71.92 dB | 0.9965 |
| `t2i_cjk_poster_typography` | T2I-Typography | 448x576 | 966.7 → 1072.8 (+11.0%) | - | 2607.4 → 2602.5 (-0.2%) | 28148.4 → 27705.4 (-1.6%) | 32.98 dB | 66.05 dB | 0.9865 |
| `t2i_cyberpunk_neon` | T2I-Neon-HDR | 512x512 | 637.3 → 795.9 (+24.9%) | - | 2651.2 → 2639.0 (-0.5%) | 28226.5 → 27799.2 (-1.5%) | 40.16 dB | 62.46 dB | 0.9901 |
| `t2i_anime_cel_lines` | T2I-Anime | 576x448 | 539.1 → 786.4 (+45.9%) | - | 2611.8 → 2700.7 (+3.4%) | 28026.1 → 27712.6 (-1.1%) | 36.80 dB | 56.71 dB | 0.9861 |
| `t2i_macro_product_glass` | T2I-Product | 512x512 | 615.9 → 777.9 (+26.3%) | - | 2677.5 → 2657.6 (-0.7%) | 28446.4 → 28014.4 (-1.5%) | 37.29 dB | 57.75 dB | 0.9906 |
| `t2i_ink_landscape_longprompt` | T2I-LongPrompt | 640x384 | 1024.3 → 1102.9 (+7.7%) | - | 2486.9 → 2471.3 (-0.6%) | 26585.6 → 26182.9 (-1.5%) | 49.83 dB | 68.55 dB | 0.9967 |
| `t2i_rgba_sticker_logo` | T2I-RGBA | 512x512 | 536.5 → 790.1 (+47.3%) | - | 2648.3 → 2635.4 (-0.5%) | 28312.7 → 28002.8 (-1.1%) | 35.94 dB | 42.38 dB | 0.9873 |
| `edit_single_relight` | Edit-Single | 512x512 | 2095.5 → 2235.5 (+6.7%) | 911.4 → 7.9 (-99.1%) | 2651.7 → 2639.2 (-0.5%) | 40369.9 → 39940.4 (-1.1%) | 33.95 dB | 70.91 dB | 0.9923 |
| `edit_single_style_transfer` | Edit-Style | 512x512 | 2333.8 → 2089.5 (-10.5%) | 908.4 → 6.3 (-99.3%) | 2653.3 → 2638.8 (-0.5%) | 39740.5 → 39572.2 (-0.4%) | 44.98 dB | 67.75 dB | 0.9958 |
| `edit_multi_ref_compose` | Edit-MultiRef | 512x512 | 4182.4 → 4118.1 (-1.5%) | 919.8 → 13.8 (-98.5%) | 2643.6 → 2634.6 (-0.3%) | 54066.1 → 54302.0 (+0.4%) | 40.76 dB | 75.54 dB | 0.9922 |
| `controlnet_canny_arch` | ControlNet-Canny | 512x512 | 591.7 → 643.4 (+8.7%) | - | 2643.5 → 2635.7 (-0.3%) | 52930.4 → 52786.5 (-0.3%) | 40.45 dB | 65.19 dB | 0.9952 |
| `controlnet_pose_character` | ControlNet-Pose | 512x512 | 705.6 → 600.8 (-14.9%) | - | 2647.6 → 2636.8 (-0.4%) | 52994.8 → 53039.1 (+0.1%) | 48.62 dB | 78.70 dB | 0.9963 |

## 3. 算子融合命中校验

- `t2i_portrait_photoreal` (T2I-Portrait):
  - TE: `[QwenTeFused] SwiGLU=36 PrepV=36 AttnUnpack=36 PermuteRope=72 (layers 1101 -> 921)`
  - DiT: `[QwenFused] AdaLNAffine=64 AdaLNGate=64 SwiGLU=32 SageAttn=32 PrepV=32 AttnUnpack=32 PermuteRope=64 (layers 1293 -> 877)`
  - VAE Dec: `[QwenVaeFused] NormScaleSwish=22 (swish=35) AddNormScaleSwish=14 FlashAttn=1 (layers 209 -> 107)` (tile: `448 x 576`)
- `t2i_cjk_poster_typography` (T2I-Typography):
  - TE: `[QwenTeFused] SwiGLU=36 PrepV=36 AttnUnpack=36 PermuteRope=72 (layers 1101 -> 921)`
  - DiT: `[QwenFused] AdaLNAffine=64 AdaLNGate=64 SwiGLU=32 SageAttn=32 PrepV=32 AttnUnpack=32 PermuteRope=64 (layers 1293 -> 877)`
  - VAE Dec: `[QwenVaeFused] NormScaleSwish=22 (swish=35) AddNormScaleSwish=14 FlashAttn=1 (layers 209 -> 107)` (tile: `448 x 576`)
- `t2i_cyberpunk_neon` (T2I-Neon-HDR):
  - TE: `[QwenTeFused] SwiGLU=36 PrepV=36 AttnUnpack=36 PermuteRope=72 (layers 1101 -> 921)`
  - DiT: `[QwenFused] AdaLNAffine=64 AdaLNGate=64 SwiGLU=32 SageAttn=32 PrepV=32 AttnUnpack=32 PermuteRope=64 (layers 1293 -> 877)`
  - VAE Dec: `[QwenVaeFused] NormScaleSwish=22 (swish=35) AddNormScaleSwish=14 FlashAttn=1 (layers 209 -> 107)` (tile: `512 x 512`)
- `t2i_anime_cel_lines` (T2I-Anime):
  - TE: `[QwenTeFused] SwiGLU=36 PrepV=36 AttnUnpack=36 PermuteRope=72 (layers 1101 -> 921)`
  - DiT: `[QwenFused] AdaLNAffine=64 AdaLNGate=64 SwiGLU=32 SageAttn=32 PrepV=32 AttnUnpack=32 PermuteRope=64 (layers 1293 -> 877)`
  - VAE Dec: `[QwenVaeFused] NormScaleSwish=22 (swish=35) AddNormScaleSwish=14 FlashAttn=1 (layers 209 -> 107)` (tile: `576 x 448`)
- `t2i_macro_product_glass` (T2I-Product):
  - TE: `[QwenTeFused] SwiGLU=36 PrepV=36 AttnUnpack=36 PermuteRope=72 (layers 1101 -> 921)`
  - DiT: `[QwenFused] AdaLNAffine=64 AdaLNGate=64 SwiGLU=32 SageAttn=32 PrepV=32 AttnUnpack=32 PermuteRope=64 (layers 1293 -> 877)`
  - VAE Dec: `[QwenVaeFused] NormScaleSwish=22 (swish=35) AddNormScaleSwish=14 FlashAttn=1 (layers 209 -> 107)` (tile: `512 x 512`)
- `t2i_ink_landscape_longprompt` (T2I-LongPrompt):
  - TE: `[QwenTeFused] SwiGLU=36 PrepV=36 AttnUnpack=36 PermuteRope=72 (layers 1101 -> 921)`
  - DiT: `[QwenFused] AdaLNAffine=64 AdaLNGate=64 SwiGLU=32 SageAttn=32 PrepV=32 AttnUnpack=32 PermuteRope=64 (layers 1293 -> 877)`
  - VAE Dec: `[QwenVaeFused] NormScaleSwish=22 (swish=35) AddNormScaleSwish=14 FlashAttn=1 (layers 209 -> 107)` (tile: `640 x 384`)
- `t2i_rgba_sticker_logo` (T2I-RGBA):
  - TE: `[QwenTeFused] SwiGLU=36 PrepV=36 AttnUnpack=36 PermuteRope=72 (layers 1101 -> 921)`
  - DiT: `[QwenFused] AdaLNAffine=64 AdaLNGate=64 SwiGLU=32 SageAttn=32 PrepV=32 AttnUnpack=32 PermuteRope=64 (layers 1293 -> 877)`
  - VAE Dec: `[QwenVaeFused] NormScaleSwish=22 (swish=35) AddNormScaleSwish=14 FlashAttn=1 (layers 209 -> 107)` (tile: `512 x 512`)
- `edit_single_relight` (Edit-Single):
  - TE: `[QwenTeFused] SwiGLU=36 PrepV=36 AttnUnpack=36 PermuteRope=72 (layers 1101 -> 921)`
  - DiT: `[QwenFused] AdaLNAffine=64 AdaLNGate=64 SwiGLU=32 SageAttn=32 PrepV=32 AttnUnpack=32 PermuteRope=64 (layers 1293 -> 877)`
  - VAE Dec: `[QwenVaeFused] NormScaleSwish=22 (swish=35) AddNormScaleSwish=14 FlashAttn=1 (layers 209 -> 107)` (tile: `512 x 512`)
- `edit_single_style_transfer` (Edit-Style):
  - TE: `[QwenTeFused] SwiGLU=36 PrepV=36 AttnUnpack=36 PermuteRope=72 (layers 1101 -> 921)`
  - DiT: `[QwenFused] AdaLNAffine=64 AdaLNGate=64 SwiGLU=32 SageAttn=32 PrepV=32 AttnUnpack=32 PermuteRope=64 (layers 1293 -> 877)`
  - VAE Dec: `[QwenVaeFused] NormScaleSwish=22 (swish=35) AddNormScaleSwish=14 FlashAttn=1 (layers 209 -> 107)` (tile: `512 x 512`)
- `edit_multi_ref_compose` (Edit-MultiRef):
  - TE: `[QwenTeFused] SwiGLU=36 PrepV=36 AttnUnpack=36 PermuteRope=72 (layers 1101 -> 921)`
  - DiT: `[QwenFused] AdaLNAffine=64 AdaLNGate=64 SwiGLU=32 SageAttn=32 PrepV=32 AttnUnpack=32 PermuteRope=64 (layers 1293 -> 877)`
  - VAE Dec: `[QwenVaeFused] NormScaleSwish=22 (swish=35) AddNormScaleSwish=14 FlashAttn=1 (layers 209 -> 107)` (tile: `512 x 512`)
- `controlnet_canny_arch` (ControlNet-Canny):
  - TE: `[QwenTeFused] SwiGLU=36 PrepV=36 AttnUnpack=36 PermuteRope=72 (layers 1101 -> 921)`
  - VAE Enc: `[QwenVaeFused] NormScaleSwish=17 (swish=25) AddNormScaleSwish=9 FlashAttn=1 (layers 159 -> 84)`
  - ControlNet: `[QwenFused] AdaLNAffine=32 AdaLNGate=32 SwiGLU=16 SageAttn=16 PrepV=16 AttnUnpack=16 PermuteRope=32 (layers 761 -> 553)`
  - DiT: `[QwenFused] AdaLNAffine=64 AdaLNGate=64 SwiGLU=32 SageAttn=32 PrepV=32 AttnUnpack=32 PermuteRope=64 (layers 1293 -> 877)`
  - VAE Dec: `[QwenVaeFused] NormScaleSwish=22 (swish=35) AddNormScaleSwish=14 FlashAttn=1 (layers 209 -> 107)` (tile: `512 x 512`)
- `controlnet_pose_character` (ControlNet-Pose):
  - TE: `[QwenTeFused] SwiGLU=36 PrepV=36 AttnUnpack=36 PermuteRope=72 (layers 1101 -> 921)`
  - VAE Enc: `[QwenVaeFused] NormScaleSwish=17 (swish=25) AddNormScaleSwish=9 FlashAttn=1 (layers 159 -> 84)`
  - ControlNet: `[QwenFused] AdaLNAffine=32 AdaLNGate=32 SwiGLU=16 SageAttn=16 PrepV=16 AttnUnpack=16 PermuteRope=32 (layers 761 -> 553)`
  - DiT: `[QwenFused] AdaLNAffine=64 AdaLNGate=64 SwiGLU=32 SageAttn=32 PrepV=32 AttnUnpack=32 PermuteRope=64 (layers 1293 -> 877)`
  - VAE Dec: `[QwenVaeFused] NormScaleSwish=22 (swish=35) AddNormScaleSwish=14 FlashAttn=1 (layers 209 -> 107)` (tile: `512 x 512`)
