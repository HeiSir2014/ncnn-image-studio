# ncnn-image-studio

**简体中文** | [English](README.en.md)

面向消费级 Vulkan GPU（**NVIDIA / AMD / Intel / Apple Silicon**）的**零 Python 全栈 AI 图像与音画同步视频工作台及异构分布式推理集群**。

全链路基于 **C++17 (`ncnn-vulkan` + 扩展开发的 `QuantGemm` / `INT8 16×16×32` CoopMat Tensor Core 算子) + Rust (`napi-rs` + 原生模型转换/SmoothQuant 量化器) + Bun (TypeScript)** 打造，在一套统一的 Studio WebUI 与 OpenAI 兼容接口下，原生驱动四大生成引擎与双模智能抠图，让单张 **16 GB 消费级显卡**即可流畅生成 **2K 电影级静帧** 与 **1344×768 48kHz 音画同步微短剧**。

> **核心引擎开源矩阵（全部支持纯 C++17 / Vulkan 零 Python 本地推理）**：
> - **Studio 工作室主仓库**：[HeiSir2014/ncnn-image-studio](https://github.com/HeiSir2014/ncnn-image-studio)
> - **MiniMax H3 视频引擎**：[HeiSir2014/h3-ncnn-vulkan](https://github.com/HeiSir2014/h3-ncnn-vulkan)
> - **MiniMax H3-Image 生图引擎**：[HeiSir2014/h3image-ncnn-vulkan](https://github.com/HeiSir2014/h3image-ncnn-vulkan)
> - **Qwen-Image-2.1 引擎**：[HeiSir2014/qwenimage-ncnn-vulkan](https://github.com/HeiSir2014/qwenimage-ncnn-vulkan)
> - **Z-Image-Turbo 引擎**：[HeiSir2014/zimage-ncnn-vulkan](https://github.com/HeiSir2014/zimage-ncnn-vulkan)

<p align="center">
  <img src="docs/showcase/qwen_02_studio_poster.webp" alt="NCNN IMAGE STUDIO — 零 Python · 消费级显卡全能影音引擎" width="100%" />
</p>

---

## 🎬 效果展示（Showcase · 单张 RTX 4070 Ti SUPER 16 GB 全原创实测）

> 以下全部静帧与音画同步视频均由本仓库 **100% 本地零 Python** 在单张 **16 GB 消费级显卡** 上直出（`0 MiB` 磁盘分页），所有 Prompt、Seed 与参数均已持久化至 [docs/showcase/manifest.json](docs/showcase/manifest.json) 与 [docs/showcase/xianxia_60s.json](docs/showcase/xianxia_60s.json)。

### 1. MiniMax H3-Video 技术实测 Vlog、音画同步微短剧 & 四题材 Showreel（Bilibili & YouTube 双平台正片）

> **🔥 最新主推实测片（全链路零 Python · 含 5 套响指一镜变装 & Code-Motion 光标演示）**

<p align="center">
  <a href="https://www.bilibili.com/video/BV1VmkZzyEfQ/">
    <img src="docs/showcase/vlog_3min/cover_16x9.webp" alt="206G压到24G！16G显卡零Python跑通ncnn H3音画视频+五连响指一镜变装" width="88%" />
  </a>
</p>

<p align="center">
  <b>观看完整 1080P 正片</b>：
  <a href="https://www.bilibili.com/video/BV1VmkZzyEfQ/">📺 Bilibili 高清（BV1VmkZzyEfQ）</a> ·
  <a href="https://youtu.be/rISsFNBH56E">▶️ YouTube 高码率（rISsFNBH56E）</a> ·
  <a href="docs/showcase/vlog_3min/README.md">📂 完整开源脚本与分镜（docs/showcase/vlog_3min）</a>
</p>

| 《雪夜问剑》20 镜 60 秒原创仙侠短剧 | 四题材 24 秒电影级混剪 Showreel |
| :---: | :---: |
| [![《雪夜问剑》60秒仙侠短剧](docs/showcase/xianxia_60s_cover_16x9.webp)](https://www.bilibili.com/video/BV1H8kdzEEFx/) | [![ncnn MiniMax H3 四题材24秒混剪](docs/showcase/showreel_grid.webp)](https://www.bilibili.com/video/BV1JYkdzjEU7/) |
| **观看正片**：[📺 Bilibili 高清](https://www.bilibili.com/video/BV1H8kdzEEFx/) · [▶️ YouTube 高码率](https://youtu.be/KaniSNNxAP8) | **观看正片**：[📺 Bilibili 高清](https://www.bilibili.com/video/BV1JYkdzjEU7/) · [▶️ YouTube 高码率](https://youtu.be/Yehbt8oLFCQ) |
| 20 镜自动尾帧接力 `FL2VA` · 原生同步中文情感对白 · 五声调式配乐 · Qwen-Image-2.1 双图锁脸 16:9 封面 · [剧本与复现脚本](docs/showcase/xianxia_60s.json) | 黑色雨夜悬疑 / 东方古装仙侠 / 雨夜情绪剧情 / 硬核科幻 4 题材 8 镜 · 48kHz 立体声原生声画同步 · [复现清单](docs/showcase/manifest.json) |

#### 单次 20 秒平显存长视频实测（`v0.5.0` · `h3-turbo8-q4sq` · `896×512` · 16GB 显存 `--strict-vram` 零换页）

> 全部基于 `beatapi/happywan-prompts` 复杂长镜头提示词，单次命令直出 **20 秒（481 帧 @ 24fps）原生音画同步视频**（`--md-window 121 --md-blend pin` + `||` 节拍提示词 + 原版 7-latent 重叠平滑 Video VAE）：

| 场景 | 风格与亮点 | 20s 完整音画视频（Release 直链） |
| :--- | :--- | :---: |
| **180m 机甲 vs 巨兽** (`mech-at-the-intersection`) | 阴天旧金山单路口 20s 零漂移 · 撞塌 50 层玻璃楼 + 圆盾格挡火星四溅 | [▶️ 观看 / 下载 MP4 (15.5 MB)](https://github.com/HeiSir2014/ncnn-image-studio/releases/download/v0.5.0/showcase-h3-mech-20s-896x512.mp4) |
| **1971 旧金山白天追车** (`seventies-car-chase`) | 35mm 胶片实拍 · 四轮飞坡腾空 + 轮毂盖飞出 + 货车避让 + 城郊尘土停车 | [▶️ 观看 / 下载 MP4 (14.0 MB)](https://github.com/HeiSir2014/ncnn-image-studio/releases/download/v0.5.0/showcase-h3-car-chase-20s-896x512.mp4) |
| **游隼日出俯冲集市** (`falcon-market-dive`) | FPV 一镜到底 · 楼顶起跳零重复 → 玻璃楼垂直俯冲 → 集市街道低空滑行 → 落回手套 | [▶️ 观看 / 下载 MP4 (13.2 MB)](https://github.com/HeiSir2014/ncnn-image-studio/releases/download/v0.5.0/showcase-h3-falcon-20s-896x512.mp4) |
| **清晨花店一镜到底** (`flower-shop-walk`) | 纯中文提示词 · 真人人脸、驼色大衣、左肩托特包与粉色芍药 20s 强一致 | [▶️ 观看 / 下载 MP4 (14.6 MB)](https://github.com/HeiSir2014/ncnn-image-studio/releases/download/v0.5.0/showcase-h3-flower-shop-20s-896x512.mp4) |

### 2. MiniMax H3-Image（2K `1920×1088` Coarse-to-Fine + 2D Latent Upscaler）

| 黑色雨夜悬疑 (`seed=101`) | 东方古装仙侠 (`seed=202`) |
| :---: | :---: |
| ![Noir Detective](docs/showcase/h3img_01_noir.webp) | ![Xianxia Swordswoman](docs/showcase/h3img_02_xianxia.webp) |
| **雨夜情绪剧情 (`seed=303`)** | **硬核科幻探索 (`seed=404`)** |
| ![Emotional Drama](docs/showcase/h3img_03_drama.webp) | ![Hard Sci-Fi](docs/showcase/h3img_04_scifi.webp) |

### 3. Qwen-Image-2.1（中英双语精准排版） & Z-Image-Turbo（轻量极速概念图）

| Qwen-Image-2.1 中文书法海报 (`896×1280`) | Z-Image-Turbo 赛博雨夜 (`1024×1024`) | Z-Image-Turbo 东方仙山 (`1024×1024`) |
| :---: | :---: | :---: |
| ![Xianxia Poster](docs/showcase/qwen_01_xianxia_poster.webp) | ![Cyber Alley](docs/showcase/zimg_01_cyber_alley.webp) | ![Immortal Peaks](docs/showcase/zimg_02_immortal_peaks.webp) |

---

## 🚀 新手指引（3 步零 Python 开箱）

### 前置条件
- **运行时**：安装 [Bun](https://bun.sh/) `>= 1.2`（不需要 Python / Conda / CUDA Toolkit）
- **显卡驱动**：支持 Vulkan 1.3 的最新显卡驱动（NVIDIA RTX 20/30/40/50、AMD RDNA2/3/4、Intel Arc、Apple Silicon）
- **可选依赖**：如需视频拼接与后处理，安装 `ffmpeg` 并加入 `PATH`

### 方式 A：一键自动安装与启动（推荐新手）

```bash
# 1. 克隆主仓库
git clone https://github.com/HeiSir2014/ncnn-image-studio.git
cd ncnn-image-studio

# 2. 一键拉取当前平台预编译原生库 (bin/) + Qwen-Image-2.1 预量化基础包 (models/)
# 国内网络建议加镜像加速：HF_ENDPOINT=https://hf-mirror.com bun run setup
bun run setup

# 3. 启动 Studio WebUI 与 OpenAI 兼容 API（默认 http://127.0.0.1:8787）
bun start
```

### 方式 B：从 GitHub Releases 手动部署

1. 前往 [Releases](https://github.com/HeiSir2014/ncnn-image-studio/releases) 下载对应平台的预编译包（如 `ncnn-image-studio-native-win32-x64.zip`）；
2. 将压缩包内所有文件（`qwenimage_c.dll`、`zimage_c.dll`、`h3image_c.dll`、`h3-ncnn-vulkan.exe`、`qwenimage_native.node` 等）解压到仓库根目录 `bin/`；
3. 按下方「模型准备与转换指南」将所需模型放入 `models/`，执行 `bun start` 即可自动识别所有可用引擎。

---

## 📦 模型准备与纯 Rust 离线转换 / SmoothQuant 量化指南

> 所有转换与量化工具均为**零 Python 纯 Rust 原生程序**（位于 `tools/`），直接读取本地 ComfyUI `safetensors` 或已有 `ncnn` 权重，峰值内存低、支持流式处理与多线程加速。

### 推荐目录结构（`models/`）

```text
models/
├── loras/
│   └── Qwen-Image-2.1-Fun-Acc-4Step.safetensors    # 4-Step 极速 LoRA
├── qwenimage21-q4-base-4step/                      # Qwen-Image-2.1 4-Step 主力生图
├── qwenimage21-q8-turbo/                           # Qwen-Image-2.1 8-Step Turbo（支持 Q8_SQ / W8A8-INT8）
├── z-image-turbo/                                  # Z-Image-Turbo 9-Step 写实极速
├── h3image/                                        # MiniMax H3-Image 2K 生图（含共享 text_encoder / vision）
├── h3-turbo8/                                      # MiniMax H3-Video 8-Step（推荐 Q4_SQ 4.26 bpw）
├── h3-latent-upscaler/                             # MiniMax H3 3D Latent Upscaler（1344×768 超分必备）
└── birefnet-dynamic/                               # BiRefNet_dynamic Vulkan 智能抠图
```

### 1. Qwen-Image-2.1 转换与 SmoothQuant 量化（`Q8_SQ` / `Q4_SQ`）

```bash
# ① 从 ComfyUI safetensors 转为 ncnn BF16
cargo run --release --manifest-path tools/qwenimage-convert/Cargo.toml -- --help

# ② 采集真实通道激活统计（1 次推理即得 ~10 MB 校准文件，零额外模型下载）
QWEN_CALIB_OUT=calib.bin bin/qwenimage-ncnn-vulkan -m models/qwenimage21-q8-turbo -p "A cinematic portrait" -s 1024,1024 -r 42 -o tmp.png

# ③ 纯 Rust SmoothQuant 量化（自动启用 16×16×32 INT8 Tensor Core，2.04× 加速！）
#   - 16 GB 显卡推荐 q8-sq（6.51 GB，PSNR 34.54 dB / SSIM 0.9834，近乎无损 + 2.04× 提速）
#   - 8~12 GB 显卡推荐 dynamic-q4-sq（3.84 GB，4.26 bpw，比 Q4_1 更小更快）
#   - 加 --lora models/loras/Qwen-Image-2.1-Fun-Acc-4Step.safetensors 可离线融合 4-Step LoRA
cargo run --release --manifest-path tools/qwenimage-quantize/Cargo.toml -- \
  q8-sq models/qwenimage21-turbo/transformer/blocks.ncnn.param models/qwenimage21-turbo/transformer/blocks.ncnn.bin \
  out/blocks.ncnn.param out/blocks.ncnn.bin 0.995 --calib calib.bin --alpha 0.5
```

### 2. MiniMax H3-Video 转换与 `Q4_SQ` 一键无损重打包（推荐默认）

```bash
# ① 从 ComfyUI safetensors 转换 H3-Video（支持 --fl2va-lora / --ref2va-lora 融合 4/8-Step，自动复用 models/h3image 的 TE/Vision）
cargo run --release --manifest-path tools/h3video-convert/Cargo.toml -- --help

# ② 转换 3D Latent Upscaler（FP16 CoopMat，1344×768 超分仅 ~4.5s）
cargo run --release --manifest-path tools/h3video-upscaler-convert/Cargo.toml -- --help

# ③ 零下载将本地 Q4_1 DiT 重打包为 Q4_SQ（4.26 bpw，显存直降 2.34 GB + DiT 提速 1.48×，加载零开销！）
cargo run --release --manifest-path tools/qwenimage-quantize/Cargo.toml -- \
  repack-q4-sq \
  models/h3-turbo8/transformer/fl2va/transformer-core.ncnn.param \
  models/h3-turbo8/transformer/fl2va/transformer-core.ncnn.bin \
  models/h3-turbo8-q4sq/transformer/fl2va/transformer-core.ncnn.param \
  models/h3-turbo8-q4sq/transformer/fl2va/transformer-core.ncnn.bin
```

### 3. MiniMax H3-Image & Z-Image-Turbo 转换

```bash
# MiniMax H3-Image（含离线烘焙 6-Step H3FIXED 调制表）
cargo run --release --manifest-path tools/h3image-convert/Cargo.toml -- --help

# Z-Image-Turbo（默认 Q8_0，运行时可设 ZIMAGE_W8A8_INT8=1 开启 INT8 16×16×32 CoopMat）
cargo run --release --manifest-path tools/zimage-convert/Cargo.toml -- --help
```

---

## ⚡ 实测性能基准（RTX 4070 Ti SUPER 16 GB · INT8 `16×16×32` CoopMat + SmoothQuant）

> v0.4.0 新增 **`INT8 16×16×32 → INT32` Cooperative Matrix** 与 **SmoothQuant（`Q8_SQ` / `Q4_SQ`）** 引擎，在 NVIDIA Ada / Ampere / Blackwell 等支持 INT8 Tensor Core 的显卡上直接释放 **4× 矩阵峰值算力（RTX 4070 Ti SUPER: 353 TOPS INT8 vs 88 TFLOPs FP16→FP32）**，K 循环全程零浮点、零反量化、零图改写。

### 1. INT8 `16×16×32` CoopMat + SmoothQuant 提速实测

| 引擎 & 任务 | 基线 (`W8A16` / `W4A16` FP16 CoopMat) | 新引擎 (`INT8 16×16×32` CoopMat) | DiT 实测加速 | 显存 / 体积变化 | 画质验证 (SSIM / PSNR) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Qwen-Image 8-Step Turbo (`1024×1024`)** | `20.13 s` (`2,108 ms/step`, Q8_0) | **`9.88 s`** (`1,037 ms/step`, `q8-sq`) | **`2.04×`** | `6.91 → 6.51 GB` | **`0.9834` / `34.54 dB`**（近乎无损） |
| **Qwen-Image 8-Step Turbo 4-bit (`1024×1024`)** | `16.68 s` (`1,707 ms/step`, Q4_1) | **`12.11 s`** (`1,181 ms/step`, `q4-sq`) | **`1.45×`** (vs Q4) / **`1.79×`** (vs Q8) | `4.42 → 3.84 GB` | **`0.9376` / `26.77 dB`**（反超 Q4_1） |
| **Qwen-Image 4-Step Base (`1024×1024`)** | `~7.2 s` (`1,800 ms/step`, Q4_1) | **`~4.3 s`** (`1,052 ms/step`, `q8-sq`) | **`1.68×`** | 8.8 GB 100% 常驻 | 手部/细节优于原版 Q4_1 |
| **MiniMax H3-Video (`960×544 56f 8-step`)** | `85.78 s` (`11.82 s/step`, Q4_1) | **`59.93 s`** (`7.83–8.48 s/step`, `Q4_SQ`) | **`1.43× – 1.51×`** | DiT VRAM **`14,386 → 11,993 MiB`** (**-2.34 GB**) | 离线零加载开销（`28.87s`） |
| **MiniMax H3-Image 2K (`1920×1088 6-step`)** | `17.54 s` (Q4_1) | **`10.54 – 11.16 s`** (`W4A8-INT8`) | **`1.57× – 1.66×`** | 11.72 → 9.99 GB | 需配合 SmoothQuant 校准 |
| **Z-Image-Turbo (`1024×1024 9-step`)** | `W8A16` (Q8_0) | `W8A8-INT8` (`ZIMAGE_W8A8_INT8=1`) | 暖态 DiT **~2×** | 显存不变 | `0.9205` / `23.82 dB`（未校准） |

### 2. 磁盘体积压缩对比（vs 官方原版 BF16/FP32）

| 引擎 / 模型 | 官方原版体积 | 本项目量化体积 | 体积缩减 | 16 GB 显卡运行态 |
| :--- | :---: | :---: | :---: | :--- |
| **Qwen-Image-2.1** | ~29.0 GB | **11.56 GB** (`Dynamic-Q4`) / **3.84 GB** (`q4-sq` DiT) | **-60% ~ -70%** | 100% 显存常驻（`0 MiB` 分页） |
| **Z-Image-Turbo** | ~20.6 GB | **9.19 GB** (`Q8_0`) | **-55%** | 100% 显存常驻，支持至 **4MP (`2048×2048`)** |
| **MiniMax H3-Image** | 93.46 ~ 119.57 GB | **31.67 GB**（`Q4_SQ` DiT 仅 `9.99 GB`） | **-66% ~ -74%** | 100% 显存常驻（`0 MiB` 分页） |
| **MiniMax H3-Video** | ~206 GB | **24.29 GB** 增量（`Q4_SQ` DiT `9.99 GB`，Video VAE `1.47 GB`） | **-87%** | **T2VA / FL2VA / Ref2VA 均 `0 MiB` 磁盘分页** |

---

## 🛠️ 不同显卡调优手册（图像生成 & 视频生成）

### 1. 按显存容量分档推荐配置

| 显卡档位 | 图像生成推荐方案 | 视频生成（H3-Video）推荐方案 | 关键调优参数 |
| :--- | :--- | :--- | :--- |
| **8 GB 独显**（RTX 3060 / 4060） | `Qwen-Image dynamic-q4-sq` (`3.84 GB`) + `Z-Image-Turbo` | `480×288` ~ `640×384`, 49f, `h3-turbo4` (4步) | `QI_IDLE_UNLOAD_SEC=60`、`--vram-budget 7200`、`--kv-cache-mib 2048` |
| **12 GB 独显**（RTX 3060 12G / 4070） | `Qwen-Image q4-sq / q8-sq` (`1024×1024`) + `Z-Image-Turbo` | `768×448` ~ `832×480`, 56f, `h3-turbo8` (`Q4_SQ`) | `--vram-budget 11200`、`--draft-scale 0.5 --draft-steps 4`、`--rough-mode 2` |
| **16 GB 独显**（RTX 4070 Ti SUPER / 4080 / 5070 Ti / RX 9060 XT） | **全引擎 100% 常驻**：`Qwen q8-sq` (4步 4.3s) + `H3-Image 2K` + `Z-Image 4MP` | **黄金 768p 配方**：`896×512 → 1344×768` 双重 3D 超分（见下），`0 MiB` 分页 | `Q4_SQ` DiT 仅占 `11.99 GB` VRAM，留出 **3.3 GB** 余量给高分辨率潜空间 |
| **24 GB+ 独显**（RTX 3090 / 4090 / 5090） | 全引擎 `q8-sq` / `BF16` 全开，`batch > 1` 并发 | 原生 `1280×704` ~ `1344×768` 121f（5 秒+）100% 常驻直出 | `--kv-cache-mib 8192`、`--rough-mode 0`（全精度无跳过） |
| **Apple Silicon (16~64 GB 统一内存)** | `Qwen-Image` / `Z-Image-Turbo`（Metal → MoltenVK） | 32 GB+ 统一内存可流畅运行 `h3-turbo8` (`Q4_SQ`) | 推荐作轻节点接入 Gateway（见下节集群配置） |

### 2. 16 GB 显卡视频生成黄金配方（`1344×768` 锐利无水波纹，100% 显存常驻）

直接推理 `1280×704` 在 16 GB 显卡上容易触发 PCIe 换页，而单纯 2× 超分可能产生细节模糊。实测最优配方为 **Coarse-to-Fine + 1.5× 3D Latent Upscaler 双重超分**：

```bash
bin/h3-ncnn-vulkan -m models/h3-turbo8-q4sq \
  -t fl2va -i keyframe.png \
  -p "你的镜头视听描述（含动作、运镜与对白/环境音）" \
  -s 896,512 -f 121 -l 8 -r 42 \
  --draft-scale 0.5 --draft-steps 5 \
  --latent-upscaler models/h3-latent-upscaler --upscale-scale 1.5 \
  -o output_1344x768.webm
```

- **实测效果**：峰值显存仅 `~12.5–14.7 GiB`（100% 显存常驻，`0 MiB` 磁盘分页），第 2 次 3D 潜空间超分（`56×32 → 84×48`）仅耗时 **`4.45 s`**，输出 `1344×768` 1:1 人脸锐利清晰、零水波纹，且比换页直跑 `1280×704` 更快！

### 3. 核心加速与调优环境变量

| 环境变量 | 适用引擎 | 说明 |
| :--- | :--- | :--- |
| `QWEN_W8A8_INT8=1` | Qwen-Image (`Q8_0`) | 对旧版 `Q8_0` 权重即时开启 `16×16×32` INT8 CoopMat（`q8-sq`/`q4-sq` 模型自动开启，无需设置） |
| `H3_W4A8_INT8=1` | H3-Video / H3-Image (`Q4_1`) | 对旧版 `Q4_1` 模型加载期即时转 `Q4_INT` 跑 INT8 CoopMat（推荐离线 `repack-q4-sq` 省去加载转换时间） |
| `ZIMAGE_W8A8_INT8=1` | Z-Image-Turbo (`Q8_0`) | 开启 `16×16×32` INT8 CoopMat 加速 |
| `H3IMAGE_ROUGH_MODE` | H3-Image | `0`（全精度）~ `3`（激进复用），默认 `2`（画质几乎无损且提速显著） |
| `H3VIDEO_VRAM_BUDGET_MB` | H3-Video | 手动限制视频子进程显存预算（MB），防止多任务抢占导致 OOM |
| `QI_IDLE_UNLOAD_SEC` | Studio 服务端 | 图像引擎空闲自动卸载显存秒数，适合 8~12 GB 小显存卡或与视频引擎混跑 |

---

## 🌐 分布式多机 / 多卡 Worker 集群配置指南

`ncnn-image-studio` 内置 **Gateway + 反向 WebSocket Worker** 架构：内网 GPU 机器无需公网 IP，主动出站连入 Gateway，支持**不同显卡、不同模型集合异构混跑**（如 1 台 16 GB 主卡跑全模型 + 1 台 Mac/12 GB 副卡只跑 Qwen）。

```mermaid
flowchart LR
    UI["Studio WebUI / OpenAI SDK"] --> GW["Gateway 节点 (CPU 服务器)<br/>Auth · SQLite · WorkerHub 调度"]
    GW <-->|"出站反向 WSS (无需公网 IP)"| W1["16GB+ 主力 Worker<br/>Qwen · Z-Image · H3-Image · H3-Video"]
    GW <-->|"出站反向 WSS"| W2["轻量化 Worker (12GB / Apple Silicon)<br/>Qwen-Image-2.1"]
```

### 1. 部署 Gateway 节点（轻量 CPU 服务器即可）

```bash
cp .env.example .env
# 编辑 .env 关键项：
#   QI_ROLE=gateway
#   PORT=8787
#   QI_API_KEYS=your-api-key-here
#   QI_WORKER_TOKENS=your-shared-worker-token
bun run setup:gateway && bun run gateway
```

### 2. 部署 GPU Worker 节点（可多台 / 多卡分别启动）

```bash
cp .env.example server/.env.worker
# 编辑 server/.env.worker 关键项：
#   QI_ROLE=worker
#   QI_GATEWAY_URL=wss://your-gateway-domain/ws/worker
#   QI_WORKER_TOKENS=your-shared-worker-token
#   QI_WORKER_NAME=gpu-node-01
#   QI_GPU_ID=0                        # 多卡机器可按 0 / 1 / 2 分别启动多个 Worker
#   QI_WORKER_ROLES=full               # 可选 encode / denoise,full 开启 QIC1 同局域网流水线拆解
bun run worker
```

- **智能路由机制**：`WorkerHub` 按模型独立追踪 EWMA 速度，普通 Qwen 流量优先派给 Qwen-only 轻节点，避免 16 GB+ 主节点反复切换 H3/Qwen 模型；视频任务以独立子进程执行，启动前自动释放常驻图像 VRAM，结束后 100% 回收显存。

---

## 🔌 API 接口与源码编译

| 端点 | 方法 | 用途 |
| :--- | :---: | :--- |
| `/v1/images/generations` | `POST` | 多模型文生图（`qwen-image-2.1-*` / `z-image-turbo` / `minimax-h3-image`）/ 多图编辑 / ControlNet / SSE |
| `/v1/images/edits` | `POST` | Multipart 上传 1–10 张参考图编辑 |
| `/v1/videos/generations` | `POST` | MiniMax H3-Video 音画同步视频生成（`t2va` / `fl2va` / `ref2va`，SSE 实时进度，断线不中止渲染） |
| `/v1/videos/concat` | `POST` | FFmpeg 多段分镜拼接为 `+faststart` MP4 成片 |
| `/v1/images/cutout` | `POST` | BiRefNet_dynamic Vulkan 智能抠图（~165 ms） |
| `/api/optimize-prompt` / `/api/optimize-video-prompt` | `POST` | DeepSeek 视觉提示词 / 视频视听分镜优化 |
| `/health` / `/v1/models` / `/openapi.json` | `GET` | 集群节点监控、模型能力矩阵与完整 OpenAPI 3.1 文档 |

<details>
<summary>展开查看从源码全量编译步骤</summary>

```bash
git submodule update --init --recursive

# 1. 编译四大 C++17 Vulkan 引擎（Windows 下 qwenimage / zimage / h3image 用 MSVC Release，h3-video 用 MSYS2 UCRT64 Ninja）
cmake -S qwenimage-ncnn-vulkan/src -B qwenimage-ncnn-vulkan/build -A x64
cmake --build qwenimage-ncnn-vulkan/build --config Release -j

# 2. 编译 Rust napi-rs 绑定层
bun run build:native
```

</details>

---

## 🖥️ 独立桌面客户端（Tauri v2）与 🧊 3D 舞台

- **独立 Tauri v2 原生桌面端（[`desktop/`](desktop/README.md)）**：复用现有 Studio WebUI（零重复前端），启动时自动拉起本机回环服务（`127.0.0.1` 免登录，无需 token），内置底部实时 GPU 显存 / 温度 / 利用率监控条与一键打开本地 `outputs/` 目录。
  ```bash
  cd desktop && bun install && bun run dev   # 开发预览
  bun run build                              # 打包原生安装包
  ```
- **交互式 3D 舞台（`🧊 3D 舞台`）**：基于 Three.js 构建，支持拖入免费 `.glb/.gltf` 3D 模型（如 Poly Pizza / Poly Haven 等，自动归一化尺寸并贴地对齐 `y=0`）、**DeepSeek 自然语言一键搭建 3D 场景与镜头机位**，并可一键导出白模图 / 线性深度图送入 **ControlNet Depth** 或 **参考图编辑**。
- **内置本地设置弹窗（`⚙️ 设置`）**：直接在界面配置 DeepSeek / OpenAI 兼容 LLM API Key、Base URL 与模型名称，自动写入本机 `server/.env` 且即时生效无需重启。

---

## 🗺️ Roadmap（后续规划）

- [x] 四大引擎 `INT8 16×16×32 → INT32` CoopMat + SmoothQuant（`Q8_SQ` / `Q4_SQ`）落地与实测
- [x] 纯 Rust 流式离线 `repack-q4-sq`（零下载将 `Q4_1` 重打包为 `Q4_SQ`，显存直降 2.34 GB）
- [x] 独立 Tauri v2 本地免登录桌面客户端（`desktop/`）+ Three.js 3D 舞台（`.glb` + DeepSeek AI 搭景）+ 本地设置 UI
- [x] **H3-Video 单卡 16GB 长视频突破（25–30s 100% 显存驻留）**：CoopMat `pack1` Radial 块稀疏注意力 + RIFLEx 长时序 RoPE + BF16 CoopMat Video VAE（2.4× 提速）+ `.raw.mkv` 无压缩高速输出 + `--strict-vram` 零 PCIe 硬门禁
- [ ] **实时去噪预览与中途导演干预（Interactive Denoise Steering）**：
  - [ ] `<2ms` 免重型 VAE 实时预览：拟合 H3 `24×3 Latent2RGB` 线性投影矩阵，每步 DiT 结束即时推送整片分镜缩略图流到 Studio 前端
  - [ ] **Level 1 早停与分叉抽卡**：Step 1 发现构图/角色不理想秒停止损，或从 Step 2 `x_t` 快照分叉生成多结局
  - [ ] **Level 2 中途热切换 Prompt**：在宏观运镜锁定后热替换 `text` 条件继续精修光影、道具与表演情绪
  - [ ] **Level 3 时空画笔局部锁定与重绘**：锁死满意的时间段/画面区域，仅对穿帮区重注噪声局部重绘
- [ ] **H3-Image & H3-Video 全自动 SmoothQuant 校准管线**：补齐 DiT-only 校准文件并发布预校准 `Q4_SQ` 权重，让 H3-Image 2K 与 H3-Video 兼得 **1.5×–1.66× 速度** 与 **PSNR 30+ dB 无损画质**
- [ ] **版本变更记录**：详见 [CHANGELOG.md](CHANGELOG.md)（每次 GitHub Release 自动同步提取对应版本说明）

---

## 📚 深度技术文档与致谢

- [系统技术架构总览](docs/architecture.md) · [文档总索引](docs/README.md)
- [BF16 / Q8 / Dynamic Q4 / 4-Step LoRA / Shader 调优基准报告](docs/bf16-profiling-report.md)
- [10 项 SOTA 文生图与多图编辑综合评测报告](docs/sota-evaluation-report.md)
- [sd.cpp (`ggml-vulkan`) vs ncnn-vulkan 深度对比调研](docs/sdcpp-vs-ncnn-research.md)
- [BiRefNet_dynamic ncnn Vulkan 智能抠图与集群交接文档](docs/birefnet-ncnn-gpu-handoff.md)

**致谢**：
- 基础模型：[Qwen/Qwen-Image-2.1](https://github.com/QwenLM/Qwen-Image-2.1)（Apache-2.0）、Z-Image-Turbo、MiniMax H3-Image / H3-Video、BiRefNet
- 上游推理引擎：[nihui/qwenimage-ncnn-vulkan](https://github.com/nihui/qwenimage-ncnn-vulkan)、[nihui/zimage-ncnn-vulkan](https://github.com/nihui/zimage-ncnn-vulkan)、[nihui/h3image-ncnn-vulkan](https://github.com/nihui/h3image-ncnn-vulkan)、[nihui/h3-ncnn-vulkan](https://github.com/nihui/h3-ncnn-vulkan) & [Tencent/ncnn](https://github.com/Tencent/ncnn)
- 4-Step 加速 LoRA：[alibaba-pai/Qwen-Image-2.1-Fun-Acc-LoRAs](https://huggingface.co/alibaba-pai/Qwen-Image-2.1-Fun-Acc-LoRAs)
