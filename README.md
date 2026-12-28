<div align="center">

# ncnn-image-studio

**简体中文** | [English](README.en.md)

**面向消费级 Vulkan GPU（NVIDIA / AMD / Intel / Apple Silicon）的零 Python 全栈 AI 图像、超分、抠图、音画同步视频与语音克隆工作台**

`C++17 (ncnn-vulkan · INT8 CoopMat)` · `Rust (napi-rs · SmoothQuant · Candle)` · `Bun (TypeScript)` · `Tauri v2`

[Studio 主仓](https://github.com/HeiSir2014/ncnn-image-studio) ·
[h3-ncnn-vulkan](https://github.com/HeiSir2014/h3-ncnn-vulkan) ·
[h3image-ncnn-vulkan](https://github.com/HeiSir2014/h3image-ncnn-vulkan) ·
[qwenimage-ncnn-vulkan](https://github.com/HeiSir2014/qwenimage-ncnn-vulkan) ·
[flux3-ncnn-vulkan](https://github.com/HeiSir2014/flux3-ncnn-vulkan) ·
[ideogram-ncnn-vulkan](https://github.com/HeiSir2014/ideogram-ncnn-vulkan) ·
[zimage-ncnn-vulkan](https://github.com/HeiSir2014/zimage-ncnn-vulkan) ·
[kandinsky-sr-ncnn-vulkan](kandinsky-sr-ncnn-vulkan/) ·
[qwen3-tts-candle](https://github.com/HeiSir2014/qwen3-tts-candle) ·
[Codec-Native H3 论文](docs/codec-native-h3/README.md) ·
[Latest Releases](https://github.com/HeiSir2014/ncnn-image-studio/releases)

<img src="docs/showcase/qwen_02_studio_poster.webp" alt="NCNN IMAGE STUDIO — 零 Python · 消费级显卡全能影音引擎" width="92%" />

</div>

> 单张 **8–16 GB 消费级显卡**（或 Apple Silicon 统一内存）、**0 MiB 内存分页（不走 PCIe 交换）**，全链路离线直出 **2K/4K 电影级静帧与多图编辑**、**1 步 Kandinsky-SR 原地细节精修与 2×/4× 超分**、**单次 20 秒真 1080P（`1920×1088`）乃至 2 分钟（2,895 帧）$O(1)$ 显存 48kHz 音画同步一镜到底**、**零 FFmpeg 高保真声音克隆** 与 **`< 3ms` 实时去噪预览**。

### 🧩 全栈零 Python 原生引擎矩阵

| 引擎 / 模块 | 模态与定位 | 量化与核心加速 | 最低显存 | 核心亮点 |
| :--- | :--- | :--- | :---: | :--- |
| **[Qwen-Image-2.1](https://github.com/HeiSir2014/qwenimage-ncnn-vulkan)** | 主力文生图 / 1–10 图编辑 / 双语排版 / ControlNet / LoRA | `Q8_SQ` / `Dynamic Q4_SQ` · `W8A8/W4A8` INT8 CoopMat · `QwenSageAttention` · KIVI KV | 8 GB | 4 步 `~4.3s`、8 步编辑热态 `13.36s`、支持局域网 TE/DiT 拆分 |
| **[FLUX.3 Image Klein (5.6B)](https://github.com/HeiSir2014/flux3-ncnn-vulkan)** | 写实人像 / 1K–4K 金字塔 / 最多 10 图参考编辑 | `Q8_SQ` / `Q4_SQ` · 12 合 1 `Flux3QkvRopeSwiGLU` · `Flux3SageAttention` · `TaylorSeer` | 8–12 GB | RTX 3060 12G `1024²` 12 步 **`9.60s`**，支持局域网 TE/DiT 拆分 |
| **[Ideogram 4.6](https://github.com/HeiSir2014/ideogram-ncnn-vulkan)** | 全页中英海报排版 / 全身写实写真 / 多图无痕重打光编辑 | 原生 `Q8_SQ` (`8.08 GB` 全驻留) · `W8A8-INT8` CoopMat · 13 层 Qwen3-VL Tap · 纯 C++17 `Diff Snapback` | 12–16 GB | 12 步 `3.15–4.2s/step` 零换页；配合 DeepSeek Flash 原生 JSON Caption 实现整页 80 字中英数零错零乱码 |
| **[MiniMax H3-Image](https://github.com/HeiSir2014/h3image-ncnn-vulkan)** | 2K（`1920×1088`）电影感构图与粗到细精修 | 原生 INT8 直转 `Pure Q8_SQ` (`18.74 GB`) / `Direct Q4_SQ` (`9.99 GB`) · 离线烘焙 6-Step `H3FIXED` · BF16 CoopMat VAE | 12–16 GB | 2K 仅 `10.5–13.8s`，消除旧版二次量化劣化，原生共享 TE/Vision 给 H3-Video |
| **[Z-Image-Turbo](https://github.com/HeiSir2014/zimage-ncnn-vulkan)** | 轻量极速概念图与 4MP（`2048×2048`）大图 | `Q8_0` (`9.19 GB`) · `W8A8-INT8` CoopMat | 8 GB | 极速出图，16 GB 显卡支持至 4MP 常驻 |
| **[Kandinsky-ImageSR-2.0-Flash (2B)](kandinsky-sr-ncnn-vulkan/)** | **全模型通用 1 步细节精修（`×1`）与 `×2`/`×4` 超清放大** | `Q8_SQ` (`2.3 GB`, `avg_cos=0.99994`) · `31×31` NA2D FlashAttention · Hann Tiled VAE · 小波校色 | 8 GB | $O(N)$ 线性显存支持至 `8MP` 零 OOM；Studio 历史作品**原地超分 + 前后拉帘 + `2×` 放大镜** |
| **[MiniMax H3-Video + RelayVSR 2×](https://github.com/HeiSir2014/h3-ncnn-vulkan)** | T2VA / FL2VA / Ref2VA 48kHz 音画同步视频 & 分钟级长镜 | 原生 `Q4_SQ (0=5)` · `128×128 8-warp` · `H3QuantFFN` · `Spark Top-20%` · `2D-DCT Spectral` · `VaeFused` · Codec-Native DPB/CTU/GOP | 8–16 GB | 16 GB 1080P 73f **全链路 `~50.5s`（纯 GPU `31.0s`，`2.05×` 反超 ComfyUI `103.46s`）**；支持真 2 分钟 1080P |
| **[Qwen3-TTS](https://github.com/HeiSir2014/qwen3-tts-candle) & BiRefNet_dynamic** | 纯 Rust 语音合成 / 声音克隆 / 文本捏声 & Vulkan 智能抠图 | Rust Candle (CUDA/Metal/CPU) · 静态 Opus/MP3 · FP16 ncnn 抠图 | 4 GB | 零 FFmpeg 原生 Opus（省流 `11.6×`）、多音字 `{原字\|同音字}`、`~165ms` 抠图 |

---

## 🎬 效果展示（RTX 4070 Ti SUPER 16 GB · 100% 本地零 Python 实测）

### 1. Codec-Native H3：$O(1)$ 显存 20s 真 1080P & 2 分钟高清一镜到底突破

> 将现代视频编解码（H.265/AV1）四大核心机制**免训练**下沉至预训练视频 DiT 隐空间：**Dual-Slot DPB（Slot-0 永久身份 + Slot-1 随 `||` 节拍刷新场景）+ 方差守恒 CTU 动态跳过（单步 `1.86×`）+ GOP I/B 双向 MV Warping 金字塔（Stage-1 `2.11×` / 端到端 `1.40×`）+ 分块流式 Audio VAE & RelayVSR 2× + GOP 断点续传**。完整数学推导与消融实验见：[📄 技术论文 (Markdown)](docs/codec-native-h3/README.md) · [🌐 交互式可视化页 (HTML)](docs/codec-native-h3/index.html)。

**① 真·2 分钟 1080P（`1920×1088` · `120.625s` / `2,895 帧` / 85 GOP / 定时 `Ns:` 节拍 + A3 动作后锁定 · DiT 显存恒定 `11,170 MiB`，0 PCIe 交换，0 动作循环，全片人脸锐利不崩）** · [🎬 原片下载/播放 (`167.4 MB WebM`)](https://github.com/HeiSir2014/ncnn-image-studio/releases/download/v0.9.1/kyoto_2min_1920x1088_flagship.webm) · [🎬 架构深度拆解 Showcase (`1080P MP4`)](https://github.com/HeiSir2014/ncnn-image-studio/releases/download/v0.9.1/codec_native_h3_showcase_1080p.mp4)

<img src="docs/codec-native-h3/assets/exp4_kyoto_2min_12grid.png" alt="真 2 分钟 1080P 2895 帧 12 帧全景闭环图" width="96%" />

> t=0s→10s 京都灯火檐下中近景开场 → t=21s 单次推开障子门入室（0 循环）→ t=35s→50s 室内暖灯单次倒茶与近景微笑品茗（人脸锐利不崩）→ t=60s→95s 雨雾庭院与金屏书桌赏竹轴 → t=105s→116s 灯火长街缓退闭环，Slot-0 永久身份槽跨越 85 个 GOP 将第 110 秒与第 0 秒 100% 闭环。

**② 20 秒真 1080P（`1920×1088` · 原生 `960×544` + `RelayVSR 2x` · DiT 恒定 `11,163 MiB`）** · [🎬 原片下载/播放 (`30.0 MB WebM`)](https://github.com/HeiSir2014/ncnn-image-studio/releases/download/v0.9.1/kyoto_20s_1920x1088.webm)

<img src="docs/codec-native-h3/assets/exp3_kyoto_20s_1080p_grid.png" alt="20 秒真 1080P 6 帧巡检图" width="96%" />

<details>
<summary><b>▶️ 展开观看更多 20 秒内嵌视频演示（战损机甲 / 1971 追车 / 游隼俯冲 / 清晨花店）</b></summary>

**① 180m 战损红机甲 vs 四足巨兽（`mech-at-the-intersection` · 20s 单路口零漂移）**

https://github.com/user-attachments/assets/2a11c83a-a8bd-4279-afd2-3ac7d4fc0db7

**② 1971 旧金山白天追车（`seventies-car-chase` · 35mm 胶片）**

https://github.com/user-attachments/assets/79c9024b-4274-494e-9b61-9efcf255d8c6

**③ 游隼日出俯冲集市（`falcon-market-dive` · FPV 一镜到底）**

https://github.com/user-attachments/assets/ee672f66-7ba5-49a6-bc5a-48685eeeee72

**④ 纯中文清晨花店一镜到底（`flower-shop-walk` · 20s 人物与道具强一致）**

https://github.com/user-attachments/assets/0e9bf0ef-e922-472a-8edd-f4bfd77d3f6c

</details>

### 2. 完整成片演示（Bilibili & YouTube 双平台 1080P）

- **单卡 16G 零换页！零 Python Vulkan 跑 MiniMax-H3 + RelayVSR 1080P 反超 ComfyUI 2×（2 分钟工程复盘 · 真人纪实口播 & 实机对比）**：[📺 Bilibili 高清](https://www.bilibili.com/video/BV1XdSjzkEJy/) · [📂 全流程开源脚本](docs/showcase/h3_2x_comfyui/)
- **MiniMax H3-Video 技术实测 Vlog（3 分钟 · 量化实测 & 五连变装）**：[📺 Bilibili 高清](https://www.bilibili.com/video/BV1VmkZzyEfQ/) · [▶️ YouTube 高码率](https://youtu.be/rISsFNBH56E) · [📂 开源脚本与分镜](docs/showcase/vlog_3min/README.md)
- **《雪夜问剑》（20 镜 60 秒原创仙侠短剧）**：[📺 Bilibili 高清](https://www.bilibili.com/video/BV1H8kdzEEFx/) · [▶️ YouTube 高码率](https://youtu.be/KaniSNNxAP8) · [📂 剧本与复现脚本](docs/showcase/xianxia_60s.json)
- **四题材电影级混剪 Showreel（24 秒 · 8 镜）**：[📺 Bilibili 高清](https://www.bilibili.com/video/BV1JYkdzjEU7/) · [▶️ YouTube 高码率](https://youtu.be/Yehbt8oLFCQ) · [📂 复现清单](docs/showcase/manifest.json)

### 3. Ideogram 4.6：原生 `Q8_SQ` 全页中英数海报排版 & 多图无痕重打光编辑

> **16 GB 显卡 100% 显存常驻（`8.08 GB` DiT，零换页） · 12 步 `3.21 s/step` · 无需 840 MB Magic Prompt LoRA**。配合 Studio 内置 **DeepSeek Flash 原生单行 JSON Caption 引擎**（T2I 输出 `compositional_deconstruction`、编辑输出 `instruction_caption`），在 `896×1344` 整页 80 字中英数双语排版实测中达成 **100% 零错字、零模糊、零多余乱码**，参考图场景迁移实现面部/服装/构图像素级锁人 + 物理级重打光：

| 时尚杂志封面海报（`832×1248` · `79.1 s`） | 东方美学宣纸特刊（`896×1344` · `72.7 s` · 微型页脚全清晰） |
| :---: | :---: |
| <img src="docs/showcase/ideogram_01_fashion_poster.webp" alt="Ideogram 4.6 Fashion Poster" height="360" /> | <img src="docs/showcase/ideogram_02_zh_magazine.webp" alt="Ideogram 4.6 Chinese Editorial Magazine Cover" height="360" /> |
| **80 字中英数科技海报（`896×1344` · `70.4 s` · 零错零乱码）** | **参考图场景迁移重打光（`768×1344` · `81.5 s` · Before → After）** |
| <img src="docs/showcase/ideogram_03_zh_tech_poster.webp" alt="Ideogram 4.6 80-Char Bilingual Tech Poster" height="360" /> | <img src="docs/showcase/ideogram_04_edit_relight.webp" alt="Ideogram 4.6 Reference Image Relighting Edit" height="360" /> |

<details>
<summary><b>🖼️ 展开查看其余三大图像引擎实拍样张（H3-Image 2K / Qwen-Image-2.1 / Z-Image-Turbo）</b></summary>

#### MiniMax H3-Image（2K `1920×1088` Coarse-to-Fine + 2D Latent Upscaler）

| 黑色雨夜悬疑 (`seed=101`) | 东方古装仙侠 (`seed=202`) |
| :---: | :---: |
| <img src="docs/showcase/h3img_01_noir.webp" alt="Noir Detective" width="100%" /> | <img src="docs/showcase/h3img_02_xianxia.webp" alt="Xianxia Swordswoman" width="100%" /> |
| **雨夜情绪剧情 (`seed=303`)** | **硬核科幻探索 (`seed=404`)** |
| <img src="docs/showcase/h3img_03_drama.webp" alt="Emotional Drama" width="100%" /> | <img src="docs/showcase/h3img_04_scifi.webp" alt="Hard Sci-Fi" width="100%" /> |

#### Qwen-Image-2.1（双语排版） & Z-Image-Turbo（轻量概念图）

| Qwen-Image-2.1 书法海报 (`896×1280`) | Z-Image-Turbo 赛博雨夜 (`1024×1024`) | Z-Image-Turbo 东方仙山 (`1024×1024`) |
| :---: | :---: | :---: |
| <img src="docs/showcase/qwen_01_xianxia_poster.webp" alt="Xianxia Poster" height="260" /> | <img src="docs/showcase/zimg_01_cyber_alley.webp" alt="Cyber Alley" height="260" /> | <img src="docs/showcase/zimg_02_immortal_peaks.webp" alt="Immortal Peaks" height="260" /> |

</details>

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
2. 将压缩包内所有文件（`qwenimage_c.dll`、`flux3_c.dll`、`ideogram_c.dll`、`zimage_c.dll`、`h3image_c.dll`、`h3-ncnn-vulkan.exe`、`kandinsky-sr-ncnn-vulkan.exe`、`tts-server.exe`、`qwenimage_native.node` 等，Linux/macOS 为对应 `.so`/`.dylib`/无后缀二进制）解压到仓库根目录 `bin/`；
3. 按下方「原始精度 `.safetensors` 纯 Rust 转换指南」将所需模型放入 `models/`，执行 `bun start` 即可自动识别所有可用引擎。

### 方式 C：🤖 一键复制 Prompt，让你的 AI Agent 自动搭环境并转换原始 `.safetensors`

> 如果你使用 **Claude Code / Antigravity / Cursor / Codex**，直接复制下方整段 Prompt 发给你的 Agent（把 `<你的本地模型目录>` 替换成你存放 ComfyUI / HuggingFace `.safetensors` 的路径，若没有可留空自动下载 starter 包）：

```text
请帮我在当前机器部署 ncnn-image-studio（严格零 Python、纯 Vulkan 推理栈）并完成原始 safetensors 模型转换与自检：
1. 环境检查：检查显卡与显存（nvidia-smi 或 Vulkan 信息）、Bun (>=1.2) 与 Rust/Cargo（如需转换本地 safetensors）。不要安装 Python / PyTorch / Conda。
2. 克隆与拉取原生引擎：如当前不在仓库目录，执行 `git clone https://github.com/HeiSir2014/ncnn-image-studio.git && cd ncnn-image-studio`，然后运行 `bun run setup`（国内网络加 `HF_ENDPOINT=https://hf-mirror.com`）拉取当前平台预编译 `bin/`。
3. 原始精度 safetensors 转换（可选，我本地原始权重目录：<你的本地模型目录>）：
   - 如检测到 Qwen-Image-2.1 原始 safetensors（DiT / VAE / Qwen3-VL-8B），运行 `cargo run --release --manifest-path tools/qwenimage-convert/Cargo.toml -- --dit <dit> --vae <vae> --text-encoder <te> --dit-quant q4 --te-quant q4 --out models/qwenimage21-q4`（如有 4-Step LoRA 可加 `--lora <lora>:1.0`）。
   - 如检测到 FLUX.3 Image Klein 原始 safetensors 目录，运行 `cargo run --release --manifest-path tools/flux3-convert/Cargo.toml -- --src <flux3_src_dir> --out models/flux3-klein-q8sq --quant q8sq --te-quant q4`（8–12 GB 卡可用 `--quant q4sq`）。
   - 如检测到 Ideogram 4.6 原始 safetensors 目录（含 DiT、Qwen3-VL-8B 与 Flux2 VAE，无需下载 Magic Prompt LoRA），运行 `cargo run --release --manifest-path tools/ideogram-convert/Cargo.toml -- --src <ideogram_src_dir> --out models/ideogram-4.6-q8sq --dit-quant q8sq --te-quant q4sq`（输出 `14.26 GB`，DiT 仅 `8.08 GB`）。
   - 如检测到 Kandinsky-ImageSR-2.0-Flash 2B 原始 safetensors 目录（含 `transformer/` 与 `vae/`），运行 `cargo run --release --manifest-path tools/kandinsky-sr-convert/Cargo.toml -- -i <ksr_src_dir> -o models/kandinsky-sr-2b-q8sq --quant q8sq`（约 5 秒输出 `2.3 GB`）。
   - 如检测到 MiniMax H3-Video 原始 safetensors（FL2VA / Ref2VA / Video VAE / Audio VAE），先运行 `cargo run --release --manifest-path tools/h3video-convert/Cargo.toml -- --fl2va <fl2va> --ref2va <ref2va> --video-vae <vvae> --audio-vae <avae> --h3image-dir models/h3image --dit-quant q4 --out models/h3-turbo8`（如有 Turbo/Pika LoRA 加 `--fl2va-lora` / `--ref2va-lora`），再用 `bin/h3-ncnn-vulkan -m models/h3-turbo8 --export-q4sq models/h3-turbo8-q4sq` 离线烘焙原生 Q4_SQ (0=5) 权重。
   - 如检测到 RelayVSR 2x 的两个 safetensors，无需转换，直接复制到 `models/relayvsr/`。
4. 启动与自检：运行 `bun start` 启动 Studio（http://127.0.0.1:8787），调用 `GET /v1/models` 确认所有已转换模型在线；如已配置 H3-Video，顺便用 `bin/h3-ncnn-vulkan -m models/h3-turbo8-q4sq -p "smoke test" -s 768,448 -f 73 -l 9 --estimate-memory` 验证 100% 显存驻留并向我汇报结果。
```

---

## 📦 模型准备与纯 Rust 离线转换 / SmoothQuant 量化指南

> 所有转换与量化工具均为**零 Python 纯 Rust 原生程序**（位于 `tools/`），直接读取本地 ComfyUI `safetensors` 或已有 `ncnn` 权重，峰值内存低、支持流式处理与多线程加速。

### 推荐目录结构（`models/`）

```text
models/
├── loras/                                          # 运行时热加载 LoRA 目录（GET /v1/loras 自动发现）
│   ├── Qwen-Image-2.1-Fun-Acc-4Step.safetensors    # 4-Step 极速 LoRA
│   └── ...                                         # 自定义风格 / 摄影质感 LoRA（.safetensors）
├── qwenimage21-q4-base-4step/                      # Qwen-Image-2.1 4-Step 主力生图
├── qwenimage21-q8-turbo/                           # Qwen-Image-2.1 8-Step Turbo（Q8_SQ / W8A8-INT8）
├── flux3-klein-q8sq/                               # FLUX.3 Klein 5.6B 高保真版（Q8_SQ DiT + Qwen3-VL-4B TE；小显存可用 flux3-klein-q4sq/）
├── ideogram-4.6-q8sq/                              # Ideogram 4.6 全页中英排版与重打光编辑（14.26 GB：8.08 GB Q8_SQ DiT + Q4_SQ 13 层 TE + Flux2 VAE）
├── kandinsky-sr-2b-q8sq/                           # Kandinsky-ImageSR-2.0-Flash 2B 原生超分精修（Q8_SQ 仅 2.3 GB）
├── z-image-turbo/                                  # Z-Image-Turbo 9-Step 写实极速
├── h3image-direct-q8sq/                            # MiniMax H3-Image 2K Pure Q8_SQ（18.74 GB DiT，含共享 text_encoder / vision；小显存可用 h3image-q4sq/）
├── h3-turbo8-v12-q8sq/                             # MiniMax H3-Video 8-Step 双模式原生 Q8_SQ（fl2va v1.2 + ref2va v1.1；小显存可用 h3-turbo8-q4sq/）
├── h3-pika6-direct-q8sq/                           # MiniMax H3-Video Pika 6-Step 原生 Q8_SQ / Q4_SQ Ref2VA 极速
├── relayvsr/                                       # RelayVSR 2x 原始 safetensors（无需转换，直接放入即可）
│   ├── relayvsr_x2_lightx2v_int8_convrot.safetensors
│   └── relayvsr_flash_vae_x2_fp32.safetensors
├── qwen3-tts/                                      # Qwen3-TTS 0.6B / 1.7B 原始权重（Base / CustomVoice / VoiceDesign）
└── birefnet-dynamic/                               # BiRefNet_dynamic Vulkan 智能抠图
```

### 1. Qwen-Image-2.1：从原始精度 `.safetensors` 转换与 SmoothQuant 量化

```bash
# ① 从原始 BF16/FP8 ComfyUI safetensors 纯 Rust 零 Python 转换（支持 --lora 离线融合）
cargo run --release --manifest-path tools/qwenimage-convert/Cargo.toml -- \
  --dit /path/to/qwen_image_2.1_bf16.safetensors \
  --vae /path/to/qwen_image_vae.safetensors \
  --text-encoder /path/to/qwen_3_vl_8b_bf16.safetensors \
  --dit-quant q4 --te-quant q4 \
  --lora models/loras/Qwen-Image-2.1-Fun-Acc-4Step.safetensors:1.0 \
  --out models/qwenimage21-q4-base-4step

# ② （可选 SmoothQuant 进阶）采集 1 次真实激活统计（~10 MB 校准文件）并量化为 q8-sq / dynamic-q4-sq
QWEN_CALIB_OUT=calib.bin bin/qwenimage-ncnn-vulkan -m models/qwenimage21-q8-turbo -p "A cinematic portrait" -s 1024,1024 -r 42 -o tmp.png
cargo run --release --manifest-path tools/qwenimage-quantize/Cargo.toml -- \
  q8-sq models/qwenimage21-turbo/transformer/blocks.ncnn.param models/qwenimage21-turbo/transformer/blocks.ncnn.bin \
  out/blocks.ncnn.param out/blocks.ncnn.bin 0.995 --calib calib.bin --alpha 0.5
```

### 2. MiniMax H3-Video：从原始 `.safetensors` 转换 + 一键离线烘焙原生 `Q4_SQ (0=5)`（推荐默认）

```bash
# ① 从原始精度 ComfyUI safetensors 转换 H3-Video（自动链接复用 models/h3image 的 TE/Vision，支持 --fl2va-lora / --ref2va-lora 融合）
cargo run --release --manifest-path tools/h3video-convert/Cargo.toml -- \
  --fl2va /path/to/h3_fl2va_bf16.safetensors \
  --ref2va /path/to/h3_ref2va_bf16.safetensors \
  --video-vae /path/to/h3_video_vae.safetensors \
  --audio-vae /path/to/h3_audio_vae.safetensors \
  --h3image-dir models/h3image-q4sq \
  --dit-quant q4 --vae-quant q4 \
  --fl2va-lora /path/to/h3_turbo8_lora.safetensors --lora-scale 1.0 \
  --out models/h3-turbo8

# ② 一键离线烘焙为原生 Q4_SQ (0=5) 权重（同时烘焙 LoRA 与 vae/decoder，加载零 CPU 重排、自动全开 W4A8-INT8 + SageAttention）
bin/h3-ncnn-vulkan -m models/h3-turbo8 --export-q4sq models/h3-turbo8-q4sq

# ③ RelayVSR 2x 无需转换：直接将两个官方 .safetensors 放入 models/relayvsr/ 即可由 Vulkan 引擎原生加载
```

### 3. Ideogram 4.6、FLUX.3 Image Klein (5.6B) & Kandinsky-ImageSR-2.0-Flash (2B) 转换

```bash
# Ideogram 4.6（BF16/FP8 原始 safetensors -> 14.26 GB：8.08 GB Q8_SQ DiT + 5.86 GB Q4_SQ Qwen3-VL-8B 13层 Tap + Flux2 VAE）
# 无需下载 840 MB Magic Prompt LoRA（Studio 内置 DeepSeek Flash 自动生成官方结构化单行 JSON Caption）
cargo run --release --manifest-path tools/ideogram-convert/Cargo.toml -- \
  --src /path/to/ideogram-4.6-src \
  --out models/ideogram-4.6-q8sq \
  --dit-quant q8sq --te-quant q4sq

# FLUX.3 Image Klein 5.6B（推荐 Q8_SQ 高写实保真；8–12 GB 显卡可选 --quant q4sq，约 3.8 GB DiT）
cargo run --release --manifest-path tools/flux3-convert/Cargo.toml -- \
  --src /path/to/flux3-klein-src \
  --out models/flux3-klein-q8sq \
  --quant q8sq --te-quant q4

# Kandinsky-ImageSR-2.0-Flash 2B（4.65s 将 4.04 GB BF16 + FLUX.1 16ch VAE 转为 2.3 GB Q8_SQ，avg_cos = 0.99994）
# 目录结构需包含 transformer/（config.json + diffusion_pytorch_model.safetensors）与 vae/（FLUX.1-schnell 16ch VAE）
cargo run --release --manifest-path tools/kandinsky-sr-convert/Cargo.toml -- \
  --input /path/to/kandinsky-sr-2b-src \
  --output models/kandinsky-sr-2b-q8sq \
  --quant q8sq
```

### 4. MiniMax H3-Image & Z-Image-Turbo 转换

```bash
# MiniMax H3-Image（含离线烘焙 6-Step H3FIXED 调制表）
# ⚠️ 重新转换或替换 transformer-core.ncnn.* 后，必须用 `--only modulations`
#    重新烘焙 fixed-modulations-bf16.bin，否则 bank 模型身份校验失败、
#    H3 引擎初始化报错（fixed modulation bank does not match model or execution backend）
cargo run --release --manifest-path tools/h3image-convert/Cargo.toml -- --help

# Z-Image-Turbo（默认 Q8_0，运行时可设 ZIMAGE_W8A8_INT8=1 开启 INT8 16×16×32 CoopMat）
cargo run --release --manifest-path tools/zimage-convert/Cargo.toml -- --help
```

---

## ⚡ 实测性能基准（RTX 4070 Ti SUPER 16 GB · INT8 `16×16×32` CoopMat + SmoothQuant）

> 全系引擎采用 **`INT8 16×16×32 → INT32` Cooperative Matrix** 与 **SmoothQuant（`Q8_SQ` / `Q4_SQ`）**，在 NVIDIA Ada / Ampere / Blackwell 等支持 INT8 Tensor Core 的显卡上直接释放 **4× 矩阵峰值算力（RTX 4070 Ti SUPER: 353 TOPS INT8 vs 88 TFLOPs FP16→FP32）**，K 循环全程零浮点、零反量化、零图改写。

### 1. INT8 `16×16×32` CoopMat + SmoothQuant 提速实测

| 引擎 & 任务 | 基线 (`W8A16` / `W4A16` FP16 CoopMat) | 新引擎 (`INT8 16×16×32` CoopMat) | DiT 实测加速 | 显存 / 体积变化 | 画质验证 (SSIM / PSNR) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Qwen-Image 8-Step Turbo (`1024×1024`)** | `20.13 s` (`2,108 ms/step`, Q8_0) | **`9.88 s`** (`1,037 ms/step`, `q8-sq`) | **`2.04×`** | `6.91 → 6.51 GB` | **`0.9834` / `34.54 dB`**（近乎无损） |
| **Qwen-Image 8-Step 1-Ref 编辑 (`1024×1024`, `v0.8.1`)** | `64.54 s` (冷) / `~53 s` (热态驱逐), `1,601 ms/step` | **`29.71 s` (冷) / `13.36 s` (热态 L1)**（`1,165 ms/step`，Prefill `1.05s`） | **`2.17×` (冷) / `4.0×` (热)** | `Q4_SQ` TE (`4.61 GB`) 全常驻零驱逐 | 暗场 **`28.58 dB` / `0.868`**（`ΔYAVG < 0.6%`） |
| **Qwen-Image 8-Step Turbo 4-bit (`1024×1024`)** | `16.68 s` (`1,707 ms/step`, Q4_1) | **`12.11 s`** (`1,181 ms/step`, `q4-sq`) | **`1.45×`** (vs Q4) / **`1.79×`** (vs Q8) | `4.42 → 3.84 GB` | **`0.9376` / `26.77 dB`**（反超 Q4_1） |
| **Qwen-Image 4-Step Base (`1024×1024`)** | `~7.2 s` (`1,800 ms/step`, Q4_1) | **`~4.3 s`** (`1,052 ms/step`, `q8-sq`) | **`1.68×`** | 8.8 GB 100% 常驻 | 手部/细节优于原版 Q4_1 |
| **MiniMax H3-Video (`960×544 56f 8-step`)** | `85.78 s` (`11.82 s/step`, Q4_1) | **`59.93 s`** (`Q4_SQ` 100% 常驻) / **`35.9–37.7 s` DiT** (`4.86–4.99 s/step`, 直转 `Q8_SQ` + 块内常驻 Paged 留存) | **`1.43× – 2.37×`** | `Q4_SQ` DiT `11,993 MiB` (**-2.34 GB**)；`Q8_SQ` 块内常驻提速 `-16%` (`PSNR=inf`) | 直转 `Q8_SQ` 消除旧版二次量化误差，支持 `fl2va v1.2 + ref2va v1.1` |
| **MiniMax H3-Video 1080P (`1792×1024 73f Pika 6-step + RelayVSR 2x`)** | ComfyUI `--sage`: `103.46 s`（早期 `h3-ncnn-vulkan` 纯 GPU `68.05 s`） | **全链路 `~50.5 s`（纯 GPU `31.0 s`**：DiT `16.76 s` + Video VAE `7.9 s` + Wan `2.66 s` + Flash 2x `3.79 s`，开启 `--spectral on --spark 0.2`） | **反超 ComfyUI `2.05×`（纯 GPU `2.20×` 提速）** | DiT VRAM 仅 **`11.0 GiB`**（`0 PCIe` 交换；124f 仅 `11.5 GiB`） | Wan / QuantGemm 优化比特级 `PSNR inf`；720p Spark `1.81×` 零漂移 |
| **Codec-Native H3 CTU / GOP I/B (`768×448 90f 8-step`)** | 全密度基线：`45.62s` (静态) / `48.00s` (奔马) | **`35.64 s`** (`--codec-skip 0.70`, 跳过步 `2.92s`) / **`34.41 s`** (`--codec-gop 4`, Stage-1 `2.70s`) | **单步 `1.86×` / `2.11×` · 总计 `1.40×`** | **零额外显存**（24ms 合成 13 帧双向 MV B 帧） | 零块效应、零多腿鬼影、高速跟拍锐利 |
| **Codec-Native H3 分钟级真 1080P (`20s` / `2m 1920×1088`)** | 传统单窗：OOM 无法运行 | **20s (`1920×1088` 481f)** 单 GOP `38.2s`；**真 2 分钟 1080P (`120.625s` 2,895f)** 85 GOP 单窗恒定 `33.3–36.0s` | **显存 $O(T^2) \to O(1)$** | **DiT 恒定 `11,170 MiB`**；Chunked VSR `~6.8 GB`；Audio `284 MiB` | Dual-Slot DPB + A3 动作后锁定：0 循环、人脸 100% 锐利、2 分钟首尾闭环 |
| **MiniMax H3-Image 2K (`1920×1088 6-step`)** | `17.54 s` (Q4_1) | **`10.54 – 11.16 s`** (`Direct Q4_SQ`) / **`11.66 – 13.76 s`** (`Pure Q8_SQ`) | **`1.57× – 1.66×`** | `9.99 GB` (`Q4_SQ`) / `18.74 GB` (`Pure Q8_SQ`) | 真 INT8 直转 `Pure Q8_SQ` 彻底修复 4-bit FFN 小脸/眼睛畸变 |
| **Ideogram 4.6 (`832×1248` / `896×1344` / `768×1344` 12-step)** | 上游 BF16 `~33.1 GB`（16 GB 卡无法常驻） | **`40.1 s` DiT（`3.21 s/step` · VAE `1.36 s`）**；80 字双语海报全链路 **`70.4 s`**；参考图重打光编辑 **`81.5 s`**（`ideogram_c.dll` FFI） | **`W8A8-INT8` CoopMat 零换页** | DiT 仅 **`8.08 GB`**（`Q8_SQ` 100% 显存常驻，总盘占 `14.26 GB`） | 80 字中英数海报 **100% 零错字零乱码**；参考图重打光面部/衣着像素级一致 |
| **FLUX.3 Klein 5.6B (`1024×1024 12-step`)** | `112.0 s` (初版 16s) | **`9.60 s`** (RTX 3060 · `W4A8` + `SageAttention` + `TaylorSeer`) | **`11.67×`** | DiT `3.8 GB` (`Q4_SQ`) / `5.8 GB` (`Q8_SQ`) | `24.69 dB`（1:1 零塑料感 · 支持 2K/4K 金字塔） |
| **Kandinsky-ImageSR-2.0-Flash 2B (`1-step`)** | BF16 `4.04 GB` (`3.88 GB` DiT + `160 MB` VAE) | **RTX 3060 12G `2MP (1152×1728) ×1` DiT `8.00 s`（冷态全链路 `33.7 s`）**；**Apple M4 `736×1280 ×1` `19.0 s` / `×2 (3.77MP)` `77.9 s`** | **`W8A8-INT8` CoopMat + $O(N)$ NA2D** | 模型仅 **`2.3 GB`**（`Q8_SQ`），`8MP (2304×3456)` 零 OOM | **`avg_cos = 0.99994`** + 5 层小波校色（零偏色/零接缝） |
| **Z-Image-Turbo (`1024×1024 9-step`)** | `W8A16` (Q8_0) | `W8A8-INT8` (`ZIMAGE_W8A8_INT8=1`) | 暖态 DiT **~2×** | 显存不变 | `0.9205` / `23.82 dB`（未校准） |

### 2. `h3-ncnn-vulkan` vs `ComfyUI --sage` 同参数 1080P 实测对比（RTX 4070 Ti SUPER 16 GB）

> 测试条件严格对齐：同显卡（`RTX 4070 Ti SUPER 16 GB`，Windows WDDM）、同模型权重（`MiniMax H3` + `Pika 6-Step Ref2VA` + `RelayVSR 2x`）、同 3D 锚定首帧 + 音色克隆参考音 + 同 Seed（`193711`）、同分辨率 `896×512 → 1792×1024 (1080P)`。

| 对比维度 | `ComfyUI --sage`（PyTorch 2.14 + CUDA 13.0） | **`h3-ncnn-vulkan`（原生 `Q4_SQ` + Vulkan CoopMat）** | 实测差距 |
| :--- | :---: | :---: | :--- |
| **运行时与依赖** | Python + PyTorch + CUDA + SageAttention + 节点生态 | **零 Python、零 CUDA、单二进制 `37 MB`** | 零环境冲突，跨 NVIDIA / AMD / Apple 通用 |
| **73 帧（3.0s · 1792×1024）总耗时** | `103.46 s`（含异步 PCIe 权重换入） | **`~50.5 s`（纯 GPU `31.0 s`；纯全密度无 Spectral `~63 s`）** | **反超 ComfyUI `2.05×`（`-51%`）** |
| **73 帧 DiT 峰值显存** | `~15.2 GiB`（触发 PCIe 异步卸载） | **`11.0 GiB`**（`0 MiB` PCIe 交换） | **直省 ~4.2 GiB 显存** |
| **124 帧（5.2s · 1792×1024）显存与批渲染** | 16 GB 显存高度吃紧，频繁换页 | **DiT 仅 `11.5–11.99 GiB`（`0 PCIe` 交换）**；《停课铃》12 镜 62s 正片 `BATCH_RUN` 全程 `24m 52s`（现叠加新优化进一步缩短） | 16 GB 单卡轻松连拍 60s 1080P 短剧 |
| **核心加速子项实测** | — | `QuantGemm` 8-wide L2 Swizzle + 2×16b SWAR + **`128×128 8-warp`** + `H3QuantFFN` 5 合 1 + **`Spark Top-20%`**（720p `13.44→7.38s/step` = **`1.81×`**）+ **`2D-DCT Spectral`**（DiT `40.79→16.76s` = **`2.43×`**）；`VaeFused` 4 合 1（`16.21→7.87s`）；RelayVSR Wan **GPU Im2col + 单 Pass `ConvRot256` + 双缓冲异步 `VkTransfer` DMA + NVMe 预热**（`9.91→2.66s` = **`3.70×`**，比特级 `PSNR inf`）；Flash 2x **CoopMat + 持久 KV 槽**（`9.17→3.79s` = **`2.38×`**） | 全部核心 kernel 比特级 `PSNR inf`，杜绝 ComfyUI 偶发水印幻觉 |

### 3. 磁盘体积压缩对比（vs 官方原版 BF16/FP32）

| 引擎 / 模型 | 官方原版体积 | 本项目量化体积 | 体积缩减 | 16 GB 显卡运行态 |
| :--- | :---: | :---: | :---: | :--- |
| **Qwen-Image-2.1** | ~29.0 GB | **11.56 GB** (`Dynamic-Q4`) / **3.84 GB** (`q4-sq` DiT) | **-60% ~ -70%** | 100% 显存常驻（`0 MiB` 分页） |
| **Z-Image-Turbo** | ~20.6 GB | **9.19 GB** (`Q8_0`) | **-55%** | 100% 显存常驻，支持至 **4MP (`2048×2048`)** |
| **MiniMax H3-Image** | 93.46 ~ 119.57 GB | **31.67 GB**（`Q4_SQ` DiT 仅 `9.99 GB`） | **-66% ~ -74%** | 100% 显存常驻（`0 MiB` 分页） |
| **FLUX.3 Klein (5.6B)** | ~20.4 GB (FP8+BF16) | **~6.2 GB** (`Q4_SQ` DiT `3.8 GB`) / **~8.2 GB** (`Q8_SQ` DiT `5.8 GB`) | **-60% ~ -70%** | **8–12 GB 显卡 100% 常驻**，支持 1K/2K/4K 与 TE/DiT 拆分 |
| **Ideogram 4.6** | ~33.1 GB (BF16 DiT + Qwen3-VL-8B + Flux2 VAE) | **14.26 GB**（`Q8_SQ` DiT `8.08 GB` + `Q4_SQ` 13 层 TE `5.86 GB` + VAE `0.32 GB`） | **-57%** | **16 GB 显卡 100% 常驻（`0 MiB` 分页）**，无需 840 MB Magic Prompt LoRA |
| **Kandinsky-ImageSR-2.0-Flash (2B)** | 4.04 GB (BF16 DiT + FLUX.1 VAE) | **2.30 GB**（`Q8_SQ` DiT `2.14 GB` + FP16 VAE `160 MB`） | **-43%** | **8 GB 独显 / 16 GB Mac 零换页**，`8MP` 线性显存零 OOM |
| **MiniMax H3-Video** | ~206 GB | **24.29 GB** 增量（`Q4_SQ` DiT `9.99 GB`，Video VAE `1.47 GB`） | **-87%** | **T2VA / FL2VA / Ref2VA 均 `0 MiB` 磁盘分页** |

---

## 🎨 Ideogram 4.6 零 Python 引擎与全页中英排版实战指南

独立纯 C++17/Vulkan 子模块 [`ideogram-ncnn-vulkan`](https://github.com/HeiSir2014/ideogram-ncnn-vulkan) 将 Ideogram 4.6 的 **34 层 `Q8_SQ` DiT（`8.08 GB` 全驻留）+ Qwen3-VL-8B 13 层多尺度 Tap（`Q4_SQ` `5.86 GB`）+ Flux2 16× VAE + 纯 C++17 `Diff Snapback`** 封装为与 Studio 统一 `qi_*` 线协议兼容的 `ideogram_c.dll` / `libideogram_c.so` / `libideogram_c.dylib`。

- **为什么 Ideogram 4.6 的整页中文小字如此锐利**：相比 32× 空间压缩引擎，Ideogram 4.6 采用 **16× Flux2 空间步长（4× latent token 密度）** + 34 层 `Q8_SQ` 无损 8-bit 权重；在 `896×1344` 三引擎（Qwen-2.1-Turbo / H3-Image / Ideogram 4.6）中文全页排版对比测试中，Ideogram 4.6 在宣纸杂志微型页脚（`第 46 期 定价 ¥68.00 ISSN 2026-0460`）与 80 字中英数深色科技卡片海报中均达成 **100% 零错字、零模糊、零凭空乱码**。
- **DeepSeek Flash 原生单行 JSON Caption（零额外显存替代 840 MB Magic Prompt LoRA）**：Studio 提示词优化器已内置 Ideogram 4.6 官方 JSON Schema——文生图自动生成 `{"caption","compositional_deconstruction","lighting","style",...}`，多图编辑自动使用 `image 1`/`image 2` 标签生成 `{"instruction_caption",...}`，并自动剥离官方会引起画幅/边框污染的 `aspect_ratio`/`target_canvas`/`bbox` 字段。在 Studio 中选中 `ideogram-4.6` 后点击一次 **「AI 润色」** 即可直接释放全部排版与构图实力。
- **纯 C++17 `Diff Snapback` 无痕编辑保真**：命令行传 `--snapback`（或在 Studio 服务端设 `IDEOGRAM_SNAPBACK=1`），可在局部编辑后基于差值掩膜将未改动背景像素平滑回贴至原图，兼顾重打光自然度与非编辑区像素级一致。

```bash
# 独立原生 CLI（文生图 12 步，支持 Windows 原生 UTF-8 中文提示词）
bin/ideogram-ncnn-vulkan -m models/ideogram-4.6-q8sq \
  -p '{"caption":"极简高级中文杂志封面..."}' -s 896,1344 -l 12 -r 42 -o poster.png

# 独立原生 CLI（参考图无痕重打光编辑 + 可选 --snapback）
bin/ideogram-ncnn-vulkan -m models/ideogram-4.6-q8sq \
  -i ref_person.png -p '{"instruction_caption":"Keep the exact woman from image 1 and relocate her into a sunlit vintage wooden bookstore..."}' \
  -s 768,1344 -l 12 -r 42 -o edit_bookstore.png

# Studio OpenAI 兼容 API（与 Qwen / FLUX.3 / H3-Image 统一接口）
curl -s http://127.0.0.1:8787/v1/images/generations \
  -H "Authorization: Bearer $AGI_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"ideogram-4.6","prompt":"现代极简中英文科技发布会海报...","size":"896x1344"}'
```

---

## ✨ Kandinsky-ImageSR-2.0-Flash (2B) 原生超分与原地精修指南（全模型通用）

内置纯 C++17/Vulkan 超分引擎 [`kandinsky-sr-ncnn-vulkan/`](kandinsky-sr-ncnn-vulkan/)，将 **47 层 Flash DiT + `31×31` 滑窗 Neighborhood FlashAttention（$O(N)$ 线性显存）+ 4 子图零 WDDM TDR 拆分 + 边界感知 Hann Tiled FLUX.1 16ch VAE + 5 层小波校色** 打包进单个零 Python 原生二进制，**适配 Studio 内全部生图模型**（`Qwen-Image-2.1` / `Ideogram 4.6` / `FLUX.3 Klein` / `Z-Image-Turbo` / `MiniMax H3-Image`）及任意外部照片。

### 1. 参数调优速查（`scale` 与 `creativity`）

| 参数 | 推荐取值 | 效果与适用场景 |
| :--- | :---: | :--- |
| **`scale`**（倍率） | **`1`** | **原分辨率 1 步细节精修**：消除 AI 皮肤塑料感、锐化发丝/瞳孔/织物纹理，不放大画幅（最快） |
| | **`2`**（默认 ⭐） | **2× 高清放大（黄金甜点）**：输出如 `1K → 2K` / `2MP → 8MP`，清晰度与速度最佳平衡 |
| | **`4`** | **4× 超清海报放大**：适合小图 / 裁切图打印级输出（注意输出像素较大，建议输入短边 ≤ 768） |
| **`creativity`**（重绘强度 `0–8`） | **`0`** | **严格保真**：文字海报、证件照、严谨人脸五官与产品文字防变形 |
| | **`2`**（默认 ⭐） | **克制写实细节**：人像毛孔、自然发丝、胶片颗粒、建筑材质，保持原图构图与长相不变 |
| | **`4–6`** | **强质感重绘**：修复低清糊图、大幅增强织物/树叶/水纹微纹理 |
| | **`7–8`** | **高创造力再造**：允许模型显著补全缺失的局部细节与表面材质 |

### 2. Studio 无缝交互体验（创作后置 + 历史作品原地精修）

- **创作区自动后精修胶囊**：生图/编辑面板内置「✨ 超清精修」胶囊开关，支持为任意生图模型自动串联 1 步 Kandinsky-SR（API 仅需在 `POST /v1/images/generations` 中追加 `"sr_scale": 2, "sr_creativity": 2`）。
- **历史作品零跳转原地超分**：在画廊卡片悬停栏或 Lightbox 大图详情页底部即可直接唤起精修面板，**无需跳转回创作区**；完成后保留原图并自动切换至**左右拉帘 Before/After 对比视图**，支持一键开启 **`2×` 局部细节同步放大** 逐像素检验发丝与肌理。

### 3. 命令行与 API 调用示例

```bash
# 独立原生 CLI（单图 2× 超分，creativity=2）
bin/kandinsky-sr-ncnn-vulkan -m models/kandinsky-sr-2b-q8sq \
  -i input.png -o output_2x.png --scale 2 --creativity 2 --gpu 0

# Studio OpenAI 兼容端点（支持 image_url 或 multipart/form-data 上传，支持异步任务与集群自动路由）
curl -s http://127.0.0.1:8787/v1/images/upscale \
  -H "Authorization: Bearer $AGI_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"image_url": "/files/xxx.png", "scale": 2, "creativity": 2}'
```

---

## 🛠️ 不同显卡调优手册（图像生成 & 视频生成）

### 1. 按显存容量分档推荐配置

| 显卡档位 | 图像生成推荐方案 | 视频生成（H3-Video）推荐方案 | 关键调优参数 |
| :--- | :--- | :--- | :--- |
| **8 GB 独显**（RTX 3060 / 4060） | `Qwen-Image dynamic-q4-sq` (`3.84 GB`) + `FLUX.3 Klein q4-sq` + `Z-Image-Turbo` + `Kandinsky-SR 2B` (`2.3 GB`) | `480×288` ~ `640×384`, 49f, `h3-turbo4` (4步) | `QI_IDLE_UNLOAD_SEC=60`、`--vram-budget 7200`、`--kv-cache-mib 2048` |
| **12 GB 独显**（RTX 3060 12G / 4070） | `Qwen-Image q4-sq / q8-sq` + `Ideogram 4.6 Q8_SQ` (`8.08 GB` DiT) + `FLUX.3 Klein q8-sq`（推荐搭配局域网 TE 拆分）+ `Kandinsky-SR 2B`（至 `8MP` 零 OOM） | `768×448` ~ `832×480`, 56f, `h3-turbo8` (`Q4_SQ`) | `--vram-budget 11200`、`--draft-scale 0.5 --draft-steps 4`、`--rough-mode 2` |
| **16 GB 独显**（RTX 4070 Ti SUPER / 4080 / 5070 Ti / RX 9060 XT） | **全引擎 100% 常驻**：`Qwen q8-sq` (4步 4.3s) + `Ideogram 4.6 Q8_SQ` (全页排版/编辑) + `FLUX.3 Klein` + `H3-Image 2K Pure Q8_SQ` + `Z-Image 4MP` + `Kandinsky-SR 2B` | **1080P 直出黄金配方**：`896×512 → 1792×1024`（`Pika 6-Step` 或 `原生 8-Step` + `RelayVSR 2x`），`0 PCIe` 交换 | `h3-pika6-q4sq` DiT 仅 `11.0–11.5 GiB`（73f 热态 `~74.4s`，124f 批渲染 `124s/镜`），建议 `--vram-budget 14200` |
| **24 GB+ 独显**（RTX 3090 / 4090 / 5090） | 全引擎 `q8-sq` / `BF16` 全开，`batch > 1` 并发 | 原生 `1280×704` ~ `1344×768` 121f（5 秒+）100% 常驻直出 | `--kv-cache-mib 8192`、`--rough-mode 0`（全精度无跳过） |
| **Apple Silicon (16~64 GB 统一内存)** | `Qwen-Image` / `FLUX.3` / `Kandinsky-SR 2B`（`×1` `19s`）/ `Z-Image`（Metal → MoltenVK）；极适合充当局域网 `encode` 文本编码节点 | 32 GB+ 统一内存可流畅运行 `h3-turbo8` (`Q4_SQ`) | 推荐设为 `QI_WORKER_ROLES=encode,full` 接入 Gateway 与 12 GB 独显协同（见下节集群配置） |

### 2. 16 GB 显卡 1080P 视频直出黄金配方（`1792×1024`，零 PCIe 交换，快于 ComfyUI）

离线使用 `--export-q4sq` 烘焙原生 `Q4_SQ (0=5)` 权重后，直接配合 `RelayVSR 2x` 与 `.raw.mkv` 无损直出即可在 16 GB 单卡上实现 **1080P 零换页极速生成**（引擎自动开启 W4A8-INT8 Tensor Core + `H3HeadGroupAttention` + `H3AdaLN` + `VaeFused` + `SageAttention` + `AsyncFrameWriter`，无需任何环境变量）：

```bash
# Pika 6-Step Ref2VA 1080P（73f ~81-88s，124f 批渲染 ~124s/镜，11.0-11.5 GiB DiT VRAM）
bin/h3-ncnn-vulkan -m models/h3-pika6-q4sq \
  -t ref2va -i firstframe_1080p.png -i char_anchor.png \
  --reference-audio voice_ref.wav --reference-short-edge 512 \
  -p "Camera: ... Scene & Lighting: ... Action: ... Dialogue: <d>[Chinese] ...</d> Soundscape: ... Music: None." \
  -s 896,512 -f 124 -l 7 --sampler lcm \
  --sigmas "1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0" \
  --spectral on --spark 0.2 \
  --vsr-2x models/relayvsr/relayvsr_x2_lightx2v_int8_convrot.safetensors \
  --vsr-vae models/relayvsr/relayvsr_flash_vae_x2_fp32.safetensors --vsr-detail 1.0 \
  --vram-budget 14200 -r 193701 -o shot01.raw.mkv

# 原生 8-Step 全模式（T2VA / FL2VA / Ref2VA）只需切换 -m models/h3-turbo8-q4sq -l 9 --sampler res_multistep
```

> **Codec-Native H3 无对白横屏长镜头配置（`v0.9.1` 引擎实测：20s 真 1080P ~13 min / 2 分钟 `1280×768` ~31.5 min，16 GB 显存 $O(1)$，建议搭配 `--checkpoint-dir` 断点续传）**。注意：这是旧引擎上的实测配置，**不再称为"黄金配方"**——当前引擎已把 DPB 窗口内的 `--codec-gop` 锚点步数封顶为 2、并改用 AV1 `GOLDEN_FRAME` 滚动刷新取代 A3 锁，数字无法逐位复现；用同类 `--md-window 56` + `--codec-gop 4` 配置拍竖屏带对白短剧时我们遇到过方块、串场与重复动作（详见[论文 §5](docs/codec-native-h3/README.md)）。带多个镜头 / 对白的场景请改用上面的多镜头配方。

```bash
# v0.9.1 实测配置：20 秒真 1080P（960×544 → 1920×1088，DiT 恒定 11.16 GiB）；2 分钟 1280×768 实测用 -s 640,384 -f 2880 --md-window 73 --md-overlap 17
bin/h3-ncnn-vulkan -m models/h3-turbo8-q4sq \
  -p "Beat 1 || Beat 2 || Beat 3 || Beat 4" \
  -s 960,544 -f 480 -l 9 --sampler res_multistep \
  --md-window 56 --md-overlap 13 --md-blend dpb --dpb-refresh-beat \
  --codec-gop 4 --checkpoint-dir ./ckpt_long \
  --vsr-2x models/relayvsr/relayvsr_x2_lightx2v_int8_convrot.safetensors \
  --vsr-vae models/relayvsr/relayvsr_flash_vae_x2_fp32.safetensors --vsr-detail 1.0 \
  --vram-budget 13200 -r 42 -o output_20s_1080p.webm
```

> **多镜头对白短剧配方（竖屏 `544×960` → RelayVSR 2× 真 1080P，每镜 1 个原生 ~5s 大窗，已用 24 镜 2 分钟短剧实测）**：

```bash
# 每个 "||" 分镜以 "1w:" 开头（严格 1 个原生 121f 窗口，避免同一句动作被喂给第 2 窗重演）
# --dpb-idr-beat：跨镜头按 H.265/AV1 IDR 干净硬切（清空 STR 重叠，仅保留首帧 Slot-0 人脸记忆）
# --live-webm：零 FFmpeg 边生成边写出可播放的 WebM Cluster；--checkpoint-dir：每窗落盘，可断点续出
bin/h3-ncnn-vulkan -m models/h3-turbo8-q4sq -t t2va \
  -p "1w:镜头1 || 1w:镜头2 || ..." \
  -s 544,960 -f 2861 -l 9 --sampler res_multistep \
  --md-window 121 --md-overlap 0 --md-blend dpb --dpb-idr-beat \
  --stream-vae --live-webm out_live.webm --checkpoint-dir ./ckpt \
  --vsr-2x models/relayvsr/relayvsr_x2_lightx2v_int8_convrot.safetensors \
  --vsr-vae models/relayvsr/relayvsr_flash_vae_x2_fp32.safetensors \
  --vram-budget 13800 -r 2026 -o out_1088x1920.webm

# 个别镜头不满意：只重拍第 N 窗（1-based，保留其余已算好的镜头），再用同一条命令断点导出
#   追加 --reroll-wins 23,24
```

> **带口型对白镜头的写法（实测经验，非通用结论）**：对白用官方 H3 格式 `(S1) says: <d>[Chinese] 台词原文</d>`，画面描述写英文；`<d>`/`</d>` 等 7 个特殊 Token 引擎已内置注册。Prompt 里**不要写 `9:16竖屏`**（画幅由 `-s` 决定），并建议对白镜头**不开 `--codec-gop`**（半帧率视频与全帧率音频的联合口型对齐未经验证）。竖屏中文对白镜头仍可能偶发烧录硬字幕（MiniMax H3 社区也有同类反馈）：对策是换种子 `--reroll-wins` 重拍该镜；仍不行时，用该镜干净首帧 + 原声以 `-t fl2va -i first.png --drive-audio audio.wav` + 纯英文 Prompt 重出该镜。

### 3. 核心加速与调优环境变量

| 环境变量 | 适用引擎 | 说明 |
| :--- | :--- | :--- |
| `QWEN_W8A8_INT8=1` | Qwen-Image (`Q8_0`) | 对旧版 `Q8_0` 权重即时开启 `16×16×32` INT8 CoopMat（`q8-sq`/`q4-sq` 模型自动开启，无需设置） |
| `H3_W4A8_INT8=1` | H3-Video / H3-Image (`Q4_1`) | 对旧版 `Q4_1` 模型加载期即时转 `Q4_INT` 跑 INT8 CoopMat（推荐离线 `repack-q4-sq` 省去加载转换时间） |
| `H3_NO_HEADGROUP_QKV=1` | H3-Video (`Q4_SQ` / `Q8_SQ`) | 关闭默认开启的 `H3HeadGroupAttention` 头分组融合注意力（仅用于 A/B 对比调试；默认开启可省 **0.4–1.56 GB** 显存并提速 ~3%） |
| `ZIMAGE_W8A8_INT8=1` | Z-Image-Turbo (`Q8_0`) | 开启 `16×16×32` INT8 CoopMat 加速 |
| `H3IMAGE_ROUGH_MODE` | H3-Image | `0`（全精度）~ `3`（激进复用），默认 `2`（画质几乎无损且提速显著） |
| `H3VIDEO_VRAM_BUDGET_MB` | H3-Video | 手动限制视频子进程显存预算（MB），防止多任务抢占导致 OOM |
| `QI_IDLE_UNLOAD_SEC` | Studio 服务端 | 图像引擎空闲自动卸载显存秒数，适合 8~12 GB 小显存卡或与视频引擎混跑 |
| `QI_LORA_DIR` | Qwen-Image / Studio | 自定义运行时 LoRA 目录（默认 `models/loras`，由 `GET /v1/loras` 自动扫描注册） |
| `QI_UPSCALE_BIN_PATH` / `QI_UPSCALE_MODEL_DIR` | Kandinsky-SR 2B | 超分二进制路径（默认 `bin/kandinsky-sr-ncnn-vulkan[.exe]`）与 `Q8_SQ` 权重目录（默认 `models/kandinsky-sr-2b-q8sq`） |
| `FLUX3_C_DLL_PATH` | FLUX.3 Klein | 手动指定 `flux3_c` 动态库路径（默认自动探测 `bin/` 与子模块编译目录） |
| `IDEOGRAM_C_DLL_PATH` / `IDEOGRAM_SNAPBACK` | Ideogram 4.6 | 手动指定 `ideogram_c` 动态库路径；设为 `IDEOGRAM_SNAPBACK=1` 时开启纯 C++17 差值掩膜 `Diff Snapback` 像素回贴保真 |
| `QI_WORKER_ROLES` / `QI_WORKER_LAN_GROUP` | 分布式集群 | 设置节点角色（`full` / `encode` / `denoise,full`）与局域网组标签，开启 Qwen / FLUX.3 跨机 TE+DiT 流水线拆分 |
| `QI_TTS_IDLE_UNLOAD_SEC` | Qwen3-TTS (`tts-server`) | TTS 空闲自动退出释放 CUDA/Metal 显存秒数（默认 `180`） |
| `TTS_MODELS_DIR` / `TTS_DEVICE` | Qwen3-TTS | 本地权重目录（默认自动探测 `models/qwen3-tts` 与子模块目录）与设备（`cuda`/`metal`/`cpu`/`auto`） |

---

## 🎙️ Qwen3-TTS 语音工坊与短剧配音实战指南（纯 Rust · 零 Python · 零 FFmpeg）

集成纯 Rust 子模块 `qwen3-tts-candle`，由 Worker 单卡 `GpuScheduler` 统一仲裁 **Image / Cutout ↔ H3-Video ↔ Qwen3-TTS** 三路显存（切入 TTS 自动释放图/视频，连续多句配音 100% 热驻留，切回或空闲自动释放显存），并在 `server/native` 中静态内嵌 **RFC 7845 Ogg Opus + LAME MP3** 编码器（**零 FFmpeg**，默认 `opus` 32 kbps 较 WAV 省流 **`11.6×`**，10 秒语音仅 `~41 KB`，且支持原生 `2.28 ms` 解码回传克隆）。GitHub Release 原生包与桌面端已内置预编译 `tts-server`（Windows CUDA 13、Linux CPU、macOS arm64 Metal），`bun run setup` 自动安装到 `bin/`。

### 1. `0.6B` vs `1.7B` 模型选型与实测参考（RTX 4070 Ti SUPER 16 GB）

| 模型权重（`models/qwen3-tts/`） | 参数 `model_size` | 角色与能力 | 显存 (BF16) | 推荐场景 |
| :--- | :---: | :--- | :---: | :--- |
| `Qwen3-TTS-12Hz-0.6B-Base` | `0.6b` | 声音克隆（ICL） | ~2.5 GB | 高频批量对白、快速出片（默认极速） |
| `Qwen3-TTS-12Hz-1.7B-Base` | `1.7b` | 高保真声音克隆（ICL） | ~4.5 GB | 主角特写、细腻气息与情绪还原 |
| `Qwen3-TTS-12Hz-0.6B-CustomVoice` | `0.6b` | 9 位预设发言人 | ~2.5 GB | 无情绪指令的极速播报 |
| `Qwen3-TTS-12Hz-1.7B-CustomVoice` | `1.7b` | 9 位预设发言人 + `instruct` | ~4.5 GB | 需自然语言控制语气/情绪/语速时自动启用 |
| `Qwen3-TTS-12Hz-1.7B-VoiceDesign` | 固定 `1.7b` | 零参考音纯文本捏声 | ~4.5 GB | 创作全新角色声线（热态 2.96s 语音仅 **`1.83 s`**，`1.62×` 实时） |

> 9 位内置预设发言人：`serena`、`vivian`、`uncle_fu`、`ryan`、`aiden`、`ono_anna`、`sohee`、`eric`、`dylan`。

### 2. 短剧 / 动画配音黄金工作流（情绪库 Emotion Bank + 零重复上传）

`Base` 克隆模型本身不接受 `instruct`，情绪与节奏完全来自参考音频的 ICL 迁移，因此实战推荐 **3 步情绪库范式**：

1. **准备角色多情绪参考音（6–10 秒/段）**：用 Studio「🎙️ 语音工坊 (`/tts`)」或 `POST /v1/audio/voice-design`（或实录干声）为每个核心角色准备 2–4 段情绪样本（如 `hero_calm`、`hero_angry`、`hero_sad`）。
2. **提取 `.bin` 声纹并永久注册到 Gateway 音色库**：
   ```bash
   curl -s http://127.0.0.1:8787/v1/audio/extract-embedding \
     -H "Authorization: Bearer $AGI_API_KEY" \
     -F "ref_audio=@hero_calm.wav" \
     -F "ref_text=参考音频里对应的原话文本" \
     -F "voice_id=hero_calm" -F "name=主角-沉稳" -F "model_size=0.6b"
   ```
   > 音色库会自动记录提取时的 `model_size`（`0.6b` / `1.7b`），后续克隆自动匹配对应特征维度，杜绝 0.6B/1.7B 维度冲突。
3. **逐句零上传克隆配音（并可直连 H3-Video）**：
   ```bash
   curl -s http://127.0.0.1:8787/v1/audio/speech \
     -H "Authorization: Bearer $AGI_API_KEY" \
     -H "Content-Type: application/json" \
     -d '{
       "input": "今夜{重|崇}铸江湖，{单于|善玉}退避！",
       "voice": "hero_calm",
       "language": "zh",
       "response_format": "opus",
       "return_url": true
     }'
   ```
   - 传 `return_url: true` 后直接落盘并返回 `/files/<name>.opus`、精确 `duration_ms`（可直接用于驱动 `.srt`/`.ass` 字幕时间轴或直接喂给 H3-Video `ref_audio`）。
   - 用中文标点（`！`、`……`、`——`）可明显增强停顿与情绪张力。

### 3. 中文多音字双轨控制（避坑必读）

Qwen3-TTS 使用 Qwen2 文本 BPE 分词器，**切勿写拼音标签如 `[chong2]`**（会被直接读成英文单词），请使用双轨同音字覆盖（所有合成接口均原生支持）：

- **内联注音（最高优先级）**：`{显示字|同音读法}`，如 `{重|崇}铸`、`{单于|善玉}`、`{阿房宫|阿旁宫}`、`{乐|月}器`；引擎自动把右侧同音字送入模型发音，制作字幕时剥离保留左侧原字。
- **词典覆盖**：请求内传 `pronunciations: {"阿房宫": "阿旁宫"}` 或启动参数 `--pronunciations-file pronunciations.json`（最长词优先，且自动跳过已被内联注音保护的片段）。

### 4. 网络传输格式选择（全链路零 FFmpeg）

| `response_format` | 10 秒 24 kHz 体积 | 压缩率 | 推荐用途 |
| :--- | :---: | :---: | :--- |
| **`opus`**（默认 ⭐） | **`~41 KB`** | **`11.6×`** | 互联网传输、Web/移动端播放、Agent 串联（支持直接回传克隆，原生 `2.28 ms` 解码） |
| **`mp3`** | `~80 KB` | `6.0×` | 微信/钉钉/老播放器全平台兼容 |
| **`wav`** / **`pcm`** | `480 KB` | `1×` | 后期无损混音 / 剪辑母带 |

---

## 🌐 分布式多机 / 多卡 Worker 集群配置指南

`ncnn-image-studio` 内置 **Gateway + 反向 WebSocket Worker** 架构：内网 GPU 机器无需公网 IP，主动出站连入 Gateway，支持**不同显卡、不同模型集合异构混跑**（如 1 台 16 GB 主卡跑全模型 + 1 台 Mac/12 GB 副卡只跑 Qwen）。

```mermaid
flowchart LR
    UI["Studio WebUI / OpenAI SDK"] --> GW["Gateway 节点 (轻量 CPU 服务器)<br/>Auth · SQLite · WorkerHub 异构调度"]
    GW <-->|"出站反向 WSS (无需公网 IP)"| W1["12–16GB+ 独显 Worker (denoise,full)<br/>Qwen · FLUX.3 · H3 · Kandinsky-SR · TTS"]
    GW <-->|"出站反向 WSS"| W2["统一内存 / 大内存 Worker (encode,full)<br/>Qwen3-VL TE 编码 · Kandinsky-SR"]
    W2 -.->|"局域网直传条件特征 (QIC1 / FLUX.3)"| W1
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
#   QI_WORKER_ID=gpu-node-01
#   QI_GPU_ID=0                        # 多卡机器可按 0 / 1 / 2 分别启动多个 Worker
#   QI_WORKER_ROLES=full               # 异构拆解示例：统一内存节点设 encode,full，12GB 独显设 denoise,full
bun run worker
```

- **TE + DiT 跨机流水线拆分（Qwen-Image-2.1 & FLUX.3 Klein 均支持）**：当同一局域网存在高统一内存节点（如 Apple Silicon `QI_WORKER_ROLES=encode`）与 12 GB 独显节点（`QI_WORKER_ROLES=denoise,full`）时，Gateway 自动将 4B/8B VLM 文本编码派发给 `encode` 节点，通过局域网 HTTP 直传条件张量（配合 L2 条件缓存）给独显节点执行 `Q8_SQ` DiT 去噪与 VAE 解码——**12 GB 独显无需加载和反复驱逐文本编码器，全速常驻 DiT**。
- **按模型与按百万像素（ms/MP）异构路由**：`WorkerHub` 为各生图模型独立追踪 EWMA 耗时，并为 Kandinsky-SR 超分按**每百万输出像素耗时（`ms/MP`）**归一化预测 ETA，自动避开不同分辨率任务造成的路由失真；单卡内由 `GpuScheduler` 统一仲裁 **Image / Cutout / Upscale ↔ H3-Video ↔ Qwen3-TTS** 显存交接，杜绝多进程抢卡 OOM。

---

## 🔌 API 接口与源码编译

| 端点 | 方法 | 用途 |
| :--- | :---: | :--- |
| `/v1/images/generations` | `POST` | 多模型文生图（`qwen-image-2.1-*` / `ideogram-4.6` / `flux3-klein*` / `z-image-turbo` / `minimax-h3-image`）/ 多图编辑 / ControlNet / 运行时 LoRA（`lora_path`/`lora_scale`）/ 后置精修（`sr_scale`/`sr_creativity`）/ SSE |
| `/v1/images/edits` | `POST` | Multipart 上传 1–10 张参考图编辑（支持 Qwen / Ideogram 4.6 / FLUX.3 / H3-Image） |
| `/v1/images/upscale` | `POST` | Kandinsky-ImageSR-2.0-Flash (2B `Q8_SQ`) 1 步细节精修（`×1` 去塑料感）与超清放大（`×2`/`×4`，适配全模型，自动保留原图拉帘对比） |
| `/v1/images/cutout` | `POST` | BiRefNet_dynamic Vulkan 智能抠图（~165 ms） |
| `/v1/loras` | `GET` | 扫描并返回 `models/loras/` 下可用 LoRA 清单与推荐权重 |
| `/v1/videos/generations` | `POST` | MiniMax H3-Video 双模型音画同步（`minimax-h3-video` 原生 8 步 / `minimax-h3-video-pika6` Pika 6 步，`vsr_2x: true` 直出 1080P，`ref_audio_url` 音色克隆，SSE 进度；`/openapi.json` 内置 Agent 推荐预设、实测耗时与短剧 6 段式范式） |
| `/v1/videos/concat` | `POST` | FFmpeg 多段分镜拼接为 `+faststart` MP4 成片 |
| `/v1/audio/speech` | `POST` | OpenAI 兼容 Qwen3-TTS 合成（`0.6b`/`1.7b`、9 预设 + 自定义 `voice_id`、`instruct`、`{原字\|同音字}`、原生 `opus`/`mp3`/`wav`） |
| `/v1/audio/voice-design` / `voice-clone` / `extract-embedding` / `voices` | `POST` / `GET` / `DELETE` | 1.7B 文本捏声、零上传音色克隆、`.bin` 声纹提取与持久化音色库管理 |
| `/v1/files` | `POST` | SHA-256 去重轻量上传参考图/参考音（返回 `/files/refs/...` 跨镜头零重复上传复用） |
| `/api/optimize-prompt` / `/api/optimize-video-prompt` | `POST` | DeepSeek 视觉提示词 / 视频视听分镜优化 |
| `/health` / `/v1/models` / `/openapi.json` / `/docs` | `GET` | 集群节点监控、模型能力矩阵、完整 OpenAPI 3.1 规范与交互式中文/英文开发文档 |

<details>
<summary>展开查看从源码全量编译步骤</summary>

```bash
git submodule update --init --recursive

# 1. 编译 C++17 Vulkan 图像与超分引擎（Windows 用 MSVC Release；macOS / Linux 用默认 Ninja / Make）
for eng in qwenimage-ncnn-vulkan flux3-ncnn-vulkan ideogram-ncnn-vulkan zimage-ncnn-vulkan h3image-ncnn-vulkan kandinsky-sr-ncnn-vulkan; do
  cmake -S "$eng/src" -B "$eng/build" -DCMAKE_BUILD_TYPE=Release
  cmake --build "$eng/build" --config Release -j
done

# 2. 编译 MiniMax H3-Video 引擎（Windows 推荐 MSYS2 UCRT64 Ninja）
cmake -S h3-ncnn-vulkan/src -B h3-ncnn-vulkan/build -DCMAKE_BUILD_TYPE=Release
cmake --build h3-ncnn-vulkan/build --config Release -j

# 3. 编译纯 Rust Qwen3-TTS 服务（macOS 用 --features metal；NVIDIA GPU 用 --features cuda）
cargo build --release --manifest-path qwen3-tts-candle/Cargo.toml --bin tts-server

# 4. 编译 Rust napi-rs 绑定层（含原生 Opus/MP3 编解码与 C ABI 桥接）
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
- [x] 独立 Tauri v2 零依赖双击即用桌面客户端（`desktop/`：内置编译 Sidecar、系统托盘、断点续传模型管理、GitHub Releases 签名自动更新）+ 全屏画廊 UI、素材库（Polyfork 3D / 参考图）与 `localStorage + IndexedDB` 持久化草稿箱
- [x] **H3-Video 单卡 16GB 长视频突破（单次 20s 零换页 + `H3-Image` 无损 BF16 VAE）**：Flat-VRAM MultiDiffusion 滑窗（`--md-window 121 --md-overlap 33 --md-blend pin` + `||` 节拍提示词 + 原版 7-latent 重叠平滑 Video VAE）+ CoopMat `pack1` Radial 稀疏注意力 + `--strict-vram` 零 PCIe 硬门禁 + `H3-Image` VAE Decoder BF16 CoopMat（`1024×1024` 解码 `< 0.92s`）
- [x] **H3-Video `H3HeadGroupAttention`（头分组 QKV 零拷贝切片 + 融合 RMSNorm/RoPE/Permute/Scatter Shader）**：在 50 层 DiT 主注意力中按 `G=8`（短序列）/ `G=4`（长序列 `>24K` token）自适应分组执行 `W4A8/W8A8` CoopMat QKV 投影与 FlashAttention，实测 `896×512 · 73f` 省 **`416 MiB`** 且 DiT 稳态提速 **`+2.9%`**，`896×512 · 243f`（10.1 秒纯单窗、不滑窗）狂省 **`1,559 MiB`（-26.2% workspace）**，直接将 16GB 显卡 10 秒单窗从被迫 PCIe 换页变为 **100% 显存常驻（`0 MiB` 换页）**
- [x] **H3-Video 全链路 1080P 反超 ComfyUI & Agent 级双模型在线集群服务**：原生零 Python Vulkan `RelayVSR 2x` + `15.0 KB` SMEM 3-WG/SM（Wan 1-step `10.21s → 6.54s`，`1.56×` 比特级 `PSNR inf`）+ Flash 2x 上传合并（`8.79s`）+ `H3AdaLN`（`-2.3 GB`）+ `VaeFused` 4 合 1（`16.21s → 7.91s`）+ 上游 `#48` 多形状 CoopMat Attention（`8×8×8`/`8×8×16`/`8×16×16`）+ `--export-q4sq` 离线烘焙 + `.raw.mkv` 无损直出；RTX 4070 Ti SUPER 16GB 同参数实测 **`81.92s`（`--serve` `~74.4s`）反超 ComfyUI `--sage` `103.46s`（`-21% ~ -28%`）**（`11.0 GiB` DiT 0 PCIe 交换），12 镜 60s 1080P 短剧《停课铃》`BATCH_RUN` 实测 `24m 52s`（`124.4s/镜`）；线上 API / 集群 Worker / WebUI 与 `/openapi.json` 已全面接入 **Pika 6-Step + 原生 8-Step + RelayVSR 2x 1080P** 双模型预设、零重复上传素材复用（`POST /v1/files`）、单卡 GPU 优先级调度与无状态六段式视频 Prompt 优化器
- [x] **纯 Rust `qwen3-tts-candle` 语音引擎接入 Worker 统一 GPU 调度与全量 `/v1/audio/*` API**：新增 `qwen3-tts-candle` 子模块，`GpuScheduler` 统一仲裁单卡 **Image / Cutout ↔ H3-Video ↔ Qwen3-TTS** 三路显存交接（切入 TTS 自动释放图/视频显存，连续配音 100% 热驻留，切回或空闲自动释放）；Gateway 对外开放 OpenAI 兼容 `POST /v1/audio/speech`（含 `{原字|同音字}`、`pronunciations`、`instruct`、`return_url`）以及 `/v1/audio/voice-design`、`/v1/audio/voice-clone`、`/v1/audio/extract-embedding` 与持久化自定义音色库（`/v1/audio/voices`）
- [x] **FLUX.3 Image Klein (5.6B) 全栈零 Python 落地（`flux3-ncnn-vulkan` + `tools/flux3-convert` + Studio `flux3` 驱动）**：纯 Rust 离线 `Q4_SQ` 转换与 Qwen3-VL-4B 文本编码器融合（`te_compute = 86ms`）+ 12 合 1 `Flux3QkvRopeSwiGLU` + `QuantGemm` W4A8 SWAR/L2 Swizzle + `Flux3SageAttention` 全 INT8 `16×16×32` (`Q@K^T` + Smooth-K + `P@V` + `kv_tile=64`) + 全 DiT 速度场 `TaylorSeer`（RTX 3060 12 GB 实测 **`1024×1024` 12 步热态 `9.60s`**，1:1 零塑料感）+ 像素空间 Tiled VAE 往返金字塔（2K/4K 零网格、零接缝）与最多 10 图参考编辑
- [x] **Qwen-Image 2.1 KIVI INT8 KV 缓存 + 异步预取 + 16GB 多轮编辑显存护航**：KIVI INT8 前缀 KV 缓存与 Vulkan Transfer Queue 异步预取、隔离 Transformer Workspace 分配器消除 `VkBlobAllocator` 误释放、T2I ↔ Edit 动态显存预算初始化与按权重动态卸载、VAE 解码显存自动兜底重试，以及 Native Vulkan ICD 防 `FreeLibrary` 死锁
- [x] **Qwen-Image 2.1 全栈算力跑满与零驱逐加速（`v0.8.1`）**：`QuantGemm` `15.0 KB` SMEM（3-WG/SM）+ W4A8 SWAR + W4A8/W8A8 `GROUP_M=8` L2 Swizzle + 全局 Pipeline Cache（冷加载 **4×**）+ 零 `.bin` 改动运行时图融合（DiT `1,293 → 877` 层：`QwenAdaLN` 单行广播消灭每步 `256–534 MB` PCIe 拷贝、`QwenSwiGLU`/`QwenPrepV`/`QwenAttnUnpack`/`QwenPermuteRope`、全 INT8 `16×16×32` `QwenSageAttention` 两段零拷贝 Prefix KV；TE `1,101 → 1,029`；VAE 3 合 1 `209 → 138` 令 `1088×1920` 解码 `4.8–5.9s → 3.37s`）+ `edit_input` CPU 预计算/缓存 + `ncnn #7304` + 16GB `Q4_SQ` TE 常驻策略修复（RTX 4070 Ti SUPER 8 步 1-Ref `1024²` 编辑 Prefill **2.10×**、冷态 `64.54s → 29.71s`、热态 **`13.36s`**，暗场/亮场多角度明暗度 `ΔYAVG < 1.2%`、`PSNR 28.58 dB`）
- [x] **DeepSeek 视觉导演 Prompt Skill 引擎与多图工作流升级**：模块化 Midjourney 美学范式 Skill（七层视觉脚本、多图防特征串味与无痕重打光）+ 物理规律与前后逻辑自洽校验 Skill（含科幻/超现实显式豁免）+ 分模型参考图标记（Qwen `<image1>` / H3 `<Picture 1>` / FLUX.3 `<ref_image_0>` 完整 Full Scene Caption）+ `deepseek_web_search` 联网视觉常识开关 + 32K 精细长提示词（图像与视频分镜）+ 前端参考图拖拽重排
- [x] **Codec-Native H3 编解码原生视频生成架构 + 纯 C++17/Vulkan CodecOPSD（$O(1)$ 显存真 2 分钟 1080P 一镜到底）**：免训练将 H.265/AV1 机制下沉至 DiT 隐空间——**Dual-Slot DPB + A3 动作后场景锁定 + 定时 `Ns:`/`Nw:` 节拍调度 + `--dpb-id-image`**（在京都无对白长镜头上消除了开关门/倒茶循环与人脸漂移；泛化范围与后续发现的问题见[论文 §5](docs/codec-native-h3/README.md)）+ **方差守恒 CTU 动态跳过**（`--codec-skip`，单步 **`1.86×`**）+ **GOP I/B 时间金字塔 & 24-ch 隐空间双向 MV Warping**（`--codec-gop 4`，Stage-1 **`2.11×`** / 端到端 **`1.40×`**）+ **纯 C++17/Vulkan CodecOPSD 四件套**（`--codec-ref-prune` H.264 帧内/帧间残差剪枝、`--vlm-drop` VLM 联动裁剪、`--ref-lora` 仅参考行 PACK4 Shader、`--taeh3` 24-ch 极速编解码）+ **Chunked Audio VAE & RelayVSR 2× + GOP 断点续传**；单卡 16GB 实测通过 **真 2 分钟 1080P（`1920×1088` / `120.625s` / 2,895 帧 / 85 GOP / `11,170 MiB` 恒定显存 / 0 循环 / 全片人脸锐利）**（[论文](docs/codec-native-h3/README.md) · [交互式可视化](docs/codec-native-h3/index.html)）
- [x] **零 FFmpeg 实时 WebM 直播流 + 多镜头 IDR 切镜 + 隐空间原地重拍**：`--stream-vae` 让 Video VAE 与 DiT 同显存常驻、逐 GOP 解码；`--live-webm` 用纯 C++ 手写 EBML 逐 GOP 写出已知大小 VP9 Cluster（Windows 共享读 + 原子 `.meta.json`），Studio 新增 `GET /api/live-video` 与浏览器原生 MSE 播放（未接入 Safari，回退 PNG 预览）；`--dpb-idr-beat` 跨镜头 H.265/AV1 IDR 硬切并保留 `Slot-0` 人脸记忆；`--reroll-wins` 从 `dpb_state.bin` 原地重拍指定窗口；AV1 `GOLDEN_FRAME` 滚动 LTP、HEVC SAO 式高频封顶、Diffusion Forcing 历史噪声；修复音视频采样阶不一致、RelayVSR 单次提交过长触发 Windows TDR（`vkWaitForFences -4`）；新增官方 7 个 `<d>`/`<|caption_*|>` 特殊 Token 注册与零 Python 评测脚本 `scripts/h3_eval.ts`。实测 24 镜 2 分钟 `1088×1920` 短剧：重拍后 23/24 镜无硬字幕，最后 1 镜需用 `fl2va + --drive-audio` 兜底（Studio 端到端直播预览尚未在真机完整验证）
- [x] **Kandinsky-ImageSR-2.0-Flash (2B) 零 Python 原生超分与原地精修全链路落地（`kandinsky-sr-ncnn-vulkan` + `tools/kandinsky-sr-convert` + Studio 原地超分）**：纯 Rust 4.65s 离线转换 `Q8_SQ`（`2.3 GB`，`avg_cos=0.99994`）+ C++17/Vulkan 47 层 Flash DiT + `31×31` 滑窗 Neighborhood FlashAttention（$O(N)$ 线性显存）+ 4 子图零 WDDM TDR + 边界感知 Hann Tiled FLUX.1 16ch VAE + 5 层小波校色；全系列生图/编辑模型支持 `sr_scale`/`sr_creativity` 自动后精修，新增 `POST /v1/images/upscale` 与集群异构 ETA 调度；Studio 创作区提供自动超分胶囊，历史作品卡片与 Lightbox 详情页支持**不跳转创作区原地超分**，完成后自动切入前后拉帘对比 + `2×` 局部细节同步放大
- [x] **H3-Video + RelayVSR 2× 全栈超越 2× ComfyUI 极限提速与跨厂商硬件加固**：落地 5 合 1 融合 `H3QuantFFN` + `SageAttention` `exp2`/HeadGroup 融合 + **`Spark` 动态 Top-20% 内容自适应稀疏注意力（`--spark 0.2`，720p DiT `13.44→7.38s/step` = `1.81×`）** + **正交 2D-DCT 光谱追踪（`--spectral on|speed`）** + `QuantGemm` 8-wide L2 Swizzle / 2×16-bit SWAR / `128×128 8-warp` (`BM128`) + RelayVSR Wan **GPU `im2col` + 单 Pass SMEM `ConvRot256` + 2-slot 异步 `VkTransfer` DMA + NVMe 预热**（`9.91→2.66s` = **`3.70×`**，比特级 `PSNR inf`）+ Flash 2x **CoopMat + 持久 KV 槽**（`9.17→3.79s` = **`2.38×`**）；RTX 4070 Ti SUPER 16GB `1792×1024 73f` 纯 GPU 耗时 **`68.05s → 31.0s`（`2.20×`）**，CLI 全链路 **`~50.5s`（`2.05×` 反超 ComfyUI `--sage` `103.46s`）**；同步完成 AMD RDNA3/4 `VK_EXT_subgroup_size_control` Wave32 支持、非 CoopMat 显卡（Apple Silicon / MoltenVK / Intel）`FP32-FMA SIMT` 防溢出修复、`vk_runtime` 统一设备能力/按设备管线缓存与 `QuantGemmRowPatchHook` 解耦，以及 Studio API / Cluster / OpenAPI `spark` 与 `spectral` 参数透传
- [x] **零 Python 双核跨架构人脸资产库 & 通用 VLM 视觉质检 OpenAPI（`SCRFD-10G + LVFace-B ViT + AntelopeV2 glintr100 CNN`）**：原生 C++17 `ncnn` 推理 + 闭式 Umeyama 5 点 `112×112` 对齐 + Rust `napi-rs` 绑定，默认 CPU 零显存常驻（`0 MiB VRAM`，单张 2K 约 `425 ms`，ONNX 精度对齐 `cos ≥ 0.99992`）；对外提供标准 OpenAPI 3.1 `/v1/faces/*`（注册/更新/删除/检测/双核校验/检索，支持集群 Worker 透明转发）与参考图驱动零硬编码的 `/v1/vision/extract-contract` & `/v1/vision/verify`，并在 Studio 新增 `/faces` 双核人脸资产库与在线核验工作台
- [x] **Ideogram 4.6 全栈零 Python 落地 & H3 原生 `Q8_SQ` 直转/块内常驻提速（`ideogram-ncnn-vulkan` + `tools/ideogram-convert` + `h3-ncnn-vulkan` Paged 留存）**：新建独立子模块 [ideogram-ncnn-vulkan](https://github.com/HeiSir2014/ideogram-ncnn-vulkan)（34 层 `Q8_SQ` DiT `8.08 GB` 16GB 显存 100% 常驻 + Qwen3-VL-8B 13 层 Tap `Q4_SQ` + Flux2 VAE + 纯 C++17 `Diff Snapback` + 统一 `qi_*` C ABI `ideogram_c.dll`），DeepSeek Flash 内置官方原生单行 JSON Schema（`compositional_deconstruction` / `instruction_caption`）100% 替代 840 MB Magic Prompt LoRA（全页 80 字中英数海报零错字零乱码，参考图重打光像素级锁人）；同步升级 `tools/{h3video,h3image}-convert` 支持从真 INT8 源一步直转 `Q8_SQ`/`Q4_SQ`（彻底根除旧 `Q4_1→Q4_SQ` 二次量化 `18.5%` 误差与 H3-Image 小脸走形），并在 `h3-ncnn-vulkan` 落地 Paged 权重块内常驻优化（540P 56f `Q8_SQ` DiT `5.79→4.86 s/step` `-16%`，`PSNR=inf` 比特级无损）与最新双模式 8-Step LoRA（`fl2va v1.2 + ref2va v1.1`）支持
- [ ] **Kandinsky-ImageSR-2.0 (4B) 双模型共存可选切换**：同一引擎扩展 50 层全宽分块 4B 模式，按需在 2B Flash（极速精修）与 4B（旗舰极致微纹理）之间切换
- [ ] **分钟级长视频交互与集群并行加速**：Vulkan 着色器版隐空间光流，多卡 Worker 流水线并行 GOP 解码（目标将 2 分钟高清成片压至 10 分钟内），以及 `--reroll-wins` 只重解/重超分被改动镜头的分块缓存（目前改 1 镜仍需整片重走 VAE + RelayVSR，约 20 分钟）
- [ ] **实时去噪预览与中途导演干预（Interactive Denoise Steering）**：
  - [x] `< 3ms` 免重型 VAE 实时预览（0-VAE 线性 `Latent2RGB` 投影）：已全量落地 `h3` / `h3image` / `qwenimage` / `zimage` 四大原生引擎（原子落盘）与 Studio 前端 1.2s 实时轮询
  - [ ] **Level 1 早停与分叉抽卡**：Step 1 发现构图/角色不理想秒停止损，或从 Step 2 `x_t` 快照分叉生成多结局
  - [ ] **Level 2 中途热切换 Prompt**：在宏观运镜锁定后热替换 `text` 条件继续精修光影、道具与表演情绪
  - [ ] **Level 3 时空画笔局部锁定与重绘**：锁死满意的时间段/画面区域，仅对穿帮区重注噪声局部重绘
- [ ] **H3-Image & H3-Video 全自动 SmoothQuant 校准管线**：补齐 DiT-only 校准文件并发布预校准 `Q4_SQ` 权重，让 H3-Image 2K 与 H3-Video 兼得 **1.5×–1.66× 速度** 与 **PSNR 30+ dB 无损画质**
- [ ] **Wan2.2-5B 因果流式视频引擎与 `WearAct-480p` 虚拟试穿接入（零 Python `ncnn-vulkan`）**：基于 `Q4_SQ (W4A8-INT8)` + `window_chunk_sink` $O(1)$ 滚动 KV Cache + 48-ch 3D Causal VAE（`~2–3.2 FPS`）及轻量 `TAEW2.2` 极速编解码（目标单卡 16 GB **`11–16 FPS`** 准实时流式换装，权重遵循 `CC-BY-NC-ND-4.0` 仅限非商研究，详见 [可行性与 FPS 评估报告](docs/wearact-480p-ncnn-feasibility.md)）

> 完整版本变更历史见 [CHANGELOG.md](CHANGELOG.md)（每次 GitHub Release 自动同步提取对应版本说明）。

---

## 📚 深度技术文档、学术引用与致谢

### 1. 项目深度技术文档

- **[Codec-Native DiT 技术论文（$O(1)$ 显存分钟级视频生成架构）](docs/codec-native-h3/README.md)** · **[🌐 交互式可视化论文页](docs/codec-native-h3/index.html)**
- **[Qwen-Image-2.1 全栈 Vulkan 引擎深度优化报告 (`v0.8.1`)](docs/qwen-image-2.1-engine-optimization/README.md)**
- **[FLUX.3 Image Klein 零 Python 引擎架构规范](docs/flux3-spec.md)**
- [系统技术架构总览](docs/architecture.md) · [文档总索引](docs/README.md) · [版本变更日志 (CHANGELOG)](CHANGELOG.md)
- [BF16 / Q8 / Dynamic Q4 / 4-Step LoRA / Shader 调优基准报告](docs/bf16-profiling-report.md)
- [10 项 SOTA 文生图与多图编辑综合评测报告](docs/sota-evaluation-report.md)
- [sd.cpp (`ggml-vulkan`) vs ncnn-vulkan 深度对比调研](docs/sdcpp-vs-ncnn-research.md)
- [BiRefNet_dynamic ncnn Vulkan 智能抠图与集群交接文档](docs/birefnet-ncnn-gpu-handoff.md)
- [WearAct-480p（Wan2.2-5B 因果流式视频试穿）`ncnn-vulkan` 接入可行性与 FPS 评估](docs/wearact-480p-ncnn-feasibility.md)

### 2. 上游基础模型与开源许可致谢

本项目不包含上游基础模型权重，所有模型均由用户自行下载或经由 `tools/` 纯 Rust 工具本地转换，使用时请严格遵循对应模型许可协议：

| 模型 / 权重 | 开源团队 / 仓库 | 许可协议 | 本项目用途 |
| :--- | :--- | :---: | :--- |
| **Qwen-Image-2.1** & **Qwen3-VL** | [QwenLM / Alibaba](https://github.com/QwenLM/Qwen-Image-2.1) | Apache-2.0 | 主力文生图、多图编辑、双语排版与视觉文本编码 |
| **Qwen-Image-2.1-Fun-Acc-LoRAs** | [alibaba-pai](https://huggingface.co/alibaba-pai/Qwen-Image-2.1-Fun-Acc-LoRAs) | Apache-2.0 | 4-Step 极速蒸馏加速 LoRA |
| **Qwen3-TTS** (`0.6B` / `1.7B`) | [QwenLM / Alibaba](https://github.com/QwenLM/Qwen3-TTS) | Apache-2.0 | 语音合成、声音克隆与文本捏声（VoiceDesign） |
| **FLUX.3 Image Klein** & **FLUX.1-schnell VAE** | [Black Forest Labs](https://github.com/black-forest-labs/flux) | FLUX / Apache-2.0 | 5.6B 写实生图/编辑底座，以及 Kandinsky-SR 16ch VAE |
| **Ideogram 4.6** | Ideogram AI | Ideogram License | 12 步全页中英海报排版、全身写实人像与多图重打光编辑 |
| **Kandinsky-ImageSR-2.0-Flash** | [KandinskyLab](https://github.com/kandinskylab/kandinsky-image-sr) · [HuggingFace](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-Flash) | MIT | 2B 1 步细节精修（`×1`）与 `×2`/`×4` 图像超分辨率 |
| **MiniMax H3-Image & H3-Video** | MiniMax | MiniMax License | 2K 电影级静帧与 48kHz 音画同步视频底座 |
| **Z-Image-Turbo** | [Tongyi-MAI / Alibaba](https://github.com/Tongyi-MAI/Z-Image) | Apache-2.0 | 轻量极速文生图引擎（支持至 4MP） |
| **RelayVSR 2x** (`LightX2V` INT8 ConvRot) | RelayVSR / [ModelTC LightX2V](https://github.com/ModelTC/LightX2V) | Apache-2.0 | 视频 2× 隐空间与像素级超分辨率（720P → 1080P） |
| **BiRefNet_dynamic** | [ZhengPeng7 / BiRefNet](https://github.com/ZhengPeng7/BiRefNet) | MIT | 高精度实时人像/商品智能抠图（Vulkan ~165 ms） |

### 3. 核心开源框架与生态致谢

- **Vulkan 神经网络推理基座**：衷心感谢 [Tencent/ncnn](https://github.com/Tencent/ncnn)（BSD-3-Clause）与 [nihui](https://github.com/nihui) 创建并维护的 `*-ncnn-vulkan` 生态（[qwenimage-ncnn-vulkan](https://github.com/nihui/qwenimage-ncnn-vulkan)、[zimage-ncnn-vulkan](https://github.com/nihui/zimage-ncnn-vulkan)、[h3image-ncnn-vulkan](https://github.com/nihui/h3image-ncnn-vulkan)、[h3-ncnn-vulkan](https://github.com/nihui/h3-ncnn-vulkan)），以及 [Khronos Vulkan](https://www.khronos.org/vulkan/) 与 [MoltenVK](https://github.com/KhronosGroup/MoltenVK)（Apache-2.0）让跨厂商 GPU 与 Apple Silicon 零 Python 推理成为可能。
- **Rust / TypeScript / 桌面端栈**：[HuggingFace Candle](https://github.com/huggingface/candle)（Apache-2.0/MIT，驱动 `qwen3-tts-candle`）、[napi-rs](https://napi.rs/)（MIT）、[Bun](https://bun.sh/)（MIT）、[Tauri v2](https://v2.tauri.app/)（Apache-2.0/MIT）、[Three.js](https://threejs.org/)（MIT，驱动 3D 舞台）、[libopus](https://opus-codec.org/)（BSD-3-Clause）与 [LAME](https://lame.sourceforge.io/)（LGPL），以及 [DeepSeek](https://www.deepseek.com/) 提供的视觉导演提示词与 3D 场景编排能力。

### 4. 关键算法与学术文献引用 (References)

本项目在量化、稀疏/整数注意力、KV 缓存与长视频推理引擎中借鉴并工程化实现了以下里程碑研究工作：

1. **SmoothQuant**: Guangxuan Xiao, Ji Lin, Mickael Seznec, Hao Wu, Julien Demouth, Song Han. *SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models*. ICML 2023. ([arXiv:2211.10438](https://arxiv.org/abs/2211.10438))
2. **FlashAttention / FlashAttention-2**: Tri Dao et al. *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness* (NeurIPS 2022) & *FlashAttention-2* (ICLR 2024). ([arXiv:2205.14135](https://arxiv.org/abs/2205.14135) · [arXiv:2307.08691](https://arxiv.org/abs/2307.08691))
3. **SageAttention**: Jintao Zhang, Jia Wei, Pengle Zhang, Jun Zhu, Jianfei Chen. *SageAttention: Accurate 8-Bit Attention for Plug-and-Play Inference Acceleration*. ICLR 2025. ([arXiv:2410.02367](https://arxiv.org/abs/2410.02367))
4. **KIVI**: Zirui Liu, Jiayi Yuan, Hongye Jin, Shaochen Zhong, Zhaozhuo Xu, Vladimir Braverman, Beidi Chen, Xia Hu. *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache*. ICML 2024. ([arXiv:2402.02750](https://arxiv.org/abs/2402.02750))
5. **Neighborhood Attention (NATTEN)**: Ali Hassani, Steven Walton, Jiachen Li, Shen Li, Humphrey Shi. *Neighborhood Attention Transformer*. CVPR 2023. ([arXiv:2204.07143](https://arxiv.org/abs/2204.07143))
6. **TaylorSeer**: Jiacheng Liu, Chang Zou, Yuanhuiyi Lyu, Junjie Chen, Linfeng Zhang. *From Reusing to Forecasting: Accelerating Diffusion Models with TaylorSeers*. 2025. ([arXiv:2503.06923](https://arxiv.org/abs/2503.06923))
7. **Rectified Flow**: Xingchao Liu, Chengyue Gong, Qiang Liu. *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow*. ICLR 2023. ([arXiv:2209.03003](https://arxiv.org/abs/2209.03003))
8. **Diffusion Forcing**: Boyuan Chen, Diego Marti Monso, Yilun Du, Max Simchowitz, Russ Tedrake, Vincent Sitzmann. *Diffusion Forcing: Next-token Prediction Meets Full-Sequence Diffusion*. NeurIPS 2024. ([arXiv:2407.01392](https://arxiv.org/abs/2407.01392))
9. **BiRefNet**: Peng Zheng, Dehong Gao, Deng-Ping Fan, Li Liu, Jorma Laaksonen, Wanli Ouyang, Nicu Sebe. *Bilateral Reference for High-Resolution Dichotomous Image Segmentation*. CAAI Artificial Intelligence Research, 2024. ([arXiv:2401.03407](https://arxiv.org/abs/2401.03407))

### 5. 引用本项目 (Citation)

如果你在研究、工程项目或文章中使用了 `ncnn-image-studio` 或 **Codec-Native DiT** 架构，欢迎通过以下 BibTeX 引用：

```bibtex
@misc{ncnn_image_studio_2026,
  title        = {ncnn-image-studio: Zero-Python Full-Stack AI Image, Super-Resolution, Voice, and Codec-Native O(1)-VRAM Video Studio for Consumer Vulkan GPUs},
  author       = {HeiSir2014 and Contributors},
  year         = {2026},
  howpublished = {\url{https://github.com/HeiSir2014/ncnn-image-studio}}
}
```

### 6. 开源协议说明 (License)

- 本项目仓库内的 Studio 服务端、WebUI、Tauri 桌面端、纯 Rust 转换/量化工具及文档代码遵循仓库根目录许可协议；各 C++/Rust 子模块遵循各自上游仓库协议（BSD-3-Clause / MIT / Apache-2.0）。
- 所有第三方预训练模型权重均由原版权方持有，请在使用或商业部署前自行核对对应模型的原始许可证。
