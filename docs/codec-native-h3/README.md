# Codec-Native DiT: 面向消费级 Vulkan GPU 的免训练 $O(1)$ 显存 20s 1080P / 分钟级高清音画同步视频生成架构

> **English Title**: *Codec-Native DiT: Training-Free Neural Video Codec Architecture for $O(1)$-VRAM, 20s 1080P & Minute-Scale HD Audio-Video Generation on Consumer Vulkan GPUs*  
> **语言**: **简体中文** | [English](./README.en.md) · **交互式可视化网页**: [index.html](./index.html)（与本文档逐章 1:1 对齐，支持架构动画、双槽 DPB 时间轴交互与原图灯箱放大）  
> **引擎实现**: `h3-ncnn-vulkan`（纯 C++17 / ncnn-vulkan，严格零 Python，原生 Q4_SQ W4A8-INT8 Tensor Core + Vulkan SageAttention）  
> **实测平台**: 单卡 NVIDIA GeForce RTX 4070 Ti SUPER（16 GB VRAM，Windows WDDM，预算 `13,200–14,000 MiB`）  
> **基座模型**: MiniMax H3-Video（50 层音画联合 DiT，$D=5376$，56 heads，3D RoPE，$4\times$ 时间压缩 3D VAE，Rectified Flow）

---

## 摘要 (Abstract)

当前主流视频 Diffusion Transformer（DiT）即便配合 $4\times$ 时间压缩的 3D VAE，在编解码视角下依然像隐空间里的 **“高级版 MJPEG”**：无论静态背景还是剧烈动作，均以均匀 Patch 网格将每一帧从纯噪声全量去噪，忽视了视频信号高达 90% 以上的时空冗余，同时在长视频下遭遇 $O(T^2)$ 显存爆炸与 10 秒后严重的身份漂移。

本文提出 **Codec-Native H3**——一套 **100% 免训练（Training-Free）** 的推理引擎架构重构方案，将现代视频编解码标准（H.265/HEVC 与 AV1）的四大核心数学机制神经化并下沉至预训练 Rectified Flow 视频 DiT 的隐空间，**无需重训权重、零 Python 依赖**，在消费级 16 GB 显卡上实现分钟级 1080P 音画同步生成：

1. **双槽解码参考帧缓存池（Dual-Slot DPB）**：用 $O(1)$ 显存流式 GOP 解码器取代传统滑窗，同时维护不可变的 **Slot-0 永久身份锚点（ID-LTP）** 与随 `||` 节拍热刷新的 **Slot-1 动态场景锚点（Scene-LTP）**（合计仅 ~270 tokens）以及干净历史 **短期参考（STR）**，经由 H3 原生有界 `ref2va` 3D RoPE 注入，根治长视频漂移与跨场景旧道具残留。
2. **方差守恒 CTU 动态跳过（Variance-Preserving CTU Skip）**：揭示并解决了朴素 $2\times 2$ token 均值池化的**噪声方差坍缩定理**（$\text{Var}=1/4$ 致 SNR 错配与块状残余噪点），在静态 $64\times 64$ CTU 中保留 1 个未平均原始代表 token（保持 $\sigma^2 \equiv 1.0$），其余 3 个静态 sibling 复用逐 token Rectified Flow 速度缓存并叠加阻尼一阶漂移补偿、$\sigma$-自适应运动上限护栏与中点 P-Refresh——在静态/对话镜头实现 **单步 $1.86\times$ 提速**，零接缝、零鬼影。
3. **GOP I/B 时间金字塔与 24 通道隐空间双向 MV Warping**：Stage 1 在精确原生 3D RoPE 时间戳上仅去噪半帧率 I 锚点（**单步 $2.11\times$ 提速**）；Stage 2 用纯 C++ 在 24 通道潜空间执行 $2\times 2$ 宏块双向运动估计 + $3\times 3$ 中值滤波 + 遮挡置信度平滑融合（**24.4 ms 合成 13 个 B 帧**），复用原噪声注入统一 `sigma_join` 轨迹；Stage 3 执行全帧率残差精修——即使在全帧高速奔马跟拍镜头上仍实现 **$1.40\times$ 端到端 DiT 提速**。
4. **分钟级流式后处理与容错基础设施**：通过 **Chunked Audio VAE**（15s 分块 + 0.6s crossfade，恒定 `284 MiB`）、**Chunked RelayVSR $2\times$**（361 帧 / 25 Wan 关键帧分块超分，消灭 193-keyframe OOM，实测 `~6.8 GB`）、DWD RAM 护栏及原子落盘 **GOP Checkpoint 断点续传**，将端到端显存彻底锁死在 $O(1)$。

在单卡 RTX 4070 Ti SUPER（16 GB）上，Codec-Native H3 实测一镜直出 **20 秒真 1080P（`1920×1088`）** 与 **真·2 分钟 1080P（`120.625s` / 2,895 帧 / 85 GOP / 定时 `Ns:` 叙事节拍）`1920×1088` 带立体声音频旗舰电影长镜头**，DiT 显存全程恒定 **`11,170 MiB`（`10.91 GiB`）**（100% 驻留 VRAM，零 PCIe 交换），A3 动作后锁定在该京都无对白场景中消除了开关门/倒茶循环，2 分钟全程人脸锐利、首尾闭环（该结论的适用范围与后续多镜头对白场景的失败案例见 §5）。

---

## 1. 引言与动机 (Introduction & Motivation)

视频生成架构与传统视频编解码在信息论本质上互为对偶，但当前视频 DiT 尚未吸收 H.265/AV1 数十年积累的结构红利：

| 传统视频编解码机制 (H.265 / AV1) | 当前视频 DiT 的核心痛点 | Codec-Native H3 神经编解码范式（免训练） |
| :--- | :--- | :--- |
| **帧间预测（I/P/B 帧 + MV + 残差）** | 每帧从纯噪声全量去噪，重复绘制平移物体与背景 | **GOP I/B 时间金字塔 + 24-ch 隐空间双向 MV Warping** |
| **CTU 自适应四叉树划分 + Skip 模式** | 均匀 Patch 网格，静态墙面与复杂人脸消耗同等算力 | **方差守恒 CTU 动态跳过 + Rectified Flow 速度复用** |
| **DPB 解码参考帧缓存池** | 长视频依赖 $O(T^2)$ 全局注意力或 10 秒后漂移的滑窗 | **双槽 DPB（Slot-0 永久身份 + Slot-1 动态场景 + STR）** |
| **流式码流解码** | >30 秒长视频在 Audio VAE / VSR 关键帧处瞬间 OOM | **分块 Audio VAE + 分块 RelayVSR $2\times$ + GOP 断点续传** |

直接让 AI 生成原始 H.264/AV1 比特流会因非刚体形变（水花、火焰、发丝）和硬解码器误差雪崩而失效；真正的破局点是将编解码的数学结构**神经化并下沉到连续隐空间**，同时严格守住预训练 DiT 与 3D VAE 的分布边界。

---

## 2. 负样本发现与物理边界分析 (Negative Results & Boundary Analysis)

在最终方案定型之前，我们通过数学推演与真机消融定位了 **3 个致命的工程与算法雷区**：

### 2.1 50 层视频 KV Cache 的显存墙
直觉上容易想到用已有的 `ReferenceKVCache` 跨步缓存静态视频块的 K/V。但对 H3（50 层、56 heads、$d=128$、FP16 K+V）：

$$\text{VRAM}_{\text{KV}}(N) = N \times 50 \times (2 \times 56 \times 128 \times 2\text{ bytes}) \approx 1.367\text{ MiB/token}$$

缓存 1,000 个视频 token 即需 **1.37 GiB**；缓存 6,000 个静态 token 需 **8.2 GiB**，16 GB 显卡瞬间溢出；且视频 token 处于双向自注意力下，跨步缓存 K/V 会产生语义漂移。  
**设计铁律 1**：*不为视频主体跨步缓存 50 层 K/V；通过将静态冗余 token 直接移出 50 层 FFN 与稠密注意力序列来降算力，仅对极紧凑锚点（$\le 288$ tokens）保留跨窗口参考。*

### 2.2 朴素 CTU 均值池化的“噪声方差坍缩定理”
第一版 CTU 原型将静态 $2\times 2$ token 块（$64\times 64$ 像素）求平均 $\bar{x}_\sigma = \frac{1}{4}\sum_{m=1}^{4} x_\sigma^{(m)}$ 送入 DiT 并将预测速度 $\bar{v}$ 广播回 4 个 token，抽帧立现满屏 $64\times 64$ 块状破碎噪点。其精确数学根因为：

$$\bar{x}_\sigma = (1 - \sigma)\bar{x}_0 + \sigma \underbrace{\left(\frac{1}{4}\sum_{m=1}^{4}\epsilon^{(m)}\right)}_{\text{Var} = \mathbf{1/4},\ \text{Std} = \mathbf{0.5}}$$

1. **SNR / AdaLN 严重错配**：4 个独立标准高斯噪声求平均后标准差骤降一半，但 AdaLN 仍按全局高噪声 $\sigma$ 调制；
2. **残余正交噪声无法抵消**：单速度 $\bar{v}$ 仅指向平均噪声 $\bar{\epsilon}$，每个 token 各自的 $\epsilon^{(m)} - \bar{\epsilon}$ 永远残留于最终潜帧。

**设计铁律 2**：*严禁对送入预训练 DiT 的带噪 token 做空间平均；进入 DiT 的每个 token 必须保持单位噪声方差 $\text{Var}(\epsilon)=1.0$，被跳过的 token 必须减去匹配自身独立噪声的速度。*

### 2.3 同帧非均匀时间步与人脸像素预算下限
* **全程 Uniform $t$ 铁律**：虽底层 `adaln_selector` 支持逐行时间步，但未经过 token-wise $t$ 训练的权重在同帧不同 $t$ 交界处会产生 AdaLN 尺度跳变与块伪影。所有自由 token 必须严格统一 $t$，用 Rectified Flow 加噪 $x_\sigma=(1-\sigma)x_0+\sigma\epsilon$ 维持同分布。
* **人脸 Token 预算**：在 $16\times$ 空间 VAE + $2\times 2$ patchify 下，`768×448` 全身远景中人脸宽仅 ~35 px（约 **1 个 DiT token**），信息论上无法承载清晰五官。借 DPB 将原生分辨率拉升至 `960×544` 并配合半身中近景运镜（`medium close-up`），人脸清晰度立刻跃升。

---

## 3. 系统架构设计 (Architecture: Codec-Native H3)

```mermaid
flowchart TD
    In["多节拍 '||' 电影脚本 + 可选参考图/音"] --> TE["Text / Vision Encoder"]
    TE --> DPB["Dual-Slot DPB 流式 GOP 控制器 (O(1) VRAM)"]

    subgraph GOP["单 GOP 去噪流水线 (56–73 帧)"]
        direction TB
        LTP["Slot-0 永久 ID-LTP + Slot-1 动态 Scene-LTP + STR 干净历史钉住"]
        LTP --> S1["Stage 1: GOP-I 半帧率锚点去噪 (原生 3D RoPE, 单步 2.11x)"]
        S1 --> MV["Stage 2: 24-ch 隐空间双向 MV Warping (24ms) -> 统一 sigma_join"]
        MV --> S3["Stage 3: 全帧率残差精修 + 方差守恒 CTU 动态跳过"]
        S3 --> CKPT["GOP 级原子 Checkpoint 落盘 (dpb_state.bin)"]
    end

    DPB --> GOP
    GOP --> AVAE["Chunked Audio VAE (15s 分块 + 0.6s Crossfade, 284 MiB)"]
    GOP --> VVAE["Streaming Video VAE (17 帧流式分块, 1,995 MiB)"]
    VVAE --> VSR["Chunked RelayVSR 2x (361 帧 / 25 Wan 关键帧, ~6.8 GB)"]
    AVAE --> MUX["WebM / MKV 音画封装 (24fps + 48kHz Stereo)"]
    VSR --> MUX
```

### 3.1 双槽 DPB 流式 GOP 解码器（`--md-blend dpb --dpb-refresh-beat`）
实现于 `src/pipeline.cpp`：
* **Slot-0 永久身份槽（ID-LTP）**：提取自 Shot 首帧，缩放至短边 $\le 18$ 潜像素（`30×18` $\rightarrow$ `135` tokens），2 分钟全程**永不覆写**，杜绝 20 代递归刷新的“复印机人脸漂移”。
* **Slot-1 动态场景槽（Scene-LTP）**：同样 `135` tokens（两槽合计 `270` tokens），每当 `||` 多节拍脚本切换场景时，原地用上一 GOP 尾帧热刷新——彻底消除“室外撑开的油纸伞被硬锁带进室内茶屋”的道具穿帮。
* **短期运动槽（STR）**：通过 `pin_video_rows` 钉住上一 GOP 末尾 `13–17` 帧干净潜帧（$t=0.999$），保障跨窗动作速度与光影无缝衔接。
* **有界分布内 3D RoPE**：双槽均以 `ReferenceKind::Image`（`reference=true`）注入 `make_transformer_layout`，紧邻每个 GOP 的起始时间戳，100% 处于预训练 `ref2va` 分布内，永不触发长程周期回绕。

### 3.2 方差守恒 CTU 动态跳过（`--codec-skip`）
实现于 `CtuPlan`（`src/pipeline.cpp`）与 `Transformer::predict_packed`（`src/transformer.cpp`）：
1. **首 2 末 1 全密度 + 中点 P-Refresh**：Step `0, 1` 锁构图与运动场，Step `N-1` 全密度精修消缝；当步数 $\ge 7$ 时在中点插入全密度 P-Refresh 重新校准光影与速度缓存。
2. **$\sigma$-自适应运动护栏 + 4 邻域 Halo**：计算每个 $64\times 64$ CTU 的归一化帧间 $\hat{x}_0$ L1 变化率 $E_{\text{rel}}$，跳过阈值受 $\tau_{\text{skip}} = \min(Q_q(E_{\text{rel}}),\ 0.22 + 0.32\sigma)$ 硬性钳制，活跃区外扩 1-CTU 4 邻域 Halo。剧烈运镜下护栏自动收窄跳过率至 `<5%`，死守人脸画质底线。
3. **方差守恒代表 Token + 一阶漂移校准**：静态 CTU 仅保留 **1 个未平均原始 token $r_0$**（$\text{Var}(\epsilon)\equiv 1.0$），其余 3 个静态 sibling 移出 50 层序列并复用缓存的逐 token Rectified Flow 速度，叠加来自 $r_0$ 的阻尼一阶局部漂移：
   $$v_{\text{out}}(r_m) = v_{\text{cached}}(r_m) + 0.5 \cdot \big(v_{\text{new}}(r_0) - v_{\text{cached}}(r_0)\big), \quad m \in \{1, 2, 3\}$$

### 3.3 GOP I/B 时间金字塔与 24-ch 隐空间双向 MV Warping（`--codec-gop N`）
实现于 `src/latent_motion.h` / `src/latent_motion.cpp` 并深度融合进单镜头与 DPB 双路径：
* **Stage 1（半帧率 I 锚点）**：保留 STR 钉住帧并对新生成潜帧按步长 2 抽取 I 锚点，保持精确物理 3D RoPE 时间戳，单步提速 **$2.11\times$**；
* **Stage 2（24-ch 双向块匹配 MV Warping）**：在 24 通道潜帧上以 $2\times 2$ 宏块搜索对称运动矢量 $(d_y, d_x) \in [-3, 3]^2$（$\pm 48$ 像素位移），经 $3\times 3$ 中值滤波去离群矢量与遮挡置信度平滑融合合成缺失 B 帧 $\hat{x}_0^B$，复用原初始噪声 $\epsilon_B$ 注入统一轨迹 $x_{\sigma_{\text{join}}}^B = (1-\sigma_{\text{join}})\hat{x}_0^B + \sigma_{\text{join}}\epsilon_B$；
* **Stage 3（全帧率残差精修）**：保留最后 $\ge 2$ 步全帧率精修，补全遮挡暴露区高频细节并严格对齐 3D VAE 因果分布。

### 3.4 分钟级流式后处理与容错设施
* **Chunked Audio VAE**（`src/audio_vae.cpp`）：超过 15 秒（600 潜帧）自动分块解码 + 0.6s 线性 crossfade，显存恒定 `284 MiB`；
* **Chunked RelayVSR $2\times$**（`src/pipeline.cpp`）：超过 481 帧按 `361` 帧（25 Wan 关键帧）共享边界关键帧分块超分并逐块 `release()` 已超分 LQ 帧，消灭 193-keyframe OOM；
* **DWD RAM 护栏 & GOP Checkpoint**（`--checkpoint-dir`）：超 12 万视频 token 自动旁路巨型全片 `dwd_hidden`；每 GOP 原子落盘 `dpb_state.bin`，中断秒级续跑。

### 3.5 A3 动作后场景锁定、定时 `Ns:` 节拍调度与独立 ID 锚点（根治长镜头动作循环）
在早期 2 分钟实验中，我们发现均分 `||` 节拍会使瞬时动作（如“推门入室”“提壶倒茶”）占据 15 秒窗口，诱发跨 7 个 GOP 的**动作循环复读**。我们在引擎层完成了三项根因修复：
* **A3 Post-Action Scene-LTP Lock**：Slot-1 场景锚点不仅在节拍切换（`b_idx != prev_beat`）时刷新，还在进入新节拍 1 个 GOP 后（`w == beat_start_win + 1`）从非外推干净潜帧 `win_lat - 2` 二次锁定“动作已完成”的新环境态，彻底阻断旧动作回放；
* **定时 `Ns:` / `Nw:` 节拍调度器**：在 `||` 脚本中直接标注精确时长前缀（如 `2.5s: 推开障子门入室 || 15s: 室内静坐赏茶`），按严格物理步长 `stride_sec = stride_lat * kVaeClipFrames / (kVaeClipLatents * kVideoFps)` 分配 GOP 窗口，将多余帧归入尾段不偏移任何前置边界；
* **`--dpb-id-image PATH`**：支持传入无道具纯肖像锚点图独立锁死 Slot-0 ID-LTP（同时自动纳入 `plan_memory` 显存预算），不再强制绑死首帧构图。

### 3.6 纯 C++17 / Vulkan CodecOPSD 参考帧压缩与轻量解码管线（零 Python）
受 [CodecOPSD](https://github.com/Kiteretsu77/CodecOPSD) 参考帧稀疏编码启发，我们在纯 C++17 + Vulkan 中原生补齐了 4 项生产级能力：
* **`--codec-ref-prune VALUE`（`src/codec_pruner.{h,cpp}`）**：H.264 风格 `16×16` 帧内（DC/V/H/Planar）+ 帧间块匹配运动估计残差剪枝，在确定性加噪后精确压实参考视频行并保留原始 3D RoPE 坐标；
* **`--vlm-drop`（`src/text_encoder.{h,cpp}`）**：联动压缩 Qwen3-VL 32B 多模态视觉嵌入、M-RoPE 坐标、注意力掩码与 DeepStack 注入；
* **`--ref-lora PATH --ref-lora-scale VALUE`（`src/ref_lora.{h,cpp}`）**：直接加载 diffusers safetensors 权重并动态编译匹配 BF16/FP16 的无竞态 PACK4 Vulkan Compute Shader，仅作用于参考帧行（激活时自动避开 HeadGroup 切片直通 6 路投影）；
* **`--taeh3 PATH`（`src/taeh3.{h,cpp}`）**：纯 C++17 复现 24 通道 `TAEH3`（`TAEHV` MemBlock + TPool + pixel_unshuffle）极速预览编解码器。

---

## 4. 实验评估与视觉证据 (Experiments & Ablations)

所有实验均在单卡 **NVIDIA GeForce RTX 4070 Ti SUPER (16 GB)** 上使用 `models/h3-turbo8-q4sq`（8 步 `res_multistep`，Q4_SQ 4.26 bpw，Vulkan SageAttention）实测完成。

### 4.1 实验一：CTU 动态跳过消融与画质对比
**配置**：`768×448` / 90 帧（9,072 video tokens），静态京都茶室轻烟场景，seed `42`。

| 实验方案 | 中间步 Token 数 | 中间步单步耗时 | DiT 总耗时 | 肉眼抽帧质检结论 |
| :--- | :---: | :---: | :---: | :--- |
| Baseline（`--codec-skip 0`） | 9,072 | `5.44 s` | `45.62 s` (1.00×) | 全密度基准 |
| 朴素 2×2 均值池化（v1） | 5,115 (-43.6%) | `2.94 s` (1.85×) | `32.96 s` (1.38×) | **失败** — 64×64 块状噪点（方差坍缩） |
| 方差守恒 CTU（v2） | 5,115 (-43.6%) | `2.93 s` (1.86×) | `32.84 s` (1.39×) | **通过** — 纹理锐利、零接缝 |
| **+ $\sigma$-护栏 + 中点 P-Refresh（v4）** | **5,115 (-43.6%)** | **`2.92 s` (1.86×)** | **`35.64 s` (1.28×)** | **通过** — 光照/顶灯/构图高度贴合全密度基线 |

*左：100% 全密度基线（`45.62 s`）；右：方差守恒 CTU v4 + 中点 P-Refresh（`35.64 s`，跳过步单步 `1.86×` 提速）：*

![实验一：CTU v4 与全密度基线对比](./assets/exp1_ctu_compare_v4.png)

> **剧烈运镜护栏压测**：在 175 帧大幅推镜头下刻意传入 `--codec-skip 0.70`，$\sigma$-自适应护栏自动将跳过率安全收紧至 `0.1%–4.4%`，人脸与灯笼重影 100% 清零（见 `exp0_dpb_7s_grid.png`）。

---

### 4.2 实验二：GOP I/B 时间金字塔在全帧高速动作上的实测
**配置**：`768×448` / 90 帧，夕阳海滩高速奔马横向跟拍（全帧剧烈运动 + 飞溅浪花 + 湿沙滩倒影），seed `42`。

| 方案 | Stage-1 Token 数 | Stage-1 单步耗时 | 13 帧 MV Warping 耗时 | DiT 总耗时 | 总加速比 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline（`--codec-gop 0`） | 9,072 | `5.71 s` | — | `48.00 s` | `1.00×` |
| **GOP I/B（`--codec-gop 4`）** | **4,704 (-48.1%)** | **`2.70 s` (2.11×)** | **`24.41 ms`**（avg MV `0.86` lat-px） | **`34.41 s`** | **`1.40×`** |

*左：全密度基线（`48.00 s`）；右：GOP I/B 金字塔 + 24-ch 双向 MV Warping（`34.41 s`，`1.40×` 提速）——四条马腿解剖精准、零多腿零残影、鬃毛与水花根根分明：*

![实验二：GOP I/B 高速奔马跟拍对比](./assets/exp2_gop_compare.png)

---

### 4.3 实验三：20 秒真 1080P（`1920×1088`）一镜到底与动态 LTP 刷新（[🎬 原片 WebM](https://github.com/HeiSir2014/ncnn-image-studio/releases/download/v0.9.1/kyoto_20s_1920x1088.webm)）
**配置**：原生 `960×544` $\times$ `481 帧 (20.04s)` + `--md-window 56 --md-overlap 13 --md-blend dpb --dpb-refresh-beat --codec-gop 4` + `RelayVSR 2x` $\rightarrow$ **`1920×1088`**。

* **显存锁死**：DiT core 恒定 **`11,163 MiB`**（14 个 GOP 全程 100% VRAM 驻留，0 PCIe 交换），单 GOP 恒定 **`38.22–38.41 s`**。
* **道具自然退场 + 高清人脸**：动态 LTP 刷新在 3 次节拍切换（潜帧 `46 / 76 / 116`）精准生效，图 4–6 进门入茶屋后油纸伞 100% 消失，第 19.4 秒结尾特写眉眼与发丝锐利如实拍电影胶片：

![实验三：20 秒 1920x1088 真 1080P 6 帧巡检图](./assets/exp3_kyoto_20s_1080p_grid.png)

---

### 4.4 实验四：真·2 分钟 1080P（`1920×1088` / `120.625s` / 2,895 帧）旗舰一镜到底（[🎬 原片 WebM](https://github.com/HeiSir2014/ncnn-image-studio/releases/download/v0.9.1/kyoto_2min_1920x1088_flagship.webm)）
**配置**：原生 `960×544` $\times$ `2,895 帧 (120.625s)` + `--md-window 56 --md-overlap 13`（85 GOP）+ 定时 `Ns:` 多节拍脚本 + `Dual-Slot DPB` + **A3 动作后场景锁定** + `GOP-4` + `Chunked Audio VAE` + `Chunked RelayVSR 2x` $\rightarrow$ **真 1080P `1920×1088`**（`167.4 MB` 带立体声 WebM）+ 85 窗原子 Checkpoint。

| 流水线阶段 | 真·2 分钟 1080P（2,895 帧）实测指标 | 显存 / 内存特征 |
| :--- | :--- | :--- |
| **DiT（85 个 GOP 窗口）** | 全程恒定 **`33.3–36.0 s / GOP`** | **`11,170 MiB` VRAM**（$O(1)$ 驻留，0 交换） |
| **Dual-Slot DPB + A3 锁** | Slot-0 ID-LTP 永锁 + Beat 切换 & 动作后二次锁 Slot-1 | `270 tokens`（**0 开关门/倒茶循环**） |
| **Chunked Audio VAE** | 120.625s 48kHz 立体声无损分块解码（`ffprobe` 验证） | **`284 MiB` VRAM**（$O(1)$） |
| **Streaming Video VAE** | 170 块流式解码，GPU 耗时 `608.04 s` | **`1,995 MiB` VRAM**（$O(1)$） |
| **Chunked RelayVSR $2\times$** | **9 个分块**（`361f` / 25 关键帧，`~74 s/块` $\rightarrow$ `1920×1088`） | **`~6.8 GB` 实时 VRAM**（0 OOM） |
| **端到端总计** | **`4,255.34 s`（70.9 分钟）出 2 分钟真 1080P 带原声旗舰片** | **0 报错，0 OOM，全片人脸 100% 锐利不崩** |

*覆盖 `t=0s → t=110s` 的 12 帧（4×3）真 1080P 全景巡检图：第 1 行京都灯火檐下中近景开场与单次推门入室（**0 开关门循环**）；第 2 行室内暖灯近景品茗与雨雾庭院回廊（**0 倒茶循环、人脸丝毫未崩**）；第 3 行金屏风书桌赏竹轴与灯火长街回望终幕，**第 110 秒与第 0 秒的人物面孔、发饰、靛蓝花卉和服与京都檐廊 100% 闭环**：*

![实验四：真 2 分钟 1080P 2895 帧 12 帧全景闭环图](./assets/exp4_kyoto_2min_12grid.png)

---

## 5. 局限性与未来展望 (Limitations & Future Work)

1. **Beat 切换帧遮挡敏感性**：若某 Beat 末尾帧恰好拍到人物背影或重度遮挡，Slot-1 Scene-LTP 刷新后的空间构图引导会偏弱（由 Slot-0 ID-LTP 兜底身份）。
2. **极少步数蒸馏模型收益上限**：4 步蒸馏模型中间步仅 1 步，CTU Skip 收益有限（但 GOP I/B 在 4–6 步下仍有效）。
3. **复现性与泛化范围（更正）**：实验三 / 四（京都、横屏、无对白）使用 `v0.9.1` 引擎与 `--md-window 56 --codec-gop 4` 实测，"0 循环、人脸不崩"只对该场景成立，不应外推。之后用同类配置拍竖屏 `544×960`、带中文对白的 2 分钟多镜头喜剧时，我们遇到：约 60 秒后背景出现 `16×16` 方块；切镜处前后场景串场、人物丢头；同一镜头被拆成 2 个窗口、同一句动作 Prompt 被重复演出；无 `--dpb-id-image` 时跨镜头人脸漂移；音画口型不同步；偶发烧录硬字幕。其中串场 / 重复动作 / 人脸漂移出自我们自己的多镜头逻辑（硬切仍钉 13 帧 STR 重叠；Slot-0 在无显式 ID 图时被关闭；多窗共用一句 Prompt），口型问题出自音频与视频采样阶不一致（引擎 bug）；方块一例在同一次修改里同时改了采样阶、GOP 与矩锚定，**根因没有被单独验证**。
4. **引擎已与本文描述不同**：当前代码中 ① A3 动作后锁已被 AV1 `GOLDEN_FRAME` 滚动刷新取代（节拍切换 + 每 2 个窗口刷新 Slot-1）；② DPB 窗口内 `--codec-gop` 锚点步数封顶为 2；③ 新增 `--dpb-idr-beat`（跨镜头 IDR 硬切）、`--reroll-wins`（原地重拍）、`--live-webm`（零 FFmpeg 实时流）、HEVC SAO 式高频封顶与 `σ_hist=0.03` 历史噪声。实验三 / 四的数字因此无法用当前引擎逐位复现。
5. **评估强度不足**：新机制目前只做过 15 秒级、单种子的配对对比（`scripts/h3_eval.ts` 的块边界比 / 高频漂移 / 亮度漂移），没有多种子消融与统计检验；口型同步修复后尚无客观同步度量；"24 镜中 23 镜无硬字幕"是单次生成的人眼检查结果。
6. **竖屏中文对白硬字幕**：MiniMax H3 基座在竖屏 + 中文对白镜头上会偶发烧录硬字幕（社区有同类反馈）。官方 `<d>[Chinese] …</d>` 格式把出现率压低但不能归零；兜底是用该镜干净首帧 + 原声以 `fl2va + --drive-audio` 配纯英文 Prompt 重出。
7. **分钟级交互体验升级**：未来将在 `ncnn-image-studio` 集群上探索 Vulkan 着色器版隐空间光流、多卡流水线并行 GOP 解码，以及只重解 / 重超分被改动镜头的分块缓存（目前改 1 镜仍需整片重走 VAE + RelayVSR，约 20 分钟）。
3. **分钟级交互体验升级**：未来将在 `ncnn-image-studio` 集群上探索 **GOP 级实时流式预览推送**、**Vulkan 着色器版隐空间光流** 与 **多卡流水线并行 GOP 解码**，进一步将 2 分钟高清成片压缩至 10 分钟以内。
