# ncnn-image-studio 技术架构文档

> **版本**：v0.3.0  
> **定位**：面向消费级 Vulkan GPU 的高性能**多模型 AI 图像与音画同步视频创作平台及异构分布式推理集群**（Qwen-Image-2.1 / Z-Image-Turbo / MiniMax H3-Image / MiniMax H3-Video / BiRefNet），实现 16 GB 单卡全链路显存常驻与异构多模型协同调度。

---

## 1. 系统分层总览

`ncnn-image-studio` 采用四层原生高性能架构（C++17 Vulkan 引擎 → Rust `napi-rs` 绑定与隔离进程 → Bun/TS 网关调度 → 零构建 Studio SPA）：

```mermaid
flowchart TB
    subgraph Client["前端与客户端层 (Browser / SDK)"]
        WebUI["Studio WebUI (SPA)<br/>/ · /video · /cutout · /works · /tasks · /dashboard · /nodes · /docs"]
        WasmCutout["浏览器本地 WASM 抠图引擎<br/>BiRefNet_lite (512×512) · SIMD128 + pthreads / 1T Fallback"]
        SDK["OpenAI SDK / cURL / 第三方客户端"]
    end

    subgraph Server["服务与调度层 (Bun + TypeScript)"]
        HTTP["Bun.serve HTTP/WS 网关<br/>/v1/images/* · /v1/videos/* · Auth · SSE · Range · SQLite"]
        Hub["WorkerHub 异构多模型调度器<br/>模型能力路由 · 跨家族切模避让 · 视频专派 · Encode→Denoise"]
        Reg["EngineRegistry + H3VideoRunner<br/>Qwen / Z-Image / H3-Image 常驻 · H3-Video 隔离进程 · 空闲卸载"]
    end

    subgraph Bridge["原生绑定与隔离执行层"]
        Napi["qwenimage_native.node (Rust napi-rs)<br/>单线程推理 Worker · 非阻塞 Promise · 流式日志与取消"]
        VideoProc["H3VideoRunner (隔离进程)<br/>bin/h3-ncnn-vulkan · 启动前释显存 · 退出 100% 回收 VRAM"]
    end

    subgraph Engine["推理引擎层 (C++17 + ncnn-vulkan)"]
        CApi["bin/{qwenimage,zimage,h3image}_c.{dll,so,dylib}<br/>Qwen / Z-Image / H3-Image / BiRefNet C ABI"]
        H3VBin["bin/h3-ncnn-vulkan<br/>Q4_1 DiT + Q4_1 Video VAE + 48kHz Audio VAE"]
        Vulkan["Vulkan Compute GPU<br/>QuantGemm Q4_1/Q8_0 + CoopMat Tensor Core"]
    end

    WebUI --> HTTP
    WebUI -.->|"本地模式（零服务器负载）"| WasmCutout
    SDK --> HTTP
    HTTP -->|"Standalone 模式"| Reg
    HTTP -.->|"Gateway 模式 (反向 WSS)"| Hub
    Hub -.->|"WorkerAgent (异构多模型)"| Reg
    Reg --> Napi
    Reg --> VideoProc
    Napi --> CApi
    VideoProc --> H3VBin
    CApi --> Vulkan
    H3VBin --> Vulkan
```

---

## 2. 推理引擎与显存管理架构（C++ / ncnn-vulkan）

伴生 C++ 引擎（submodule `qwenimage-ncnn-vulkan`）通过稳定 C ABI（`src/c_api.h`）向上层暴露文生图、多图编辑、条件预编码与智能抠图能力。

### 2.1 Dynamic-Q4 量化与 CoopMat Tensor Core 加速
- **离线量化工具**（`tools/qwenimage-quantize`）：将 Qwen-Image-2.1 从 BF16（29.04 GB）按层敏感度混合量化为 Dynamic-Q4（**11.56 GB**，余弦相似度 `min_cos ≥ 0.995`），并支持离线融合 4-Step LoRA。
- **自定义 Vulkan Compute Shader**：基于 `VK_KHR_cooperative_matrix` 深度调优 `64×128×32`（128 threads, 19.5 KB SMEM）Tile 的 Q4_1 / Q8_0 FP16-CM 算子，在 16 GB 消费级显卡上实现全链路常驻：
  - `512×512` 4-Step 文生图（热态）：**~2.9 s**
  - `1024×1024` 4-Step 文生图（热态）：**~12.3 s**
  - `1024×1024` 4-Step 图像编辑（热态）：**~28.2 s**（Edit KV Cache 100% 显存常驻）
- **自适应分块 VAE 解码（Tiled VAE）**：在常驻模式下自动根据可用 VRAM 限制 VAE tile 预算，`1920×1080` / `2048×2048` 高分辨率生成实现 0 OOM。
- **低显存保护与空闲释放**：
  - 在 ControlNet 场景或 ≤12 GB 显卡上运行编辑任务时，引擎自动编排模块加载/卸载顺序避免显存峰值溢出；
  - `EngineRegistry` 内置空闲计时器（`QI_IDLE_UNLOAD_SEC`，默认 300 s），超时自动释放全部模型显存。

### 2.2 L1 / L2 磁盘 LRU 缓存与条件复用
针对多图参考编辑与重复 Prompt 抽卡场景，引擎内置两级持久化缓存（`src/disk_cache.{h,cpp}`）：
- **L1 缓存**：缓存参考图的 `VisionFeatures`（视觉编码特征）与 `VaeLatent`（VAE 隐空间编码），以 128-bit 双通道 FNV-1a 内容哈希索引。
- **L2 缓存**：缓存完整的 `EditCondition` 与 `TextCondition` 张量集合，以 `QIC1` 二进制格式持久化到磁盘 LRU（默认上限 `QI_DISK_CACHE_MB=2048` MB）。
- 命中后直接跳过耗时的 Text Encoder / Vision / VAE Encoder 阶段，大幅缩短二次抽卡与多轮编辑首帧延迟。

---

## 3. 异构多 GPU 集群与 Encode → Denoise 流水线拆解

当集群中存在硬件配置差异较大的异构节点时（例如：统一大内存节点擅长编码 + 12 GB 消费级独显擅长 DiT 去噪；或高端 16 GB+ 独显跑全链路），`ncnn-image-studio` 提供了完整的**反向 WebSocket 集群**与 **Encode → Denoise 流水线拆解架构**。

### 3.1 角色模型（`QI_WORKER_ROLES`）
每个 Worker 节点通过环境变量 `QI_WORKER_ROLES` 声明自己支持的阶段角色（逗号分隔，默认 `full`）：

| 角色 | 说明 | 典型适用硬件 |
| :--- | :--- | :--- |
| `full` | 完整执行 Encode + DiT Denoise + VAE Decode | 16 GB+ 独立显卡（全链路显存常驻） |
| `encode` | 仅执行 Text Encoder + Vision + VAE Encoder，产出 `QIC1` 条件包 | 大内存统一架构节点（如 Apple Silicon）、高内存 GPU/CPU 节点 |
| `denoise` | 接收预编码 `QIC1` 条件包，直接注入显存执行 DiT Denoise + VAE Decode | 12 GB 中端独显（无需反复卸载/重载 Text Encoder，DiT 常驻） |
| `denoise,full` | 优先作为低开销 Denoiser 与 Encoder 协同；当无可用 Encoder 时自动回退为 `full` | 12 GB 独立显卡（兼顾高可用与最优性能） |

### 3.2 `QIC1` 分布式条件传输协议与直连 LAN 加速

```mermaid
sequenceDiagram
    participant Client as Client / WebUI
    participant GW as Gateway (WorkerHub)
    participant Enc as Encoder Worker (encode)
    participant Den as Denoiser Worker (denoise)

    Client->>GW: POST /v1/images/generations (or edits)
    GW->>GW: 计算确定性 SHA-256 conditionKey<br/>基于 ETA 选择最优执行计划
    alt 计划 A：Denoiser 命中本地缓存 / KV Cache
        GW->>Den: job.dispatch (conditionCachedOnWorker=true)
        Note over Den: 0 编码 + 0 传输，直接复用 RAM / Edit KV Cache
        Den-->>GW: job.image
    else 计划 B：Encode → Denoise 流水线拆解
        GW->>Enc: job.encode.dispatch (preferLan=true)
        Note over Enc: 执行 qi_engine_encode_condition()<br/>序列化为 QIC1 二进制 Blob
        alt 同局域网 (相同 lanGroup)
            Enc-->>GW: job.encode.result (conditionUrl=http://<LAN_IP>:18790/conditions/<id>)
            GW->>Den: job.dispatch (conditionUrl, conditionKey)
            Den->>Enc: HTTP GET /conditions/<id> (Bearer WorkerToken)
            Enc-->>Den: QIC1 Condition Blob (~50ms 内网直传)
        else 跨局域网 / 公网回退
            Enc-->>GW: job.encode.result (inline QIC1 payload)
            GW->>Den: job.condition (QIC1 payload) + job.dispatch
        end
        Note over Den: inject_condition() 注入显存与 KV Cache<br/>仅执行 DiT + VAE Decode
        Den-->>GW: job.image
    else 计划 C：Full Worker 直出
        GW->>Den: job.dispatch (完整任务)
        Den-->>GW: job.image
    end
    GW-->>Client: 返回图片 / SSE 流式事件（含单图 seed、节点与耗时）
```

### 3.3 异构多模型 ETA 感知调度器（`WorkerHub`）
- **多模型能力矩阵与严格路由**：每个 Worker 在 `worker.hello` 中上报本机就绪的模型预设（如 `qwen-image-2.1-*`、`z-image-turbo`、`minimax-h3-image`、`minimax-h3-video`），`WorkerHub` 通过 `capabilitiesForFamily(family)` 为 `/health` 与前端提供准确的模型能力声明；独占模型严格仅派发给具备该模型的节点，并在该节点进入 `draining` 或离线时自动隐藏。
- **按模型隔离的 EWMA 与跨家族切模避让**：`WorkerSession.ewmaByModel` 按 `modelId` 独立统计吞吐速度；当节点当前热态模型与目标请求跨家族（如从 H3-Image 切到 Qwen）时施加跨家族切模惩罚（桌面端 `+25s` / Apple `+45s`），并对持有独占模型的节点施加温和保护偏置（`+6s`），使普通 Qwen 流量优先落到 Qwen-only 节点，保护 16 GB+ 主节点留在 H3 / Z-Image 热态。
- **音画视频隔离执行与显存保护**：MiniMax H3-Video 通过 `video.frame` / `video.dispatch` / `video.progress` / `video.result` / `video.cancel` 协议专派给声明 `minimax-h3-video` 的节点；Worker 执行前自动卸载常驻图像引擎，并以独立子进程运行 `bin/h3-ncnn-vulkan`（退出或取消时 100% 释放 VRAM），期间 `WorkerHub` 为该节点施加 `+90s` 图像/抠图避让权重防止同卡 OOM。
- **Encode → Denoise 流水线重叠（仅 `qwen-image-2.1`）**：当目标 Denoiser 正在处理上一个任务时，Gateway 提前向 Encoder 派发下一个任务的编码工作，实现编码与去噪时间重叠，并在 `condition_cache_miss` 时透明降级重试。
- **Batch 多图并行 Fan-out**：当请求 `n > 1` 时，Gateway 自动将多张图拆分为独立子任务并行派发到多台可用 GPU Worker，并将每张图各自的 `seed`、`timings`、`workerId` 与 `backend` 持久化至 SQLite（`items_json`）。

---

## 4. 双模智能抠图架构（Vulkan GPU + 浏览器本地 WASM）

Smart Cutout Studio（`/cutout`）与 `POST /v1/images/cutout` 提供**服务端 GPU** 与 **客户端浏览器本地 WASM** 双引擎无缝协同：

### 4.1 服务端 GPU 引擎（`BiRefNet_dynamic`）
- **模型规格**：共享骨干（Shared-Backbone）FP16 `BiRefNet_dynamic`（5 个轻量级 ncnn 文件，总计 ~474 MB）。
- **自定义 Vulkan 算子**：在 `qwenimage-ncnn-vulkan` 中实现自定义 `MatMul`、`ExpandDims`、`DeformableConv2D` Vulkan Compute 算子（含 MoltenVK `afp` 兼容修复与 BF16/FP16 CoopMat 加速），RTX 4070 Ti SUPER 实测纯推理 **~165 ms** / 端到端 **~211 ms**。
- **API 协议**：支持 `response_format=binary | b64_json` 与 HTTP `Accept` 头内容协商，可选返回透明 PNG/WebP、纯色背景或灰度 Alpha Mask。
- **集群调度**：独立的异构 ETA 抠图调度器，具备 EWMA 速度追踪、争用感知、失败冷却（Cooldown）与自动故障转移重试。

### 4.2 浏览器本地 WASM 引擎（`BiRefNet_lite`）
- **零服务器开销**：在客户端 Web Worker（`server/ui/wasm/cutout-worker.js`）中运行 `BiRefNet_lite`（512×512）ncnn WASM 引擎。
- **性能与兼容性优化**：
  - 桌面端自动启用 **WASM SIMD128 + pthreads 多线程**（配合服务端下发的 `COOP` / `COEP` / `CORP` 隔离响应头开启 `SharedArrayBuffer`）；
  - 移动端或受限环境自动降级为 **SIMD128 单线程零拷贝模式**，禁用 ncnn 局部内存池以消除移动端解码器 OOM（`-4`），峰值内存降低 ~150 MB；
  - 权重文件通过浏览器 **Cache Storage** 持久化缓存，二次打开秒级加载；
  - 前端对 `>1024px` 原图先进行代理缩图推理，再将预测 Alpha 蒙版高精度合成回全分辨率原图，兼顾速度与原画清晰度。

---

## 5. Studio WebUI 与数据持久化

- **零构建单页应用**（`server/ui/index.html`）：基于浏览器原生 History API 路由（`/`、`/video`、`/cutout`、`/works`、`/tasks`、`/dashboard`、`/nodes`、`/docs`），包含模型能力联动创作页、LibTV 风格分镜与时间轴「🎬 视频工坊」以及双模智能抠图页；`/files/*` 支持 `.mp4`/`.webm` 的 HTTP `Range` (`206 Partial Content`) 拖拽播放。
- **SQLite 持久化**（`server/src/history.ts`）：基于 `bun:sqlite`（WAL 模式），存储完整生成历史、每张子图的精确 `seed` / `timings` / `workerId` / `backend`（`items_json`）、参考图缩略图、收藏标记与磁盘配额自动清理（`QI_MAX_STORAGE_MB`）。
- **安全与隐私边界**：
  - 鉴权支持 `Authorization: Bearer <API_KEY>`、HttpOnly Session Cookie 登录，以及独立的 `QI_WORKER_TOKENS` 集群接入与 LAN 条件直传鉴权；
  - 默认严格禁止 API 访问本地文件系统路径（`allowLocalFiles` 默认关闭），所有运行日志与密钥配置（`.env`、`.env.*`、`logs/`）均在 `.gitignore` 中隔离。
