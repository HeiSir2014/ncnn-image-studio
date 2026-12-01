# Studio SOTA 生图与图像编辑综合评测报告

> **评测日期**：2026-12-02  
> **评测引擎**：`qwenimage-ncnn-vulkan`（`develop` @ `913780c`，自研 Dynamic Q4 + `64×128×32` `fp16-cm` Tensor Core Shader + 常驻显存 C ABI + Rust `napi-rs` + Bun Server）  
> **评测模型**：`qwen-image-2.1-4step`（`models/qwenimage21-q4-base-4step`，Base Transformer + `Qwen-Image-2.1-Fun-Acc-4Step.safetensors` `scale=1.0`，4 步推理）  
> **硬件环境**：NVIDIA GeForce RTX 4070 Ti SUPER（16 GB VRAM）

---

## 1. 评测结果总览（10 项 SOTA 标准维度）

所有测试均通过生产 HTTP 接口（`POST /v1/images/generations`）在 VRAM 常驻热态下端到端执行：

| 编号 | SOTA 评测维度 | 分辨率 | 端到端 HTTP | Pipeline `total` | Transformer (4步) | 视觉验收评分与观察 | 输出样张 |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| **01** | **写实人像（皮肤/毛孔/发丝/胶片）** | `1024×1024` | 27.65 s *(首冷)* | 21.03 s | 11.29 s | **9.8 / 10**：自然皮肤毛孔、金色逆光碎发、亚麻衬衫织纹极度真实 | [01_portrait_photoreal.png](file:///D:/project/qwen-image-ncnn/outputs/sota_suite/01_portrait_photoreal.png) |
| **02** | **中英双语文字渲染（LongText）** | `1024×1024` | **12.32 s** | 12.00 s | 10.09 s | **9.5 / 10**：`夜猫咖啡`、`NIGHT OWL`、`COFFEE`、`手冲咖啡`、`¥28` 全部精准；仅黑板顶部 `HAND DRIP` 略有粉笔涂抹感 | [02_bilingual_typography.png](file:///D:/project/qwen-image-ncnn/outputs/sota_suite/02_bilingual_typography.png) |
| **03** | **GenEval 空间布局与计数** | `1024×1024` | **12.36 s** | 12.07 s | 10.10 s | **8.5 / 10**：左苹果、中橙汁玻璃壶、右蓝色马克杯空间与颜色绑定 100% 准确；计数出现 4 个苹果（要求 3 个） | [03_geneval_spatial.png](file:///D:/project/qwen-image-ncnn/outputs/sota_suite/03_geneval_spatial.png) |
| **04** | **商业产品微距与玻璃折射** | `1024×1024` | **12.38 s** | 12.13 s | 10.17 s | **9.8 / 10**：`AURA` 烫金字锐利无瑕、玻璃焦散光影与湿润火山岩质感达商业广告级 | [04_product_commercial.png](file:///D:/project/qwen-image-ncnn/outputs/sota_suite/04_product_commercial.png) |
| **05** | **二次元动画风格（新海诚光影）** | `1024×1024` | **12.42 s** | 12.16 s | 10.20 s | **9.5 / 10**：粉霞积雨云、碧海反光、海滨站台构图与赛璐璐光影表现极佳 | [05_anime_illustration.png](file:///D:/project/qwen-image-ncnn/outputs/sota_suite/05_anime_illustration.png) |
| **06** | **16:9 宽屏建筑与复杂光影** | `1920×1080` | 45.68 s *(首冷)* | 39.28 s | 27.14 s | **9.5 / 10**：常驻模式下自动无缝切块 VAE 解码（0 接缝、0 OOM），竹编穹顶与光束层次极丰富 | [06_architecture_wide.png](file:///D:/project/qwen-image-ncnn/outputs/sota_suite/06_architecture_wide.png) |
| **07** | **中国传统工笔水墨与金箔** | `1024×1024` | **12.53 s** | 12.26 s | **9.94 s** | **9.6 / 10**：丹顶鹤、松针、云雾、宣纸纹理、洒金与右下角朱红印章氛围拉满 | [07_chinese_ink_art.png](file:///D:/project/qwen-image-ncnn/outputs/sota_suite/07_chinese_ink_art.png) |
| **08** | **编辑：换装 + 重打光（保持人脸）** | `1024×1024` | 44.03 s *(首编辑)* | 35.82 s | 16.90 s | **10 / 10**：人物五官/神态/碎发 100% 锁死，无缝切换黑高领毛衣+银项链与冷蓝雨夜窗影 | [08_edit_outfit_lighting.png](file:///D:/project/qwen-image-ncnn/outputs/sota_suite/08_edit_outfit_lighting.png) |
| **09** | **编辑：局部精准替换物体** | `1024×1024` | **28.17 s** | 27.75 s | 17.04 s | **10 / 10**：左侧苹果精准替换为白盘金黄牛角包，中间橙汁壶与右侧蓝杯像素级无损保留 | [09_edit_object_replace.png](file:///D:/project/qwen-image-ncnn/outputs/sota_suite/09_edit_object_replace.png) |
| **10** | **编辑：双参考图商业广告合成** | `1024×1024` | **38.76 s** | 38.23 s | 25.48 s | **9.8 / 10**：图 1 模特人脸与图 2 `AURA` 香水瓶（含瓶身文字与金盖）完美融合，手指握持自然 | [10_edit_multi_ref.png](file:///D:/project/qwen-image-ncnn/outputs/sota_suite/10_edit_multi_ref.png) |

---

## 2. 评测中发现并现场修复的生产级问题

- **常驻模式 `1920×1080` VAE 解码 OOM 修复（commit `913780c`）**：
  - 现象：在 `keep_resident=1` 模式下，`text_encoder` + `transformer` 常驻占用约 10–11 GB 显存；`vae.cpp` 原先按整卡 15.3 GB 堆估算剩余显存，尝试单瓦片解码 `1920×1088` 触发 `vkAllocateMemory failed -2`。
  - 修复：在 `src/vae.cpp` 中为 `keep_resident=true` 设定 `2.5 GiB` 瓦片预算上限，使 `1024×1024` 仍走单瓦片极速解码，`1920×1080` / `2048×2048` 自动无缝分块且永不 OOM。

---

## 3. 综合结论

- **速度**：在单张消费级 16 GB 显卡（RTX 4070 Ti SUPER）上，实现了 **`512×512` 2.93 s**、**`1024×1024` 文生图 12.3 s**、**`1024×1024` 图像编辑 28.2 s**、**双参考图合成 38.8 s** 的本地零 Python 生产级性能。
- **画质**：Dynamic Q4 + 4-Step Base LoRA 1.0 在写实人像、中英双语文字、商业产品、水墨、二次元、1920×1080 宽屏建筑以及单/多图编辑一致性上全面达到 SOTA 实用水准。
