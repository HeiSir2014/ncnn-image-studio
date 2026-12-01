# 本机环境检查与 ComfyUI 现有模型复用审计

> **审计日期**：2026-12-01  
> **检查目标**：评估本机硬件运行 `qwenimage-ncnn-vulkan` 的能力，并确认 `D:\project\comfyui\data\models` 中已下载的 Qwen-Image 2.1 / Turbo 模型是否可直接复用。

---

## 1. 本机硬件与工具链基线

| 项目 | 实测结果 | 备注 |
| :--- | :--- | :--- |
| **操作系统** | Windows | WDDM Vulkan 共享内存规则：`RAM/2 + VRAM >= 16 GB` |
| **GPU** | NVIDIA GeForce RTX 4070 Ti SUPER | **16,376 MiB（16 GB）VRAM**，驱动版本 `617.42`，支持 `VK_KHR_cooperative_matrix` |
| **系统内存** | 23.92 GB（24 GB RAM） | `24/2 + 16 = 28 GB >= 16 GB`，满足最低要求 |
| **D 盘剩余空间** | ~465 GiB（499.29 GB） | 足够容纳 BF16 基线模型与后续量化产物 |
| **构建与运行工具** | `git`、`cmake`、`ninja`、`cl`（ccache）、`vulkaninfo`、`uv`、`curl.exe` | 具备随时源码编译与 Vulkan 调试能力 |
| **预编译基准版本** | `qwenimage-ncnn-vulkan-20261010-windows.zip`（4.83 MB） | 已解压至 `D:\project\qwen-image-ncnn\bin\qwenimage-ncnn-vulkan-20261010-windows\` 并验证 `-h` 正常 |
| **源码仓库** | `git@github.com:nihui/qwenimage-ncnn-vulkan.git` | 已通过 Git SSH 克隆至 `D:\project\qwen-image-ncnn\qwenimage-ncnn-vulkan\` |

---

## 2. ComfyUI 现有模型盘点与复用结论

扫描目录：`D:\project\comfyui\data\models`（筛选 Qwen-Image 2.1 相关资产）：

| 文件路径 | 归属组件 | `qwenimage-ncnn-vulkan` 能否复用 | `stable-diffusion.cpp` 能否复用 | 说明 |
| :--- | :--- | :---: | :---: | :--- |
| `diffusion_models\qwen_image_2.1_int8_convrot.safetensors` | DiT Base | **不能** | 不能直接加载（需 GGUF/未旋转权重） | ncnn 仅加载预转换的 BF16 `.ncnn.param/.bin`，不支持直接加载 `int8_convrot` safetensors |
| `diffusion_models\qwen_image_2.1_turbo_int8_convrot.safetensors` | DiT Turbo | **不能** | 同上 | 同上；远期可在自研量化转换器中增加 `int8_convrot → QuantGemm` 转换支持 |
| `text_encoders\qwen3.5_9b_qwen_image_2.1_pe_i2i.int8_convrot.safetensors` | Text Encoder | **不能** | 同上 | ncnn 需使用 `text_encoder.ncnn.param/.bin` |
| `text_encoders\qwen3vl_8b_int8_convrot.safetensors` | Vision-Language | **不能** | 同上 | 同上 |
| `vae\qwen_image_2.1_vae_bf16.safetensors` | VAE | **不能** | **可以直接复用** | ncnn 需使用拆分好的 `vae/encoder.ncnn.*` 与 `vae/decoder.ncnn.*`；`sd.cpp` 可通过 `--vae` 直接读取 |
| `loras\Qwen-Image-2.1-Consistency-LoRA\qwen-image-2.1-consistency.safetensors` | LoRA | **可直接测试挂载** | **可直接测试挂载** | `qwenimage-ncnn-vulkan` 原生支持 `--lora <path.safetensors>`（含 PEFT `lora_A`/`lora_B`） |
| `model_patches\Qwen-Image-2.1-Fun-Controlnet-Union\Qwen-Image-2.1-Fun-Controlnet-Union.safetensors` | ControlNet | **不能** | 视版本支持 | ncnn 需使用 `controlnet/controlnet.ncnn.param/.bin`（7.03 GB） |

---

## 3. ncnn 模型精简下载方案（Turbo-Only，省 ~20.3 GB）

通过阅读源码 [models.cpp](../qwenimage-ncnn-vulkan/src/models.cpp#L278-L350) 确认：
- 当 `-m` 指向以 `-turbo` 结尾的目录（如 `models/qwenimage21-turbo`）时，程序优先加载 Turbo 目录内的权重，缺失的共享组件自动回退到同级 `models/qwenimage21/` 目录。
- `validate_model_paths` 与 `validate_edit_model_paths` 均**不要求** `qwenimage21/transformer/`（Base 40 步，13.25 GB）或 `qwenimage21/controlnet/`（7.03 GB）存在。

因此本次仅从 Hugging Face `nihui-szyl/qwen-image-ncnn` 下载 Turbo 必需的 **29.04 GB**（相比全量 49.32 GB 节省 **20.28 GB**）：

| 目录 / 文件 | 大小 | 用途 |
| :--- | :---: | :--- |
| `qwenimage21/processor/{vocab.txt, merges.txt}` | < 1 MB | 分词器 |
| `qwenimage21/text_encoder/text_encoder.ncnn.{param,bin}` | 14.10 GB | 文本编码器（共享） |
| `qwenimage21/vision/{vision_encoder.ncnn.{param,bin}, vision_pos_embed.f32}` | 1.08 GB | 图像编辑视觉编码器（共享） |
| `qwenimage21/vae/{encoder,decoder}.ncnn.{param,bin}` | 0.61 GB | VAE 编解码器（共享） |
| `qwenimage21-turbo/transformer/{input,blocks,output}.ncnn.{param,bin}` | 13.25 GB | Turbo 8 步 DiT Transformer |
| **合计** | **29.04 GB** | 覆盖文生图 + 图像编辑 + 多参考图 + LoRA |
