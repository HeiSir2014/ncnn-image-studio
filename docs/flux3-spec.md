# FLUX.3 Image Klein — ncnn-vulkan 架构与转换规格书（Phase 0 审计定稿）

> **目标模型**：`black-forest-labs/flux-3-image-klein`（Step-Distilled Flow-Map，16 steps，无 CFG）
> **验证转换源**：`unsloth/flux-3-image-klein-FP8`（`gated: false`，~11.8 GB，含完整 BF16 敏感层与 Rowwise FP8 主干）
> **严格零 Python 栈**：`Rust (tools/flux3-convert) → C++17 ncnn-vulkan (flux3-ncnn-vulkan) → Rust napi-rs → Bun/TS Studio`
> **支持能力**：Text-to-Image（T2I）+ 单图/多图参考编辑（最多 10 张参考图，原生像素级一致）

---

## 1. 核心架构实测结论（已对照 `diffusers` 源码与 `.safetensors` 头部 100% 锁定）

1. **完全不需要 Qwen3-VL Vision Tower**：
   - 多图参考编辑时，参考图**只进入 FLUX.2 VAE Encoder**（打包为 `image_cond` tokens），**不进入 Qwen3-VL 视觉编码器**。
   - `Qwen3-VL-4B` 仅作为纯文本编码器使用，且只需运行前 32 层（0-based `layers.0..=31`），可直接裁剪 `model.visual.*`、`layers.32..35` 与 `lm_head`，节省约 1.1 GB 权重与显存。
2. **蒸馏版是 Flow Map（`flow_map = true`）**：
   - 每步同时传入当前 `timestep = t / 1000` 和跳转目标 `target_timestep = next_t / 1000`（最后一步 `target_timestep = 0`）。
   - `target_temb` 同时叠加到 `image_temb` 和 `zero_temb` 上。
3. **极简共享 Modulation**：
   - 全模型仅有 6 个 `Flux3Modulation`（`Linear(3072, 9216, bias=False)`）：`early_stream_modulations.{image,image_cond,txt}` 与 `single_stream_modulations.{image,image_cond,txt}`，分别在 5 层 Early Blocks 与 28 层 Single Blocks 内跨层共享。
4. **128 对齐硬件红利**：
   - DiT 维度 `3072 / 9216 / 18432 / 20480` 与 Text Encoder 维度 `2560 / 4096 / 1024 / 9728` 全部是 128 的整数倍，100% 满足 `QuantGemm` Vulkan Compute Shader 的 16 字节对齐与 `64×128×32` `VK_KHR_cooperative_matrix` Tile 要求。

---

## 2. 四大组件精确数学与张量规格

### 2.1 Text Encoder（`Qwen3-VL-4B-Instruct` 文本子图）

- **源权重**：`flux-3-image-klein-text_encoder-FP8.safetensors`（714 tensors）
  - `model.language_model.embed_tokens.weight`：`BF16 [151936, 2560]`
  - `model.language_model.layers.{0..31}.*`：
    - `input_layernorm.weight` / `post_attention_layernorm.weight`：`BF16 [2560]`
    - `self_attn.{q_norm,k_norm}.weight`：`BF16 [128]`
    - `self_attn.{q_proj,k_proj,v_proj,o_proj}.weight`、`mlp.{gate_proj,up_proj,down_proj}.weight`：无独立 scale 的 `F8_E4M3`（`scale = 1.0`）
- **模型超参**：
  - `hidden_size = 2560`，`intermediate_size = 9728`，`num_attention_heads = 32`，`num_key_value_heads = 8`，`head_dim = 128`，`rms_norm_eps = 1e-6`，`rope_theta = 5000000.0`（纯文本 1D RoPE 等价于 M-RoPE 三轴相同 `position_ids`）
- **输入预处理与 Padding 配方（必须严格一致）**：
  1. Chat Template（无 system prompt）：
     ```text
     <|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n
     ```
  2. 分词后截断至 `max_sequence_length = 8192`，并**向右 pad 到 80 的整数倍**：
     `padded_length = min(ceil(real_length / 80) * 80, 8192)`
  3. Attention Mask：有效 token 为 `1`（因果下三角），pad token 为 `0`（在 Qwen3-VL 内部被屏蔽，**但在 DiT 中不被屏蔽**）。
  4. **Position IDs（关键坑）**：
     `position_ids = arange(padded_length)`，但所有 `attention_mask == 0` 的位置**必须强制置为 `1`**（对齐 transformers 4.57 训练环境）。
- **多隐层特征提取**：
  - 抽取 HuggingFace `hidden_states[4, 8, 12, 16, 20, 24, 28, 32]`，即 **0-based 第 `3, 7, 11, 15, 19, 23, 27, 31` 层**的残差输出（无需最终 RMSNorm）。
  - 沿特征维拼接为 `[20480, padded_length]`（`8 × 2560 = 20480`）。

---

### 2.2 Diffusion Transformer（`Flux3Transformer2DModel`, 5.6B）

- **源权重**：`flux-3-image-klein-FP8.safetensors`（587 tensors）
  - **BF16 敏感层（45 个张量）**：
    - `timestep_embedder.linear_{1,2}.weight`：`[3072, 256]`, `[3072, 3072]`（均无 bias）
    - `target_timestep_embedder.linear_{1,2}.weight`：`[3072, 256]`, `[3072, 3072]`（均无 bias）
    - `early_stream_modulations.{image,image_cond,txt}.linear.weight`：`[9216, 3072]`
    - `single_stream_modulations.{image,image_cond,txt}.linear.weight`：`[9216, 3072]`
    - `x_embedders.{image,image_cond}.weight`：`[3072, 128]`
    - `context_embedder.weight`：`[3072, 20480]`
    - `txt_mode_blocks.{0..4}` 全部 6 个 Linear（原版已保留 BF16）
    - `norm_out.linear.weight`：`[6144, 3072]`
    - `proj_out.weight`：`[128, 3072]`
  - **Rowwise FP8 主干（228 个 `_weight_qdata` + 228 个 `_weight_scale`）**：
    - `mode_blocks.image.{0..4}`、`mode_blocks.image_cond.{0..4}`、`single_transformer_blocks.{0..27}` 共 38 个 Block × 6 个 Linear（`to_q`, `to_k`, `to_v`, `to_out.0`, `ff.linear_in [18432,3072]`, `ff.linear_out [3072,9216]`）
    - 反量化公式：`w_f32[r, c] = fp8_e4m3_to_f32(_weight_qdata[r, c]) * _weight_scale[r, 0]`
  - **F32 Norm（86 个张量）**：所有 Block 的 `attn.norm_q.weight` / `attn.norm_k.weight`（`F32 [128]`，RMSNorm `eps=1e-6`）

- **时间步嵌入与调制（CPU 侧或轻量小图预计算，每步开销 < 0.1 ms）**：
  1. `time_proj(t_scaled)`：`Timesteps(num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=0)`
  2. `TimestepEmbedding(x)`：`linear_2(silu(linear_1(x)))`（无 bias）
  3. 令 `image_temb = timestep_embedder(time_proj(t * 1000))`、`zero_temb = timestep_embedder(time_proj(0))`
  4. 当 `flow_map = true`：`target_temb = target_timestep_embedder(time_proj(next_t * 1000))`；
     `image_temb += target_temb`，`zero_temb += target_temb`
  5. 调制向量（均为 `[9216]`，按 3 等分拆为 `(shift, scale, gate)` 各 `3072`）：
     - `txt_early_mod = early_mod["txt"](silu(zero_temb))`
     - `txt_single_mod = single_mod["txt"](silu(zero_temb))`
     - `image_early_mod = early_mod["image"](silu(image_temb))`
     - `image_single_mod = single_mod["image"](silu(image_temb))`
     - `cond_early_mod = early_mod["image_cond"](silu(zero_temb))`（Edit 模式）
     - `cond_single_mod = single_mod["image_cond"](silu(zero_temb))`（Edit 模式）
  6. 输出调制（`norm_out`）：`(scale, shift) = chunk(norm_out.linear(silu(image_temb)), 2)` → `LayerNorm(x) * (1 + scale) + shift` → `proj_out`（注意 `norm_out` 顺序是 `(scale, shift)`，而 Block 内 `Flux3Modulation` 顺序是 `(shift, scale, gate)`！）。

- **Block 内部计算（Parallel Attention + SwiGLU FFN）**：
  - `norm_x = (1 + mod_scale) * LayerNorm_no_affine(x, eps=1e-6) + mod_shift`
  - `attn_out = Flux3Attention(norm_x, rope)`（Q/K 在 FP32 下做 head RMSNorm 后施加 4-axis RoPE）
  - `ff_out = linear_out(silu(in_a) * in_b)`，其中 `(in_a, in_b) = split(linear_in(norm_x), 2)`（前一半过 SiLU，乘后一半）
  - `x = x + mod_gate * (attn_out + ff_out)`

- **ncnn 静态子图拆分（4 个子图，零动态分支）**：
  1. `early_txt.ncnn.{param,bin}`：`context_embedder` + 5 层 `txt_mode_blocks`
  2. `early_cond.ncnn.{param,bin}`：`x_embedders.image_cond` + 5 层 `mode_blocks.image_cond`（仅 Edit 运行）
  3. `early_img.ncnn.{param,bin}`：`x_embedders.image` + 5 层 `mode_blocks.image`
  4. `single_blocks.ncnn.{param,bin}`：28 层 `single_transformer_blocks`（拼接序列 `[txt | image | (可选) cond]`，输入 per-mode 调制向量与 4-axis RoPE）+ `norm_out` + `proj_out`（仅切片输出 `image` token 段）
  - *额外轻量权重文件*：`time_mod.bin`（存储 `timestep_embedder`、`target_timestep_embedder`、6 个 `modulation` 及 `norm_out.linear` 权重，C++ 侧每步直接做向量矩阵乘生成各路 3072/9216 调制向量，极快且零图调度开销）。

---

### 2.3 4-Axis RoPE `(t, h, w, l)` 精确坐标

- `axes_dims_rope = [32, 32, 32, 32]`，`rope_theta = 10000`，`image_rope_scale = 0.5`，`repeat_interleave_real = true`（即偶数/奇数交错旋转，对应 ncnn `RotaryEmbed` `interleaved=1`）。
- 各模态位置 ID `[S, 4]`：
  - **Text (`txt_ids`)**：`(0, 0, 0, i)`，`i = 0 .. seq_txt - 1`
  - **Target Image (`img_ids`)**：`(0, y * 0.5, x * 0.5, 0)`，`y = 0 .. H/16 - 1`，`x = 0 .. W/16 - 1`（行主序 `y * (W/16) + x`）
  - **Reference Image `k` (`k = 0 .. N_ref - 1`)**：`(0, y * 0.5, x * 0.5, -(1 + k))`（`l` 轴依次为 `-1, -2, ..., -10`），多张参考图直接沿序列维拼接。

---

### 2.4 FLUX.2 32-Channel VAE（`AutoencoderKLFlux2`）与多图预处理

- **源权重**：`vae/diffusion_pytorch_model.safetensors`（251 tensors，纯 F32，320.6 MB）
- **配置**：`latent_channels = 32`，`patch_size = [2, 2]`，`block_out_channels = [128, 256, 512, 512]`，`layers_per_block = 2`，`norm_num_groups = 32`，`mid_block_add_attention = true`，`use_quant_conv = true`，`use_post_quant_conv = true`，`batch_norm_eps = 1e-4`。
- **Patchify / Unpatchify 精确轴序**：
  - **Encode 后**：`z = vae.encode(img).mode()`（`[32, H/8, W/8]`，取 `quant_conv` 输出的前 32 通道 `mean`）
    → `patchify`：`[32, H/16, 2, W/16, 2] → permute(0, 2, 4, 1, 3) → [128, H/16, W/16]`
    → `z_norm = (z - bn.running_mean) / sqrt(bn.running_var + 1e-4)`
    → 展平为 token `[128, (H/16)*(W/16)]`
  - **Decode 前**：`z_raw = z_norm * sqrt(bn.running_var + 1e-4) + bn.running_mean`
    → `unpatchify`：`[32, 2, 2, H/16, W/16] → permute(0, 3, 1, 4, 2) → [32, H/8, W/8]`
    → `post_quant_conv` → `decoder` → `[-1, 1]` 映射回 `[0, 255]` RGB。
- **参考图预处理规则（对齐 `Flux3ImageProcessor`）**：
  - **单参考图（`len == 1`，`resize_mode="fill"`）**：等比缩小至画布（向上取整到 16 倍数，范围 `[64, 4096]`）面积 ≤ 4 MP，居中 reflect-pad 到画布尺寸；若用户未显式指定输出宽高，默认沿用该画布并在解码后按 `reference_crop` 裁回原比例。
  - **多参考图（`len >= 2`，`resize_mode="crop"`）**：每张图等比缩小至面积 ≤ 1 MP，中心裁剪至 16 倍数尺寸。

---

### 2.5 采样器（`FlowMatchEulerDiscreteScheduler`）

- 固定 `shift = 6.93`，蒸馏版默认 `num_inference_steps = 16`，`cfg = 1.0`。
- 初始线性序列：`raw_sigmas = linspace(1.0, 1.0 / steps, steps)`
- Shift 变换：`sigma[i] = shift * raw_sigmas[i] / (1.0 + (shift - 1.0) * raw_sigmas[i])`，末尾补 `sigma[steps] = 0.0`。
- 第 `i` 步（`0 .. steps - 1`）：
  - `timestep = sigma[i]`，`target_timestep = sigma[i + 1]`
  - `v = transformer(latents, prompt_embeds, timestep, target_timestep, ...)`
  - `latents = latents + (sigma[i + 1] - sigma[i]) * v`（FP32 累加防精度漂移）。

---

## 3. 量化方案与显存预算

| 档位 | DiT 主干（38 Block × 6 Linear） | DiT 敏感层（embedder / mod / `txt_mode_blocks` / `proj_out`） | Text Encoder（0..=31 层） | VAE | 预计总盘/显存 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`dynamic-q4`（默认）** | `Q4_1` (group=32) | `Q8_0` / `BF16` | `Q4_1` (group=32) | `FP32` | **~5.9 GB** |
| **`q8-hq`（16 GB 高画质）** | `Q8_0` (group=32) | `Q8_0` / `BF16` | `Q4_1` (group=32) | `FP32` | **~8.3 GB** |

> 相比此前估算再省 ~0.4 GB，因为已实测确认可完整裁掉 Qwen3-VL Vision Tower + `layers.32..35` + `lm_head`。
