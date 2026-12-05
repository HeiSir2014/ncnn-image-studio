# Z-Image-Turbo & FLUX.2-klein 4B — Pure-Rust ncnn Conversion & Studio Integration Roadmap

> Strict Zero-Python Stack (`C++17 ncnn-vulkan + Rust + Bun/TypeScript`): direct conversion from local ComfyUI `.safetensors` weights without Python, PyTorch, or pnnx.

---

## 1. Z-Image-Turbo (Active — Phase 1 Complete, Phase 2 In Progress)

### Verified Local Inputs (ComfyUI)
- **DiT**: `diffusion_models/z_image_turbo_int8_convrot.safetensors` (5.78 GB)
  - Format: `int8_tensorwise` + `convrot` (`group_size=256`, symmetric orthogonal Radix-4 `H4` Hadamard rotation)
- **Text Encoder**: `text_encoders/qwen_3_4b_fp8_mixed.safetensors` (5.25 GB)
  - Format: mixed `BF16` + `float8_e4m3fn` + `nvfp4` (cuBLAS blocked FP8 E4M3 block scales + per-tensor `weight_scale_2`, `hi_first=true`, E2M1 LUT)
  - Uses `layers.0..=34` (`hidden_states[-2]`, no final RMSNorm)
- **VAE Decoder**: `vae/ae.safetensors` (0.31 GB, pure `F32`, FLUX.1 16-channel VAE)
- **Tokenizer**: Qwen BPE (`vocab.txt` + `merges.txt`, 151,643 entries)

### Pure-Rust Converter
- Location: `tools/zimage-convert/`
- Converts all 9 subgraphs + copies tokenizer in ~103s (zero Python).
- Verified end-to-end 1024×1024 generation on RTX 4070 Ti SUPER (`zimage-ncnn-vulkan`).

### Phase 2 Goals (In Progress)
1. **Speed & Size Optimization**:
   - Resolve Vulkan Cooperative Matrix (`bf16-cm` vs `fp16-cm`) Tensor Core acceleration.
   - Add Q4 / INT8 quantized `Gemm` export (`QuantGemm` / ncnn INT8) to shrink model footprint from ~19.4 GB FP16 down to ~5–6 GB (faster cold load + fits in 16 GB VRAM alongside Text Encoder).
2. **Fork & Studio Integration**:
   - Fork `nihui/zimage-ncnn-vulkan` to `HeiSir2014/zimage-ncnn-vulkan` and add as git submodule.
   - Expose C ABI (`zimage_c.dll`) with resident model handles, progress callbacks, and VRAM-aware offloading.
   - Wire into `server/native/` (Rust napi-rs) + `server/src/` (Bun API & model registry) + `server/ui/`.

---

## 2. FLUX.2-klein 4B (Queued — Next Model)

### Verified Local Inputs (ComfyUI)
- **DiT**: `diffusion_models/flux-2-klein-4b.safetensors` (7.22 GB)
- **Text Encoder**: `text_encoders/qwen_3_4b_fp8_mixed.safetensors` (5.25 GB)
  - **Shared with Z-Image-Turbo!** Reuse the exact same pure-Rust `safetensors.rs` dequantizer (`BF16 + FP8 + NVFP4`) and Qwen3-4B graph builder (verify which hidden layer(s) FLUX.2-klein extracts, e.g. multi-layer concat `[9, 18, 27]` vs `[-2]`).
- **VAE**: `vae/flux2-vae.safetensors` (0.31 GB)
  - FLUX.2 32-channel (or 16-channel) VAE — inspect `decoder.conv_in.weight` shape and scaling/shift constants in ComfyUI's `latent_formats.py` before writing the ncnn graph.

### Planned Implementation Steps (When Resumed)
1. Inspect `flux-2-klein-4b.safetensors` tensor keys, dtypes, and shapes (double-stream blocks + single-stream blocks + guidance/timestep embedders + RoPE axes).
2. Inspect `flux2-vae.safetensors` keys and scaling factors.
3. Inspect ComfyUI's FLUX.2-klein text encoder layer extraction & conditioning projection.
4. Extend `tools/zimage-convert/` (or add `tools/flux2-convert/` sharing `safetensors.rs` + `ncnn_writer.rs`) to emit `.ncnn.{param,bin}` (with Q4/INT8 support from day 1).
5. Build C++17 ncnn-vulkan inference pipeline (`flux2_c.dll` or unified multi-arch `ncnn-vulkan` backend) with Euler / FlowMatch scheduler and verify 1024×1024 end-to-end generation.
6. Register `flux-2-klein-4b` as a selectable model family in `ncnn-image-studio`.
