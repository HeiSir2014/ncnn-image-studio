---
license: apache-2.0
tags:
  - ncnn
  - vulkan
  - qwen-image
  - qwen-image-2.1
  - quantized
  - q4
  - controlnet
  - text-to-image
  - image-to-image
base_model:
  - Qwen/Qwen-Image-2.1
---

# Qwen-Image-2.1 ncnn Vulkan — Dynamic-Q4 Quantized Pack

Pre-quantized **Dynamic-Q4 (`Q4_1` / `BF16` hybrid)** ncnn-vulkan weights for **Qwen-Image-2.1**, designed for fast local inference on **NVIDIA / AMD / Intel / Apple Silicon (MoltenVK)** GPUs with **16 GB VRAM / 24 GB Unified Memory** — keeping Text Encoder, Transformer, ControlNet, and VAE resident simultaneously with zero Python/PyTorch/CUDA runtime dependencies.

## Included Components (~19.1 GB Total)

| Path | Precision | Size | Notes |
| :--- | :---: | ---: | :--- |
| `qwenimage21/processor/` | — | 3 MB | BPE tokenizer (`vocab.txt`, `merges.txt`) |
| `qwenimage21/vae/` | BF16 | 0.62 GB | Native 4-channel RGBA VAE (supports transparent PNG/WebP) |
| `qwenimage21/vision/` | BF16 | 1.08 GB | Multi-reference vision encoder (up to 10 reference images) |
| `qwenimage21/text_encoder/` | Dynamic-Q4 | 5.20 GB | Quantized Qwen text encoder |
| `qwenimage21/controlnet/` | Dynamic-Q4 | 2.56 GB | Unified ControlNet (Clay/Grayscale, Depth, Canny, Lineart, HED, MLSD, Pose, Scribble), `2.74x` smaller than 7.03 GB BF16, `min_cosine = 0.9978` (SQNR `23.55 dB`) |
| `qwenimage21-q4-base-4step/transformer/` | Dynamic-Q4 | 4.67 GB | Base Transformer for 4-step fast generation (pair with `Qwen-Image-2.1-Fun-Acc-4Step.safetensors`) |
| `qwenimage21-q4-turbo/transformer/` | Dynamic-Q4 | 4.67 GB | 8-step Turbo Transformer (recommended for crisp native RGBA transparent background generation) |
| `loras/Qwen-Image-2.1-Fun-Acc-4Step.safetensors` | BF16 | 0.32 GB | Official 4-step acceleration LoRA |

> **Why Dynamic-Q4?**  
> Outlier-sensitive layers automatically stay in higher precision while bulk `Gemm` blocks use `Q4_1` (`min_cosine >= 0.996`). Compared with BF16, total resident footprint drops by **~2.8x**, enabling full-pipeline VRAM residency (including ControlNet) without unloading the text encoder between requests.

## Quick Download & Setup

### 1. Download via Hugging Face CLI

```bash
pip install -U huggingface_hub
hf download heisir/qwen-image-2.1-ncnn-q4 --local-dir ./models
```

*(If you only need 4-step generation + ControlNet and want a smaller ~14.4 GB footprint, add `--exclude "qwenimage21-q4-turbo/*"`.)*

### 2. Link Shared Components (Zero-Copy)

All model presets share `processor`, `vae`, `vision`, `text_encoder`, and `controlnet` from `models/qwenimage21/`:

#### macOS / Linux
```bash
cd models
for preset in qwenimage21-q4-base-4step qwenimage21-q4-turbo; do
  if [ -d "$preset" ]; then
    for sub in processor vae vision text_encoder controlnet; do
      ln -sfn "../qwenimage21/$sub" "$preset/$sub"
    done
  fi
done
```

#### Windows (PowerShell)
```powershell
$base = (Resolve-Path .\models\qwenimage21).Path
foreach ($preset in @("qwenimage21-q4-base-4step", "qwenimage21-q4-turbo")) {
  $dir = ".\models\$preset"
  if (Test-Path $dir) {
    foreach ($sub in @("processor", "vae", "vision", "text_encoder", "controlnet")) {
      $link = Join-Path $dir $sub
      if (-not (Test-Path $link)) {
        New-Item -ItemType Junction -Path $link -Target (Join-Path $base $sub) | Out-Null
      }
    }
  }
}
```

## Recommended Inference Settings

- **4-Step Fast T2I / Multi-Ref Edit / ControlNet**: `qwenimage21-q4-base-4step` + `Qwen-Image-2.1-Fun-Acc-4Step.safetensors`, `steps=4`, `guidance_scale=1.0`.
- **Transparent RGBA PNG/WebP**: `qwenimage21-q4-turbo`, `steps=8`, `guidance_scale=1.0`, `size=1024x1024`, include `"on a transparent background"` in the prompt.
- **3D Clay / White-Model ControlNet**: `control_scale=0.65 ~ 0.85` (preserves architectural/product geometry while allowing rich materials and lighting).

## Credits & License

- Base model: [Qwen/Qwen-Image-2.1](https://github.com/QwenLM/Qwen-Image-2.1) (Apache-2.0)
- Inference engine: [nihui/qwenimage-ncnn-vulkan](https://github.com/nihui/qwenimage-ncnn-vulkan) & [Tencent/ncnn](https://github.com/Tencent/ncnn)
- 4-Step LoRA: [alibaba-pai/Qwen-Image-2.1-Fun-Acc-LoRAs](https://huggingface.co/alibaba-pai/Qwen-Image-2.1-Fun-Acc-LoRAs)
