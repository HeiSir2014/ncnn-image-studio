import type { EngineDescriptor } from "./engines/driver";

export function buildOpenApiSpec(baseUrl: string, presets: EngineDescriptor[]) {
  const modelIds = presets.map((p) => p.id);
  const defaultModel = modelIds[0] ?? "qwen-image-2.1-4step";

  return {
    openapi: "3.1.0",
    info: {
      title: "Yt.AGI Studio API",
      version: "3.0.0",
      description:
        "Multi-Model AI Image Generation (Qwen-Image-2.1 / Z-Image-Turbo / MiniMax H3-Image), Synchronized Audio-Video Generation (MiniMax H3-Video T2VA/FL2VA/Ref2VA), BiRefNet Cutout & DeepSeek Prompt Optimization API powered by ncnn-vulkan GPU Worker Cluster.",
    },
    servers: [{ url: baseUrl.replace(/\/+$/, "") }],
    components: {
      securitySchemes: {
        BearerAuth: {
          type: "http",
          scheme: "bearer",
          bearerFormat: "sk-...",
        },
        ApiKeyHeader: {
          type: "apiKey",
          in: "header",
          name: "X-API-Key",
        },
      },
    },
    security: [{ BearerAuth: [] }, { ApiKeyHeader: [] }],
    paths: {
      "/v1/models": {
        get: {
          tags: ["Models"],
          summary: "List available image generation models",
          responses: {
            "200": { description: "OpenAI-compatible model list" },
            "401": { description: "Unauthorized" },
          },
        },
      },
      "/v1/images/generations": {
        post: {
          tags: ["Images"],
          summary: "Generate images from text (supports stream: true SSE & optional reference images)",
          requestBody: {
            required: true,
            content: {
              "application/json": {
                schema: {
                  type: "object",
                  required: ["prompt"],
                  properties: {
                    model: { type: "string", enum: modelIds, default: defaultModel },
                    prompt: { type: "string", description: "Positive prompt (Chinese or English)" },
                    negative_prompt: { type: "string", description: "Optional negative prompt (requires guidance_scale > 1.0)" },
                    size: { type: "string", default: "1024x1024", description: "WxH, aligned to multiples of 16/32" },
                    n: { type: "integer", minimum: 1, maximum: 8, default: 1 },
                    steps: { type: "integer", description: "Sampling steps (4 for 4-step, 8 for turbo)" },
                    guidance_scale: { type: "number", default: 1.0, description: "Recommended 1.0 for distilled 4-step/turbo models" },
                    seed: { type: "integer", description: "Random seed (omit for random)" },
                    control_image: { type: "string", description: "Optional ControlNet condition image (clay render / depth / canny / pose) as data URL or base64" },
                    control_scale: { type: "number", default: 1.0, minimum: 0, maximum: 2, description: "ControlNet strength (0.7~1.0 recommended for clay/white-model renders)" },
                    lora_path: { type: "string", description: "Optional .safetensors LoRA filename in models/loras" },
                    lora_scale: { type: "number", default: 1.0 },
                    background: { type: "string", enum: ["auto", "opaque", "transparent"], default: "auto", description: "Set 'transparent' for native 32-bit RGBA PNG/WebP output" },
                    stream: { type: "boolean", default: false, description: "Enable SSE incremental image streaming" },
                    response_format: { type: "string", enum: ["url", "b64_json"], default: "b64_json" },
                    output_format: { type: "string", enum: ["png", "jpeg", "webp"], default: "png" },
                  },
                },
              },
            },
          },
          responses: {
            "200": { description: "JSON image list or text/event-stream when stream=true" },
            "401": { description: "Unauthorized" },
          },
        },
      },
      "/v1/images/edits": {
        post: {
          tags: ["Images"],
          summary: "Edit images with 1-10 reference images (multipart/form-data)",
          requestBody: {
            required: true,
            content: {
              "multipart/form-data": {
                schema: {
                  type: "object",
                  required: ["prompt", "image"],
                  properties: {
                    model: { type: "string", default: defaultModel },
                    prompt: { type: "string", description: "Reference uploaded images with <image1>, <image2>, ..." },
                    image: { type: "string", format: "binary", description: "One or more reference image files (up to 10; optional when control_image is provided)" },
                    control_image: { type: "string", format: "binary", description: "Optional ControlNet clay-render / depth / canny / pose condition image" },
                    control_scale: { type: "number", default: 1.0, minimum: 0, maximum: 2 },
                    lora_path: { type: "string", description: "Optional .safetensors LoRA filename" },
                    lora_scale: { type: "number", default: 1.0 },
                    background: { type: "string", enum: ["auto", "opaque", "transparent"], default: "auto" },
                    size: { type: "string", default: "1024x1024" },
                    n: { type: "integer", minimum: 1, maximum: 8, default: 1 },
                    steps: { type: "integer" },
                    guidance_scale: { type: "number", default: 1.0 },
                    stream: { type: "boolean", default: false },
                    response_format: { type: "string", enum: ["url", "b64_json"], default: "b64_json" },
                    output_format: { type: "string", enum: ["png", "jpeg", "webp"], default: "png" },
                  },
                },
              },
            },
          },
          responses: {
            "200": { description: "Edited image JSON or SSE stream" },
            "401": { description: "Unauthorized" },
          },
        },
      },
      "/api/optimize-prompt": {
        post: {
          tags: ["Prompt"],
          summary: "Optimize prompt with DeepSeek LLM (standalone endpoint)",
          requestBody: {
            required: true,
            content: {
              "application/json": {
                schema: {
                  type: "object",
                  required: ["prompt"],
                  properties: {
                    prompt: { type: "string" },
                    negative_prompt: { type: "string" },
                    aspect: { type: "string", example: "16:9" },
                    language: { type: "string", enum: ["zh", "en"], default: "zh" },
                    transparent: { type: "boolean", description: "True when generating native RGBA transparent background output" },
                    has_control_image: { type: "boolean", description: "True when a ControlNet guidance image is attached" },
                    images: { type: "array", items: { type: "string" }, description: "Optional base64 data URLs of reference images" },
                  },
                },
              },
            },
          },
          responses: {
            "200": { description: "Optimized prompt & notes" },
          },
        },
      },
      "/api/optimize-video-prompt": {
        post: {
          tags: ["Prompt", "Videos"],
          summary: "Optimize video shot prompt with DeepSeek (temporal motion, camera choreography & 48kHz stereo audio design)",
          requestBody: {
            required: true,
            content: {
              "application/json": {
                schema: {
                  type: "object",
                  required: ["prompt"],
                  properties: {
                    prompt: { type: "string", description: "User's raw shot idea, motion or dialogue" },
                    mode: { type: "string", enum: ["t2va", "fl2va", "ref2va"], default: "t2va" },
                    frames: { type: "integer", default: 56, description: "Target frame count @ 24fps (56 / 88 / 124) for motion & dialogue pacing" },
                    resolution: { type: "string", default: "832x480" },
                    language: { type: "string", enum: ["zh", "en"], default: "zh" },
                    first_frame_url: { type: "string", description: "Optional /files/<name> or data:image/... URL for FL2VA first frame" },
                    last_frame_url: { type: "string", description: "Optional /files/<name> or data:image/... URL for FL2VA last frame" },
                    ref_image_urls: { type: "array", items: { type: "string" }, description: "Optional 1-5 /files/<name> or data:image/... URLs for Ref2VA" },
                  },
                },
              },
            },
          },
          responses: {
            "200": {
              description: "Optimized single-shot video prompt with camera_move, audio_summary, notes, and token usage",
            },
          },
        },
      },
      "/v1/videos/generations": {
        post: {
          tags: ["Videos"],
          summary: "Generate 1080P synchronized audio-video (MiniMax H3-Video Pika 6-Step / Native 8-Step Q4_SQ + RelayVSR 2x + 48kHz stereo audio)",
          description: [
            "Generates synchronized video + 48kHz stereo audio on 16GB Vulkan GPUs with zero Python, zero CUDA, and zero PCIe weight swap.",
            "",
            "### Recommended Model & Resolution Presets (RTX 4070 Ti SUPER 16GB measured ETAs)",
            "1. **1080P Fast Short-Drama (`minimax-h3-video-pika6`, Ref2VA)** — Recommended for multi-shot anchored storytelling:",
            "   - `model: \"minimax-h3-video-pika6\"`, `mode: \"ref2va\"`, `width: 896`, `height: 512`, `vsr_2x: true` (outputs **1792×1024** 1080P), `steps: 6` (auto `lcm` + Pika ManualSigmas), `vsr_detail: 1.0`.",
            "   - `frames: 73` (3.0s @ 24fps): **~81s warm / ~88s cold** (`11.0 GiB` DiT VRAM, 0 PCIe swap).",
            "   - `frames: 124` (5.2s @ 24fps): **~124s/shot in batch** (`11.5–12.0 GiB` DiT VRAM, 0 PCIe swap).",
            "2. **1080P Full-Mode (`minimax-h3-video`, T2VA / FL2VA / Ref2VA)** — Native 8-Step Q4_SQ:",
            "   - `model: \"minimax-h3-video\"`, `mode: \"t2va\" | \"fl2va\" | \"ref2va\"`, `width: 896`, `height: 512` (or `960×544` -> `1920×1088`, `512×896` -> `1024×1792`), `vsr_2x: true`, `steps: 8` (auto `res_multistep`).",
            "   - `frames: 73`: **~105s**; `frames: 124`: **~155s**.",
            "",
            "### Agent Best Practices — Keyframe Generation Paradigm (Anti-Drift & Spatial Lock)",
            "- Generate keyframes first at **1080P (`1920x1088`)** using `POST /v1/images/generations` with `model: \"qwen-image-2.1-turbo\"`, `steps: 8`.",
            "- Use **3-layer multi-reference consistency** (`images: [cam3d_whitebox, master_style_anchor, character_anchor]`): Image 1 locks camera perspective, furniture & board text coordinates; Image 2 locks room materials, lighting & 35mm film color palette; Image 3 locks character identity & outfit.",
            "- For **same-camera continuity** (e.g. seated -> standing, calm -> smiling), edit the previous shot's keyframe directly as Image 1 so background & text stay pixel-locked.",
            "- Any prop used in motion (chalk, pen, bell, teacup, book) MUST already be in the character's hand on frame 1.",
            "- Reference images are automatically capped via `--reference-short-edge 512` on the worker to prevent Vulkan buffer overflow.",
            "",
            "### Agent Best Practices — H3 Ref2VA 6-Section Prompt Paradigm",
            "- Write prompts in **structured 6-section English** with Chinese dialogue wrapped in `<d>[Chinese] ...</d>`:",
            "  `Camera:` (35mm lens, framing, steady active motion) | `Scene & Lighting:` (materials, sun direction, dust/depth) | `Action:` (start active motion from frame 0, reference `<Picture 1>` / `<Picture 2>`) | `Dialogue:` (speaker tag + `<Audio 1>` voice binding + `<d>[Chinese] ...</d>`, OR explicit closed-lips silent cue) | `Soundscape:` (diegetic foley & room acoustics) | `Music: None. Pure natural room acoustics and realistic diegetic foley only.`",
            "- **Hard Rules**: Zero clothing re-descriptions in video prompts (100% locked to `<Picture 1>`); zero slow adverbs (`slowly/gently/softly/smoothly` cause frozen slideshows); zero negative sentences (`no/without/do not`); always use `stream: true` for long jobs and trim the first `0.25s` when stitching clips.",
          ].join("\n"),
          "x-recommended-presets": [
            {
              name: "pika6_1080p_3s_ref2va",
              model: "minimax-h3-video-pika6",
              mode: "ref2va",
              width: 896,
              height: 512,
              output_resolution: "1792x1024",
              frames: 73,
              duration_sec: 3.04,
              steps: 6,
              sampler: "lcm",
              vsr_2x: true,
              vsr_detail: 1.0,
              estimated_seconds_rtx4070tis: 81,
              dit_vram_gib: 11.0,
            },
            {
              name: "pika6_1080p_5s_ref2va",
              model: "minimax-h3-video-pika6",
              mode: "ref2va",
              width: 896,
              height: 512,
              output_resolution: "1792x1024",
              frames: 124,
              duration_sec: 5.17,
              steps: 6,
              sampler: "lcm",
              vsr_2x: true,
              vsr_detail: 1.0,
              estimated_seconds_rtx4070tis: 124,
              dit_vram_gib: 11.5,
            },
            {
              name: "native8_1080p_3s_allmodes",
              model: "minimax-h3-video",
              mode: "t2va",
              width: 896,
              height: 512,
              output_resolution: "1792x1024",
              frames: 73,
              duration_sec: 3.04,
              steps: 8,
              sampler: "res_multistep",
              vsr_2x: true,
              vsr_detail: 1.0,
              estimated_seconds_rtx4070tis: 105,
              dit_vram_gib: 11.2,
            },
            {
              name: "native8_1080p_5s_allmodes",
              model: "minimax-h3-video",
              mode: "fl2va",
              width: 960,
              height: 544,
              output_resolution: "1920x1088",
              frames: 124,
              duration_sec: 5.17,
              steps: 8,
              sampler: "res_multistep",
              vsr_2x: true,
              vsr_detail: 1.0,
              estimated_seconds_rtx4070tis: 165,
              dit_vram_gib: 12.1,
            },
          ],
          requestBody: {
            required: true,
            content: {
              "application/json": {
                schema: {
                  type: "object",
                  required: ["prompt"],
                  properties: {
                    model: {
                      type: "string",
                      enum: ["minimax-h3-video", "minimax-h3-video-pika6"],
                      default: "minimax-h3-video",
                      description:
                        "minimax-h3-video = Native 8-Step Q4_SQ (T2VA/FL2VA/Ref2VA, res_multistep); minimax-h3-video-pika6 = Pika 6-Step Q4_SQ (Ref2VA fast cinematic, auto lcm + ManualSigmas).",
                    },
                    mode: {
                      type: "string",
                      enum: ["t2va", "fl2va", "ref2va"],
                      default: "t2va",
                      description: "t2va = text-to-audio-video; fl2va = first/last keyframe; ref2va = 1-5 reference images + optional reference voice audio (required for Pika 6-Step).",
                    },
                    prompt: {
                      type: "string",
                      description:
                        "Recommended 6-section English prompt (Camera / Scene & Lighting / Action / Dialogue / Soundscape / Music: None). Reference images as <Picture 1>, <Picture 2>; voice as <Audio 1>; wrap spoken Chinese in <d>[Chinese] ...</d>.",
                    },
                    width: {
                      type: "integer",
                      default: 896,
                      description: "Base DiT width (multiple of 32). With vsr_2x=true, output width is 2x (e.g. 896->1792, 960->1920, 512->1024).",
                    },
                    height: {
                      type: "integer",
                      default: 512,
                      description: "Base DiT height (multiple of 32). With vsr_2x=true, output height is 2x (e.g. 512->1024, 544->1088, 896->1792).",
                    },
                    frames: {
                      type: "integer",
                      default: 73,
                      minimum: 24,
                      maximum: 362,
                      description: "Frames at 24fps (56=2.3s, 73=3.0s, 88=3.7s, 124=5.2s, 158=6.6s, 243=10.1s). Recommended: 73 or 124 per shot; chain via /v1/videos/last-frame + /v1/videos/concat for 60s+ short dramas.",
                    },
                    steps: {
                      type: "integer",
                      default: 8,
                      minimum: 4,
                      maximum: 40,
                      description: "Denoising steps (auto-defaults to 6 for minimax-h3-video-pika6, 8 for minimax-h3-video).",
                    },
                    sampler: {
                      type: "string",
                      enum: ["res_multistep", "euler", "lcm"],
                      description: "Optional override. Defaults to lcm for minimax-h3-video-pika6 and res_multistep for minimax-h3-video.",
                    },
                    sigmas: {
                      type: "string",
                      description: "Optional comma-separated manual sigma schedule (auto-filled with Pika 6-step schedule when model=minimax-h3-video-pika6).",
                    },
                    vsr_2x: {
                      type: "boolean",
                      default: true,
                      description: "Enable native Vulkan RelayVSR 2x super-resolution (Wan 1-step + Flash VAE 2x) for direct 1080P output (e.g. 896x512 -> 1792x1024, +~20-23s).",
                    },
                    vsr_detail: {
                      type: "number",
                      default: 1.0,
                      minimum: 0,
                      maximum: 1,
                      description: "RelayVSR 2x high-frequency detail strength in [0, 1] (recommended 1.0).",
                    },
                    seed: { type: "integer", description: "Deterministic RNG seed for reproducibility." },
                    rough_mode: { type: "integer", enum: [0, 1, 2, 3], default: 0 },
                    first_frame_url: { type: "string", description: "Static /files/<name> image URL, data URL, or http(s) URL for FL2VA first frame." },
                    last_frame_url: { type: "string", description: "Optional image URL for FL2VA last frame." },
                    ref_image_urls: {
                      type: "array",
                      items: { type: "string" },
                      description: "1-5 reference image URLs for Ref2VA (e.g. [<shot_firstframe_1080p>, <character_anchor>]). Referenced as <Picture 1>, <Picture 2> in prompt.",
                    },
                    ref_audio_url: {
                      type: "string",
                      description: "Optional WAV/WebM reference voice audio URL or data URL for zero-shot lip-synced voice cloning (<Audio 1>) in Ref2VA/FL2VA.",
                    },
                    stream: { type: "boolean", default: false, description: "Recommended true for Agents: emits SSE progress events (prepare/encode/denoise/vae/mux/done/error) to avoid HTTP proxy timeouts." },
                  },
                },
              },
              "multipart/form-data": {
                schema: {
                  type: "object",
                  required: ["prompt"],
                  properties: {
                    model: { type: "string", enum: ["minimax-h3-video", "minimax-h3-video-pika6"], default: "minimax-h3-video" },
                    mode: { type: "string", enum: ["t2va", "fl2va", "ref2va"], default: "t2va" },
                    prompt: { type: "string" },
                    size: { type: "string", example: "896x512" },
                    frames: { type: "integer", default: 73 },
                    steps: { type: "integer", default: 8 },
                    sampler: { type: "string", enum: ["res_multistep", "euler", "lcm"] },
                    sigmas: { type: "string" },
                    vsr_2x: { type: "boolean", default: true },
                    vsr_detail: { type: "number", default: 1.0 },
                    seed: { type: "integer" },
                    first_frame: { type: "string", format: "binary" },
                    last_frame: { type: "string", format: "binary" },
                    ref_images: { type: "string", format: "binary" },
                    ref_audio: { type: "string", format: "binary" },
                    stream: { type: "boolean", default: false },
                  },
                },
              },
            },
          },
          responses: {
            "200": { description: "JSON video metadata with /files/*.webm URL, actual upscaled width/height, frames, seed, duration_ms, or text/event-stream when stream=true" },
            "400": { description: "Invalid request parameters" },
            "503": { description: "No online GPU worker available for the requested video model" },
          },
        },
      },
      "/v1/videos/concat": {
        post: {
          tags: ["Videos"],
          summary: "Stitch multiple generated video clips (.webm / .mp4) into a single +faststart MP4 movie via FFmpeg",
          requestBody: {
            required: true,
            content: {
              "application/json": {
                schema: {
                  type: "object",
                  required: ["clips"],
                  properties: {
                    clips: {
                      type: "array",
                      items: { type: "string" },
                      description: "Ordered list of /files/<name>.webm or /files/<name>.mp4 URLs",
                    },
                  },
                },
              },
            },
          },
          responses: {
            "200": { description: "JSON with stitched MP4 url, filename, and clip_count" },
            "400": { description: "Invalid clip list" },
            "404": { description: "One or more clip files not found" },
          },
        },
      },
      "/v1/videos/last-frame": {
        post: {
          tags: ["Videos"],
          summary: "Extract the final frame of a generated video clip as PNG for seamless multi-shot chaining (30s+)",
          requestBody: {
            required: true,
            content: {
              "application/json": {
                schema: {
                  type: "object",
                  required: ["url"],
                  properties: {
                    url: { type: "string", description: "/files/<name>.webm or /files/<name>.mp4 URL" },
                  },
                },
              },
            },
          },
          responses: {
            "200": { description: "JSON with extracted PNG url and filename" },
            "404": { description: "Video clip not found" },
          },
        },
      },
      "/api/cluster/workers": {
        get: {
          tags: ["Cluster"],
          summary: "Get GPU cluster KPIs and connected worker telemetry",
          responses: { "200": { description: "Cluster status JSON" } },
        },
      },
      "/api/cluster/workers/{workerId}/drain": {
        post: {
          tags: ["Cluster"],
          summary: "Toggle drain (maintenance) mode on a GPU worker",
          parameters: [{ name: "workerId", in: "path", required: true, schema: { type: "string" } }],
          responses: { "200": { description: "Updated drain state" } },
        },
      },
      "/api/cluster/workers/{workerId}/unload": {
        post: {
          tags: ["Cluster"],
          summary: "Unload resident VRAM models on a specific GPU worker",
          parameters: [{ name: "workerId", in: "path", required: true, schema: { type: "string" } }],
          responses: { "200": { description: "Unload dispatched" } },
        },
      },
      "/v1/images/cutout": {
        post: {
          tags: ["Images"],
          summary: "Remove background with BiRefNet_dynamic ncnn Vulkan FP16 (supports binary & JSON via response_format / Accept)",
          requestBody: {
            required: true,
            content: {
              "multipart/form-data": {
                schema: {
                  type: "object",
                  required: ["image"],
                  properties: {
                    image: { type: "string", format: "binary", description: "Source JPEG/PNG/WebP image" },
                    bg: { type: "string", enum: ["white", "transparent"], default: "white" },
                    output_format: {
                      type: "string",
                      enum: ["jpeg", "png", "webp"],
                      description: "Defaults to jpeg for bg=white, png for bg=transparent",
                    },
                    response_format: {
                      type: "string",
                      enum: ["binary", "b64_json"],
                      description:
                        "Explicit response encoding (overrides HTTP Accept header). Defaults to binary unless Accept: application/json is sent.",
                    },
                    return_mask: {
                      type: "string",
                      enum: ["0", "1"],
                      default: "0",
                      description: "Include grayscale alpha mask in JSON response (requires response_format=b64_json or Accept: application/json)",
                    },
                  },
                },
              },
            },
          },
          responses: {
            "200": {
              description:
                "Cutout image binary (when response_format=binary or default Accept) or JSON envelope (when response_format=b64_json or Accept: application/json). Always includes Vary: Accept and X-Inference-Ms / X-Model / X-Foreground-Ratio / X-Cutout-Worker headers.",
              content: {
                "image/jpeg": { schema: { type: "string", format: "binary" } },
                "image/png": { schema: { type: "string", format: "binary" } },
                "image/webp": { schema: { type: "string", format: "binary" } },
                "application/json": {
                  schema: {
                    type: "object",
                    properties: {
                      model: { type: "string", example: "birefnet_dynamic_ncnn_fp16" },
                      width: { type: "integer" },
                      height: { type: "integer" },
                      content_type: { type: "string", example: "image/png" },
                      foreground_ratio: { type: "number" },
                      inference_ms: { type: "integer" },
                      timings_ms: { type: "object" },
                      b64_json: { type: "string", description: "Base64-encoded cutout image" },
                      mask_b64: { type: ["string", "null"], description: "Base64-encoded grayscale PNG mask when return_mask=1" },
                    },
                  },
                },
              },
            },
            "400": { description: "Invalid request parameters (e.g., return_mask=1 with binary response)" },
            "401": { description: "Unauthorized" },
            "503": { description: "No local BiRefNet model or online cutout-capable GPU worker" },
          },
        },
      },
    },
  };
}
