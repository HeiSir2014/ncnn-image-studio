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
          summary: "Generate synchronized audio-video (MiniMax H3-Video T2VA / FL2VA / Ref2VA + 48kHz stereo audio)",
          requestBody: {
            required: true,
            content: {
              "application/json": {
                schema: {
                  type: "object",
                  required: ["prompt"],
                  properties: {
                    mode: { type: "string", enum: ["t2va", "fl2va", "ref2va"], default: "t2va" },
                    prompt: { type: "string", description: "Single-shot motion, camera & synchronized audio/dialogue prompt (use <Picture 1>, <Picture 2> for Ref2VA)" },
                    width: { type: "integer", default: 832, description: "Multiple of 32 (e.g. 384 or 832)" },
                    height: { type: "integer", default: 480, description: "Multiple of 32 (e.g. 256 or 480)" },
                    frames: { type: "integer", default: 56, minimum: 24, maximum: 362, description: "Frames at 24fps (56=2.3s, 88=3.7s, 124=5.2s, 158=6.6s, 243=10.1s, up to 362=15.1s; chain with /v1/videos/last-frame + /v1/videos/concat for 30s+)" },
                    steps: { type: "integer", default: 8, minimum: 4, maximum: 40 },
                    seed: { type: "integer" },
                    rough_mode: { type: "integer", enum: [0, 1, 2, 3], default: 0 },
                    first_frame_url: { type: "string", description: "Static /files/<name> image URL for FL2VA first frame" },
                    last_frame_url: { type: "string", description: "Optional static /files/<name> image URL for FL2VA last frame" },
                    ref_image_urls: { type: "array", items: { type: "string" }, description: "1-5 static /files/<name> image URLs for Ref2VA" },
                    stream: { type: "boolean", default: false, description: "Enable SSE progress events (progress / done / error)" },
                  },
                },
              },
              "multipart/form-data": {
                schema: {
                  type: "object",
                  required: ["prompt"],
                  properties: {
                    mode: { type: "string", enum: ["t2va", "fl2va", "ref2va"], default: "t2va" },
                    prompt: { type: "string" },
                    size: { type: "string", example: "832x480" },
                    frames: { type: "integer", default: 56 },
                    steps: { type: "integer", default: 8 },
                    seed: { type: "integer" },
                    first_frame: { type: "string", format: "binary" },
                    last_frame: { type: "string", format: "binary" },
                    ref_images: { type: "string", format: "binary" },
                    stream: { type: "boolean", default: false },
                  },
                },
              },
            },
          },
          responses: {
            "200": { description: "JSON video metadata with /files/*.webm URL, or text/event-stream when stream=true" },
            "400": { description: "Invalid request parameters" },
            "503": { description: "No online GPU worker available for MiniMax H3-Video" },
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
