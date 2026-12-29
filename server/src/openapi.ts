import type { EngineDescriptor } from "./engines/driver";
import { buildLoraAgentGuide, type LoraCatalogItem } from "./lora_catalog";
import { H3_SIX_SECTION_PROMPT_GUIDE } from "./optimizer";

export interface OpenApiOptions {
  publicTrial?: boolean;
  trialPointsPerKey?: number;
  trialVideoCostPoints?: number;
  trialLlmQuotaPerKey?: number;
  trialTtlHours?: number;
  trialAgentPowBaseBits?: number;
}

export function buildOpenApiSpec(
  baseUrl: string,
  presets: EngineDescriptor[],
  loras: LoraCatalogItem[] = [],
  options: OpenApiOptions = {}
) {
  const modelIds = presets.map((p) => p.id);
  const defaultModel = modelIds[0] ?? "qwen-image-2.1-4step";
  const loraIds = loras.map((l) => l.id);
  const loraDescription = buildLoraAgentGuide(loras);
  const loraPathSchema: Record<string, unknown> = {
    type: "string",
    description: loraDescription,
    ...(loraIds.length > 0 ? { enum: loraIds } : {}),
  };
  const loraScaleSchema: Record<string, unknown> = {
    type: "number",
    minimum: 0.05,
    maximum: 2.0,
    description:
      "LoRA strength multiplier (0.05–2.0). Omit to automatically use the selected LoRA's recommended_scale from GET /v1/loras.",
  };

  const trialPaths: Record<string, unknown> = options.publicTrial
    ? {
        "/v1/trial/challenge": {
          post: {
            tags: ["Public Trial"],
            security: [],
            summary: "Request a stateless SHA-256 PoW challenge for Agent trial key registration (no API key required)",
            description:
              "Step 1 of self-service Agent onboarding. Returns `{ challenge_token, salt, difficulty_bits, expires_at }`. Find a string `nonce` such that `SHA-256(salt + ':' + nonce)` has at least `difficulty_bits` leading zero bits, then submit it to `POST /v1/trial/register`.",
            responses: {
              "200": { description: "PoW challenge payload" },
              "429": { description: "Per-IP 24h key issuance limit reached" },
            },
          },
        },
        "/v1/trial/register": {
          post: {
            tags: ["Public Trial"],
            security: [],
            summary: "Register a temporary isolated trial API key (`sk-trial-...`) without pre-existing credentials",
            description: `Step 2 of self-service Agent onboarding. Issues an isolated tenant key with ${options.trialPointsPerKey ?? 30} GPU points (1 pt/image, ${options.trialVideoCostPoints ?? 6} pts/video) and ${options.trialLlmQuotaPerKey ?? 300} DeepSeek prompt-assist credits valid for ${options.trialTtlHours ?? 24} hours. All generated media, assets, faces, and voices are strictly isolated per key and purged on expiry.`,
            requestBody: {
              required: true,
              content: {
                "application/json": {
                  schema: {
                    type: "object",
                    properties: {
                      challenge_token: { type: "string", description: "Token returned by POST /v1/trial/challenge" },
                      nonce: { type: "string", description: "Solution nonce satisfying leading zero bits" },
                      agent_name: { type: "string", description: "Optional display name for your agent" },
                      client_id: { type: "string", description: "Optional stable agent identifier" },
                    },
                  },
                },
              },
            },
            responses: {
              "201": { description: "Issued trial API key (`api_key`), quota snapshot, and allowed models" },
              "400": { description: "Missing or invalid PoW nonce / expired challenge" },
              "429": { description: "Per-IP 24h key issuance limit reached" },
            },
          },
        },
        "/v1/trial/me": {
          get: {
            tags: ["Public Trial"],
            summary: "Inspect remaining GPU points, DeepSeek assist quota, parameter limits, and expiry for the current trial key",
            responses: {
              "200": { description: "Current trial quota snapshot" },
              "401": { description: "Unauthorized or expired trial key" },
            },
          },
        },
      }
    : {};

  return {
    openapi: "3.1.0",
    info: {
      title: "NCNN Image Studio API",
      version: "3.1.0",
      description: options.publicTrial
        ? `Multi-Model AI Image, Video, TTS, Cutout & Face Bank API. Public Trial enabled: AI Agents can self-register without an API key via POST /v1/trial/challenge -> POST /v1/trial/register (see ${baseUrl.replace(/\/+$/, "")}/llms.txt).`
        : "Multi-Model AI Image Generation (Qwen-Image-2.1 / FLUX.3 Klein 16-Step Q8_SQ / Z-Image-Turbo / MiniMax H3-Image), Kandinsky-ImageSR-2.0-Flash (2B Q8_SQ) 1-Step Super-Resolution & Micro-Detail Refinement, Synchronized Audio-Video Generation (MiniMax H3-Video T2VA/FL2VA/Ref2VA), BiRefNet Cutout & DeepSeek Prompt Optimization API powered by ncnn-vulkan.",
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
      ...trialPaths,
      "/v1/models": {
        get: {
          tags: ["Models"],
          summary: "List available image generation models (with supports_runtime_lora & available_loras)",
          responses: {
            "200": { description: "OpenAI-compatible model list" },
            "401": { description: "Unauthorized" },
          },
        },
      },
      "/v1/loras": {
        get: {
          tags: ["Models"],
          summary: "List currently installed runtime style/task LoRAs with Agent selection guidance",
          description:
            "Returns every runtime LoRA currently installed on online workers (excluding internal preset accelerators), including compatible_models, recommended_scale, scale_range, modes (t2i/edit), use_when, and avoid_when so Agents can pick the right LoRA or omit lora_path for clean base output.",
          responses: {
            "200": {
              description: "Installed runtime LoRA catalog",
              content: {
                "application/json": {
                  schema: {
                    type: "object",
                    properties: {
                      object: { type: "string", enum: ["list"] },
                      selection_guide: { type: "string" },
                      data: {
                        type: "array",
                        items: {
                          type: "object",
                          properties: {
                            id: { type: "string", description: "Filename to pass as lora_path" },
                            label: { type: "string" },
                            family: { type: "string" },
                            category: { type: "string" },
                            compatible_models: { type: "array", items: { type: "string" } },
                            modes: { type: "array", items: { type: "string", enum: ["t2i", "edit"] } },
                            recommended_scale: { type: "number" },
                            scale_range: { type: "array", items: { type: "number" }, minItems: 2, maxItems: 2 },
                            description: { type: "string" },
                            use_when: { type: "string" },
                            avoid_when: { type: "string" },
                          },
                        },
                      },
                    },
                  },
                },
              },
            },
            "401": { description: "Unauthorized" },
          },
        },
      },
      "/v1/images/generations": {
        post: {
          tags: ["Images"],
          summary: "Generate images from text (supports stream: true SSE & optional reference images)",
          description: [
            "Generates high-resolution images across the ncnn-vulkan GPU worker cluster. Omit `steps` and `guidance_scale` to use each model's optimal defaults.",
            "",
            "### Agent Model Selection Guide",
            "- **`qwen-image-2.1-turbo`** (`Q8_SQ`, 8 steps, `guidance_scale=1.0`): Best for **Chinese text/signage rendering**, Chinese historical/cultural scenes, native RGBA transparency (`background='transparent'`), ControlNet, 1–10 ref image editing (`<image1>`, `<image2>`), and runtime style LoRAs (`GET /v1/loras`).",
            "- **`flux3-klein`** (`Q8_SQ`, 16 full steps, Exact SDPA, `guidance_scale=1.0`): Best for **unretouched candid photography**, micro skin/hair realism, English typography, 2K/4K output, and 4-Axis RoPE 1–10 ref editing (`<ref_image_0>`, `<ref_image_1>` — **0-based**).",
            "- **`ideogram-4.6`** (`Q8_SQ`, 12 steps, `guidance_scale=1.0`): Best for **exact English typography/posters** (put text in quotes + hex codes), realistic full-body portraits, and seamless relighting multi-image editing (`image 1`, `image 2`).",
            "- **`qwen-image-2.1-4step`** (4 steps): Fast draft previews (does not support custom style LoRAs).",
            "",
            "### Critical Agent Pitfall-Avoidance Rules (MUST FOLLOW)",
            "1. **No `negative_prompt` on Distilled / CFG=1.0 Models**: `qwen-image-2.1-turbo`, `qwen-image-2.1-4step`, `flux3-klein*`, `minimax-h3-image`, and `z-image-turbo` ignore `negative_prompt` at `guidance_scale=1.0`. Omit `negative_prompt` (or pass `\"\"`) and express quality/realism rules in positive affirmative sentences.",
            "2. **Prevent 'Real-Person Comic / Plastic Skin' WITHOUT Making Faces Ugly**:",
            "   - Achieve photographic realism via **lighting, optics, and film grain** (`清透自然光胶片人像写真实拍`, flat overcast/window diffused daylight, airy Kodak Portra 400 / Japanese film tones, 85mm/50mm shallow DOF, subtle natural film grain) — and **NEVER** stack CGI/wax triggers (`studio softbox / 棚拍柔光箱`, `subsurface scattering glow`, `dramatic backlit rim light / 华丽逆光轮廓`, `hyper-detailed CG`).",
            "   - **CRITICAL FOR `flux3-klein*` YOUNG PORTRAITS**: FLUX.3 is hyper-literal! Unless the user asks for an aged/weathered character, **DO NOT** write flaw/aging words (`visible pores / 可见毛孔`, `uneven skin tone / 肤色不均`, `under-eye wrinkles / 眼下细纹`, `dry frizzy hair / 干燥碎发`, `fabric pilling / 起球`, `chin pit / 凹坑`) — on FLUX.3 those directly produce rough, aged, unattractive faces! Instead use `fair clear soft-matte skin with subtle natural texture / 白皙清透的自然柔和哑光肤色` and `silky healthy jet-black hair / 丰盈柔顺乌黑长发`.",
            "3. **Chinese/East-Asian Portrait Beauty & Anti-Western-Drift (`flux3-klein*`)**:",
            "   - FLUX.3 Klein has a strong Western training prior. When depicting young Chinese / East-Asian people, **ALWAYS explicitly anchor refined East-Asian beauty traits**: delicate small East-Asian oval face (`精致小巧的东亚鹅蛋脸`), clear dark-brown almond eyes (`灵动清澈的深黑褐色杏眼`), slender nose bridge (`小巧挺直的鼻梁`), **silky jet-black hair** (`丰盈柔顺乌黑发色` — NEVER omit black hair color or it drifts to brown-haired European/mixed faces), and fair clear natural matte complexion.",
            "   - **NEVER inject Europeanized place/style tokens into Chinese street scenes**: e.g., do NOT expand `上海老街/梧桐树` into `法租界 / French Concession`, `法国梧桐 / French plane tree`, or `欧式老洋房 / European villa` — use native local descriptors (`上海老街红砖与灰白粉刷街墙、茂密梧桐树荫、本土街景`).",
            "   - For dense Chinese text/calligraphy/signboards or classic Chinese aesthetic portraits out-of-the-box, prefer `qwen-image-2.1-turbo`.",
            "4. **Reference Image Tag Syntax & FLUX.3 Full-Scene Caption Rule**:",
            "   - `qwen-image-2.1-*`: 1-based `<image1>`, `<image2>`, ... (anchor faces to ref tags; do not re-describe facial features).",
            "   - `flux3-klein*`: **0-based** `<ref_image_0>`, `<ref_image_1>`, ... AND **MUST write a complete, self-contained full-scene caption** of the target output (never a bare short instruction like 'change background to beach').",
            "   - `minimax-h3-image`: 1-based `<Picture 1>`, `<Picture 2>`, ...",
            "5. **Steps & Resolution**: Omit `steps` to use optimal defaults (`16` for `flux3-klein`, `8` for `qwen-image-2.1-turbo`, `4` for `qwen-image-2.1-4step`). Avoid passing `steps < 16` on `flux3-klein` for final outputs. Optionally call `POST /api/optimize-prompt` with `model` & `model_family` to auto-apply all rules above.",
            "6. **Kandinsky-ImageSR-2.0-Flash (2B) Detail Refinement & Super-Resolution (Model-Agnostic)**:",
            "   - Works on outputs from **every** model (`qwen-image-2.1-*`, `flux3-klein*`, `z-image-turbo`, `minimax-h3-image`) or any uploaded photo.",
            "   - **Inline post-SR**: pass `sr_scale: 1` (native-resolution anti-plastic micro-texture refinement) or `sr_scale: 2` (2× HD upscale) with `sr_creativity` (`0..8`, default `4`) directly on `/v1/images/generations` or `/v1/images/edits`.",
            "   - **Two-stage zero-reupload workflow (recommended for Agents)**: generate first, inspect or pick the best candidate, then call `POST /v1/images/upscale` with `image_url: '/files/<filename>'` and `parent_id: '<history_id>'` — zero re-upload and automatically preserves Before/After split-curtain comparison.",
            "   - **Scale & Creativity Best Practices**: use `scale=1` for already high-res (`>= 1080p / 2MP`) images to sharpen eyes/eyelashes/hair/skin/linen without blowing up pixel count; use `scale=2` for `~1MP` (`736×1280` / `896×1184` / `1024×1024`) images to reach crisp `2K–3.8MP`; reserve `scale=4` strictly for small inputs (`<= 512px`). Creativity: `2` conservative (logos/text), `4` balanced studio default (portraits/scenes), `6` richer organic texture (fabric/hair/nature).",
          ].join("\n"),
          "x-image-agent-guide": {
            model_defaults: {
              "qwen-image-2.1-turbo": { steps: 8, guidance_scale: 1.0, supports_negative_prompt: false, ref_tag: "<image1>", supports_runtime_lora: true, strengths: ["Chinese text rendering", "Chinese cultural scenes", "1-10 ref editing", "RGBA transparent", "ControlNet", "style LoRAs"] },
              "flux3-klein": { steps: 16, guidance_scale: 1.0, supports_negative_prompt: false, ref_tag: "<ref_image_0>", supports_runtime_lora: false, strengths: ["unretouched candid photorealism", "English typography", "2K/4K output", "4-Axis RoPE 1-10 ref editing"] },
              "qwen-image-2.1-4step": { steps: 4, guidance_scale: 1.0, supports_negative_prompt: false, ref_tag: "<image1>", supports_runtime_lora: false, strengths: ["fast 4-step draft previews"] },
            },
            pitfalls: [
              "Do not pass negative_prompt on distilled/CFG=1.0 presets (qwen-image-2.1-turbo, qwen-image-2.1-4step, flux3-klein*, minimax-h3-image, z-image-turbo); use positive affirmative constraints instead.",
              "Anti-comic & anti-aging portrait rule: get realism from flat overcast/window daylight, 85mm/50mm film optics, Kodak Portra 400 tones & subtle film grain; avoid studio softbox/CG rim-light clichés; on hyper-literal flux3-klein young portraits NEVER stack flaw/aging words (visible pores, uneven skin tone, under-eye wrinkles, dry frizzy hair, pilling, chin pits) which make faces rough and unattractive.",
              "FLUX.3 Chinese/East-Asian beauty & anti-Western-drift rule: explicitly anchor delicate small East-Asian oval face, clear dark-brown almond eyes, slender nose bridge, silky jet-black hair (never omit hair color), and fair clear natural matte skin; never inject Europeanized tokens like 法租界/法国梧桐/欧式老洋房 into Chinese scenes.",
              "FLUX.3 editing rule: use 0-based <ref_image_0>, <ref_image_1> and write a full self-contained scene caption (not a short edit command).",
              "Keep default steps=16 on flux3-klein for crisp eyes and film texture; use qwen-image-2.1-turbo when rendering dense Chinese signage or calligraphy.",
              "Upscale/SR rule: prefer two-stage generation -> POST /v1/images/upscale (zero-reupload via '/files/<name>') or inline sr_scale=1|2. Use scale=1 on >=2MP images, scale=2 on ~1MP images, scale=4 only on <=512px thumbnails; keep creativity at 2 (text/logos), 4 (balanced default), or 6 (rich organic textures).",
            ],
          },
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
                      enum: modelIds,
                      default: defaultModel,
                      description:
                        "Target model preset. Use `qwen-image-2.1-turbo` (8 steps, Q8_SQ) for Chinese text/signage, LoRAs, ControlNet & RGBA; use `flux3-klein` (16 steps, Q8_SQ Exact SDPA) for unretouched candid photography & 2K/4K.",
                    },
                    prompt: {
                      type: "string",
                      description:
                        "Positive prompt (Chinese or English). For realistic portraits achieve realism via natural daylight + film optics/grain (avoid softbox/CG buzzwords); on FLUX.3 young Chinese portraits explicitly anchor delicate East-Asian oval face, jet-black hair, clear dark-brown eyes & fair clear matte skin, do NOT stack flaw/aging words (pores/wrinkles/uneven tone), and avoid Europeanized scene words (法租界/法国梧桐/欧式洋房).",
                    },
                    negative_prompt: {
                      type: "string",
                      description:
                        "Optional negative prompt (ONLY effective on non-distilled Base models with guidance_scale > 1.0; ignored on qwen-image-2.1-turbo, qwen-image-2.1-4step, flux3-klein*, minimax-h3-image, and z-image-turbo — omit or pass '').",
                    },
                    resolution: {
                      type: "string",
                      enum: ["512", "1K", "2K"],
                      default: "1K",
                      description: "Recommended for Agents: quality tier paired with aspect_ratio (512=fast draft, 1K=standard ~1MP, 2K=HD ~2MP). All resolved dimensions are 32-aligned.",
                    },
                    aspect_ratio: {
                      type: "string",
                      enum: ["16:9", "4:3", "1:1", "3:4", "9:16", "21:9", "3:2", "2:3"],
                      default: "1:1",
                      description: "Recommended for Agents: aspect ratio paired with resolution (e.g. resolution='2K' + aspect_ratio='9:16' -> 1088x1920). Ignored if explicit WxH `size` is passed.",
                    },
                    size: { type: "string", description: "Optional explicit WxH override (aligned to multiples of 16/32) or ratio shorthand like '16:9'. Omit when using resolution + aspect_ratio." },
                    n: { type: "integer", minimum: 1, maximum: 8, default: 1 },
                    steps: {
                      type: "integer",
                      description:
                        "Sampling steps. Omit to use each model's optimal default (4 for qwen-image-2.1-4step, 8 for qwen-image-2.1-turbo, 16 for flux3-klein — avoid reducing flux3-klein below 16 for final quality).",
                    },
                    guidance_scale: { type: "number", default: 1.0, description: "Fixed 1.0 for distilled models (4-step / turbo / flux3-klein / z-image / h3-image)." },
                    seed: { type: "integer", description: "Random seed (omit for random)" },
                    images: {
                      type: "array",
                      items: { type: "string" },
                      maxItems: 10,
                      description:
                        "Optional 1-10 reference images for multi-image editing/fusion. Tag format by family: Qwen=`<image1>`, `<image2>`; FLUX.3=`<ref_image_0>`, `<ref_image_1>` (0-based + full-scene caption required); H3-Image=`<Picture 1>`, `<Picture 2>`. Supports zero-reupload server references ('/files/<name>', '/files/refs/<name>' from POST /v1/files, 'asset:<id>' from /api/assets/manifest), data URLs, raw base64, or http(s) URLs.",
                    },
                    image: {
                      type: "string",
                      description: "Optional single reference image alias (same formats as 'images').",
                    },
                    asset_ids: {
                      type: "array",
                      items: { type: "string" },
                      maxItems: 10,
                      description:
                        "Optional Studio Asset IDs from `GET /api/studio-assets`. The server automatically injects each asset's `imageUrl` as a reference image (1..N) and expands `@<asset.name>` mentions in `prompt` into the model-appropriate reference tag (`<imageN>` / `<ref_image_N-1>` / `<Picture N>`) + `promptSnippet`, enabling zero-copy cross-shot character/scene consistency for AI Agents.",
                    },
                    control_image: {
                      type: "string",
                      description:
                        "Optional ControlNet condition image (clay render / depth / canny / pose). Supports '/files/<name>', '/files/refs/<name>', 'asset:<id>', data URL, or base64.",
                    },
                    control_scale: { type: "number", default: 1.0, minimum: 0, maximum: 2, description: "ControlNet strength (0.7~1.0 recommended for clay/white-model renders)" },
                    lora_path: loraPathSchema,
                    lora_scale: loraScaleSchema,
                    sr_scale: {
                      type: "integer",
                      enum: [1, 2],
                      description:
                        "Optional Kandinsky-ImageSR-2.0-Flash (2B) post-refinement applied automatically after generation (works across all models: Qwen-Image-2.1, FLUX.3 Klein, Z-Image, H3-Image). Use 1 for native-resolution anti-plastic micro-texture refinement (skin pores, hair strands, fabric), or 2 for 2× HD upscaling.",
                    },
                    sr_creativity: {
                      type: "integer",
                      minimum: 0,
                      maximum: 8,
                      default: 4,
                      description:
                        "Kandinsky-SR detail creativity level (0..8, default 4). 0-2 conservative/faithful, 3-4 balanced studio sharpness (recommended), 5-6 richer organic skin/hair/linen texture, 7-8 strong detail synthesis.",
                    },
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
          description: [
            "Multi-reference image editing and fusion (1–10 images). Follow the same anti-comic portrait & FLUX.3 East-Asian anti-Western-drift rules as `POST /v1/images/generations`:",
            "- **Reference Tag Syntax**: Qwen uses 1-based `<image1>`, `<image2>`; FLUX.3 uses **0-based** `<ref_image_0>`, `<ref_image_1>` (and **MUST** provide a full self-contained scene caption of the final image rather than a brief edit command); H3-Image uses `<Picture 1>`, `<Picture 2>`.",
            "- **Identity Lock**: Anchor facial identity directly to the reference tag instead of re-describing facial features.",
          ].join("\n"),
          requestBody: {
            required: true,
            content: {
              "multipart/form-data": {
                schema: {
                  type: "object",
                  required: ["prompt", "image"],
                  properties: {
                    model: { type: "string", enum: modelIds, default: defaultModel },
                    prompt: {
                      type: "string",
                      description:
                        "Reference uploaded images using family-specific tags: `<image1>`, `<image2>` (Qwen); `<ref_image_0>`, `<ref_image_1>` 0-based + full-scene caption (FLUX.3); `<Picture 1>`, `<Picture 2>` (H3-Image).",
                    },
                    image: {
                      type: "string",
                      format: "binary",
                      description:
                        "One or more reference image files (up to 10; optional when image_urls or control_image is provided). Also accepts string server references ('/files/<name>', '/files/refs/<name>', 'asset:<id>').",
                    },
                    image_urls: {
                      type: "string",
                      description:
                        "Optional repeatable form field(s) for zero-reupload server references ('/files/<name>', '/files/refs/<name>', 'asset:<id>'). Can be mixed with uploaded binary 'image' fields.",
                    },
                    control_image: {
                      type: "string",
                      format: "binary",
                      description:
                        "Optional ControlNet clay-render / depth / canny / pose condition image (binary file or server reference string).",
                    },
                    control_scale: { type: "number", default: 1.0, minimum: 0, maximum: 2 },
                    lora_path: loraPathSchema,
                    lora_scale: loraScaleSchema,
                    sr_scale: {
                      type: "integer",
                      enum: [1, 2],
                      description:
                        "Optional Kandinsky-ImageSR-2.0-Flash (2B) post-refinement applied automatically after generation (works across all models: Qwen-Image-2.1, FLUX.3 Klein, Z-Image, H3-Image). Use 1 for native-resolution anti-plastic micro-texture refinement (skin pores, hair strands, fabric), or 2 for 2× HD upscaling.",
                    },
                    sr_creativity: {
                      type: "integer",
                      minimum: 0,
                      maximum: 8,
                      default: 4,
                      description:
                        "Kandinsky-SR detail creativity level (0..8, default 4). 0-2 conservative/faithful, 3-4 balanced studio sharpness (recommended), 5-6 richer organic skin/hair/linen texture, 7-8 strong detail synthesis.",
                    },
                    background: { type: "string", enum: ["auto", "opaque", "transparent"], default: "auto" },
                    resolution: {
                      type: "string",
                      enum: ["512", "1K", "2K"],
                      default: "1K",
                      description: "Quality tier paired with aspect_ratio (512 | 1K | 2K). All resolved dimensions are 32-aligned.",
                    },
                    aspect_ratio: {
                      type: "string",
                      enum: ["16:9", "4:3", "1:1", "3:4", "9:16", "21:9", "3:2", "2:3"],
                      default: "1:1",
                      description: "Aspect ratio paired with resolution (ignored if explicit WxH `size` is passed).",
                    },
                    size: { type: "string", description: "Optional explicit WxH override (32-aligned for edits). Omit when using resolution + aspect_ratio." },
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
          summary: "Optimize prompt with DeepSeek LLM (auto-applies model-specific anti-comic & FLUX.3 anti-Western-drift rules)",
          description:
            "Rewrites a brief idea into a model-tailored prompt for `qwen-image-2.1-*`, `flux3-klein*`, `minimax-h3-image`, or `z-image-turbo`. Automatically enforces unretouched natural portrait realism (preventing comic/plastic skin), FLUX.3 East-Asian facial/hair anchoring without Europeanized scene drift, correct ref-image tag syntax (`<image1>` / `<ref_image_0>` / `<Picture 1>`), and empty `negative_prompt` on CFG=1.0 distilled models.",
          requestBody: {
            required: true,
            content: {
              "application/json": {
                schema: {
                  type: "object",
                  required: ["prompt"],
                  properties: {
                    prompt: { type: "string" },
                    model: { type: "string", enum: modelIds, description: "Target image model preset ID (recommended so optimizer selects exact model profile & distilled CFG=1.0 rules)" },
                    model_family: { type: "string", enum: ["qwen-image-2.1", "flux3", "h3image", "ideogram", "zimage"], description: "Optional explicit model family override" },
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
          summary: "Stateless H3-Video 6-section prompt optimizer with zero-cost linter, multi-turn refinement, & optional 2-pass agent self-audit",
          description: [
            "Transforms a raw shot idea (or refines an existing draft) into a production-ready **MiniMax H3-Video 6-section prompt**, paired with a `<1ms` deterministic H3 rule linter (`warnings[]`) and ready-to-submit `recommended_params` for `POST /v1/videos/generations`.",
            "",
            "### Recommended 6-Section Prompt Instruction (H3 Best Practice)",
            "```text",
            H3_SIX_SECTION_PROMPT_GUIDE,
            "```",
            "- **Hard Rules Enforced**:",
            "  1. **Zero slow adverbs** (`slowly / gently / softly / smoothly / gradually` trigger frozen slideshows on Pika 6-Step & 8-Step); start active motion from frame 0.",
            "  2. **Zero negative sentences** (`no / without / do not / never`, except `Music: None.`); describe positive visual presence only.",
            "  3. **Zero outfit/appearance re-description in `ref2va` / `fl2va`**: lock subject identity 100% to `<Picture 1>`, `<Picture 2>`.",
            "  4. **24fps dialogue pacing**: wrap spoken Chinese in `<d>[Chinese] ...</d>`, bind `<Audio 1>` when `has_ref_audio: true`, keep ~3–4 Chinese chars/sec (`73f ≈ 10–12 chars`, `124f ≈ 18–22 chars`); for silent shots explicitly state closed lips.",
            "  5. **Diegetic audio only**: lock `Music: None. Pure natural room acoustics and realistic diegetic foley only.` so post-production BGM mixes cleanly.",
            "",
            "### Stateless Multi-Turn Agent Workflow",
            "- **Caller-driven multi-turn (Recommended for external Agents & Studio JS)**: Pass `previous_prompt` + `feedback` (and optional `prev_shot_summary` for multi-shot continuity) across rounds; inspect `warnings[]` returned on every call to decide whether another refinement pass is needed.",
            "- **Single-call 2-pass self-audit (`agent_review: true`)**: Runs an internal `Director Draft -> H3 Critic Audit -> Final Polish` loop inside one stateless HTTP call and returns `critic_issues[]` alongside the polished `prompt`.",
          ].join("\n"),
          "x-h3-prompt-template": {
            format: "six_section_english_with_chinese_dialogue_tags",
            sections: [
              "Camera",
              "Scene & Lighting",
              "Action",
              "Dialogue",
              "Soundscape",
              "Music",
            ],
            example: H3_SIX_SECTION_PROMPT_GUIDE,
            hard_rules: [
              "Never use slow adverbs: slowly, gently, softly, smoothly, gradually",
              "Never use negative visual phrasing: no, without, do not, never (except 'Music: None.')",
              "In ref2va/fl2va, reference <Picture 1>, <Picture 2> and never re-describe clothing or facial features",
              "Wrap spoken Chinese in <d>[Chinese] ...</d> and bind <Audio 1> when ref_audio_url is used; cap at ~3-4 Chinese chars/sec",
              "End with 'Music: None. Pure natural room acoustics and realistic diegetic foley only.'",
            ],
          },
          requestBody: {
            required: true,
            content: {
              "application/json": {
                schema: {
                  type: "object",
                  required: ["prompt"],
                  properties: {
                    prompt: { type: "string", description: "User's raw shot idea, motion, or dialogue (may be brief when refining previous_prompt)" },
                    model: {
                      type: "string",
                      enum: ["minimax-h3-video-pika6", "minimax-h3-video"],
                      description: "Target video model (auto-recommends minimax-h3-video-pika6 for ref2va and minimax-h3-video for t2va/fl2va)",
                    },
                    mode: { type: "string", enum: ["t2va", "fl2va", "ref2va"], default: "t2va" },
                    frames: { type: "integer", default: 73, description: "Target frame count @ 24fps (73=3.0s, 88=3.7s, 124=5.2s) used for motion & dialogue pacing" },
                    resolution: { type: "string", default: "896x512", description: "Base DiT resolution before 2x RelayVSR (e.g. 896x512 -> 1792x1024)" },
                    language: {
                      type: "string",
                      enum: ["en", "zh"],
                      default: "en",
                      description: "Recommended 'en' (H3 native 6-section English with <d>[Chinese] ...</d> dialogue tags); 'zh' outputs Chinese 6-section format.",
                    },
                    first_frame_url: {
                      type: "string",
                      description: "Optional FL2VA first frame (supports zero-reupload '/files/<name>', '/files/refs/<name>', 'asset:<id>', or data URL)",
                    },
                    last_frame_url: {
                      type: "string",
                      description: "Optional FL2VA last frame (same zero-reupload reference formats)",
                    },
                    ref_image_urls: {
                      type: "array",
                      items: { type: "string" },
                      description: "Optional 1-5 Ref2VA reference images ('/files/<name>', '/files/refs/<name>', 'asset:<id>', or data URL)",
                    },
                    has_ref_audio: {
                      type: "boolean",
                      default: false,
                      description: "Set true if you will pass ref_audio_url to /v1/videos/generations so Dialogue binds <Audio 1>.",
                    },
                    previous_prompt: {
                      type: "string",
                      description: "Stateless multi-turn refinement: previous prompt draft to polish instead of starting from scratch.",
                    },
                    feedback: {
                      type: "string",
                      description: "Stateless multi-turn refinement: specific revision instructions for this round (e.g. 'shorten dialogue to 8 chars, make dolly faster').",
                    },
                    prev_shot_summary: {
                      type: "string",
                      description: "Optional brief summary of the preceding shot to preserve cross-shot eyeline, lighting, and action continuity.",
                    },
                    agent_review: {
                      type: "boolean",
                      default: false,
                      description: "When true, runs an additional internal Critic -> Refine pass in the same stateless call and returns critic_issues[].",
                    },
                  },
                },
              },
            },
          },
          responses: {
            "200": {
              description: "Optimized 6-section video prompt with deterministic linter warnings, optional critic_issues, and ready-to-use recommended_params",
              content: {
                "application/json": {
                  schema: {
                    type: "object",
                    properties: {
                      prompt: { type: "string" },
                      camera_move: { type: "string" },
                      audio_summary: { type: "string" },
                      notes: { type: "string" },
                      warnings: {
                        type: "array",
                        items: { type: "string" },
                        description: "Deterministic <1ms H3 linter findings (freeze adverbs, negative phrasing, dialogue overflow, missing <Picture 1>/<Audio 1>, chorus risk).",
                      },
                      critic_issues: {
                        type: "array",
                        items: { type: "string" },
                        description: "Present when agent_review=true: issues identified and fixed by the Critic pass.",
                      },
                      recommended_params: {
                        type: "object",
                        description: "Ready-to-submit parameters for POST /v1/videos/generations (model, mode, width, height, output_resolution, frames, steps, sampler, vsr_2x, estimated_seconds_rtx4070tis).",
                      },
                      usage: { type: "object" },
                    },
                  },
                },
              },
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
            {
              name: "native8_1080p_20s_dpb_longtake",
              model: "minimax-h3-video",
              mode: "t2va",
              width: 960,
              height: 544,
              output_resolution: "1920x1088",
              frames: 480,
              duration_sec: 20.0,
              steps: 8,
              sampler: "res_multistep",
              md_window: 56,
              md_overlap: 13,
              md_blend: "dpb",
              dpb_refresh_beat: true,
              codec_gop: 4,
              vsr_2x: true,
              vsr_detail: 1.0,
              estimated_seconds_rtx4070tis: 785,
              dit_vram_gib: 11.2,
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
                    resolution: {
                      type: "string",
                      enum: ["360P", "480P", "720P", "1080P"],
                      default: "1080P",
                      description: "Recommended for Agents: output tier paired with aspect_ratio. 360P/480P disable vsr_2x for fast direct output; 720P/1080P enable RelayVSR 2x (e.g. 1080P+16:9 -> 896x512 base -> 1792x1024 output).",
                    },
                    aspect_ratio: {
                      type: "string",
                      enum: ["16:9", "4:3", "1:1", "3:4", "9:16", "21:9", "3:2", "2:3"],
                      default: "16:9",
                      description: "Recommended for Agents: video aspect ratio paired with resolution (overridden if explicit width/height/size is passed).",
                    },
                    duration: {
                      type: "number",
                      description: "Optional duration in seconds (2.3 | 3.0 | 3.7 | 5.2 | 6.6 | 10 | 15 | 20 | 30 | 60 | 120), auto-mapped to nearest H3 24fps frame bucket (56..2880). Durations >7.3s (>175f) auto-engage DPB O(1) streaming GOP + Chunked Audio VAE + Chunked RelayVSR 2x. Overridden by explicit `frames`.",
                    },
                    width: {
                      type: "integer",
                      description: "Optional explicit base DiT width override (multiple of 32). Omit when using resolution + aspect_ratio.",
                    },
                    height: {
                      type: "integer",
                      description: "Optional explicit base DiT height override (multiple of 32). Omit when using resolution + aspect_ratio.",
                    },
                    frames: {
                      type: "integer",
                      minimum: 24,
                      maximum: 4325,
                      description: "Optional explicit frames override at 24fps (up to 4325 = 3 min in DPB mode; e.g. 480=20s, 720=30s, 1440=60s, 2880=120s). Frames >175 auto-enable DPB O(1) VRAM streaming GOP.",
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
                    md_window: {
                      type: "integer",
                      minimum: 0,
                      description: "Codec-Native DPB / MultiDiffusion sliding window in video frames (0=off; e.g. 56 for 960x544 or 73 for 768x448). Auto-set when frames > 175 for O(1) VRAM.",
                    },
                    md_overlap: {
                      type: "integer",
                      minimum: 0,
                      description: "Short-term reference (STR) overlap in video frames between consecutive GOP windows (e.g. 13 or 17).",
                    },
                    md_blend: {
                      type: "string",
                      enum: ["dpb", "pin", "warmup", "average"],
                      description: "Long-video window strategy: dpb (Recommended: O(1) VRAM + 252-tok LTP long-term anchor + STR clean-history), pin, warmup, or average.",
                    },
                    dpb_refresh_beat: {
                      type: "boolean",
                      default: false,
                      description: "Enable Dual-Slot DPB (Slot-0 ID-LTP locked + Slot-1 Scene-LTP with A3 beat-start & 1-GOP post-action lock). Supports timed 'Ns:' / 'Nw:' prefixes in '||' multi-beat prompts (e.g., '2w: ... || 1w: slides open door || 4w: walking inside') to prevent punctual action looping.",
                    },
                    dpb_id_image_url: {
                      type: "string",
                      description: "Optional prop-free portrait/character reference URL or data URI locked into DPB Slot-0 (ID-LTP) without forcing it as Frame 0.",
                    },
                    codec_gop: {
                      type: "integer",
                      minimum: 0,
                      description: "Codec-Native GOP I/B temporal pyramid: Stage-1 half-FPS I-anchor steps (0=off; recommended 4 for 8-step or 2-3 for 6-step; ~1.4x speedup on fast motion via 24-ch latent bidirectional MV warping).",
                    },
                    codec_skip: {
                      type: "number",
                      minimum: 0,
                      maximum: 0.9,
                      description: "Codec-Native CTU dynamic static-token skip ratio in [0, 0.9] (0=off; recommended 0.50-0.70 for static/dialogue shots; sigma-aware motion guardrail protects fast camera moves).",
                    },
                    codec_ref_prune: {
                      type: "number",
                      minimum: 0,
                      maximum: 0.9,
                      description: "CodecOPSD-style pure-C++ reference token pruning ratio in [0, 0.9] for ref2va (0=off; e.g. 0.65 drops redundant flat background tokens while keeping faces/edges at full resolution).",
                    },
                    vlm_drop: {
                      type: "boolean",
                      default: false,
                      description: "Drop redundant reference vision tokens before Qwen3-VL 32B text encoder (auto-enabled with codec_ref_prune).",
                    },
                    spark: {
                      type: "number",
                      minimum: 0,
                      exclusiveMaximum: 1,
                      description: "Spark dynamic content-adaptive Top-K sparse attention ratio in (0, 1) (0=off; recommended 0.2 for long/720p sequences, ~1.81x DiT speedup with zero temporal drift).",
                    },
                    spectral: {
                      type: "string",
                      enum: ["off", "on", "speed"],
                      default: "off",
                      description: "Orthonormal 2D-DCT spectral tracing coarse-to-fine denoising ('on' ~1.4-1.5x DiT speedup with high fidelity; 'speed' more aggressive).",
                    },
                    first_frame_url: {
                      type: "string",
                      description:
                        "First keyframe for FL2VA. Supports zero-reupload server references ('/files/<name>', '/files/refs/<name>', 'asset:<id>'), data URL, or http(s) URL.",
                    },
                    last_frame_url: {
                      type: "string",
                      description: "Optional last keyframe for FL2VA (same reference formats as first_frame_url).",
                    },
                    ref_image_urls: {
                      type: "array",
                      items: { type: "string" },
                      description:
                        "1-5 reference images for Ref2VA (e.g. ['/files/<shot_ff>.png', '/files/refs/<char_anchor>.png', 'asset:<id>']). Zero-reupload server references avoid downloading and re-uploading. Referenced as <Picture 1>, <Picture 2> in prompt.",
                    },
                    ref_audio_url: {
                      type: "string",
                      description:
                        "Optional reference voice audio for zero-shot lip-synced voice cloning (<Audio 1>) in Ref2VA/FL2VA. Pass '/files/refs/<name>.wav' (uploaded once via POST /v1/files) or a data:audio/... base64 URL.",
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
                    resolution: { type: "string", enum: ["360P", "480P", "720P", "1080P"], default: "1080P" },
                    aspect_ratio: { type: "string", enum: ["16:9", "4:3", "1:1", "3:4", "9:16", "21:9", "3:2", "2:3"], default: "16:9" },
                    duration: { type: "number", description: "Optional duration in seconds (auto-mapped to H3 frames)" },
                    size: { type: "string", example: "896x512", description: "Optional explicit WxH override" },
                    frames: { type: "integer", description: "Optional explicit frames override" },
                    steps: { type: "integer", default: 8 },
                    sampler: { type: "string", enum: ["res_multistep", "euler", "lcm"] },
                    sigmas: { type: "string" },
                    vsr_2x: { type: "boolean", default: true },
                    vsr_detail: { type: "number", default: 1.0 },
                    md_window: { type: "integer" },
                    md_overlap: { type: "integer" },
                    md_blend: { type: "string", enum: ["dpb", "pin", "warmup", "average"] },
                    dpb_refresh_beat: { type: "boolean", default: false },
                    dpb_id_image: { type: "string", format: "binary", description: "Optional prop-free character portrait locked into DPB Slot-0 ID-LTP." },
                    codec_gop: { type: "integer" },
                    codec_skip: { type: "number", minimum: 0, maximum: 0.9 },
                    spark: { type: "number", minimum: 0, exclusiveMaximum: 1 },
                    spectral: { type: "string", enum: ["off", "on", "speed"], default: "off" },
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
      "/v1/audio/voices": {
        get: {
          tags: ["Audio & TTS"],
          summary: "List Qwen3-TTS preset speakers, custom registered voices, and TTS worker capabilities",
          responses: {
            "200": {
              description: "Available preset CustomVoice speakers (with instruct support) and saved custom voice_ids",
            },
          },
        },
      },
      "/v1/audio/voices/{voiceId}": {
        delete: {
          tags: ["Audio & TTS"],
          summary: "Delete a saved custom voice embedding by voice_id",
          parameters: [{ name: "voiceId", in: "path", required: true, schema: { type: "string" } }],
          responses: {
            "200": { description: "Voice deleted" },
            "404": { description: "Voice not found" },
          },
        },
      },
      "/v1/audio/speech": {
        post: {
          tags: ["Audio & TTS"],
          summary: "OpenAI-compatible TTS synthesis powered by pure-Rust Qwen3-TTS (CustomVoice / VoiceDesign / VoiceClone)",
          description: [
            "Synthesizes 24 kHz speech via GPU-scheduled pure-Rust `qwen3-tts-candle` (zero Python).",
            "Supports inline Chinese polyphone overrides `{display|spoken}` (e.g. `{重|崇}铸`) and `pronunciations` map.",
            "Pass `return_url: true` (or `Accept: application/json`) to persist the audio under `/files/<name>.wav` and return its reusable URL (which can be fed directly into `POST /v1/videos/generations` `ref_audio`).",
          ].join("\n"),
          requestBody: {
            required: true,
            content: {
              "application/json": {
                schema: {
                  type: "object",
                  required: ["input"],
                  properties: {
                    model: {
                      type: "string",
                      default: "qwen3-tts",
                      description: "`qwen3-tts` (CustomVoice or auto-clone if voice matches saved voice_id), `qwen3-tts-design`, or `qwen3-tts-clone`",
                    },
                    model_size: {
                      type: "string",
                      enum: ["0.6b", "1.7b"],
                      description: "Model size: `0.6b` (faster, ~2.5 GB) or `1.7b` (higher fidelity + CustomVoice `instruct`, ~4.5 GB). VoiceDesign always uses 1.7B.",
                    },
                    input: { type: "string", description: "Text to synthesize (supports `{display|spoken}` inline homophone overrides)" },
                    voice: { type: "string", default: "serena", description: "Preset speaker (`serena`, `vivian`, `uncle_fu`, `ryan`, `aiden`, `ono_anna`, `sohee`, `eric`, `dylan`) or saved `voice_id`" },
                    instruct: { type: "string", description: "Natural-language style/emotion instruction (1.7B CustomVoice or VoiceDesign)" },
                    language: { type: "string", default: "zh", description: "Target language (`zh`, `en`, `ja`, `ko`, etc.)" },
                    response_format: { type: "string", enum: ["opus", "mp3", "wav", "pcm"], default: "opus", description: "Native Rust zero-FFmpeg codec: `opus` (~12x smaller 32kbps Ogg Opus, default), `mp3` (~6x smaller 64kbps), `wav` (uncompressed 24kHz), or `pcm`" },
                    pronunciations: { type: "object", additionalProperties: { type: "string" }, description: "Optional dictionary overrides (`{\"阿房宫\": \"阿旁宫\"}`)" },
                    seed: { type: "integer", description: "Optional RNG seed for VoiceDesign" },
                    ref_audio: { type: "string", description: "Optional reference audio (`/files/...`, `asset:<id>`, URL, or data URI) for inline cloning" },
                    ref_text: { type: "string", description: "Optional transcript of reference audio for ICL cloning" },
                    embedding_url: { type: "string", description: "Optional `/files/<name>.bin` pre-extracted speaker embedding URL" },
                    return_url: { type: "boolean", default: false, description: "If true, saves output under `/files/` and returns JSON `{ url, duration_ms, sample_rate, ... }`" },
                  },
                },
              },
            },
          },
          responses: {
            "200": { description: "Raw audio (`audio/wav`, `audio/mpeg`, or `audio/pcm`) or JSON envelope when `return_url=true`" },
            "503": { description: "No TTS-capable worker online" },
          },
        },
      },
      "/v1/audio/voice-design": {
        post: {
          tags: ["Audio & TTS"],
          summary: "Create a novel voice & emotion from natural-language description (Qwen3-TTS 1.7B-VoiceDesign)",
          requestBody: {
            required: true,
            content: {
              "application/json": {
                schema: {
                  type: "object",
                  required: ["text", "instruct"],
                  properties: {
                    text: { type: "string" },
                    instruct: { type: "string", description: "Detailed voice timbre, age, gender, emotion, and pacing description" },
                    language: { type: "string", default: "zh" },
                    seed: { type: "integer" },
                    pronunciations: { type: "object", additionalProperties: { type: "string" } },
                    response_format: { type: "string", enum: ["opus", "mp3", "wav", "pcm"], default: "opus", description: "Native Rust zero-FFmpeg codec: `opus` (~12x smaller 32kbps Ogg Opus, default), `mp3` (~6x smaller 64kbps), `wav` (uncompressed 24kHz), or `pcm`" },
                    return_url: { type: "boolean", default: false },
                  },
                },
              },
            },
          },
          responses: {
            "200": { description: "Audio binary or JSON URL envelope" },
          },
        },
      },
      "/v1/audio/voice-clone": {
        post: {
          tags: ["Audio & TTS"],
          summary: "Zero-shot / Emotion-Bank voice cloning via reference audio, saved voice_id, or .bin embedding",
          description: [
            "Clones any voice from a 5–10s reference clip (WAV/Opus/MP3) or a pre-extracted `voice_id` / `.bin` embedding.",
            "Choose `model_size: \"0.6b\"` (faster, ~2.5 GB VRAM) or `\"1.7b\"` (higher fidelity, ~4.5 GB VRAM). When using a saved `voice_id`, its recorded `model_size` is auto-matched.",
          ].join("\n"),
          requestBody: {
            required: true,
            content: {
              "application/json": {
                schema: {
                  type: "object",
                  required: ["text"],
                  properties: {
                    text: { type: "string" },
                    language: { type: "string", default: "zh" },
                    model_size: { type: "string", enum: ["0.6b", "1.7b"], description: "Base model size (`0.6b` fast | `1.7b` high fidelity)" },
                    voice_id: { type: "string", description: "Saved voice_id registered via `/v1/audio/extract-embedding`" },
                    embedding_url: { type: "string", description: "Reusable `/files/<name>.bin` embedding URL" },
                    ref_audio: { type: "string", description: "Reference audio (`/files/...`, `/files/refs/...`, `asset:<id>`, URL, or data URI; Ogg Opus auto-decoded natively)" },
                    ref_text: { type: "string", description: "Transcript of `ref_audio` for higher ICL fidelity" },
                    pronunciations: { type: "object", additionalProperties: { type: "string" } },
                    response_format: { type: "string", enum: ["opus", "mp3", "wav", "pcm"], default: "opus", description: "Native Rust zero-FFmpeg codec: `opus` (~12x smaller 32kbps Ogg Opus, default), `mp3` (~6x smaller 64kbps), `wav` (uncompressed 24kHz), or `pcm`" },
                    return_url: { type: "boolean", default: false },
                  },
                },
              },
              "multipart/form-data": {
                schema: {
                  type: "object",
                  required: ["text"],
                  properties: {
                    text: { type: "string" },
                    language: { type: "string", default: "zh" },
                    model_size: { type: "string", enum: ["0.6b", "1.7b"] },
                    voice_id: { type: "string" },
                    ref_audio: { type: "string", format: "binary" },
                    ref_text: { type: "string" },
                    embedding: { type: "string", format: "binary" },
                    response_format: { type: "string", enum: ["opus", "mp3", "wav", "pcm"], default: "opus" },
                    return_url: { type: "boolean" },
                  },
                },
              },
            },
          },
          responses: {
            "200": { description: "Cloned audio binary or JSON URL envelope" },
          },
        },
      },
      "/v1/audio/extract-embedding": {
        post: {
          tags: ["Audio & TTS"],
          summary: "Extract reusable .bin speaker embedding and optionally register it as a named voice_id",
          requestBody: {
            required: true,
            content: {
              "application/json": {
                schema: {
                  type: "object",
                  required: ["ref_audio"],
                  properties: {
                    ref_audio: { type: "string", description: "Reference audio (`/files/...`, `/files/refs/...`, `asset:<id>`, URL, or data URI)" },
                    ref_text: { type: "string", description: "Transcript of the reference clip" },
                    voice_id: { type: "string", description: "Optional unique ID (e.g. `xiaowei`) to register permanently on Gateway" },
                    name: { type: "string", description: "Human-readable display name" },
                    description: { type: "string" },
                    language: { type: "string", default: "zh" },
                    model_size: { type: "string", enum: ["0.6b", "1.7b"], default: "0.6b", description: "Model size used to extract embedding (auto-matched on future clone calls)" },
                  },
                },
              },
              "multipart/form-data": {
                schema: {
                  type: "object",
                  required: ["ref_audio"],
                  properties: {
                    ref_audio: { type: "string", format: "binary" },
                    ref_text: { type: "string" },
                    voice_id: { type: "string" },
                    name: { type: "string" },
                    description: { type: "string" },
                    model_size: { type: "string", enum: ["0.6b", "1.7b"], default: "0.6b" },
                  },
                },
              },
            },
          },
          responses: {
            "200": { description: "JSON with `embedding_url`, `voice_id`, `bytes`, and `inference_ms`" },
          },
        },
      },
      "/v1/files": {
        post: {
          tags: ["Files & Assets"],
          summary: "Upload a reusable reference image or voice audio once (SHA-256 deduplicated, zero-reupload across shots)",
          description:
            "Uploads a PNG/JPEG/WebP/BMP image or WAV/MP3/WebM/OGG/FLAC/M4A audio file (max 20 MB) to server-side content-addressed storage (`/files/refs/ref-<sha256>.<ext>`). Pass the returned `url` directly to `/v1/images/generations`, `/v1/images/edits`, `/v1/images/cutout`, or `/v1/videos/generations` without re-uploading across multiple shots.",
          requestBody: {
            required: true,
            content: {
              "multipart/form-data": {
                schema: {
                  type: "object",
                  required: ["file"],
                  properties: {
                    file: {
                      type: "string",
                      format: "binary",
                      description: "Image (PNG/JPEG/WebP/BMP) or audio (WAV/MP3/WebM/OGG/FLAC/M4A), up to 20 MB.",
                    },
                  },
                },
              },
            },
          },
          responses: {
            "200": {
              description: "Uploaded file descriptor with reusable /files/refs/<filename> URL",
              content: {
                "application/json": {
                  schema: {
                    type: "object",
                    properties: {
                      id: { type: "string", example: "ref-a1b2c3d4e5f60718.png" },
                      object: { type: "string", example: "file" },
                      filename: { type: "string", example: "ref-a1b2c3d4e5f60718.png" },
                      url: { type: "string", example: "/files/refs/ref-a1b2c3d4e5f60718.png" },
                      bytes: { type: "integer" },
                      mime_type: { type: "string", example: "image/png" },
                      kind: { type: "string", enum: ["image", "audio"] },
                      deduplicated: { type: "boolean", description: "True if an identical file (same SHA-256) already existed on the server." },
                      created_at: { type: "integer" },
                    },
                  },
                },
              },
            },
            "400": { description: "Missing file or unsupported media format" },
            "413": { description: "File exceeds 20 MB limit" },
          },
        },
      },
      "/api/assets/manifest": {
        get: {
          tags: ["Files & Assets"],
          summary: "List curated asset library catalog (3D models, image recipes, video storyboard templates)",
          description:
            "Returns categorized reusable assets. Any asset with an image/thumbnail can be referenced directly in image/video generation endpoints using `asset:<id>` without downloading or re-uploading.",
          responses: {
            "200": {
              description: "Asset manifest JSON with categories and items",
              content: {
                "application/json": {
                  schema: {
                    type: "object",
                    properties: {
                      version: { type: "string" },
                      updatedAt: { type: "string" },
                      categories: {
                        type: "array",
                        items: {
                          type: "object",
                          properties: { id: { type: "string" }, label: { type: "string" } },
                        },
                      },
                      items: {
                        type: "array",
                        items: {
                          type: "object",
                          properties: {
                            id: { type: "string", description: "Pass as 'asset:<id>' in image/video endpoints for direct server-side reuse" },
                            category: { type: "string" },
                            title: { type: "string" },
                            subtitle: { type: "string" },
                            tags: { type: "array", items: { type: "string" } },
                            thumbnail: { type: "string" },
                            assetUrl: { type: "string" },
                            format: { type: "string" },
                            prompt: { type: "string" },
                            size: { type: "string" },
                          },
                        },
                      },
                    },
                  },
                },
              },
            },
          },
        },
      },
      "/api/assets/proxy": {
        get: {
          tags: ["Files & Assets"],
          summary: "Fetch a whitelisted external asset via disk-cached server proxy",
          parameters: [
            {
              name: "url",
              in: "query",
              required: true,
              schema: { type: "string", format: "uri" },
              description: "Whitelisted HTTPS asset URL from /api/assets/manifest",
            },
          ],
          responses: {
            "200": { description: "Cached binary asset stream" },
            "400": { description: "Missing or non-whitelisted URL" },
          },
        },
      },
      "/v1/tasks/{id}": {
        get: {
          tags: ["History"],
          summary: "Get a single generation task by Task ID (returns full public image_urls, ref_urls, steps, seed, prompt & timings for Agent reuse)",
          parameters: [{ name: "id", in: "path", required: true, schema: { type: "string" }, description: "Unique Task ID (UUID)" }],
          responses: {
            "200": {
              description: "Task record with task_id, status, prompt, steps, seed, image_urls[] (full absolute online URLs), ref_urls[], and per-item metadata",
            },
            "404": { description: "Task not found" },
          },
        },
      },
      "/api/history": {
        get: {
          tags: ["History"],
          summary: "List image & video generation logs (including output /files/<name> and input keyframe /files/refs/<name>)",
          parameters: [
            { name: "limit", in: "query", schema: { type: "integer", default: 100, minimum: 1, maximum: 500 } },
            { name: "offset", in: "query", schema: { type: "integer", default: 0, minimum: 0 } },
            { name: "q", in: "query", schema: { type: "string" }, description: "Optional substring filter on prompt, model, or source" },
          ],
          responses: {
            "200": {
              description: "Paginated generation records; each record includes files[] (/files/<name>) and refFiles[] (/files/refs/<name>) ready for direct reuse",
            },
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
      "/v1/images/upscale": {
        post: {
          tags: ["Images"],
          summary:
            "Upscale or refine micro-details of any image with Kandinsky-ImageSR-2.0-Flash (2B Q8_SQ, model-agnostic, prompt-free 1-step)",
          description: [
            "Prompt-free 1-step optical detail refinement & super-resolution powered by **Kandinsky-ImageSR-2.0-Flash (2B Q8_SQ)** (47-block Flash DiT + 31×31 sliding Neighborhood FlashAttention + boundary-aware Hann Tiled FLUX.1 16ch VAE + 5-level wavelet color preservation).",
            "",
            "### Best Practices & Agent Selection Guide",
            "- **Model-Agnostic**: Works identically on outputs from `qwen-image-2.1-*`, `flux3-klein*`, `z-image-turbo`, `minimax-h3-image`, or any external photo.",
            "- **Choose `scale` by input size**:",
            "  - `scale: 1` (Native Detail Refinement): Best for already crisp `1MP–2MP` images (`1024×1024`, `1152×1728`). Removes residual AI skin smoothness and sharpens eyelashes, hair strands, and fabric weave without multiplying output size.",
            "  - `scale: 2` (Recommended HD Upscale): Best for standard `~1MP` outputs (`736×1280` → `1472×2560`, `896×1184` → `1792×2368`, `1024×1024` → `2048×2048`). Avoid `scale: 2` on already `>= 2K` (`>= 2048px`) images unless you explicitly need 8–16MP print assets.",
            "  - `scale: 4`: Reserve for small sources (`<= 512px`, e.g., `512×512` → `2048×2048`).",
            "- **Choose `creativity` (`0..8`, default `4`) by visual genre**:",
            "  - `0–1` (Strict / Cel-Shaded 2D & Small Text): Flat 2D cel-shaded anime, minimal linework, dense small lettering/logos where adding micro-grain is unwanted.",
            "  - `2` (Crisp Photorealistic Sweet Spot): Verified across 42 benchmarks for portraits, Hanfu/fashion, e-commerce KV, interior design, 3D renders, and thick-paint game art — razor-sharp hair strands, lashes, petals, and matte metal with zero identity drift or color shift.",
            "  - `3–4` (Balanced Studio Default): Richer skin/linen/film grain synthesis for candid portraits and cinematic frames.",
            "  - `5–6` (Rich Texture): Heavy wool/linen fabrics, foliage, weathered wood/stone, or slightly soft inputs.",
            "  - `7–8` (Max Synthesis): Heavily compressed/blurry inputs (may slightly alter tiny lettering).",
            "- **Zero-Reupload Reuse**: Pass `image_url: '/files/<filename>'` (from any prior `/v1/images/generations` or `/api/history` response) plus `parent_id: '<history_id>'`. The server automatically saves the original in `refFiles` so Studio displays interactive Before/After split-curtain comparison.",
          ].join("\n"),
          "x-upscale-agent-guide": {
            model: "kandinsky-sr-2b",
            quantization: "Q8_SQ (avg_cos=0.99994)",
            scales: {
              "1": {
                role: "native_detail_refine",
                best_for: "1MP-2MP images needing anti-plastic skin/hair/eye sharpness at original resolution",
                recommended_max_input_px: 2048,
              },
              "2": {
                role: "hd_upscale_recommended",
                best_for: "~1MP images (736x1280, 896x1184, 1024x1024) -> crisp 2K-4MP outputs",
                recommended_max_input_px: 1536,
              },
              "4": {
                role: "thumbnail_upscale",
                best_for: "Small <=512px images/crops -> 2K outputs (avoid on >=1024px inputs)",
                recommended_max_input_px: 640,
              },
            },
            creativity_presets: {
              flat_2d_and_text: { value: 1, use_when: "Flat 2D cel-shaded anime, dense small text, logos, strict pixel fidelity" },
              crisp_photo_and_product: { value: 2, use_when: "Benchmark sweet spot for portraits, e-commerce KV, interior design, 3D & thick-paint art (zero identity drift)" },
              balanced: { value: 4, use_when: "Default for candid photography and cinema frames wanting richer micro-grain" },
              rich_texture: { value: 6, use_when: "Linen/wool/hair/nature or soft inputs needing stronger texture synthesis" },
            },
            workflows: [
              "Inline post-SR: pass sr_scale (1 or 2) and sr_creativity (0..8) directly to POST /v1/images/generations or POST /v1/images/edits.",
              "Two-stage zero-reupload (recommended): generate first, pick best seed, then POST /v1/images/upscale with image_url='/files/<file>' and parent_id='<history_id>'.",
            ],
          },
          requestBody: {
            required: true,
            content: {
              "application/json": {
                schema: {
                  type: "object",
                  required: ["image_url"],
                  properties: {
                    image_url: {
                      type: "string",
                      description:
                        "Source image path ('/files/<name>', '/files/refs/<name>', 'asset:<id>') or data/http(s) URL",
                    },
                    scale: {
                      type: "integer",
                      enum: [1, 2, 4],
                      default: 2,
                      description: "1 = native-resolution micro-detail refinement, 2 = 2× HD upscale (recommended), 4 = 4× upscale",
                    },
                    creativity: {
                      type: "integer",
                      minimum: 0,
                      maximum: 8,
                      default: 4,
                      description: "Detail strength (0-2 conservative, 3-4 balanced, 5-6 strong texture, 7-8 max synthesis)",
                    },
                    output_format: { type: "string", enum: ["png", "jpeg", "webp"], default: "png" },
                    response_format: { type: "string", enum: ["url", "b64_json", "binary"], default: "url" },
                    parent_id: {
                      type: "string",
                      description: "Optional Studio history record ID to inherit prompt metadata cleanly",
                    },
                  },
                },
              },
              "multipart/form-data": {
                schema: {
                  type: "object",
                  properties: {
                    image: { type: "string", format: "binary", description: "Source PNG/JPEG/WebP file" },
                    image_url: { type: "string", description: "Alternative server image path or URL" },
                    scale: { type: "integer", enum: [1, 2, 4], default: 2 },
                    creativity: { type: "integer", minimum: 0, maximum: 8, default: 4 },
                    output_format: { type: "string", enum: ["png", "jpeg", "webp"], default: "png" },
                    response_format: { type: "string", enum: ["url", "b64_json", "binary"], default: "url" },
                  },
                },
              },
            },
          },
          responses: {
            "200": {
              description: "Upscaled image URL/base64 + timings + history_id (or raw binary when response_format=binary)",
            },
            "503": { description: "No Kandinsky-SR capable GPU worker is online" },
          },
        },
      },
      "/v1/images/cutout": {
        post: {
          tags: ["Images"],
          summary: "Remove background with BiRefNet_dynamic ncnn Vulkan FP16 (supports binary upload, zero-reupload JSON/URL reuse, & binary/JSON response)",
          requestBody: {
            required: true,
            content: {
              "multipart/form-data": {
                schema: {
                  type: "object",
                  properties: {
                    image: {
                      type: "string",
                      format: "binary",
                      description: "Source JPEG/PNG/WebP image file (or pass image_url for zero-reupload reuse)",
                    },
                    image_url: {
                      type: "string",
                      description: "Server reference ('/files/<name>', '/files/refs/<name>', 'asset:<id>') or data/http(s) URL",
                    },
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
              "application/json": {
                schema: {
                  type: "object",
                  required: ["image_url"],
                  properties: {
                    image_url: {
                      type: "string",
                      description: "Zero-reupload server reference ('/files/<name>', '/files/refs/<name>', 'asset:<id>'), data URL, or http(s) URL",
                    },
                    bg: { type: "string", enum: ["white", "transparent"], default: "white" },
                    output_format: { type: "string", enum: ["jpeg", "png", "webp"] },
                    response_format: { type: "string", enum: ["binary", "b64_json"] },
                    return_mask: { type: "boolean", default: false },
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
      "/api/studio-assets": {
        get: {
          tags: ["Studio Assets"],
          summary: "List or search reusable Studio Asset cards (Characters / Scenes / Props / Styles)",
          description: [
            "Query the persistent Studio Asset Hub so AI Agents can discover and reuse existing character anchors, scene plates, props, styles, and bound TTS `voiceId`s before generating new shots.",
            "",
            "### Recommended Autonomous Agent Workflow",
            "1. **Check before creating**: Call `GET /api/studio-assets?kind=character&q=<name>` to avoid duplicating an existing character.",
            "2. **Create / register anchor**: After generating a hero character/scene image via `POST /v1/images/generations` (`response_format='url'`), register it via `POST /api/studio-assets` with `imageUrl`, concise `promptSnippet`, optional cloned `voiceId`, and `tags`.",
            "3. **Reuse across shots**: Pass `asset_ids: [asset.id]` to `POST /v1/images/generations` and mention `@<asset.name>` in `prompt` (or pass `imageUrl` into `images[]` / `first_frame_url` / `ref_image_urls`), and pass `asset.voiceId` to `POST /v1/audio/speech` for locked voice consistency.",
          ].join("\n"),
          parameters: [
            {
              name: "kind",
              in: "query",
              schema: { type: "string", enum: ["character", "scene", "prop", "style"] },
              description: "Filter assets by category",
            },
            {
              name: "q",
              in: "query",
              schema: { type: "string" },
              description: "Case-insensitive substring search across name, description, promptSnippet, and tags",
            },
          ],
          responses: {
            "200": {
              description: "List of StudioAssetRecord items",
              content: {
                "application/json": {
                  schema: {
                    type: "object",
                    properties: {
                      items: {
                        type: "array",
                        items: {
                          type: "object",
                          properties: {
                            id: { type: "string" },
                            name: { type: "string", example: "林清霜" },
                            kind: { type: "string", enum: ["character", "scene", "prop", "style"] },
                            description: { type: "string" },
                            imageUrl: { type: "string", example: "/files/gen-xxx.png" },
                            extraImages: { type: "array", items: { type: "string" } },
                            voiceId: { type: ["string", "null"], example: "vivian" },
                            promptSnippet: { type: "string", example: "黑长直发、淡雅青色宋制汉服少女" },
                            tags: { type: "array", items: { type: "string" } },
                            createdAt: { type: "integer" },
                            updatedAt: { type: "integer" },
                          },
                        },
                      },
                    },
                  },
                },
              },
            },
            "401": { description: "Unauthorized" },
          },
        },
        post: {
          tags: ["Studio Assets"],
          summary: "Create or update (upsert) a Studio Asset card for @mention & cross-shot consistency",
          description:
            "Creates a new Studio Asset when `id` is omitted, or performs a partial upsert when an existing `id` is provided (omitted optional fields preserve their stored values, making it safe for Agents to attach a `voiceId`, `tags`, or `extraImages` incrementally).",
          requestBody: {
            required: true,
            content: {
              "application/json": {
                schema: {
                  type: "object",
                  properties: {
                    id: { type: "string", description: "Omit to create a new asset; provide existing ID to partially update" },
                    name: { type: "string", maxLength: 60, description: "Display name used in `@name` mentions (required on create)" },
                    kind: { type: "string", enum: ["character", "scene", "prop", "style"], default: "character" },
                    description: { type: "string", maxLength: 400 },
                    imageUrl: { type: "string", description: "Primary anchor image URL (`/files/<name>` or `/files/refs/<name>`, required on create)" },
                    extraImages: { type: "array", items: { type: "string" }, maxItems: 8, description: "Optional multi-angle reference images" },
                    voiceId: { type: ["string", "null"], description: "Optional Qwen3-TTS preset speaker or cloned voice ID from `GET /v1/audio/voices`" },
                    promptSnippet: { type: "string", maxLength: 1000, description: "Appearance/style anchor phrase automatically expanded on `@name` or `asset_ids`" },
                    tags: { type: "array", items: { type: "string" }, maxItems: 12 },
                  },
                },
              },
            },
          },
          responses: {
            "201": { description: "Created or updated `{ ok: true, item }` envelope" },
            "400": { description: "Missing required name/imageUrl or invalid JSON" },
            "401": { description: "Unauthorized" },
          },
        },
      },
      "/api/studio-assets/{id}": {
        get: {
          tags: ["Studio Assets"],
          summary: "Get a single Studio Asset card by ID",
          parameters: [{ name: "id", in: "path", required: true, schema: { type: "string" } }],
          responses: {
            "200": { description: "`{ item: StudioAssetRecord }`" },
            "404": { description: "Asset not found" },
          },
        },
        delete: {
          tags: ["Studio Assets"],
          summary: "Delete a Studio Asset card by ID",
          parameters: [{ name: "id", in: "path", required: true, schema: { type: "string" } }],
          responses: {
            "200": { description: "`{ ok: true, id }`" },
            "404": { description: "Asset not found" },
          },
        },
      },
      "/api/projects": {
        get: {
          tags: ["Projects & Storyboards"],
          summary: "List storyboard projects (optionally filtered by Series name)",
          parameters: [
            { name: "series", in: "query", schema: { type: "string" }, description: "Optional exact series name filter" },
          ],
          responses: {
            "200": { description: "List of ProjectRecord items including `series` and `shots[]`" },
          },
        },
        post: {
          tags: ["Projects & Storyboards"],
          summary: "Create or update a storyboard project and its shot list",
          description:
            "Persists multi-shot short-drama storyboards (keyframes, H3 videos, Qwen3-TTS audio, dialogue, and bound `assetIds[]`) shared across Card View, Node Flow Canvas, and Backlot Living Board.",
          requestBody: {
            required: true,
            content: {
              "application/json": {
                schema: {
                  type: "object",
                  required: ["name"],
                  properties: {
                    id: { type: "string" },
                    name: { type: "string", maxLength: 80 },
                    series: { type: "string", maxLength: 60, description: "Optional series/season grouping label" },
                    description: { type: "string", maxLength: 400 },
                    aspectRatio: { type: "string", default: "16:9" },
                    defaultModel: { type: "string", default: "qwen-image-2.1-turbo" },
                    shots: {
                      type: "array",
                      maxItems: 60,
                      items: {
                        type: "object",
                        properties: {
                          id: { type: "string" },
                          title: { type: "string" },
                          prompt: { type: "string" },
                          durationSec: { type: "number", default: 5.2 },
                          assetIds: { type: "array", items: { type: "string" } },
                          voiceId: { type: ["string", "null"] },
                          dialogue: { type: "string" },
                          firstFrameUrl: { type: ["string", "null"] },
                          videoUrl: { type: ["string", "null"] },
                          audioUrl: { type: ["string", "null"] },
                          status: { type: "string", enum: ["draft", "keyframe", "rendered"] },
                        },
                      },
                    },
                  },
                },
              },
            },
          },
          responses: {
            "201": { description: "`{ ok: true, item }`" },
            "400": { description: "Invalid payload" },
          },
        },
      },
      "/api/projects/{id}": {
        get: {
          tags: ["Projects & Storyboards"],
          summary: "Get a single storyboard project by ID",
          parameters: [{ name: "id", in: "path", required: true, schema: { type: "string" } }],
          responses: {
            "200": { description: "`{ item: ProjectRecord }`" },
            "404": { description: "Project not found" },
          },
        },
        delete: {
          tags: ["Projects & Storyboards"],
          summary: "Delete a storyboard project by ID",
          parameters: [{ name: "id", in: "path", required: true, schema: { type: "string" } }],
          responses: {
            "200": { description: "`{ ok: true, id }`" },
            "404": { description: "Project not found" },
          },
        },
      },
      "/api/recipes": {
        get: {
          tags: ["Studio Workspace"],
          summary: "List saved generation parameter recipes",
          responses: { "200": { description: "`{ items: RecipeRecord[] }`" } },
        },
        post: {
          tags: ["Studio Workspace"],
          summary: "Save or update a reusable generation recipe (model, LoRA, KSR, prompt, size)",
          requestBody: {
            required: true,
            content: {
              "application/json": {
                schema: {
                  type: "object",
                  required: ["name", "model"],
                  properties: {
                    id: { type: "string" },
                    name: { type: "string" },
                    description: { type: "string" },
                    model: { type: "string" },
                    prompt: { type: "string" },
                    negativePrompt: { type: "string" },
                    size: { type: "string", default: "1024x1024" },
                    steps: { type: ["integer", "null"] },
                    cfg: { type: ["number", "null"] },
                    loraPath: { type: ["string", "null"] },
                    loraScale: { type: ["number", "null"] },
                    srScale: { type: "integer", default: 0 },
                    srCreativity: { type: "integer", default: 4 },
                    transparent: { type: "boolean", default: false },
                  },
                },
              },
            },
          },
          responses: { "201": { description: "`{ ok: true, item }`" } },
        },
      },
      "/api/recipes/{id}": {
        delete: {
          tags: ["Studio Workspace"],
          summary: "Delete a saved recipe by ID",
          parameters: [{ name: "id", in: "path", required: true, schema: { type: "string" } }],
          responses: { "200": { description: "`{ ok: true, id }`" }, "404": { description: "Not found" } },
        },
      },
      "/api/boards": {
        get: {
          tags: ["Studio Workspace"],
          summary: "List Gallery collection boards",
          responses: { "200": { description: "`{ items: BoardRecord[] }`" } },
        },
        post: {
          tags: ["Studio Workspace"],
          summary: "Create a Gallery board",
          requestBody: {
            required: true,
            content: {
              "application/json": {
                schema: {
                  type: "object",
                  required: ["name"],
                  properties: {
                    name: { type: "string" },
                    color: { type: "string", default: "#4F6EF7" },
                  },
                },
              },
            },
          },
          responses: { "201": { description: "`{ ok: true, item }`" } },
        },
      },
      "/api/boards/{boardId}/items": {
        post: {
          tags: ["Studio Workspace"],
          summary: "Add a generation history record to a Gallery board",
          parameters: [{ name: "boardId", in: "path", required: true, schema: { type: "string" } }],
          requestBody: {
            required: true,
            content: {
              "application/json": {
                schema: {
                  type: "object",
                  required: ["generationId"],
                  properties: { generationId: { type: "string" } },
                },
              },
            },
          },
          responses: { "200": { description: "`{ ok: true }`" } },
        },
      },
      "/api/lora-overrides": {
        get: {
          tags: ["Studio Workspace"],
          summary: "List user/Agent custom LoRA covers, default scales, notes, and trigger words",
          responses: { "200": { description: "`{ items: LoraOverrideRecord[] }`" } },
        },
        post: {
          tags: ["Studio Workspace"],
          summary: "Upsert custom cover URL, preferred scale, notes, or trigger words for a LoRA file",
          requestBody: {
            required: true,
            content: {
              "application/json": {
                schema: {
                  type: "object",
                  required: ["loraId"],
                  properties: {
                    loraId: { type: "string", example: "lenovo.safetensors" },
                    coverUrl: { type: ["string", "null"], example: "/files/sample.png" },
                    customScale: { type: ["number", "null"], example: 0.85 },
                    notes: { type: "string" },
                    triggerWords: { type: "array", items: { type: "string" } },
                  },
                },
              },
            },
          },
          responses: { "200": { description: "`{ ok: true, item }`" } },
        },
      },
      "/v1/faces": {
        get: {
          tags: ["Face Bank"],
          summary: "List registered dual-core Face Identities (supports ?prefix= and ?asset_id=)",
          responses: { "200": { description: "List of saved face identities with anchor thumbnails & consistency scores" } },
        },
        post: {
          tags: ["Face Bank"],
          summary: "Register or update a Face Identity from 1-8 anchor photos (SCRFD-10G + LVFace-B ViT + glintr100 CNN)",
          requestBody: {
            required: true,
            content: {
              "application/json": {
                schema: {
                  type: "object",
                  required: ["name", "images"],
                  properties: {
                    id: { type: "string", description: "Optional stable ID (e.g. studio_model_a)" },
                    name: { type: "string" },
                    description: { type: "string" },
                    asset_id: { type: "string" },
                    overwrite: { type: "boolean", default: false },
                    images: { type: "array", items: { type: "string" }, description: "1-8 anchor image URLs, /files/refs/... paths, or data URLs" },
                  },
                },
              },
            },
          },
          responses: { "201": { description: "Registered face identity record" } },
        },
      },
      "/v1/faces/{id}": {
        get: {
          tags: ["Face Bank"],
          summary: "Get a single saved Face Identity by ID",
          parameters: [{ name: "id", in: "path", required: true, schema: { type: "string" } }],
          responses: { "200": { description: "Face identity record" }, "404": { description: "Not found" } },
        },
        patch: {
          tags: ["Face Bank"],
          summary: "Update face identity metadata or add/remove anchor images and recompute dual-core centroids",
          parameters: [{ name: "id", in: "path", required: true, schema: { type: "string" } }],
          responses: { "200": { description: "Updated face identity record" }, "404": { description: "Not found" } },
        },
        delete: {
          tags: ["Face Bank"],
          summary: "Delete a saved Face Identity",
          parameters: [{ name: "id", in: "path", required: true, schema: { type: "string" } }],
          responses: { "200": { description: "`{ ok: true, id }`" } },
        },
      },
      "/v1/faces/detect": {
        post: {
          tags: ["Face Bank"],
          summary: "Stateless face detection, 5-point landmarks, head-height ratio, and optional dual-core embeddings",
          requestBody: {
            required: true,
            content: {
              "application/json": {
                schema: {
                  type: "object",
                  required: ["image"],
                  properties: {
                    image: { type: "string" },
                    include_embeddings: { type: "boolean", default: false },
                    score_threshold: { type: "number", default: 0.5 },
                    max_faces: { type: "integer", default: 16 },
                  },
                },
              },
            },
          },
          responses: { "200": { description: "Detected face bounding boxes, ratios, landmarks, and quality norms" } },
        },
      },
      "/v1/faces/verify": {
        post: {
          tags: ["Face Bank"],
          summary: "Dual-core cross-architecture Face Identity Gate (LVFace-B ViT + glintr100 CNN consensus)",
          requestBody: {
            required: true,
            content: {
              "application/json": {
                schema: {
                  type: "object",
                  required: ["image"],
                  properties: {
                    image: { type: "string" },
                    face_id: { type: "string", description: "Registered face_id from /v1/faces" },
                    reference_images: { type: "array", items: { type: "string" }, description: "Alternative ad-hoc anchor images when face_id is omitted" },
                    threshold: { type: "number", default: 0.72 },
                    vit_floor: { type: "number", default: 0.60 },
                    cnn_floor: { type: "number", default: 0.76 },
                    expected_faces: { type: "integer", default: 1 },
                    min_face_ratio: { type: "number", default: 0.05 },
                    max_face_ratio: { type: "number", default: 0.38 },
                    match_mode: {
                      type: "string",
                      enum: ["best", "centroid", "max_anchor"],
                      default: "best",
                      description: "Matching strategy: 'best' passes if either multi-anchor centroid OR any single paired anchor meets threshold & both floors (ideal for multi-hairstyle/multi-pose anchors); 'centroid' evaluates centroid only; 'max_anchor' evaluates best single paired anchor only.",
                    },
                  },
                },
              },
            },
          },
          responses: { "200": { description: "Pass/fail verification result with centroid & paired best-anchor vit/cnn/fused scores, matched_via, and fail_reasons" } },
        },
      },
      "/v1/faces/search": {
        post: {
          tags: ["Face Bank"],
          summary: "Identify top-K matching registered faces for a query image (supports match_mode: best | centroid | max_anchor)",
          responses: { "200": { description: "Ranked matching face identities" } },
        },
      },
      "/v1/vision/extract-contract": {
        post: {
          tags: ["Vision QA"],
          summary: "Extract a garment-agnostic structural verification contract (GarmentContract) from reference product photos",
          responses: { "200": { description: "Structured GarmentContract JSON" } },
        },
      },
      "/v1/vision/verify": {
        post: {
          tags: ["Vision QA"],
          summary: "Compare a generated candidate image against reference product photos & GarmentContract with self-healing corrective_prompt_patch",
          responses: { "200": { description: "Structured QC report with pass/fail, scores, failed_critical, and corrective_prompt_patch" } },
        },
      },
    },
  };
}
