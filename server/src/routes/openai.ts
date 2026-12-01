import { resolveModelPreset, type ModelPreset, type ServerConfig } from "../config";
import type { HistoryStore } from "../history";
import type { NativeQwenEngine } from "../types";
import {
  errorResponse,
  jsonResponse,
  parseSize,
  resolveImageInputToBuffer,
  resolveSafeLoraPath,
  saveGeneratedImage,
  validateSteps,
} from "../utils";

type EngineResolver = (preset: ModelPreset) => NativeQwenEngine;

interface OpenAIGenerateBody {
  model?: string;
  prompt?: string;
  negative_prompt?: string;
  n?: number;
  size?: string;
  response_format?: "b64_json" | "url";
  output_format?: "png" | "jpeg" | "webp";
  seed?: number;
  steps?: number;
  guidance_scale?: number;
  lora_path?: string;
  lora_scale?: number;
  /** Optional 1..10 reference images (data URL, base64, or http(s) URL) for multi-image editing */
  images?: string[];
  /** Optional single reference image alias */
  image?: string;
}

export async function handleOpenAIGenerations(
  req: Request,
  getEngine: EngineResolver,
  cfg: ServerConfig,
  history: HistoryStore
): Promise<Response> {
  let body: OpenAIGenerateBody;
  try {
    body = (await req.json()) as OpenAIGenerateBody;
  } catch {
    return errorResponse("Invalid JSON request body", 400);
  }

  if (!body.prompt || typeof body.prompt !== "string" || !body.prompt.trim()) {
    return errorResponse("Missing required field: prompt", 400);
  }

  const preset = resolveModelPreset(cfg, body.model);
  const engine = getEngine(preset);

  if (engine.status().queuedJobs >= cfg.maxQueueDepth) {
    return errorResponse("Server busy: GPU inference queue is full, please retry shortly", 429, "rate_limit_error");
  }

  const rawRefInputs: string[] = [];
  if (Array.isArray(body.images)) {
    for (const item of body.images) {
      if (typeof item === "string" && item.trim()) rawRefInputs.push(item);
    }
  }
  if (typeof body.image === "string" && body.image.trim()) {
    rawRefInputs.push(body.image);
  }
  if (rawRefInputs.length > 10) {
    return errorResponse("Maximum 10 reference images supported", 400);
  }

  const refBuffers: Buffer[] = [];
  try {
    for (const item of rawRefInputs) {
      refBuffers.push(
        await resolveImageInputToBuffer(item, {
          allowLocalFiles: cfg.allowLocalRefFiles,
          allowRemoteUrls: cfg.allowRemoteRefUrls,
        })
      );
    }
  } catch (e) {
    return errorResponse(e instanceof Error ? e.message : String(e), 400);
  }

  const isEdit = refBuffers.length > 0;
  let width: number;
  let height: number;
  let steps: number | undefined;
  let loraPath: string | undefined;
  let loraScale: number | undefined;
  try {
    ({ width, height } = parseSize(body.size, isEdit));
    steps = validateSteps(body.steps ?? preset.defaultSteps, preset.isTurboModel);
    loraPath = body.lora_path
      ? resolveSafeLoraPath(body.lora_path, cfg.loraDir)
      : preset.defaultLoraPath;
    loraScale = body.lora_scale ?? preset.defaultLoraScale;
  } catch (e) {
    return errorResponse(e instanceof Error ? e.message : String(e), 400);
  }

  const n = Math.max(1, Math.min(8, Number(body.n ?? 1)));
  const responseFormat = body.response_format ?? "b64_json";
  const outputFormat = body.output_format ?? "png";

  const refFiles = isEdit ? history.saveRefBuffers(refBuffers) : [];
  const jobId = history.startJob({
    source: req.headers.get("x-client-source") === "studio" ? "studio" : isEdit ? "openai_edit" : "openai_gen",
    model: preset.id,
    backend: cfg.backend,
    prompt: body.prompt,
    negativePrompt: body.negative_prompt,
    width,
    height,
    steps,
    seed: body.seed,
    batch: n,
    refCount: refBuffers.length,
    refFiles,
  });

  let result;
  try {
    result = await engine.generate({
      prompt: body.prompt,
      negativePrompt: body.negative_prompt,
      guidanceScale: body.guidance_scale,
      width,
      height,
      steps,
      batch: n,
      seed: body.seed,
      outputFormat,
      loraPath,
      loraScale,
      refImageBuffers: isEdit ? refBuffers : undefined,
    });
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    history.failJob(jobId, msg);
    throw err;
  }

  const savedUrls = result.images.map((img) =>
    saveGeneratedImage(cfg.staticDir, cfg.publicBaseUrl, img.data, outputFormat)
  );
  history.completeJob(
    jobId,
    savedUrls.map((u) => u.slice(u.lastIndexOf("/") + 1)),
    result.timings
  );

  const data = result.images.map((img, idx) => {
    if (responseFormat === "url") {
      return {
        url: savedUrls[idx],
        revised_prompt: body.prompt,
      };
    }
    return {
      b64_json: img.data.toString("base64"),
      revised_prompt: body.prompt,
    };
  });

  return jsonResponse(
    {
      created: Math.floor(Date.now() / 1000),
      data,
      usage: {
        timings_ms: result.timings,
        backend: result.backend,
      },
    },
    200,
    {
      "X-Inference-Total-Ms": String(Math.round(result.timings.totalMs)),
      "X-Inference-Backend": result.backend,
      "X-History-Id": jobId,
    }
  );
}

export async function handleOpenAIEdits(
  req: Request,
  getEngine: EngineResolver,
  cfg: ServerConfig,
  history: HistoryStore
): Promise<Response> {
  let form: FormData;
  try {
    form = await req.formData();
  } catch {
    return errorResponse("Expected multipart/form-data for /v1/images/edits", 400);
  }

  const prompt = String(form.get("prompt") ?? "").trim();
  if (!prompt) {
    return errorResponse("Missing required form field: prompt", 400);
  }

  const requestedModel = form.get("model") ? String(form.get("model")) : undefined;
  const preset = resolveModelPreset(cfg, requestedModel);
  const engine = getEngine(preset);

  const imageEntries = [...form.getAll("image"), ...form.getAll("image[]")];
  const refBuffers: Buffer[] = [];
  for (const entry of imageEntries) {
    if (entry instanceof Blob) {
      refBuffers.push(Buffer.from(await entry.arrayBuffer()));
    }
  }
  if (refBuffers.length === 0) {
    return errorResponse("At least one 'image' file is required for editing", 400);
  }
  if (refBuffers.length > 10) {
    return errorResponse("Maximum 10 reference images supported", 400);
  }

  if (engine.status().queuedJobs >= cfg.maxQueueDepth) {
    return errorResponse("Server busy: GPU inference queue is full, please retry shortly", 429, "rate_limit_error");
  }

  const sizeStr = form.get("size") ? String(form.get("size")) : undefined;
  let width: number;
  let height: number;
  let steps: number | undefined;
  try {
    ({ width, height } = parseSize(sizeStr, true));
    const reqSteps = form.get("steps") ? Number(form.get("steps")) : undefined;
    steps = validateSteps(reqSteps ?? preset.defaultSteps, preset.isTurboModel);
  } catch (e) {
    return errorResponse(e instanceof Error ? e.message : String(e), 400);
  }
  const n = Math.max(1, Math.min(8, Number(form.get("n") ?? 1)));
  const responseFormat = (form.get("response_format") ? String(form.get("response_format")) : "b64_json") as
    | "b64_json"
    | "url";
  const outputFormat = (form.get("output_format") ? String(form.get("output_format")) : "png") as
    | "png"
    | "jpeg"
    | "webp";
  const seedVal = form.get("seed") ? Number(form.get("seed")) : undefined;
  const negVal = form.get("negative_prompt") ? String(form.get("negative_prompt")) : undefined;
  const guidanceVal = form.get("guidance_scale") ? Number(form.get("guidance_scale")) : undefined;
  const loraPath = form.get("lora_path")
    ? resolveSafeLoraPath(String(form.get("lora_path")), cfg.loraDir)
    : preset.defaultLoraPath;
  const loraScale = form.get("lora_scale") ? Number(form.get("lora_scale")) : preset.defaultLoraScale;

  const refFiles = history.saveRefBuffers(refBuffers);
  const jobId = history.startJob({
    source: req.headers.get("x-client-source") === "studio" ? "studio" : "openai_edit",
    model: preset.id,
    backend: cfg.backend,
    prompt,
    negativePrompt: negVal,
    width,
    height,
    steps,
    seed: seedVal,
    batch: n,
    refCount: refBuffers.length,
    refFiles,
  });

  let result;
  try {
    result = await engine.generate({
      prompt,
      negativePrompt: negVal,
      guidanceScale: guidanceVal,
      width,
      height,
      steps,
      batch: n,
      seed: seedVal,
      outputFormat,
      loraPath,
      loraScale,
      refImageBuffers: refBuffers,
    });
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    history.failJob(jobId, msg);
    throw err;
  }

  const savedUrls = result.images.map((img) =>
    saveGeneratedImage(cfg.staticDir, cfg.publicBaseUrl, img.data, outputFormat)
  );
  history.completeJob(
    jobId,
    savedUrls.map((u) => u.slice(u.lastIndexOf("/") + 1)),
    result.timings
  );

  const data = result.images.map((img, idx) => {
    if (responseFormat === "url") {
      return {
        url: savedUrls[idx],
      };
    }
    return {
      b64_json: img.data.toString("base64"),
    };
  });

  return jsonResponse(
    {
      created: Math.floor(Date.now() / 1000),
      data,
      usage: {
        timings_ms: result.timings,
        backend: result.backend,
      },
    },
    200,
    {
      "X-Inference-Total-Ms": String(Math.round(result.timings.totalMs)),
      "X-Inference-Backend": result.backend,
      "X-History-Id": jobId,
    }
  );
}
