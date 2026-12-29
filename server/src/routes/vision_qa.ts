import { loadDeepSeekSettings } from "../optimizer";
import type { ServerConfig } from "../config";
import type { RotatingLogger } from "../logger";
import { errorResponse, jsonResponse, resolveImageInputToBuffer } from "../utils";

export interface GarmentFeatureCheck {
  id: string;
  aspect: string;
  expected_from_ref: string;
  must_avoid: string;
  severity: "critical" | "major";
}

export interface GarmentContract {
  category: string;
  objective_color: string;
  fabric_texture: string;
  recommended_wear_modes: string[];
  feature_checks: GarmentFeatureCheck[];
}

interface VlmMessageContent {
  type: "text" | "image_url";
  text?: string;
  image_url?: { url: string };
}

function bufferToDataUrl(buf: Buffer): string {
  const isPng = buf.length >= 4 && buf[0] === 0x89 && buf[1] === 0x50 && buf[2] === 0x4e && buf[3] === 0x47;
  const isWebp = buf.length >= 12 && buf.subarray(0, 4).toString("ascii") === "RIFF" && buf.subarray(8, 12).toString("ascii") === "WEBP";
  const mime = isPng ? "image/png" : isWebp ? "image/webp" : "image/jpeg";
  return `data:${mime};base64,${buf.toString("base64")}`;
}

function extractJsonObject(raw: string): Record<string, unknown> {
  const trimmed = raw.trim();
  const fenced = trimmed.match(/```(?:json)?\s*([\s\S]*?)```/i);
  const candidate = fenced ? fenced[1].trim() : trimmed;
  const start = candidate.indexOf("{");
  const end = candidate.lastIndexOf("}");
  if (start < 0 || end <= start) {
    throw new Error(`VLM returned non-JSON output: ${trimmed.slice(0, 240)}`);
  }
  return JSON.parse(candidate.slice(start, end + 1)) as Record<string, unknown>;
}

async function callStudioVlm(
  systemPrompt: string,
  userParts: VlmMessageContent[],
  modelOverride?: string
): Promise<{ json: Record<string, unknown>; model: string }> {
  const settings = loadDeepSeekSettings();
  // Never accept caller-supplied baseUrl/apiKey to prevent SSRF against internal network targets.
  const apiKey = (settings?.apiKey || "").trim();
  const baseUrl = (settings?.baseUrl || "").replace(/\/+$/, "");
  const model = (modelOverride?.trim() || settings?.model || "deepseek-flash").trim();

  if (!apiKey || !baseUrl) {
    throw new Error("VLM not configured: set DEEPSEEK_API_KEY / DEEPSEEK_API_BASEURL in Studio Settings");
  }

  const endpoint = baseUrl.endsWith("/chat/completions") ? baseUrl : `${baseUrl}/chat/completions`;
  const resp = await fetch(endpoint, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${apiKey}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      model,
      temperature: 0.1,
      max_tokens: 2048,
      messages: [
        { role: "system", content: systemPrompt },
        { role: "user", content: userParts },
      ],
    }),
    signal: AbortSignal.timeout(90_000),
  });

  if (!resp.ok) {
    const errText = await resp.text();
    throw new Error(`VLM API HTTP ${resp.status}: ${errText.slice(0, 300)}`);
  }

  const data = (await resp.json()) as {
    choices?: Array<{ message?: { content?: string } }>;
    error?: { message?: string };
  };
  if (data.error?.message) {
    throw new Error(`VLM API error: ${data.error.message}`);
  }
  const content = data.choices?.[0]?.message?.content ?? "";
  if (!content.trim()) {
    throw new Error("VLM returned empty response");
  }
  return { json: extractJsonObject(content), model };
}

const EXTRACT_CONTRACT_SYSTEM = `You are a senior luxury fashion technical pattern-maker and commercial QC director.
Inspect the supplied real product reference image(s) of ANY garment or fashion item (coat, jacket, down puffer, knitwear, shirt, dress, skirt, trousers, bag, etc.) and output a strictly grounded JSON verification contract.

Rules:
- NEVER assume or invent features not visible in the reference image(s).
- Observe exact physical structure: front closure type and EXACT countable hardware (e.g., exact button rows x columns if buttons exist, zipper vs hidden placket, pullover with no closure), collar/lapel shape and stitching, pocket placement and symmetry, sleeve/cuff finish, presence or ABSENCE of belts/hoods/drawstrings, silhouette length, and objective visual color tone (ignore misleading marketing names and describe what the eye actually sees).
- Output ONLY valid JSON matching this schema:
{
  "category": "string (e.g. double-breasted cashmere coat / puffer jacket / crew-neck knit / tailored trousers)",
  "objective_color": "string (objective visual color description in Chinese)",
  "fabric_texture": "string (objective surface texture/weave/luster description in Chinese)",
  "recommended_wear_modes": ["string", "..."],
  "feature_checks": [
    {
      "id": "snake_case_id",
      "aspect": "short Chinese label",
      "expected_from_ref": "precise physical fact observable in the reference image (in Chinese)",
      "must_avoid": "most likely generative drift to reject (in Chinese)",
      "severity": "critical or major"
    }
  ]
}
Include 4 to 7 high-signal feature_checks that truly distinguish 1:1 fidelity for THIS specific item.`;

const VERIFY_CANDIDATE_SYSTEM = `You are a strict commercial luxury fashion QC inspector performing automated pass/fail verification.
You will receive:
1. One or more REAL REFERENCE product photos (primary item + optional companion/innerwear item).
2. A GENERATED CANDIDATE fashion photograph.
3. A dynamic GarmentContract (or infer key structural features directly from the reference photos if omitted) and the intended wear mode / styling requirements.

Evaluate the candidate strictly across THREE universal dimensions (never hardcode assumptions outside the reference photos):
1. garment_fidelity (0-100): Does the generated garment match the real reference photo(s) 1:1 on EVERY observable structural fact (exact closure/button count & alignment if applicable, lapel/collar, pockets, sleeves/cuffs, hem length, belt presence/absence, objective color without drift, prints/quilting)?
2. anatomy_posture (0-100): Is the model's posture upright and graceful (zero hunching, slouching, or forward neck poke)? Are head-to-shoulder/body proportions natural (not big-head/narrow-shoulder)? Are hands, fingers, limbs, and background geometry physically realistic with zero extra limbs/artifacts?
3. styling_compliance (0-100): Does the candidate satisfy the requested wear mode (e.g., open vs buttoned) and clearly display any supplied companion/innerwear item accurately?

Output ONLY valid JSON:
{
  "passed": true/false,
  "overall_score": 0-100,
  "garment_fidelity_score": 0-100,
  "anatomy_posture_score": 0-100,
  "styling_compliance_score": 0-100,
  "checks": [
    {
      "id": "string",
      "aspect": "string",
      "passed": true/false,
      "severity": "critical or major",
      "observed": "concise Chinese observation of what the candidate actually rendered",
      "expected": "concise Chinese expectation from the reference"
    }
  ],
  "failed_critical": ["concise Chinese failure summaries"],
  "corrective_prompt_patch": "If passed is false, write 1-2 concise affirmative Chinese prompt sentences that directly fix every failed item for the next generation retry; if passed is true, return empty string."
}
Set passed=false if ANY critical check fails, or garment_fidelity_score < 82, or anatomy_posture_score < 80, or styling_compliance_score < 80.`;

export async function handleExtractGarmentContract(
  req: Request,
  cfg: ServerConfig,
  logger?: RotatingLogger
): Promise<Response> {
  let body: Record<string, unknown>;
  try {
    body = (await req.json()) as Record<string, unknown>;
  } catch {
    return errorResponse("Invalid JSON body for /v1/vision/extract-contract", 400);
  }

  const refs: string[] = [];
  if (Array.isArray(body.reference_images)) {
    for (const r of body.reference_images) if (typeof r === "string" && r.trim()) refs.push(r.trim());
  } else if (Array.isArray(body.images)) {
    for (const r of body.images) if (typeof r === "string" && r.trim()) refs.push(r.trim());
  } else if (typeof body.image === "string" && body.image.trim()) {
    refs.push(body.image.trim());
  } else if (typeof body.image_url === "string" && body.image_url.trim()) {
    refs.push(body.image_url.trim());
  }
  if (refs.length === 0) {
    return errorResponse("Missing required field: reference_images (or images / image / image_url)", 400);
  }

  const parts: VlmMessageContent[] = [];
  try {
    for (let i = 0; i < refs.length; i++) {
      const buf = await resolveImageInputToBuffer(refs[i], {
        allowLocalFiles: cfg.allowLocalRefFiles,
        localRefRoot: cfg.localRefRoot,
        allowRemoteUrls: cfg.allowRemoteRefUrls,
        staticDir: cfg.staticDir,
        dataDir: cfg.dataDir,
        publicBaseUrl: cfg.publicBaseUrl,
        canAccessStaticFile: cfg.requestScope?.canAccessMedia,
      });
      parts.push({ type: "text", text: `Reference image #${i + 1}:` });
      parts.push({ type: "image_url", image_url: { url: bufferToDataUrl(buf) } });
    }
  } catch (err) {
    return errorResponse(err instanceof Error ? err.message : String(err), 400);
  }

  const metaLines: string[] = [];
  const skuCode =
    typeof body.sku_code === "string" && body.sku_code.trim()
      ? body.sku_code.trim()
      : typeof body.sku === "string" && body.sku.trim()
        ? body.sku.trim()
        : "";
  if (skuCode) metaLines.push(`SKU: ${skuCode}`);
  if (typeof body.item_title === "string" && body.item_title.trim()) metaLines.push(`Title: ${body.item_title.trim()}`);
  if (typeof body.color_name === "string" && body.color_name.trim()) metaLines.push(`Merchant color label: ${body.color_name.trim()}`);
  const extraNotes =
    typeof body.extra_notes === "string" && body.extra_notes.trim()
      ? body.extra_notes.trim()
      : typeof body.notes === "string" && body.notes.trim()
        ? body.notes.trim()
        : "";
  if (extraNotes) metaLines.push(`Operator notes: ${extraNotes}`);
  parts.push({
    type: "text",
    text: metaLines.length > 0
      ? `Extract the GarmentContract JSON strictly from the visual facts in the reference photo(s).\n${metaLines.join("\n")}`
      : "Extract the GarmentContract JSON strictly from the visual facts in the reference photo(s).",
  });

  const t0 = performance.now();
  try {
    const modelOverride = typeof body.vlm_model === "string" ? body.vlm_model : undefined;
    const { json, model } = await callStudioVlm(EXTRACT_CONTRACT_SYSTEM, parts, modelOverride);
    const elapsedMs = Math.round(performance.now() - t0);
    logger?.info("vision_qa", "extracted garment contract", { model, elapsedMs, refs: refs.length });
    return jsonResponse({
      model,
      elapsed_ms: elapsedMs,
      contract: json,
    });
  } catch (err) {
    return errorResponse(err instanceof Error ? err.message : String(err), 502, "upstream_vlm_error");
  }
}

export async function handleVerifyCandidateVisual(
  req: Request,
  cfg: ServerConfig,
  logger?: RotatingLogger
): Promise<Response> {
  let body: Record<string, unknown>;
  try {
    body = (await req.json()) as Record<string, unknown>;
  } catch {
    return errorResponse("Invalid JSON body for /v1/vision/verify", 400);
  }

  const candidateRef =
    typeof body.candidate_image === "string" && body.candidate_image.trim()
      ? body.candidate_image.trim()
      : typeof body.image === "string" && body.image.trim()
        ? body.image.trim()
        : "";
  if (!candidateRef) {
    return errorResponse("Missing required field: candidate_image", 400);
  }

  const primaryRefs: string[] = [];
  if (Array.isArray(body.reference_images)) {
    for (const r of body.reference_images) if (typeof r === "string" && r.trim()) primaryRefs.push(r.trim());
  }
  const companionRefs: string[] = [];
  if (Array.isArray(body.companion_images)) {
    for (const r of body.companion_images) if (typeof r === "string" && r.trim()) companionRefs.push(r.trim());
  }
  if (primaryRefs.length === 0) {
    return errorResponse("Missing required field: reference_images (at least 1 real garment photo)", 400);
  }

  const resolveOpts = {
    allowLocalFiles: cfg.allowLocalRefFiles,
    localRefRoot: cfg.localRefRoot,
    allowRemoteUrls: cfg.allowRemoteRefUrls,
    staticDir: cfg.staticDir,
    dataDir: cfg.dataDir,
    publicBaseUrl: cfg.publicBaseUrl,
    canAccessStaticFile: cfg.requestScope?.canAccessMedia,
  };

  const parts: VlmMessageContent[] = [];
  try {
    for (let i = 0; i < primaryRefs.length; i++) {
      const buf = await resolveImageInputToBuffer(primaryRefs[i], resolveOpts);
      parts.push({ type: "text", text: `PRIMARY REAL GARMENT REFERENCE #${i + 1}:` });
      parts.push({ type: "image_url", image_url: { url: bufferToDataUrl(buf) } });
    }
    for (let i = 0; i < companionRefs.length; i++) {
      const buf = await resolveImageInputToBuffer(companionRefs[i], resolveOpts);
      parts.push({ type: "text", text: `COMPANION / INNERWEAR REAL REFERENCE #${i + 1}:` });
      parts.push({ type: "image_url", image_url: { url: bufferToDataUrl(buf) } });
    }
    const candBuf = await resolveImageInputToBuffer(candidateRef, resolveOpts);
    parts.push({ type: "text", text: "GENERATED CANDIDATE IMAGE TO INSPECT:" });
    parts.push({ type: "image_url", image_url: { url: bufferToDataUrl(candBuf) } });
  } catch (err) {
    return errorResponse(err instanceof Error ? err.message : String(err), 400);
  }

  const instructions: string[] = [];
  const contractObj = body.contract ?? body.garment_contract;
  if (contractObj) {
    instructions.push(`GarmentContract:\n${JSON.stringify(contractObj, null, 2)}`);
  }
  if (typeof body.wear_mode === "string" && body.wear_mode.trim()) {
    instructions.push(`Requested wear_mode: ${body.wear_mode.trim()}`);
  }
  const stylingReq =
    typeof body.styling_requirements === "string" && body.styling_requirements.trim()
      ? body.styling_requirements.trim()
      : typeof body.styling_goal === "string" && body.styling_goal.trim()
        ? body.styling_goal.trim()
        : "";
  if (stylingReq) {
    instructions.push(`Styling requirements: ${stylingReq}`);
  }
  instructions.push("Return ONLY the strict JSON QC report comparing the generated candidate against the real reference photo(s).");
  parts.push({ type: "text", text: instructions.join("\n\n") });

  const t0 = performance.now();
  try {
    const modelOverride = typeof body.vlm_model === "string" ? body.vlm_model : undefined;
    const { json, model } = await callStudioVlm(VERIFY_CANDIDATE_SYSTEM, parts, modelOverride);
    const elapsedMs = Math.round(performance.now() - t0);
    logger?.info("vision_qa", "verified candidate image", {
      model,
      elapsedMs,
      passed: Boolean(json.passed),
      overall: json.overall_score,
    });
    return jsonResponse({
      model,
      elapsed_ms: elapsedMs,
      ...json,
    });
  } catch (err) {
    return errorResponse(err instanceof Error ? err.message : String(err), 502, "upstream_vlm_error");
  }
}
