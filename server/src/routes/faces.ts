import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import type { ServerConfig } from "../config";
import type { RotatingLogger } from "../logger";
import type { FaceDetectOptions, FaceDetectResult } from "../types";
import { errorResponse, jsonResponse, resolveImageInputToBuffer } from "../utils";

export type FaceRunner = (options: FaceDetectOptions) => Promise<FaceDetectResult>;
export type FaceMatchMode = "best" | "centroid" | "max_anchor";
export type FaceMatchedVia = "both" | "centroid" | "anchor" | "none";

export interface SavedFaceRecord {
  id: string;
  name: string;
  description?: string;
  assetId?: string;
  packId: string;
  anchorUrls: string[];
  anchorCount: number;
  hasVit: boolean;
  hasCnn: boolean;
  vitAnchorConsistency?: number;
  cnnAnchorConsistency?: number;
  embeddingFile: string;
  createdAt: string;
  updatedAt: string;
}

interface StoredFaceEmbeddings {
  packId: string;
  vitCentroid: number[] | null;
  vitAnchors: number[][];
  cnnCentroid: number[] | null;
  cnnAnchors: number[][];
}

const SAFE_FACE_ID_RE = /^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$/;
const DEFAULT_VIT_WEIGHT = 0.55;
const DEFAULT_CNN_WEIGHT = 0.45;
const DEFAULT_FUSED_THRESHOLD = 0.72;
const DEFAULT_VIT_FLOOR = 0.60;
const DEFAULT_CNN_FLOOR = 0.76;
const DEFAULT_MIN_FACE_RATIO = 0.05;
const DEFAULT_MAX_FACE_RATIO = 0.38;

// In-process async mutex serializing read-modify-write mutations to faces.json.
let facesWriteTail: Promise<void> = Promise.resolve();
async function withFacesIndexLock<T>(fn: () => Promise<T> | T): Promise<T> {
  const prev = facesWriteTail;
  let release!: () => void;
  facesWriteTail = new Promise<void>((resolve) => {
    release = resolve;
  });
  await prev;
  try {
    return await fn();
  } finally {
    release();
  }
}

function parseBoundedNumber(
  raw: unknown,
  fallback: number,
  min: number,
  max: number,
  fieldName: string
): { value: number } | { error: string } {
  if (raw === undefined || raw === null || raw === "") {
    return { value: fallback };
  }
  const n = Number(raw);
  if (!Number.isFinite(n) || n < min || n > max) {
    return { error: `Invalid numeric parameter '${fieldName}': expected finite number in [${min}, ${max}]` };
  }
  return { value: n };
}

function parseMatchMode(raw: unknown): { value: FaceMatchMode } | { error: string } {
  if (raw === undefined || raw === null || raw === "") {
    return { value: "best" };
  }
  if (typeof raw === "string") {
    const norm = raw.trim().toLowerCase();
    if (norm === "best" || norm === "centroid" || norm === "max_anchor") {
      return { value: norm };
    }
  }
  return { error: "Invalid parameter 'match_mode': expected one of 'best', 'centroid', 'max_anchor'" };
}

function tenantSafeDirKey(ownerId: string): string {
  return crypto.createHash("sha256").update(ownerId, "utf8").digest("hex").slice(0, 16);
}

function facesDir(cfg: ServerConfig): string {
  const ownerId = cfg.requestScope?.ownerId;
  const dir =
    ownerId && ownerId !== "admin"
      ? path.join(path.dirname(cfg.staticDir), "faces", "tenants", tenantSafeDirKey(ownerId))
      : path.join(path.dirname(cfg.staticDir), "faces");
  fs.mkdirSync(dir, { recursive: true });
  return dir;
}

export function purgeFacesForOwner(cfg: ServerConfig, ownerId: string): void {
  if (!ownerId || ownerId === "admin") return;
  const dir = path.join(path.dirname(cfg.staticDir), "faces", "tenants", tenantSafeDirKey(ownerId));
  try {
    fs.rmSync(dir, { recursive: true, force: true });
  } catch {
    // ignore cleanup error
  }
}

function facesIndexPath(cfg: ServerConfig): string {
  return path.join(facesDir(cfg), "faces.json");
}

export function loadSavedFaces(cfg: ServerConfig): SavedFaceRecord[] {
  const idxPath = facesIndexPath(cfg);
  if (!fs.existsSync(idxPath)) return [];
  try {
    const parsed = JSON.parse(fs.readFileSync(idxPath, "utf8"));
    return Array.isArray(parsed) ? (parsed as SavedFaceRecord[]) : [];
  } catch {
    return [];
  }
}

function saveSavedFaces(cfg: ServerConfig, list: SavedFaceRecord[]): void {
  const idxPath = facesIndexPath(cfg);
  const tmp = `${idxPath}.tmp`;
  fs.writeFileSync(tmp, `${JSON.stringify(list, null, 2)}\n`, "utf8");
  fs.renameSync(tmp, idxPath);
}

function findSavedFace(cfg: ServerConfig, id: string): SavedFaceRecord | undefined {
  const needle = id.trim().toLowerCase();
  return loadSavedFaces(cfg).find((f) => f.id.toLowerCase() === needle);
}

function loadFaceEmbeddings(cfg: ServerConfig, record: SavedFaceRecord): StoredFaceEmbeddings | null {
  const embPath = path.join(facesDir(cfg), path.basename(record.embeddingFile));
  if (!fs.existsSync(embPath)) return null;
  try {
    return JSON.parse(fs.readFileSync(embPath, "utf8")) as StoredFaceEmbeddings;
  } catch {
    return null;
  }
}

function saveFaceEmbeddings(cfg: ServerConfig, filename: string, data: StoredFaceEmbeddings): void {
  const embPath = path.join(facesDir(cfg), path.basename(filename));
  const tmp = `${embPath}.tmp`;
  fs.writeFileSync(tmp, JSON.stringify(data), "utf8");
  fs.renameSync(tmp, embPath);
}

function dot(a: number[], b: number[]): number {
  const len = Math.min(a.length, b.length);
  let sum = 0;
  for (let i = 0; i < len; i++) {
    sum += a[i] * b[i];
  }
  return sum;
}

function normalizeVec(v: number[]): number[] {
  const norm = Math.sqrt(dot(v, v));
  if (norm <= 1e-12) return v.slice();
  return v.map((x) => x / norm);
}

function computeCentroid(vecs: number[][]): number[] | null {
  if (vecs.length === 0) return null;
  const dim = vecs[0].length;
  const sum = new Array<number>(dim).fill(0);
  for (const v of vecs) {
    for (let i = 0; i < dim; i++) sum[i] += v[i];
  }
  return normalizeVec(sum);
}

function computeMinPairwiseCosine(vecs: number[][]): number | undefined {
  if (vecs.length < 2) return undefined;
  let minCos = 1.0;
  for (let i = 0; i < vecs.length; i++) {
    for (let j = i + 1; j < vecs.length; j++) {
      const c = dot(vecs[i], vecs[j]);
      if (c < minCos) minCos = c;
    }
  }
  return Number(minCos.toFixed(4));
}

function persistAnchorImage(cfg: ServerConfig, buf: Buffer): string {
  const refsDir = path.join(cfg.staticDir, "refs");
  fs.mkdirSync(refsDir, { recursive: true });
  const isPng = buf.length >= 4 && buf[0] === 0x89 && buf[1] === 0x50 && buf[2] === 0x4e && buf[3] === 0x47;
  const isWebp = buf.length >= 12 && buf.subarray(0, 4).toString("ascii") === "RIFF" && buf.subarray(8, 12).toString("ascii") === "WEBP";
  const ext = isPng ? "png" : isWebp ? "webp" : "jpg";
  const ownerId = cfg.requestScope?.ownerId;
  const ownerTag = ownerId && ownerId !== "admin" ? `${tenantSafeDirKey(ownerId).slice(0, 8)}-` : "";
  const hash = crypto.createHash("sha256").update(buf).digest("hex").slice(0, 16);
  const fileName = `face-${ownerTag}${hash}.${ext}`;
  const fullPath = path.join(refsDir, fileName);
  if (!fs.existsSync(fullPath)) {
    fs.writeFileSync(fullPath, buf);
  }
  cfg.requestScope?.registerMedia?.("refs", fileName);
  return `/files/refs/${fileName}`;
}

async function resolveImageInputs(
  rawRefs: string[],
  cfg: ServerConfig
): Promise<Buffer[]> {
  const buffers: Buffer[] = [];
  for (const ref of rawRefs) {
    const trimmed = ref.trim();
    if (!trimmed) continue;
    const buf = await resolveImageInputToBuffer(trimmed, {
      allowLocalFiles: cfg.allowLocalRefFiles,
      localRefRoot: cfg.localRefRoot,
      allowRemoteUrls: cfg.allowRemoteRefUrls,
      staticDir: cfg.staticDir,
      dataDir: cfg.dataDir,
      publicBaseUrl: cfg.publicBaseUrl,
      canAccessStaticFile: cfg.requestScope?.canAccessMedia,
    });
    buffers.push(buf);
  }
  return buffers;
}

async function parseSingleImageFromRequest(
  req: Request,
  cfg: ServerConfig
): Promise<{ imageBuffer: Buffer; params: Record<string, unknown> } | { error: Response }> {
  const ct = (req.headers.get("content-type") || "").toLowerCase();
  if (ct.includes("application/json")) {
    let body: Record<string, unknown>;
    try {
      body = (await req.json()) as Record<string, unknown>;
    } catch {
      return { error: errorResponse("Invalid JSON request body", 400) };
    }
    const imgRef =
      typeof body.image_url === "string" && body.image_url.trim()
        ? body.image_url
        : typeof body.image === "string" && body.image.trim()
          ? body.image
          : "";
    if (!imgRef) {
      return { error: errorResponse("Missing required field: image or image_url", 400) };
    }
    try {
      const [buf] = await resolveImageInputs([imgRef], cfg);
      return { imageBuffer: buf, params: body };
    } catch (err) {
      return { error: errorResponse(err instanceof Error ? err.message : String(err), 400) };
    }
  }

  let form: FormData;
  try {
    form = await req.formData();
  } catch {
    return { error: errorResponse("Expected application/json or multipart/form-data", 400) };
  }
  const params: Record<string, unknown> = {};
  for (const [k, v] of form.entries()) {
    if (typeof v === "string") params[k] = v;
  }
  const entry = form.get("image") ?? form.get("file");
  const urlEntry = form.get("image_url");
  if (entry instanceof Blob && entry.size > 0) {
    return { imageBuffer: Buffer.from(await entry.arrayBuffer()), params };
  }
  const ref = typeof urlEntry === "string" && urlEntry.trim() ? urlEntry : typeof entry === "string" ? entry : "";
  if (!ref.trim()) {
    return { error: errorResponse("Missing required image field", 400) };
  }
  try {
    const [buf] = await resolveImageInputs([ref], cfg);
    return { imageBuffer: buf, params };
  } catch (err) {
    return { error: errorResponse(err instanceof Error ? err.message : String(err), 400) };
  }
}

function serializeFaceRecord(rec: SavedFaceRecord) {
  return {
    id: rec.id,
    name: rec.name,
    description: rec.description ?? "",
    asset_id: rec.assetId ?? null,
    pack_id: rec.packId,
    anchor_count: rec.anchorCount,
    thumbnail_url: rec.anchorUrls[0] ?? null,
    anchor_urls: rec.anchorUrls,
    has_vit: rec.hasVit,
    has_cnn: rec.hasCnn,
    vit_anchor_consistency: rec.vitAnchorConsistency ?? null,
    cnn_anchor_consistency: rec.cnnAnchorConsistency ?? null,
    created_at: rec.createdAt,
    updated_at: rec.updatedAt,
  };
}

function computeFusedPair(
  cosVit: number | null,
  cosCnn: number | null,
  vitWeight: number,
  cnnWeight: number
): number | null {
  if (cosVit !== null && cosCnn !== null) {
    const wSum = vitWeight + cnnWeight;
    return (cosVit * vitWeight + cosCnn * cnnWeight) / (wSum > 0 ? wSum : 1);
  }
  if (cosVit !== null) return cosVit;
  if (cosCnn !== null) return cosCnn;
  return null;
}

function computeCalibratedGap(cosVit: number | null, cosCnn: number | null): number {
  // LVFace-B naturally sits ~0.14 lower than glintr100 on the same face; flag sharp cross-architecture disagreement.
  return cosVit !== null && cosCnn !== null ? Math.abs(cosCnn - 0.14 - cosVit) : 0;
}

function scoreFaceAgainstEmbeddings(
  face: {
    vitEmbedding?: number[] | null;
    cnnEmbedding?: number[] | null;
  },
  target: StoredFaceEmbeddings,
  matchMode: FaceMatchMode = "best",
  vitWeight = DEFAULT_VIT_WEIGHT,
  cnnWeight = DEFAULT_CNN_WEIGHT
) {
  let cosVitCentroid: number | null = null;
  let cosVitMax: number | null = null;
  let cosVitMin: number | null = null;
  const vitPerAnchor: number[] = [];
  if (face.vitEmbedding && target.vitCentroid) {
    cosVitCentroid = dot(face.vitEmbedding, target.vitCentroid);
    for (const a of target.vitAnchors) {
      vitPerAnchor.push(dot(face.vitEmbedding, a));
    }
    if (vitPerAnchor.length > 0) {
      cosVitMax = Math.max(...vitPerAnchor);
      cosVitMin = Math.min(...vitPerAnchor);
    }
  }

  let cosCnnCentroid: number | null = null;
  let cosCnnMax: number | null = null;
  let cosCnnMin: number | null = null;
  const cnnPerAnchor: number[] = [];
  if (face.cnnEmbedding && target.cnnCentroid) {
    cosCnnCentroid = dot(face.cnnEmbedding, target.cnnCentroid);
    for (const a of target.cnnAnchors) {
      cnnPerAnchor.push(dot(face.cnnEmbedding, a));
    }
    if (cnnPerAnchor.length > 0) {
      cosCnnMax = Math.max(...cnnPerAnchor);
      cosCnnMin = Math.min(...cnnPerAnchor);
    }
  }

  const fusedCentroid = computeFusedPair(cosVitCentroid, cosCnnCentroid, vitWeight, cnnWeight) ?? 0;
  const centroidGap = computeCalibratedGap(cosVitCentroid, cosCnnCentroid);

  // Pair ViT and CNN on the SAME anchor index so cross-architecture consensus cannot cherry-pick across anchors.
  const anchorCount = Math.max(vitPerAnchor.length, cnnPerAnchor.length);
  let bestAnchorIndex: number | null = null;
  let bestAnchorFused: number | null = null;
  let bestAnchorVit: number | null = null;
  let bestAnchorCnn: number | null = null;
  let bestAnchorGap = 0;

  for (let i = 0; i < anchorCount; i++) {
    const v = i < vitPerAnchor.length ? vitPerAnchor[i] : null;
    const c = i < cnnPerAnchor.length ? cnnPerAnchor[i] : null;
    const f = computeFusedPair(v, c, vitWeight, cnnWeight);
    if (f !== null && (bestAnchorFused === null || f > bestAnchorFused)) {
      bestAnchorIndex = i;
      bestAnchorFused = f;
      bestAnchorVit = v;
      bestAnchorCnn = c;
      bestAnchorGap = computeCalibratedGap(v, c);
    }
  }

  let effectiveFused = fusedCentroid;
  let effectiveGap = centroidGap;
  if (matchMode === "max_anchor" && bestAnchorFused !== null) {
    effectiveFused = bestAnchorFused;
    effectiveGap = bestAnchorGap;
  } else if (matchMode === "best" && bestAnchorFused !== null && bestAnchorFused > fusedCentroid) {
    effectiveFused = bestAnchorFused;
    effectiveGap = bestAnchorGap;
  }

  return {
    fused: Number(effectiveFused.toFixed(4)),
    fused_centroid: Number(fusedCentroid.toFixed(4)),
    vit_centroid: cosVitCentroid !== null ? Number(cosVitCentroid.toFixed(4)) : null,
    vit_max_anchor: cosVitMax !== null ? Number(cosVitMax.toFixed(4)) : null,
    vit_min_anchor: cosVitMin !== null ? Number(cosVitMin.toFixed(4)) : null,
    cnn_centroid: cosCnnCentroid !== null ? Number(cosCnnCentroid.toFixed(4)) : null,
    cnn_max_anchor: cosCnnMax !== null ? Number(cosCnnMax.toFixed(4)) : null,
    cnn_min_anchor: cosCnnMin !== null ? Number(cosCnnMin.toFixed(4)) : null,
    best_anchor_index: bestAnchorIndex,
    best_anchor_fused: bestAnchorFused !== null ? Number(bestAnchorFused.toFixed(4)) : null,
    best_anchor_vit: bestAnchorVit !== null ? Number(bestAnchorVit.toFixed(4)) : null,
    best_anchor_cnn: bestAnchorCnn !== null ? Number(bestAnchorCnn.toFixed(4)) : null,
    cross_arch_gap: Number(effectiveGap.toFixed(4)),
    _centroid_gap: Number(centroidGap.toFixed(4)),
    _anchor_gap: Number(bestAnchorGap.toFixed(4)),
  };
}

export function handleListFaces(req: Request, cfg: ServerConfig, engineAvailable: boolean): Response {
  const url = new URL(req.url);
  const prefix = url.searchParams.get("prefix")?.trim().toLowerCase() ?? "";
  const assetId = url.searchParams.get("asset_id")?.trim() ?? "";
  let list = loadSavedFaces(cfg);
  if (prefix) {
    list = list.filter((f) => f.id.toLowerCase().startsWith(prefix));
  }
  if (assetId) {
    list = list.filter((f) => f.assetId === assetId);
  }
  return jsonResponse({
    object: "list",
    engine_available: engineAvailable,
    data: list.map(serializeFaceRecord),
  });
}

export function handleGetFace(id: string, cfg: ServerConfig): Response {
  const rec = findSavedFace(cfg, id);
  if (!rec) return errorResponse(`Face identity '${id}' not found`, 404, "not_found_error");
  return jsonResponse(serializeFaceRecord(rec));
}

export async function handleDeleteFace(id: string, cfg: ServerConfig): Promise<Response> {
  return await withFacesIndexLock(() => {
    const list = loadSavedFaces(cfg);
    const idx = list.findIndex((f) => f.id.toLowerCase() === id.trim().toLowerCase());
    if (idx < 0) return errorResponse(`Face identity '${id}' not found`, 404, "not_found_error");
    const [removed] = list.splice(idx, 1);
    saveSavedFaces(cfg, list);
    try {
      const embPath = path.join(facesDir(cfg), path.basename(removed.embeddingFile));
      if (fs.existsSync(embPath)) fs.unlinkSync(embPath);
    } catch {
      // Best-effort cleanup of deleted embedding file.
    }
    return jsonResponse({ ok: true, id: removed.id });
  });
}

export async function handleUpdateFace(
  id: string,
  req: Request,
  runFace: FaceRunner | null,
  cfg: ServerConfig,
  logger?: RotatingLogger
): Promise<Response> {
  const list = loadSavedFaces(cfg);
  const idx = list.findIndex((f) => f.id.toLowerCase() === id.trim().toLowerCase());
  if (idx < 0) {
    return errorResponse(`Face identity '${id}' not found`, 404, "not_found_error");
  }
  const existing = list[idx];
  const stored = loadFaceEmbeddings(cfg, existing);
  if (!stored) {
    return errorResponse(`Stored embeddings missing for face '${existing.id}'`, 500);
  }

  let body: Record<string, unknown>;
  try {
    body = (await req.json()) as Record<string, unknown>;
  } catch {
    return errorResponse("Invalid JSON body for PATCH /v1/faces/:id", 400);
  }

  const nextName =
    typeof body.name === "string" && body.name.trim() ? body.name.trim() : existing.name;
  const nextDescription =
    typeof body.description === "string" ? body.description.trim() : existing.description;
  const nextAssetId =
    body.asset_id === null
      ? undefined
      : typeof body.asset_id === "string"
        ? body.asset_id.trim() || undefined
        : existing.assetId;

  let anchorUrls = [...existing.anchorUrls];
  let vitAnchors = stored.vitAnchors.map((v) => v.slice());
  let cnnAnchors = stored.cnnAnchors.map((v) => v.slice());
  let packId = existing.packId;

  const removeSet = new Set<string>();
  if (Array.isArray(body.remove_anchor_urls)) {
    for (const u of body.remove_anchor_urls) {
      if (typeof u === "string" && u.trim()) removeSet.add(u.trim());
    }
  }
  if (removeSet.size > 0) {
    const keepUrls: string[] = [];
    const keepVit: number[][] = [];
    const keepCnn: number[][] = [];
    for (let i = 0; i < anchorUrls.length; i++) {
      if (removeSet.has(anchorUrls[i])) continue;
      keepUrls.push(anchorUrls[i]);
      if (vitAnchors[i]) keepVit.push(vitAnchors[i]);
      if (cnnAnchors[i]) keepCnn.push(cnnAnchors[i]);
    }
    anchorUrls = keepUrls;
    vitAnchors = keepVit;
    cnnAnchors = keepCnn;
  }

  const addRefs: string[] = [];
  if (Array.isArray(body.add_images)) {
    for (const r of body.add_images) if (typeof r === "string" && r.trim()) addRefs.push(r.trim());
  }

  if (addRefs.length > 0) {
    if (!runFace) {
      return errorResponse("Face engine unavailable: cannot extract embeddings for added anchors", 503, "service_unavailable");
    }
    if (anchorUrls.length + addRefs.length > 8) {
      return errorResponse("A face identity supports at most 8 anchor images", 400);
    }
    let addBufs: Buffer[];
    try {
      addBufs = await resolveImageInputs(addRefs, cfg);
    } catch (err) {
      return errorResponse(err instanceof Error ? err.message : String(err), 400);
    }
    for (let i = 0; i < addBufs.length; i++) {
      const buf = addBufs[i];
      const det = await runFace({ imageBuffer: buf, scoreThreshold: 0.45, maxFaces: 4, extractEmbeddings: true });
      if (det.faces.length !== 1) {
        return errorResponse(
          `Added anchor #${i + 1} must contain exactly 1 clear face (detected ${det.faces.length})`,
          422,
          "invalid_anchor_error"
        );
      }
      packId = det.packId || packId;
      const face = det.faces[0];
      if (face.vitEmbedding) vitAnchors.push(face.vitEmbedding);
      if (face.cnnEmbedding) cnnAnchors.push(face.cnnEmbedding);
      anchorUrls.push(persistAnchorImage(cfg, buf));
    }
  }

  if (anchorUrls.length === 0) {
    return errorResponse("Cannot remove all anchor images; keep at least 1 anchor or DELETE the face identity", 400);
  }

  const vitCentroid = computeCentroid(vitAnchors);
  const cnnCentroid = computeCentroid(cnnAnchors);

  return await withFacesIndexLock(() => {
    const latestList = loadSavedFaces(cfg);
    const latestIdx = latestList.findIndex((f) => f.id.toLowerCase() === existing.id.toLowerCase());
    if (latestIdx < 0) {
      return errorResponse(`Face identity '${id}' was deleted concurrently`, 404, "not_found_error");
    }
    saveFaceEmbeddings(cfg, existing.embeddingFile, {
      packId,
      vitCentroid,
      vitAnchors,
      cnnCentroid,
      cnnAnchors,
    });

    const updated: SavedFaceRecord = {
      ...latestList[latestIdx],
      name: nextName,
      description: nextDescription || undefined,
      assetId: nextAssetId,
      packId,
      anchorUrls,
      anchorCount: anchorUrls.length,
      hasVit: vitCentroid !== null,
      hasCnn: cnnCentroid !== null,
      vitAnchorConsistency: computeMinPairwiseCosine(vitAnchors),
      cnnAnchorConsistency: computeMinPairwiseCosine(cnnAnchors),
      updatedAt: new Date().toISOString(),
    };

    latestList[latestIdx] = updated;
    saveSavedFaces(cfg, latestList);
    logger?.info("faces", "updated face identity", { id: updated.id, anchors: updated.anchorCount });
    return jsonResponse(serializeFaceRecord(updated));
  });
}

export async function handleRegisterFace(
  req: Request,
  runFace: FaceRunner | null,
  cfg: ServerConfig,
  logger?: RotatingLogger
): Promise<Response> {
  if (!runFace) {
    return errorResponse(
      "Face engine unavailable: install models/face-dual-lvfaceb-glintr100-ncnn to enable /v1/faces",
      503,
      "service_unavailable"
    );
  }

  let id = "";
  let name = "";
  let description = "";
  let assetId = "";
  let overwrite = false;
  const anchorBuffers: Buffer[] = [];

  const ct = (req.headers.get("content-type") || "").toLowerCase();
  if (ct.includes("application/json")) {
    let body: Record<string, unknown>;
    try {
      body = (await req.json()) as Record<string, unknown>;
    } catch {
      return errorResponse("Invalid JSON body for POST /v1/faces", 400);
    }
    id = String(body.id ?? "").trim();
    name = String(body.name ?? "").trim();
    description = String(body.description ?? "").trim();
    assetId = String(body.asset_id ?? "").trim();
    overwrite = body.overwrite === true || body.overwrite === "true";

    const rawRefs: string[] = [];
    if (Array.isArray(body.images)) {
      for (const item of body.images) if (typeof item === "string") rawRefs.push(item);
    }
    if (Array.isArray(body.image_urls)) {
      for (const item of body.image_urls) if (typeof item === "string") rawRefs.push(item);
    }
    if (typeof body.image === "string") rawRefs.push(body.image);
    if (typeof body.image_url === "string") rawRefs.push(body.image_url);

    try {
      anchorBuffers.push(...(await resolveImageInputs(rawRefs, cfg)));
    } catch (err) {
      return errorResponse(err instanceof Error ? err.message : String(err), 400);
    }
  } else {
    let form: FormData;
    try {
      form = await req.formData();
    } catch {
      return errorResponse("Expected application/json or multipart/form-data for POST /v1/faces", 400);
    }
    id = String(form.get("id") ?? "").trim();
    name = String(form.get("name") ?? "").trim();
    description = String(form.get("description") ?? "").trim();
    assetId = String(form.get("asset_id") ?? "").trim();
    overwrite = String(form.get("overwrite") ?? "") === "true" || String(form.get("overwrite") ?? "") === "1";

    const rawRefs: string[] = [];
    for (const key of ["images", "image", "files", "file"]) {
      for (const val of form.getAll(key)) {
        if (val instanceof Blob && val.size > 0) {
          anchorBuffers.push(Buffer.from(await val.arrayBuffer()));
        } else if (typeof val === "string" && val.trim()) {
          rawRefs.push(val);
        }
      }
    }
    if (rawRefs.length > 0) {
      try {
        anchorBuffers.push(...(await resolveImageInputs(rawRefs, cfg)));
      } catch (err) {
        return errorResponse(err instanceof Error ? err.message : String(err), 400);
      }
    }
  }

  if (!name) {
    return errorResponse("Missing required field: name", 400);
  }
  if (!id) {
    const slug = name
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "_")
      .replace(/^_+|_+$/g, "")
      .slice(0, 32);
    id = slug ? `face_${slug}_${Date.now().toString(36)}` : `face_${crypto.randomBytes(4).toString("hex")}`;
  }
  if (!SAFE_FACE_ID_RE.test(id)) {
    return errorResponse("Invalid face id: must start with alphanumeric and contain only [a-zA-Z0-9._-]", 400);
  }
  if (anchorBuffers.length === 0 || anchorBuffers.length > 8) {
    return errorResponse("Provide between 1 and 8 anchor images to register a face identity", 400);
  }

  const existing = findSavedFace(cfg, id);
  if (existing && !overwrite) {
    return errorResponse(`Face identity '${id}' already exists (pass overwrite: true to update)`, 409, "conflict_error");
  }

  const vitAnchors: number[][] = [];
  const cnnAnchors: number[][] = [];
  const anchorUrls: string[] = [];
  let packId = "face-dual-lvfaceb-glintr100-ncnn";

  for (let i = 0; i < anchorBuffers.length; i++) {
    const buf = anchorBuffers[i];
    const det = await runFace({ imageBuffer: buf, scoreThreshold: 0.45, maxFaces: 4, extractEmbeddings: true });
    if (det.faces.length === 0) {
      return errorResponse(`Anchor image #${i + 1} has no detectable face`, 422, "invalid_anchor_error");
    }
    if (det.faces.length > 1) {
      return errorResponse(
        `Anchor image #${i + 1} contains ${det.faces.length} faces; anchor images must contain a single clear subject`,
        422,
        "invalid_anchor_error"
      );
    }
    packId = det.packId || packId;
    const face = det.faces[0];
    if (face.vitEmbedding) vitAnchors.push(face.vitEmbedding);
    if (face.cnnEmbedding) cnnAnchors.push(face.cnnEmbedding);
    anchorUrls.push(persistAnchorImage(cfg, buf));
  }

  const vitCentroid = computeCentroid(vitAnchors);
  const cnnCentroid = computeCentroid(cnnAnchors);
  const embFile = `${id}.emb.json`;

  return await withFacesIndexLock(() => {
    const currentList = loadSavedFaces(cfg);
    const currentExisting = currentList.find((f) => f.id.toLowerCase() === id.toLowerCase());
    if (currentExisting && !overwrite) {
      return errorResponse(`Face identity '${id}' already exists (pass overwrite: true to update)`, 409, "conflict_error");
    }
    saveFaceEmbeddings(cfg, embFile, {
      packId,
      vitCentroid,
      vitAnchors,
      cnnCentroid,
      cnnAnchors,
    });

    const now = new Date().toISOString();
    const record: SavedFaceRecord = {
      id,
      name,
      description: description || undefined,
      assetId: assetId || undefined,
      packId,
      anchorUrls,
      anchorCount: anchorUrls.length,
      hasVit: vitCentroid !== null,
      hasCnn: cnnCentroid !== null,
      vitAnchorConsistency: computeMinPairwiseCosine(vitAnchors),
      cnnAnchorConsistency: computeMinPairwiseCosine(cnnAnchors),
      embeddingFile: embFile,
      createdAt: currentExisting?.createdAt ?? now,
      updatedAt: now,
    };

    const nextList = currentList.filter((f) => f.id.toLowerCase() !== id.toLowerCase());
    nextList.unshift(record);
    saveSavedFaces(cfg, nextList);

    logger?.info("faces", "registered face identity", {
      id: record.id,
      anchors: record.anchorCount,
      packId: record.packId,
      vitConsistency: record.vitAnchorConsistency,
      cnnConsistency: record.cnnAnchorConsistency,
    });

    return jsonResponse(serializeFaceRecord(record), currentExisting ? 200 : 201);
  });
}

export async function handleDetectFaces(
  req: Request,
  runFace: FaceRunner | null,
  cfg: ServerConfig
): Promise<Response> {
  if (!runFace) {
    return errorResponse("Face engine unavailable on this node", 503, "service_unavailable");
  }
  const parsed = await parseSingleImageFromRequest(req, cfg);
  if ("error" in parsed) return parsed.error;

  const { imageBuffer, params } = parsed;
  const includeEmbeddings = params.include_embeddings === true || params.include_embeddings === "true";
  const scoreParsed = parseBoundedNumber(params.score_threshold, 0.5, 0.05, 0.99, "score_threshold");
  if ("error" in scoreParsed) return errorResponse(scoreParsed.error, 400);
  const maxFacesParsed = parseBoundedNumber(params.max_faces, 16, 1, 64, "max_faces");
  if ("error" in maxFacesParsed) return errorResponse(maxFacesParsed.error, 400);

  const res = await runFace({
    imageBuffer,
    scoreThreshold: scoreParsed.value,
    maxFaces: Math.round(maxFacesParsed.value),
    extractEmbeddings: includeEmbeddings,
  });

  return jsonResponse({
    pack_id: res.packId,
    width: res.width,
    height: res.height,
    face_count: res.faces.length,
    has_vit: res.hasVit,
    has_cnn: res.hasCnn,
    faces: res.faces.map((f) => ({
      bbox: f.bbox.map((v) => Number(v.toFixed(1))),
      det_score: Number(f.detScore.toFixed(4)),
      face_height_ratio: Number(f.faceHeightRatio.toFixed(4)),
      landmarks: f.landmarks.map((v) => Number(v.toFixed(1))),
      vit_raw_norm: Number(f.vitRawNorm.toFixed(2)),
      cnn_raw_norm: Number(f.cnnRawNorm.toFixed(2)),
      ...(includeEmbeddings
        ? {
            vit_embedding: f.vitEmbedding ?? null,
            cnn_embedding: f.cnnEmbedding ?? null,
          }
        : {}),
    })),
    timings_ms: res.timings,
  });
}

export async function handleVerifyFace(
  req: Request,
  runFace: FaceRunner | null,
  cfg: ServerConfig,
  logger?: RotatingLogger
): Promise<Response> {
  if (!runFace) {
    return errorResponse("Face engine unavailable on this node", 503, "service_unavailable");
  }
  const parsed = await parseSingleImageFromRequest(req, cfg);
  if ("error" in parsed) return parsed.error;

  const { imageBuffer, params } = parsed;
  const faceId = typeof params.face_id === "string" ? params.face_id.trim() : "";

  let targetEmb: StoredFaceEmbeddings | null = null;
  let targetLabel = "";

  if (faceId) {
    const rec = findSavedFace(cfg, faceId);
    if (!rec) return errorResponse(`Face identity '${faceId}' not found`, 404, "not_found_error");
    targetEmb = loadFaceEmbeddings(cfg, rec);
    if (!targetEmb) return errorResponse(`Stored embeddings missing for face '${faceId}'`, 500);
    targetLabel = rec.id;
  } else {
    const rawRefs: string[] = [];
    if (Array.isArray(params.reference_images)) {
      for (const r of params.reference_images) if (typeof r === "string") rawRefs.push(r);
    } else if (typeof params.reference_image === "string") {
      rawRefs.push(params.reference_image);
    }
    if (rawRefs.length === 0) {
      return errorResponse("Provide either 'face_id' or 'reference_images' for /v1/faces/verify", 400);
    }
    let refBufs: Buffer[];
    try {
      refBufs = await resolveImageInputs(rawRefs, cfg);
    } catch (err) {
      return errorResponse(err instanceof Error ? err.message : String(err), 400);
    }
    const vitAnchors: number[][] = [];
    const cnnAnchors: number[][] = [];
    let packId = "face-dual-lvfaceb-glintr100-ncnn";
    for (const buf of refBufs) {
      const r = await runFace({ imageBuffer: buf, extractEmbeddings: true, maxFaces: 2 });
      if (r.faces.length === 0) continue;
      packId = r.packId;
      if (r.faces[0].vitEmbedding) vitAnchors.push(r.faces[0].vitEmbedding);
      if (r.faces[0].cnnEmbedding) cnnAnchors.push(r.faces[0].cnnEmbedding);
    }
    if (vitAnchors.length === 0 && cnnAnchors.length === 0) {
      return errorResponse("No detectable face found in reference_images", 422);
    }
    targetEmb = {
      packId,
      vitCentroid: computeCentroid(vitAnchors),
      vitAnchors,
      cnnCentroid: computeCentroid(cnnAnchors),
      cnnAnchors,
    };
    targetLabel = "adhoc_references";
  }

  const thresholdParsed = parseBoundedNumber(params.threshold, DEFAULT_FUSED_THRESHOLD, 0.1, 1.0, "threshold");
  if ("error" in thresholdParsed) return errorResponse(thresholdParsed.error, 400);
  const vitFloorParsed = parseBoundedNumber(params.vit_floor, DEFAULT_VIT_FLOOR, 0.0, 1.0, "vit_floor");
  if ("error" in vitFloorParsed) return errorResponse(vitFloorParsed.error, 400);
  const cnnFloorParsed = parseBoundedNumber(params.cnn_floor, DEFAULT_CNN_FLOOR, 0.0, 1.0, "cnn_floor");
  if ("error" in cnnFloorParsed) return errorResponse(cnnFloorParsed.error, 400);
  const expectedFacesParsed = parseBoundedNumber(params.expected_faces, 1, 0, 32, "expected_faces");
  if ("error" in expectedFacesParsed) return errorResponse(expectedFacesParsed.error, 400);
  const minRatioParsed = parseBoundedNumber(params.min_face_ratio, DEFAULT_MIN_FACE_RATIO, 0.0, 1.0, "min_face_ratio");
  if ("error" in minRatioParsed) return errorResponse(minRatioParsed.error, 400);
  const maxRatioParsed = parseBoundedNumber(params.max_face_ratio, DEFAULT_MAX_FACE_RATIO, 0.0, 1.0, "max_face_ratio");
  if ("error" in maxRatioParsed) return errorResponse(maxRatioParsed.error, 400);
  const matchModeParsed = parseMatchMode(params.match_mode);
  if ("error" in matchModeParsed) return errorResponse(matchModeParsed.error, 400);

  const threshold = thresholdParsed.value;
  const vitFloor = vitFloorParsed.value;
  const cnnFloor = cnnFloorParsed.value;
  const expectedFaces = Math.round(expectedFacesParsed.value);
  const minFaceRatio = minRatioParsed.value;
  const maxFaceRatio = maxRatioParsed.value;
  const matchMode = matchModeParsed.value;
  if (minFaceRatio > maxFaceRatio) {
    return errorResponse("Invalid parameters: min_face_ratio cannot exceed max_face_ratio", 400);
  }

  const det = await runFace({ imageBuffer, scoreThreshold: 0.45, maxFaces: 8, extractEmbeddings: true });
  const failReasons: string[] = [];
  const warnings: string[] = [];

  if (expectedFaces > 0 && det.faces.length !== expectedFaces) {
    failReasons.push(`face_count_mismatch: expected ${expectedFaces}, detected ${det.faces.length}`);
  }
  if (det.faces.length === 0) {
    return jsonResponse({
      passed: false,
      face_id: faceId || null,
      pack_id: det.packId,
      width: det.width,
      height: det.height,
      face_count: 0,
      match_mode: matchMode,
      matched_via: "none" as FaceMatchedVia,
      best_match: null,
      faces: [],
      fail_reasons: failReasons.length > 0 ? failReasons : ["no_face_detected"],
      warnings,
      timings_ms: det.timings,
    });
  }

  const scoredFacesRaw = det.faces.map((f) => {
    const scores = scoreFaceAgainstEmbeddings(f, targetEmb!, matchMode);
    const centroidPass =
      scores.fused_centroid >= threshold &&
      (scores.vit_centroid === null || scores.vit_centroid >= vitFloor) &&
      (scores.cnn_centroid === null || scores.cnn_centroid >= cnnFloor);
    const anchorPass =
      scores.best_anchor_fused !== null &&
      scores.best_anchor_fused >= threshold &&
      (scores.best_anchor_vit === null || scores.best_anchor_vit >= vitFloor) &&
      (scores.best_anchor_cnn === null || scores.best_anchor_cnn >= cnnFloor);

    let matchedVia: FaceMatchedVia = "none";
    if (matchMode === "centroid") {
      matchedVia = centroidPass ? "centroid" : "none";
    } else if (matchMode === "max_anchor") {
      matchedVia = anchorPass ? "anchor" : "none";
    } else {
      if (centroidPass && anchorPass) matchedVia = "both";
      else if (centroidPass) matchedVia = "centroid";
      else if (anchorPass) matchedVia = "anchor";
    }

    const effectiveGap =
      matchedVia === "anchor"
        ? scores._anchor_gap
        : matchedVia === "centroid"
          ? scores._centroid_gap
          : scores.cross_arch_gap;

    const { _centroid_gap: _cg, _anchor_gap: _ag, ...publicScores } = scores;
    return {
      bbox: f.bbox.map((v) => Number(v.toFixed(1))),
      det_score: Number(f.detScore.toFixed(4)),
      face_height_ratio: Number(f.faceHeightRatio.toFixed(4)),
      landmarks: f.landmarks.map((v) => Number(v.toFixed(1))),
      vit_raw_norm: Number(f.vitRawNorm.toFixed(2)),
      cnn_raw_norm: Number(f.cnnRawNorm.toFixed(2)),
      ...publicScores,
      cross_arch_gap: effectiveGap,
      matched_via: matchedVia,
    };
  });
  scoredFacesRaw.sort((a, b) => {
    const aPass = a.matched_via !== "none" ? 1 : 0;
    const bPass = b.matched_via !== "none" ? 1 : 0;
    if (aPass !== bPass) return bPass - aPass;
    return b.fused - a.fused;
  });
  const best = scoredFacesRaw[0];

  if (best.face_height_ratio < minFaceRatio) {
    failReasons.push(`face_too_small: ratio ${best.face_height_ratio} < ${minFaceRatio}`);
  }
  if (best.face_height_ratio > maxFaceRatio) {
    failReasons.push(`face_too_large: ratio ${best.face_height_ratio} > ${maxFaceRatio}`);
  }

  if (best.matched_via === "none") {
    const useAnchorDiag =
      matchMode === "max_anchor" ||
      (matchMode === "best" && best.best_anchor_fused !== null && best.best_anchor_fused > best.fused_centroid);
    const diagFused = useAnchorDiag && best.best_anchor_fused !== null ? best.best_anchor_fused : best.fused_centroid;
    const diagVit = useAnchorDiag ? best.best_anchor_vit : best.vit_centroid;
    const diagCnn = useAnchorDiag ? best.best_anchor_cnn : best.cnn_centroid;
    if (diagFused < threshold) {
      failReasons.push(`fused_below_threshold: ${diagFused} < ${threshold}`);
    }
    if (diagVit !== null && diagVit < vitFloor) {
      failReasons.push(`vit_below_floor: ${diagVit} < ${vitFloor}`);
    }
    if (diagCnn !== null && diagCnn < cnnFloor) {
      failReasons.push(`cnn_below_floor: ${diagCnn} < ${cnnFloor}`);
    }
  }
  if (best.cross_arch_gap > 0.16) {
    warnings.push(`high_cross_arch_disagreement: calibrated gap ${best.cross_arch_gap}`);
  }

  const passed = failReasons.length === 0;
  logger?.debug("faces", "face verification completed", {
    target: targetLabel,
    matchMode,
    matchedVia: best.matched_via,
    passed,
    fused: best.fused,
    vit: best.vit_centroid,
    cnn: best.cnn_centroid,
    bestAnchorFused: best.best_anchor_fused,
    totalMs: Math.round(det.timings.totalMs),
  });

  return jsonResponse({
    passed,
    face_id: faceId || null,
    pack_id: det.packId,
    width: det.width,
    height: det.height,
    face_count: det.faces.length,
    match_mode: matchMode,
    matched_via: best.matched_via,
    thresholds: {
      fused: threshold,
      vit_floor: vitFloor,
      cnn_floor: cnnFloor,
      expected_faces: expectedFaces,
      min_face_ratio: minFaceRatio,
      max_face_ratio: maxFaceRatio,
      match_mode: matchMode,
    },
    best_match: best,
    faces: scoredFacesRaw,
    fail_reasons: failReasons,
    warnings,
    timings_ms: det.timings,
  });
}

export async function handleSearchFaces(
  req: Request,
  runFace: FaceRunner | null,
  cfg: ServerConfig
): Promise<Response> {
  if (!runFace) {
    return errorResponse("Face engine unavailable on this node", 503, "service_unavailable");
  }
  const parsed = await parseSingleImageFromRequest(req, cfg);
  if ("error" in parsed) return parsed.error;

  const { imageBuffer, params } = parsed;
  const topKParsed = parseBoundedNumber(params.top_k, 5, 1, 20, "top_k");
  if ("error" in topKParsed) return errorResponse(topKParsed.error, 400);
  const matchModeParsed = parseMatchMode(params.match_mode);
  if ("error" in matchModeParsed) return errorResponse(matchModeParsed.error, 400);
  const topK = Math.round(topKParsed.value);
  const matchMode = matchModeParsed.value;
  const prefix = typeof params.prefix === "string" ? params.prefix.trim().toLowerCase() : "";

  const det = await runFace({ imageBuffer, scoreThreshold: 0.45, maxFaces: 4, extractEmbeddings: true });
  if (det.faces.length === 0) {
    return jsonResponse({ pack_id: det.packId, face_count: 0, match_mode: matchMode, matches: [], timings_ms: det.timings });
  }
  const queryFace = det.faces[0];
  let saved = loadSavedFaces(cfg);
  if (prefix) saved = saved.filter((s) => s.id.toLowerCase().startsWith(prefix));

  const matches = [];
  for (const rec of saved) {
    const emb = loadFaceEmbeddings(cfg, rec);
    if (!emb) continue;
    const { _centroid_gap: _cg, _anchor_gap: _ag, ...sc } = scoreFaceAgainstEmbeddings(queryFace, emb, matchMode);
    matches.push({
      id: rec.id,
      name: rec.name,
      asset_id: rec.assetId ?? null,
      thumbnail_url: rec.anchorUrls[0] ?? null,
      ...sc,
    });
  }
  matches.sort((a, b) => b.fused - a.fused);

  return jsonResponse({
    pack_id: det.packId,
    face_count: det.faces.length,
    match_mode: matchMode,
    matches: matches.slice(0, topK),
    timings_ms: det.timings,
  });
}
