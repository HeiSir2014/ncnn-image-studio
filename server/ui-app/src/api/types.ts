export interface StageTimings {
  visionMs: number;
  textEncoderMs: number;
  vaeEncoderMs: number;
  transformerMs: number;
  vaeDecoderMs: number;
  totalMs: number;
}

export interface ModelCapabilities {
  supportsNegativePrompt: boolean;
  supportsGuidanceScale?: boolean;
  supportsRefImages?: boolean;
  supportsControlNet?: boolean;
  maxRefImages?: number;
}

export interface ModelPresetInfo {
  id: string;
  label: string;
  family: string;
  defaultSteps: number;
  supportsRuntimeLora: boolean;
  capabilities: ModelCapabilities;
  onlineWorkers?: number;
  available?: boolean;
}

export function isPresetAvailable(p: ModelPresetInfo | undefined | null): boolean {
  if (!p) return false;
  if (typeof p.available === "boolean") return p.available;
  return (p.onlineWorkers ?? 0) > 0;
}

export interface TrialQuotaSnapshot {
  trialId: string;
  keyPrefix: string;
  channel: "web" | "agent";
  pointsTotal: number;
  pointsUsed: number;
  pointsRemaining: number;
  videoCostPoints: number;
  llmTotal: number;
  llmUsed: number;
  llmRemaining: number;
  maxConcurrency: number;
  maxImagePixels: number;
  maxRefImages: number;
  maxVideoRes: "360P" | "480P" | "720P";
  maxVideoFrames: number;
  allowedModels: string[];
  expiresAt: number;
  createdAt: number;
}

export interface LoraCatalogItem {
  id: string;
  name: string;
  category: string;
  summary: string;
  recommended_scale: number;
  scale_range?: [number, number];
  compatible_models: string[];
  recommended_for?: string[];
  avoid_for?: string[];
  trigger_words?: string[];
  mode?: "t2i" | "edit" | "both";
}

export interface ClusterWorkerInfo {
  workerId: string;
  state: string;
  draining?: boolean;
  gpuName?: string;
  vramTotalMb?: number | null;
  vramUsedMb?: number | null;
  activeModelId?: string | null;
  activeJobId?: string | null;
  queuedJobs?: number;
  rttMs?: number;
  presets?: string[];
  roles?: string[];
}

export interface ClusterStatusInfo {
  onlineWorkers: number;
  activeSchedulableWorkers: number;
  reconnectingWorkers: number;
  queuedJobs: number;
  upscaleAvailable?: boolean;
  cutoutAvailable?: boolean;
  videoAvailable?: boolean;
  controlnetAvailable?: boolean;
  workers: ClusterWorkerInfo[];
}

export interface HealthResponse {
  ok: boolean;
  role: "standalone" | "gateway" | "worker" | "admin" | "user" | "trial";
  publicTrialEnabled?: boolean;
  serviceOnline?: boolean;
  trial?: TrialQuotaSnapshot | null;
  desktopMode: boolean;
  authRequired: boolean;
  uiFeatures?: {
    auth: boolean;
    cluster: boolean;
    apiDocs: boolean;
    modelManager: boolean;
    publicTrial?: boolean;
  };
  cluster?: ClusterStatusInfo;
  controlnetAvailable?: boolean;
  cutoutAvailable?: boolean;
  upscaleAvailable?: boolean;
  videoAvailable?: boolean;
  loras: LoraCatalogItem[];
  modelName: string;
  isTurboModel: boolean;
  deepseekConfigured: boolean;
  activePreset: {
    id: string;
    label: string;
    family: string;
    defaultSteps: number;
    supportsRuntimeLora: boolean;
  };
  presets: ModelPresetInfo[];
}

export interface HistoryItemMeta {
  file: string;
  seed: number;
  timings: StageTimings;
  workerId?: string;
  backend?: string;
}

export interface HistoryRecord {
  id: string;
  parentId: string | null;
  source: "openai_gen" | "openai_edit" | "studio" | "video" | "cutout" | "upscale" | "tts";
  model: string;
  backend: string;
  workerId: string | null;
  prompt: string;
  negativePrompt: string | null;
  width: number;
  height: number;
  steps: number | null;
  seed: number | null;
  batch: number;
  loraPath: string | null;
  loraScale: number | null;
  refCount: number;
  refFiles: string[];
  favorite: boolean;
  boardIds: string[];
  files: string[];
  items: HistoryItemMeta[];
  timings: StageTimings | null;
  status: "running" | "done" | "error";
  errorMessage: string | null;
  createdAt: number;
  finishedAt: number | null;
}

export interface HistoryListResponse {
  items: HistoryRecord[];
  total: number;
  totalImages: number;
  offset: number;
  limit: number;
  hasMore: boolean;
}

export interface LineageResponse {
  targetId: string;
  ancestors: HistoryRecord[];
  current: HistoryRecord | null;
  descendants: HistoryRecord[];
}

export interface RecipeRecord {
  id: string;
  name: string;
  description: string;
  model: string;
  prompt: string;
  negativePrompt: string;
  size: string;
  steps: number | null;
  cfg: number | null;
  loraPath: string | null;
  loraScale: number | null;
  srScale: number;
  srCreativity: number;
  transparent: boolean;
  createdAt: number;
  updatedAt: number;
}

export interface BoardRecord {
  id: string;
  name: string;
  color: string;
  itemCount: number;
  createdAt: number;
}

export interface ParsedPngInfo {
  source: "ncnn-studio" | "a1111" | "unknown";
  prompt: string;
  negativePrompt?: string;
  model?: string;
  width?: number;
  height?: number;
  steps?: number;
  seed?: number;
  cfg?: number;
  loraPath?: string;
  loraScale?: number;
  srScale?: number;
  srCreativity?: number;
  rawText: string;
  chunks: Record<string, string>;
}

export interface OptimizePromptResult {
  prompt: string;
  negative_prompt?: string;
  aspect?: string;
  notes?: string;
  model_family?: string;
  web_search_enabled?: boolean;
  web_search_used?: boolean;
  usage?: {
    model: string;
    totalTokens: number;
    durationMs: number;
    costCny: number;
  };
}

export interface OptimizeVideoPromptResult {
  prompt: string;
  camera_move?: string;
  audio_summary?: string;
  notes?: string;
  critic_issues?: string[];
  warnings?: string[];
  usage?: {
    model: string;
    totalTokens: number;
    durationMs: number;
    costCny: number;
  };
}

export interface RefImageSlot {
  id: string;
  url: string;
  name: string;
}

export interface GenerateRequestPayload {
  model: string;
  prompt: string;
  negative_prompt?: string;
  size?: string;
  aspect_ratio?: string;
  resolution?: string;
  steps?: number;
  guidance_scale?: number;
  seed?: number;
  n?: number;
  lora_path?: string;
  lora_scale?: number;
  sr_scale?: number;
  sr_creativity?: number;
  background?: "transparent" | "opaque" | "auto";
  output_format?: "png" | "jpeg" | "webp";
  response_format?: "url" | "b64_json";
  images?: string[];
  control_image?: string;
  control_scale?: number;
  parent_id?: string;
  stream?: boolean;
}

export interface ShareLinkResponse {
  ok: boolean;
  token: string;
  share_url: string;
  media_url: string;
  expires_at: number;
}

export interface StreamCompletedEvent {
  type: string;
  index: number;
  total: number;
  seed: number;
  elapsed_ms: number;
  size: string;
  url?: string;
  history_id?: string;
  cached?: boolean;
  usage?: {
    timings_ms: StageTimings;
    backend: string;
  };
}

export interface StreamProgressEvent {
  type: string;
  index?: number;
  stage?: string;
  pct?: number;
  message?: string;
}

export type StudioAssetKind = "character" | "scene" | "prop" | "style";

export interface StudioAssetRecord {
  id: string;
  name: string;
  kind: StudioAssetKind;
  description: string;
  imageUrl: string;
  extraImages: string[];
  voiceId: string | null;
  promptSnippet: string;
  tags: string[];
  createdAt: number;
  updatedAt: number;
}

export interface StoryboardShot {
  id: string;
  title: string;
  prompt: string;
  durationSec: number;
  assetIds: string[];
  voiceId?: string | null;
  dialogue?: string;
  imageModel?: string;
  imageResolution?: "512" | "1K" | "2K";
  aspectRatio?: string;
  videoModel?: string;
  videoResolution?: "360P" | "480P" | "720P" | "1080P";
  seed?: string;
  lastKeyframeSig?: string;
  lastVideoSig?: string;
  lastAudioSig?: string;
  firstFrameUrl?: string | null;
  videoUrl?: string | null;
  audioUrl?: string | null;
  status: "draft" | "keyframe" | "rendered";
}

export interface ProjectRecord {
  id: string;
  name: string;
  series: string;
  description: string;
  aspectRatio: string;
  defaultModel: string;
  shots: StoryboardShot[];
  createdAt: number;
  updatedAt: number;
}

export interface TtsVoicesResponse {
  available: boolean;
  capabilities: {
    customVoice: boolean;
    customVoiceInstruct: boolean;
    voiceDesign: boolean;
    voiceClone: boolean;
    speakers: string[];
  };
  preset_speakers: Array<{
    id: string;
    type: "preset";
    instruct_supported: boolean;
  }>;
  custom_voices: Array<{
    id: string;
    type: "cloned";
    name: string;
    description: string | null;
    ref_text: string | null;
    language: string;
    model_size: string;
    embedding_url: string;
    created_at: string;
  }>;
}

export interface CutoutResponse {
  model: string;
  history_id?: string;
  url?: string;
  data?: Array<{ url?: string }>;
  width: number;
  height: number;
  content_type: string;
  foreground_ratio: number;
  inference_ms: number;
  b64_json?: string;
  mask_b64?: string | null;
}

export interface ClusterWorkersResponse {
  role: string;
  gatewayWsUrl: string;
  maxStorageMb: number;
  onlineWorkers: number;
  activeSchedulableWorkers: number;
  reconnectingWorkers: number;
  queuedJobs: number;
  totalCompletedJobs: number;
  totalImages: number;
  avgRttMs: number;
  workers: Array<{
    workerId: string;
    state: string;
    draining?: boolean;
    gpuName?: string;
    vramTotalMb?: number | null;
    vramUsedMb?: number | null;
    platform?: string;
    arch?: string;
    modelsLoaded?: boolean;
    activeModelId?: string | null;
    activeJobId?: string | null;
    queuedJobs?: number;
    rttMs?: number;
    uptimeSec?: number;
    completedJobs?: number;
    failedJobs?: number;
    totalImages?: number;
    avgJobMs?: number | null;
    presets?: string[];
    roles?: string[];
  }>;
}

export interface DashboardResponse {
  granularity: string;
  range: string;
  summary: {
    totalJobs: number;
    doneJobs: number;
    failedJobs: number;
    runningJobs: number;
    successRate: number;
    totalImages: number;
    t2iImages: number;
    editImages: number;
    cutoutCount: number;
    avgWallMs: number;
    p50WallMs: number;
    p95WallMs: number;
    avgInferMs: number;
    totalComputeSec: number;
    stageAvgs: {
      textEncoderMs: number;
      visionMs: number;
      vaeEncoderMs: number;
      transformerMs: number;
      vaeDecoderMs: number;
    };
    optimizer: {
      totalCalls: number;
      totalTokens: number;
      totalCostCny: number;
    };
  };
  series: Array<{
    bucket: string;
    jobs: number;
    images: number;
    failed: number;
  }>;
  models: Array<{
    model: string;
    jobs: number;
    images: number;
    avgInferMs: number;
  }>;
}

export interface LoraOverrideRecord {
  loraId: string;
  coverUrl: string | null;
  customScale: number | null;
  notes: string;
  triggerWords: string[];
  updatedAt: number;
}

export interface SettingsResponse {
  llm: {
    configured: boolean;
    maskedKey?: string;
    baseUrl?: string;
    model?: string;
  };
  desktopMode: boolean;
  authRequired: boolean;
  outputDir?: string;
  modelsDir?: string;
  dataDir?: string;
  hfEndpoint?: string;
  role: string;
}

export interface FaceIdentityRecord {
  id: string;
  name: string;
  description: string;
  asset_id: string | null;
  pack_id: string;
  anchor_count: number;
  thumbnail_url: string | null;
  anchor_urls: string[];
  has_vit: boolean;
  has_cnn: boolean;
  vit_anchor_consistency: number | null;
  cnn_anchor_consistency: number | null;
  created_at: string;
  updated_at: string;
}

export interface FaceListResponse {
  object: "list";
  engine_available: boolean;
  data: FaceIdentityRecord[];
}

export type FaceMatchMode = "best" | "centroid" | "max_anchor";
export type FaceMatchedVia = "both" | "centroid" | "anchor" | "none";

export interface FaceVerifyMatch {
  bbox: number[];
  det_score: number;
  face_height_ratio: number;
  landmarks: number[];
  vit_raw_norm: number;
  cnn_raw_norm: number;
  fused: number;
  fused_centroid: number;
  vit_centroid: number | null;
  vit_max_anchor: number | null;
  vit_min_anchor: number | null;
  cnn_centroid: number | null;
  cnn_max_anchor: number | null;
  cnn_min_anchor: number | null;
  best_anchor_index: number | null;
  best_anchor_fused: number | null;
  best_anchor_vit: number | null;
  best_anchor_cnn: number | null;
  cross_arch_gap: number;
  matched_via?: FaceMatchedVia;
}

export interface FaceVerifyResponse {
  passed: boolean;
  face_id: string | null;
  pack_id: string;
  width: number;
  height: number;
  face_count: number;
  match_mode?: FaceMatchMode;
  matched_via?: FaceMatchedVia;
  thresholds?: {
    fused: number;
    vit_floor: number;
    cnn_floor: number;
    expected_faces: number;
    min_face_ratio: number;
    max_face_ratio: number;
    match_mode?: FaceMatchMode;
  };
  best_match: FaceVerifyMatch | null;
  faces: FaceVerifyMatch[];
  fail_reasons: string[];
  warnings: string[];
  timings_ms: {
    detectMs: number;
    vitMs: number;
    cnnMs: number;
    totalMs: number;
  };
}
