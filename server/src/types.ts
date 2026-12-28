export interface EngineConfig {
  backend: "cli" | "c_api";
  modelDir: string;
  binPath?: string;
  dllPath?: string;
  gpuId?: number;
  keepResident?: boolean;
  idleUnloadSec?: number;
}

export interface GenerateOptions {
  prompt: string;
  negativePrompt?: string;
  guidanceScale?: number;
  width?: number;
  height?: number;
  steps?: number;
  batch?: number;
  seed?: number;
  outputFormat?: "png" | "jpeg" | "webp";
  loraPath?: string;
  loraScale?: number;
  controlImagePath?: string;
  controlImageBuffer?: Buffer;
  controlnetPath?: string;
  controlScale?: number;
  refImagePaths?: string[];
  refImageBuffers?: Buffer[];
  /** Optional cluster job ID propagated from Gateway to Worker for dual-side persistence. */
  jobId?: string;
  /** Optional AbortSignal for real-time step-level cancellation (local or remote). */
  signal?: AbortSignal;
  /** Optional request source tag for Worker local DB record. */
  source?: "openai_gen" | "openai_edit" | "studio";
  /** Optional logical model preset ID for Worker routing & local DB record. */
  modelId?: string;
  /** Optional precomputed QIC1 condition blob from a remote encoder worker. */
  precomputedConditionData?: Buffer;
  /** Deterministic cache key for KV cache & condition_cache reuse across workers. */
  precomputedConditionKey?: string;
  /** True when the precomputed condition is for Edit mode (false for T2I). */
  precomputedConditionIsEdit?: boolean;
}

export interface EncodeConditionResult {
  conditionData: Buffer;
  conditionKey: string;
  isEdit: boolean;
  timings: StageTimings;
  backend: string;
}

export interface StageTimings {
  visionMs: number;
  textEncoderMs: number;
  vaeEncoderMs: number;
  transformerMs: number;
  vaeDecoderMs: number;
  totalMs: number;
}

export interface GeneratedImage {
  data: Buffer;
  width: number;
  height: number;
  seed: number;
  thumbData?: Buffer;
  thumbMime?: "image/webp" | "image/jpeg";
}

export interface GenerateResult {
  images: GeneratedImage[];
  timings: StageTimings;
  backend: string;
}

export interface EngineStatus {
  backend: string;
  modelDir: string;
  queuedJobs: number;
  ready: boolean;
  modelsLoaded: boolean;
  idleUnloadSec: number;
}

export interface NativeLogEntry {
  timestampMs: number;
  level: string;
  source: string;
  tag: string;
  message: string;
}

export interface NativeQwenEngine {
  status(): EngineStatus;
  unload(): void;
  cancelCurrent?(): void;
  generate(options: GenerateOptions): Promise<GenerateResult>;
  encodeCondition?(options: GenerateOptions): Promise<EncodeConditionResult>;
  hasCondition?(conditionKey: string, isEdit: boolean): boolean;
}

export interface CutoutEngineConfig {
  modelDir: string;
  dllPath: string;
  gpuId?: number;
  numThreads?: number;
  keepResident?: boolean;
  idleUnloadSec?: number;
}

export interface CutoutOptions {
  imageBuffer: Buffer;
  bg?: "white" | "transparent";
  outputFormat?: "jpeg" | "png" | "webp";
  returnMask?: boolean;
  jobId?: string;
  signal?: AbortSignal;
}

export interface CutoutTimings {
  loadMs: number;
  preprocessMs: number;
  bbFullMs: number;
  bbHalfMs: number;
  decoderMs: number;
  postprocessMs: number;
  totalMs: number;
}

export interface CutoutResult {
  data: Buffer;
  contentType: string;
  maskData?: Buffer | null;
  width: number;
  height: number;
  foregroundRatio: number;
  timings: CutoutTimings;
  model: string;
  workerId?: string;
  thumbData?: Buffer;
  thumbMime?: "image/webp" | "image/jpeg";
}

export interface CutoutEngineStatus {
  modelDir: string;
  queuedJobs: number;
  ready: boolean;
  modelsLoaded: boolean;
  idleUnloadSec: number;
}

export interface NativeCutoutEngine {
  status(): CutoutEngineStatus;
  unload(): void;
  cutout(options: CutoutOptions): Promise<CutoutResult>;
}

export interface FaceEngineConfig {
  modelDir: string;
  dllPath: string;
  gpuId?: number;
  numThreads?: number;
  keepResident?: boolean;
  idleUnloadSec?: number;
}

export interface FaceDetectOptions {
  imageBuffer: Buffer;
  scoreThreshold?: number;
  nmsThreshold?: number;
  maxFaces?: number;
  extractEmbeddings?: boolean;
  signal?: AbortSignal;
}

export interface DetectedFaceItem {
  bbox: number[];
  detScore: number;
  faceHeightRatio: number;
  landmarks: number[];
  vitEmbedding?: number[] | null;
  vitRawNorm: number;
  cnnEmbedding?: number[] | null;
  cnnRawNorm: number;
}

export interface FaceTimings {
  loadMs: number;
  decodeMs: number;
  detectMs: number;
  vitMs: number;
  cnnMs: number;
  totalMs: number;
}

export interface FaceDetectResult {
  packId: string;
  width: number;
  height: number;
  hasVit: boolean;
  hasCnn: boolean;
  faces: DetectedFaceItem[];
  timings: FaceTimings;
  workerId?: string;
}

export interface FaceEngineStatus {
  modelDir: string;
  queuedJobs: number;
  ready: boolean;
  modelsLoaded: boolean;
  idleUnloadSec: number;
}

export interface NativeFaceEngine {
  status(): FaceEngineStatus;
  unload(): void;
  detect(options: FaceDetectOptions): Promise<FaceDetectResult>;
}

export type UpscaleScale = 1 | 2 | 4;

export interface UpscaleProgressEvent {
  stage: "vae_enc" | "dit" | "vae_dec" | "wavelet";
  pct: number;
  message: string;
}

export interface UpscaleOptions {
  imageBuffer: Buffer;
  scale?: UpscaleScale;
  creativity?: number;
  outputFormat?: "png" | "jpeg" | "webp";
  jobId?: string;
  onProgress?: (ev: UpscaleProgressEvent) => void;
  signal?: AbortSignal;
}

export interface UpscaleTimings {
  preprocessMs: number;
  vaeEncodeMs: number;
  ditLoadMs: number;
  ditMs: number;
  vaeDecodeMs: number;
  waveletMs: number;
  totalMs: number;
}

export interface UpscaleResult {
  data: Buffer;
  contentType: string;
  width: number;
  height: number;
  sourceWidth: number;
  sourceHeight: number;
  scale: UpscaleScale;
  creativity: number;
  timings: UpscaleTimings;
  model: string;
  workerId?: string;
  thumbData?: Buffer;
  thumbMime?: "image/webp" | "image/jpeg";
}

export type UpscaleRunner = (options: UpscaleOptions) => Promise<UpscaleResult>;
