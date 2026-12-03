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
}
