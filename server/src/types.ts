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
  controlnetPath?: string;
  controlScale?: number;
  refImagePaths?: string[];
  refImageBuffers?: Buffer[];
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

export interface NativeQwenEngine {
  status(): EngineStatus;
  unload(): void;
  generate(options: GenerateOptions): Promise<GenerateResult>;
}
