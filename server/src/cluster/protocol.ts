import type { WorkerPipelineRole } from "../config";
import type { EngineCapabilities, EngineDescriptor } from "../engines/driver";
import type { TtsAction, TtsAudioFormat, TtsCapabilities, TtsModelSize, TtsSpeakerInfo } from "../engines/tts_driver";
import type { CutoutTimings, StageTimings, UpscaleScale, UpscaleTimings } from "../types";

export interface WorkerPresetInfo {
  id: string;
  label: string;
  family: string;
  isTurboModel: boolean;
  defaultSteps: number;
}

export type ClusterMessageType =
  | "worker.hello"
  | "worker.welcome"
  | "ping"
  | "pong"
  | "ack"
  | "job.ref"
  | "job.control"
  | "job.condition"
  | "job.dispatch"
  | "job.cancel"
  | "job.image"
  | "job.error"
  | "job.encode.dispatch"
  | "job.encode.result"
  | "job.encode.error"
  | "worker.unload"
  | "cutout.dispatch"
  | "cutout.mask"
  | "cutout.result"
  | "cutout.error"
  | "face.dispatch"
  | "face.result"
  | "face.error"
  | "upscale.dispatch"
  | "upscale.progress"
  | "upscale.result"
  | "upscale.error"
  | "upscale.cancel"
  | "video.frame"
  | "video.dispatch"
  | "video.progress"
  | "video.result"
  | "video.error"
  | "video.cancel"
  | "tts.ref_audio"
  | "tts.ref_embedding"
  | "tts.dispatch"
  | "tts.result"
  | "tts.error";

export interface EnvelopeHeader {
  type: ClusterMessageType;
  seq?: number;
  ack?: number;
  [key: string]: unknown;
}

export interface WorkerTelemetry {
  gpuName?: string;
  vramTotalMb?: number;
  vramUsedMb?: number;
  selfVramUsedMb?: number;
  gpuUtilPct?: number;
  gpuTempC?: number;
  gpuPowerW?: number;
  cpuUsagePct?: number;
  cpuCores?: number;
  loadAvg1m?: number;
  ramTotalMb?: number;
  ramUsedMb?: number;
  processRssMb?: number;
  diskTotalGb?: number;
  diskUsedGb?: number;
  diskFreeGb?: number;
  platform?: string;
  arch?: string;
  modelsLoaded: boolean;
  queuedJobs: number;
  activeModelId?: string;
  activeJobId?: string | null;
  outboxSize?: number;
}

export interface WorkerHelloHeader extends EnvelopeHeader {
  type: "worker.hello";
  workerId: string;
  sessionId: string;
  lastServerSeq: number;
  presets: WorkerPresetInfo[];
  capabilities: EngineCapabilities;
  gpuName?: string;
  vramTotalMb?: number;
  vramUsedMb?: number;
  selfVramUsedMb?: number;
  gpuUtilPct?: number;
  gpuTempC?: number;
  gpuPowerW?: number;
  cpuUsagePct?: number;
  cpuCores?: number;
  loadAvg1m?: number;
  ramTotalMb?: number;
  ramUsedMb?: number;
  processRssMb?: number;
  diskTotalGb?: number;
  diskUsedGb?: number;
  diskFreeGb?: number;
  platform?: string;
  arch?: string;
  modelsLoaded: boolean;
  queuedJobs: number;
  activeModelId?: string;
  activeJobId?: string | null;
  controlnetAvailable?: boolean;
  cutoutAvailable?: boolean;
  faceAvailable?: boolean;
  upscaleAvailable?: boolean;
  ttsAvailable?: boolean;
  ttsCapabilities?: TtsCapabilities;
  availableLoras?: string[];
  workerRoles?: WorkerPipelineRole[];
  lanGroup?: string;
  lanUrl?: string;
}

export interface WorkerWelcomeHeader extends EnvelopeHeader {
  type: "worker.welcome";
  sessionId: string;
  resumed: boolean;
  lastWorkerSeq: number;
  graceMs: number;
}

export interface JobRefHeader extends EnvelopeHeader {
  type: "job.ref";
  jobId: string;
  refIndex: number;
  refTotal: number;
}

export interface JobControlHeader extends EnvelopeHeader {
  type: "job.control";
  jobId: string;
}

export interface JobConditionHeader extends EnvelopeHeader {
  type: "job.condition";
  jobId: string;
  conditionKey: string;
  isEdit: boolean;
}

export interface JobEncodeDispatchHeader extends EnvelopeHeader {
  type: "job.encode.dispatch";
  jobId: string;
  modelId: string;
  prompt: string;
  negativePrompt?: string;
  guidanceScale?: number;
  width: number;
  height: number;
  steps?: number;
  refCount: number;
  conditionKey: string;
  preferLan?: boolean;
}

export interface JobEncodeResultHeader extends EnvelopeHeader {
  type: "job.encode.result";
  jobId: string;
  conditionKey: string;
  isEdit: boolean;
  conditionBytes: number;
  conditionUrl?: string;
  timings: StageTimings;
  backend: string;
}

export interface JobEncodeErrorHeader extends EnvelopeHeader {
  type: "job.encode.error";
  jobId: string;
  message: string;
  cancelled?: boolean;
  retryable?: boolean;
  resourceExhausted?: boolean;
  ramUsedMb?: number;
  vramUsedMb?: number;
  selfVramUsedMb?: number;
}

export interface JobDispatchHeader extends EnvelopeHeader {
  type: "job.dispatch";
  jobId: string;
  modelId: string;
  source: "openai_gen" | "openai_edit" | "studio";
  prompt: string;
  negativePrompt?: string;
  guidanceScale?: number;
  width: number;
  height: number;
  steps?: number;
  batch: number;
  seed?: number;
  outputFormat: "png" | "jpeg" | "webp";
  loraPath?: string;
  loraScale?: number;
  refCount: number;
  hasControlImage?: boolean;
  controlScale?: number;
  /** Optional precomputed condition metadata for decoupled denoise execution */
  conditionKey?: string;
  conditionIsEdit?: boolean;
  /** Direct LAN HTTP URL to fetch QIC1 condition blob from encoder worker */
  conditionUrl?: string;
  /** True when condition blob is delivered via preceding job.condition WS frame */
  conditionInline?: boolean;
  /** True when gateway believes conditionKey is already hot in this worker's local cache / KV cache */
  conditionCachedOnWorker?: boolean;
}

export interface JobCancelHeader extends EnvelopeHeader {
  type: "job.cancel";
  jobId: string;
}

export interface JobImageHeader extends EnvelopeHeader {
  type: "job.image";
  jobId: string;
  index: number;
  total: number;
  width: number;
  height: number;
  seed: number;
  format: "png" | "jpeg" | "webp";
  timings: StageTimings;
  backend: string;
  /** Optional worker-precomputed thumbnail (~15-25KB WebP) so gateway spends 0 CPU transcoding */
  thumbB64?: string;
  thumbMime?: "image/webp" | "image/jpeg";
}

export interface JobErrorHeader extends EnvelopeHeader {
  type: "job.error";
  jobId: string;
  message: string;
  cancelled?: boolean;
  retryable?: boolean;
  resourceExhausted?: boolean;
  ramUsedMb?: number;
  vramUsedMb?: number;
  selfVramUsedMb?: number;
}

export interface CutoutDispatchHeader extends EnvelopeHeader {
  type: "cutout.dispatch";
  jobId: string;
  bg: "white" | "transparent";
  outputFormat?: "jpeg" | "png" | "webp";
  returnMask?: boolean;
}

export interface CutoutMaskHeader extends EnvelopeHeader {
  type: "cutout.mask";
  jobId: string;
}

export interface CutoutResultHeader extends EnvelopeHeader {
  type: "cutout.result";
  jobId: string;
  contentType: string;
  width: number;
  height: number;
  foregroundRatio: number;
  timings: CutoutTimings;
  model: string;
  hasMask?: boolean;
  thumbB64?: string;
  thumbMime?: "image/webp" | "image/jpeg";
}

export interface CutoutErrorHeader extends EnvelopeHeader {
  type: "cutout.error";
  jobId: string;
  message: string;
}

export interface FaceDispatchHeader extends EnvelopeHeader {
  type: "face.dispatch";
  jobId: string;
  scoreThreshold?: number;
  nmsThreshold?: number;
  maxFaces?: number;
  extractEmbeddings?: boolean;
}

export interface FaceResultHeader extends EnvelopeHeader {
  type: "face.result";
  jobId: string;
}

export interface FaceErrorHeader extends EnvelopeHeader {
  type: "face.error";
  jobId: string;
  message: string;
}

export interface VideoFrameHeader extends EnvelopeHeader {
  type: "video.frame";
  jobId: string;
  slot: "first" | "last" | "ref" | "ref_audio";
  refIndex?: number;
}

export interface VideoDispatchHeader extends EnvelopeHeader {
  type: "video.dispatch";
  jobId: string;
  modelId: string;
  mode: "t2va" | "fl2va" | "ref2va";
  prompt: string;
  width: number;
  height: number;
  frames: number;
  steps?: number;
  seed?: number;
  sampler?: "res_multistep" | "euler" | "lcm";
  sigmas?: string;
  roughMode?: number;
  useRelayVsr2x?: boolean;
  vsrDetail?: number;
  mdWindow?: number;
  mdOverlap?: number;
  mdBlend?: "pin" | "dpb" | "warmup" | "average";
  dpbRefreshBeat?: boolean;
  codecSkip?: number;
  codecGop?: number;
  spark?: number;
  spectral?: "off" | "on" | "speed";
  refCount: number;
  hasFirstFrame?: boolean;
  hasLastFrame?: boolean;
}

export interface VideoProgressHeader extends EnvelopeHeader {
  type: "video.progress";
  jobId: string;
  stage: "prepare" | "encode" | "denoise" | "vae" | "mux";
  step?: number;
  totalSteps?: number;
  pct: number;
  message: string;
}

export interface VideoResultHeader extends EnvelopeHeader {
  type: "video.result";
  jobId: string;
  width: number;
  height: number;
  frames: number;
  seed: number;
  durationMs: number;
  backend: string;
  thumbB64?: string;
  thumbMime?: "image/webp" | "image/jpeg";
}

export interface VideoErrorHeader extends EnvelopeHeader {
  type: "video.error";
  jobId: string;
  message: string;
  cancelled?: boolean;
  retryable?: boolean;
  resourceExhausted?: boolean;
  ramUsedMb?: number;
  vramUsedMb?: number;
  selfVramUsedMb?: number;
}

export interface VideoCancelHeader extends EnvelopeHeader {
  type: "video.cancel";
  jobId: string;
}

export interface TtsRefAudioHeader extends EnvelopeHeader {
  type: "tts.ref_audio";
  jobId: string;
  ext?: string;
}

export interface TtsRefEmbeddingHeader extends EnvelopeHeader {
  type: "tts.ref_embedding";
  jobId: string;
}

export interface TtsDispatchHeader extends EnvelopeHeader {
  type: "tts.dispatch";
  jobId: string;
  action: TtsAction;
  modelSize?: TtsModelSize;
  text?: string;
  voice?: string;
  instruct?: string;
  language?: string;
  seed?: number;
  chunkFrames?: number;
  pronunciations?: Record<string, string>;
  refText?: string;
  responseFormat?: TtsAudioFormat;
  hasRefAudio?: boolean;
  hasEmbedding?: boolean;
}

export interface TtsResultHeader extends EnvelopeHeader {
  type: "tts.result";
  jobId: string;
  action: TtsAction;
  contentType: string;
  sampleRate: number;
  durationMs: number;
  inferMs: number;
  backend: string;
  speakers?: TtsSpeakerInfo[];
  customVoiceInstruct?: boolean;
}

export interface TtsErrorHeader extends EnvelopeHeader {
  type: "tts.error";
  jobId: string;
  message: string;
}

export interface UpscaleDispatchHeader extends EnvelopeHeader {
  type: "upscale.dispatch";
  jobId: string;
  scale: UpscaleScale;
  creativity: number;
  outputFormat: "png" | "jpeg" | "webp";
}

export interface UpscaleProgressHeader extends EnvelopeHeader {
  type: "upscale.progress";
  jobId: string;
  stage: "vae_enc" | "dit" | "vae_dec" | "wavelet";
  pct: number;
  message: string;
}

export interface UpscaleResultHeader extends EnvelopeHeader {
  type: "upscale.result";
  jobId: string;
  contentType: string;
  width: number;
  height: number;
  sourceWidth: number;
  sourceHeight: number;
  scale: UpscaleScale;
  creativity: number;
  timings: UpscaleTimings;
  model: string;
  thumbB64?: string;
  thumbMime?: "image/webp" | "image/jpeg";
}

export interface UpscaleErrorHeader extends EnvelopeHeader {
  type: "upscale.error";
  jobId: string;
  message: string;
  cancelled?: boolean;
  retryable?: boolean;
  resourceExhausted?: boolean;
  ramUsedMb?: number;
  vramUsedMb?: number;
  selfVramUsedMb?: number;
}

export interface UpscaleCancelHeader extends EnvelopeHeader {
  type: "upscale.cancel";
  jobId: string;
}

export interface DecodedEnvelope {
  header: EnvelopeHeader;
  payload: Buffer;
}

const EMPTY_BUF = Buffer.alloc(0);

/**
 * Self-describing binary framing:
 *   [4-byte uint32 BE headerLen][UTF-8 JSON header][optional raw binary payload]
 * Eliminates JSON/Binary frame interleaving races under concurrent WebSocket sends.
 */
export function encodeEnvelope(header: EnvelopeHeader, payload?: Buffer | Uint8Array): Buffer {
  const headerBytes = Buffer.from(JSON.stringify(header), "utf8");
  const body = payload && payload.byteLength > 0 ? Buffer.from(payload.buffer, payload.byteOffset, payload.byteLength) : EMPTY_BUF;
  const out = Buffer.allocUnsafe(4 + headerBytes.length + body.length);
  out.writeUInt32BE(headerBytes.length, 0);
  headerBytes.copy(out, 4);
  if (body.length > 0) {
    body.copy(out, 4 + headerBytes.length);
  }
  return out;
}

export function decodeEnvelope(raw: string | Buffer | ArrayBuffer | Uint8Array): DecodedEnvelope {
  if (typeof raw === "string") {
    return { header: JSON.parse(raw) as EnvelopeHeader, payload: EMPTY_BUF };
  }
  const buf =
    raw instanceof Buffer
      ? raw
      : raw instanceof ArrayBuffer
        ? Buffer.from(raw)
        : Buffer.from(raw.buffer, raw.byteOffset, raw.byteLength);

  if (buf.length < 4) {
    throw new Error("Invalid cluster envelope: shorter than 4 bytes");
  }
  const headerLen = buf.readUInt32BE(0);
  if (headerLen <= 0 || 4 + headerLen > buf.length) {
    throw new Error(`Invalid cluster envelope header length: ${headerLen} (frame=${buf.length})`);
  }
  const headerJson = buf.subarray(4, 4 + headerLen).toString("utf8");
  const header = JSON.parse(headerJson) as EnvelopeHeader;
  const payload = buf.subarray(4 + headerLen);
  return { header, payload };
}

export function presetToWorkerInfo(p: EngineDescriptor): WorkerPresetInfo {
  return {
    id: p.id,
    label: p.label,
    family: p.family,
    isTurboModel: p.isTurboModel,
    defaultSteps: p.defaultSteps,
  };
}
