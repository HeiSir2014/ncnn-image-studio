import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import type { EngineDescriptor } from "./engines/driver";

export type ModelPreset = EngineDescriptor;
export type ServerRole = "standalone" | "gateway" | "worker";
export type WorkerPipelineRole = "full" | "encode" | "denoise";

export interface DesktopUserConfig {
  modelsDir?: string;
  outputDir?: string;
  hfEndpoint?: string;
}

export interface RequestScope {
  role: "admin" | "user" | "trial";
  ownerId: string;
  isAdmin: boolean;
  trialId?: string;
  canAccessMedia?: (bucket: "static" | "refs", filename: string) => boolean;
  registerMedia?: (bucket: "static" | "refs", filename: string) => void;
  trialPermit?: {
    commit: () => void;
    refund: () => void;
  };
}

export interface ServerConfig {
  requestScope?: RequestScope;
  role: ServerRole;
  desktopMode: boolean;
  desktopToken: string;
  resourceDir: string;
  dataDir: string;
  modelsDir: string;
  outputRootDir: string;
  modelsInstalled: boolean;
  hfEndpoint: string;
  port: number;
  host: string;
  backend: "cli" | "c_api";
  modelDir: string;
  isTurboModel: boolean;
  binPath: string;
  dllPath: string;
  h3VideoBinPath: string;
  h3VideoModelDir: string;
  h3VideoPika6ModelDir?: string;
  h3LatentUpscalerDir?: string;
  h3RelayVsrWanPath?: string;
  h3RelayVsrVaePath?: string;
  ttsBinPath: string;
  ttsModelsDir?: string;
  ttsBaseModelDir?: string;
  ttsBase06bDir?: string;
  ttsBase17bDir?: string;
  ttsCustomVoiceModelDir?: string;
  ttsCustomVoice06bDir?: string;
  ttsCustomVoice17bDir?: string;
  ttsVoiceDesignModelDir?: string;
  ttsPronunciationsFile?: string;
  ttsDevice: string;
  ttsPort: number;
  ttsIdleUnloadSec: number;
  ttsExternalUrl?: string;
  cutoutModelDir: string;
  faceModelDir: string;
  faceGpuId: number;
  upscaleBinPath: string;
  upscaleModelDir: string;
  gpuId?: number;
  loraDir: string;
  allowLocalRefFiles: boolean;
  localRefRoot: string;
  allowRemoteRefUrls: boolean;
  corsOrigin: string;
  maxQueueDepth: number;
  idleUnloadSec: number;
  defaultModelName: string;
  presets: ModelPreset[];
  publicBaseUrl: string;
  staticDir: string;
  maxStorageMb: number;
  authRequired: boolean;
  apiKeys: string[];
  userApiKeys: string[];
  workerTokens: string[];
  sessionSecret: string;
  sessionTtlSec: number;
  publicTrialEnabled: boolean;
  adminLoginPath: string;
  brandName: string;
  brandTagline: string;
  brandLogoDir: string;
  analyticsGaId: string;
  analyticsBaiduId: string;
  telemetryEnabled: boolean;
  shareTtlDays: number;
  trustedProxies: string[];
  trialTtlHours: number;
  trialPointsPerKey: number;
  trialLlmQuotaPerKey: number;
  trialVideoCostPoints: number;
  trialMaxKeysPerIpPerChannel: number;
  trialIpDailyPointsCap: number;
  trialGlobalDailyPoints: number;
  trialGlobalLlmDailyLimit: number;
  trialAgentPowBaseBits: number;
  trialAllowedModels: string[];
  trialMaxImagePixels: number;
  trialMaxRefImages: number;
  trialMaxVideoRes: "360P" | "480P" | "720P";
  trialMaxVideoFrames: number;
  trialMaxConcurrencyPerKey: number;
  trialMaxQueued: number;
  trialLlmMaxPromptChars: number;
  trialLlmRpm: number;
  gatewayUrl: string;
  workerId: string;
  workerToken: string;
  workerResumeGraceMs: number;
  /** Pipeline stage roles this worker accepts: "full", "encode", "denoise". Default: ["full"]. */
  workerRoles: WorkerPipelineRole[];
  /** Optional LAN group label (e.g. "lan-home"); auto-inferred from private IPv4 /24 if omitted. */
  workerLanGroup: string;
  /** Local LAN HTTP base URL advertised by encoder workers for direct condition blob fetch. */
  workerLanUrl: string;
  /** Local HTTP port for direct LAN condition blob server on encoder workers (0 disables). */
  workerLanPort: number;
}

export function isCompiledBinary(dir = import.meta.dir): boolean {
  return dir.startsWith("/$bunfs") || dir.includes("~BUN") || dir.includes("$bunfs");
}

function looksLikeAppRoot(dir: string): boolean {
  try {
    return (
      fs.existsSync(path.join(dir, "models")) ||
      fs.existsSync(path.join(dir, "server", ".env.worker")) ||
      fs.existsSync(path.join(dir, ".env.worker")) ||
      fs.existsSync(path.join(dir, "bin"))
    );
  } catch {
    return false;
  }
}

export function resolveAppRootDir(): string {
  const explicit = process.env.QI_ROOT_DIR?.trim();
  if (explicit) return path.resolve(explicit);
  if (!isCompiledBinary()) {
    return path.resolve(import.meta.dir, "..", "..");
  }
  const exeDir = path.dirname(path.resolve(process.execPath));
  const candidates = [exeDir, path.dirname(exeDir), process.cwd()];
  for (const candidate of candidates) {
    if (looksLikeAppRoot(candidate)) return candidate;
  }
  return process.cwd();
}

export function loadEnvFileIfExists(filePath: string): boolean {
  if (!filePath || !fs.existsSync(filePath)) return false;
  try {
    const content = fs.readFileSync(filePath, "utf8");
    for (const rawLine of content.split(/\r?\n/)) {
      const line = rawLine.trim();
      if (!line || line.startsWith("#")) continue;
      const eqIdx = line.indexOf("=");
      if (eqIdx <= 0) continue;
      const key = line.slice(0, eqIdx).trim();
      let val = line.slice(eqIdx + 1).trim();
      if (
        val.length >= 2 &&
        ((val.startsWith('"') && val.endsWith('"')) || (val.startsWith("'") && val.endsWith("'")))
      ) {
        val = val.slice(1, -1);
      }
      if (process.env[key] === undefined) {
        process.env[key] = val;
      }
    }
    return true;
  } catch {
    return false;
  }
}

export interface ParsedRuntimeCli {
  role?: ServerRole;
  envFile?: string;
  rootDir?: string;
  showHelp: boolean;
  showVersion: boolean;
}

export function parseRuntimeCliArgs(argv: string[]): ParsedRuntimeCli {
  const out: ParsedRuntimeCli = { showHelp: false, showVersion: false };
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if ((arg === "--role" || arg === "-r") && argv[i + 1]) {
      const r = argv[++i].trim().toLowerCase();
      if (r === "worker" || r === "gateway" || r === "standalone") out.role = r;
    } else if ((arg === "--env" || arg === "-e") && argv[i + 1]) {
      out.envFile = argv[++i].trim();
    } else if (arg === "--root" && argv[i + 1]) {
      out.rootDir = argv[++i].trim();
    } else if (arg === "--help" || arg === "-h") {
      out.showHelp = true;
    } else if (arg === "--version" || arg === "-v") {
      out.showVersion = true;
    }
  }
  return out;
}

/**
 * Bootstraps CLI flags (`--role`, `--env`, `--root`, `--help`, `--version`) and auto-loads
 * `.env.worker` / `.env` directly inside the runtime entrypoint so compiled standalone binaries
 * (`ncnn-studio-worker`) run with zero external Bun installation or nested launcher processes.
 */
export function bootstrapRuntimeCli(argv = process.argv.slice(2)): {
  exitCode?: number;
  loadedEnvPath?: string;
} {
  const cli = parseRuntimeCliArgs(argv);
  if (cli.showHelp) {
    console.log(
      [
        "ncnn-image-studio standalone server / GPU worker",
        "",
        "Usage:",
        "  ncnn-studio-worker --role worker [--env <path>] [--root <dir>]",
        "  ncnn-studio-worker --role standalone [--env <path>] [--root <dir>]",
        "  ncnn-studio-worker --role gateway [--env <path>] [--root <dir>]",
        "",
        "Options:",
        "  -r, --role <worker|standalone|gateway>  Runtime role (overrides QI_ROLE)",
        "  -e, --env <path>                        Explicit env file to load",
        "      --root <dir>                        Explicit project/data root directory",
        "  -v, --version                           Print runtime build info",
        "  -h, --help                              Show this help message",
      ].join("\n")
    );
    return { exitCode: 0 };
  }
  if (cli.showVersion) {
    const mode = isCompiledBinary() ? "compiled-standalone" : "bun-script";
    console.log(`ncnn-image-studio (${mode}, ${process.platform}-${process.arch})`);
    return { exitCode: 0 };
  }

  if (cli.rootDir) {
    process.env.QI_ROOT_DIR = path.resolve(cli.rootDir);
  }
  const rootDir = resolveAppRootDir();
  const effectiveRole = (cli.role ?? process.env.QI_ROLE ?? "standalone").trim().toLowerCase();

  let loadedEnvPath: string | undefined;
  if (cli.envFile) {
    const explicitPath = path.isAbsolute(cli.envFile)
      ? cli.envFile
      : path.resolve(process.cwd(), cli.envFile);
    if (loadEnvFileIfExists(explicitPath)) loadedEnvPath = explicitPath;
  } else {
    const exeDir = path.dirname(path.resolve(process.execPath));
    const candidates =
      effectiveRole === "worker"
        ? [
            path.join(rootDir, "server", ".env.worker"),
            path.join(rootDir, ".env.worker"),
            path.join(exeDir, ".env.worker"),
          ]
        : [path.join(rootDir, ".env"), path.join(rootDir, "server", ".env"), path.join(exeDir, ".env")];
    for (const candidate of candidates) {
      if (loadEnvFileIfExists(candidate)) {
        loadedEnvPath = candidate;
        break;
      }
    }
  }

  if (cli.role) {
    process.env.QI_ROLE = cli.role;
  }

  return { loadedEnvPath };
}

export function resolveResourceDir(): string {
  const envDir = process.env.QI_RESOURCE_DIR?.trim();
  return envDir ? path.resolve(envDir) : resolveAppRootDir();
}

export function resolveDataDir(): string {
  const envDir = process.env.QI_DATA_DIR?.trim();
  return envDir ? path.resolve(envDir) : resolveAppRootDir();
}

export function getDesktopConfigPath(dataDir = resolveDataDir()): string {
  return path.join(dataDir, "desktop-config.json");
}

export function loadDesktopUserConfig(dataDir = resolveDataDir()): DesktopUserConfig {
  const cfgPath = getDesktopConfigPath(dataDir);
  if (!fs.existsSync(cfgPath)) return {};
  try {
    const parsed = JSON.parse(fs.readFileSync(cfgPath, "utf8")) as DesktopUserConfig;
    return {
      modelsDir: typeof parsed.modelsDir === "string" && parsed.modelsDir.trim() ? parsed.modelsDir.trim() : undefined,
      outputDir: typeof parsed.outputDir === "string" && parsed.outputDir.trim() ? parsed.outputDir.trim() : undefined,
      hfEndpoint:
        typeof parsed.hfEndpoint === "string" && parsed.hfEndpoint.trim()
          ? parsed.hfEndpoint.trim().replace(/\/+$/, "")
          : undefined,
    };
  } catch {
    return {};
  }
}

export function saveDesktopUserConfig(
  patch: Partial<DesktopUserConfig>,
  dataDir = resolveDataDir()
): DesktopUserConfig {
  const current = loadDesktopUserConfig(dataDir);
  const next: DesktopUserConfig = {
    modelsDir: patch.modelsDir !== undefined ? patch.modelsDir.trim() || undefined : current.modelsDir,
    outputDir: patch.outputDir !== undefined ? patch.outputDir.trim() || undefined : current.outputDir,
    hfEndpoint:
      patch.hfEndpoint !== undefined
        ? patch.hfEndpoint.trim().replace(/\/+$/, "") || undefined
        : current.hfEndpoint,
  };
  fs.mkdirSync(dataDir, { recursive: true });
  fs.writeFileSync(getDesktopConfigPath(dataDir), `${JSON.stringify(next, null, 2)}\n`, "utf8");
  return next;
}

const BIREFNET_REQUIRED_FILES = [
  "dyn_bb_full.ncnn.param",
  "dyn_bb_half.ncnn.param",
  "dyn_bb_shared_fp16.bin",
  "dyn_dec_native_fp32.param",
  "dyn_dec_native_fp32.bin",
];

export function hasCutoutModelFiles(modelDir: string): boolean {
  try {
    return BIREFNET_REQUIRED_FILES.every((f) => fs.existsSync(path.join(modelDir, f)));
  } catch {
    return false;
  }
}

export function resolveModelPreset(cfg: ServerConfig, requestedModel?: string): ModelPreset {
  if (requestedModel) {
    const key = requestedModel.trim().toLowerCase();
    const matched = cfg.presets.find((p) => p.id.toLowerCase() === key);
    if (matched) return matched;
  }
  return cfg.presets[0];
}

export function loadConfig(): ServerConfig {
  const REPO_ROOT_DIR = resolveAppRootDir();
  const desktopMode = process.env.QI_DESKTOP_MODE === "1";
  const desktopToken = (process.env.QI_DESKTOP_TOKEN ?? "").trim();
  const resourceDir = resolveResourceDir();
  const dataDir = resolveDataDir();
  const userCfg = loadDesktopUserConfig(dataDir);
  const modelsDir = path.resolve(
    process.env.QI_MODELS_DIR?.trim() || userCfg.modelsDir || path.join(dataDir, "models")
  );
  const outputRootDir = path.resolve(
    process.env.QI_OUTPUT_DIR?.trim() || userCfg.outputDir || path.join(dataDir, "outputs")
  );
  const hfEndpoint = (
    process.env.HF_ENDPOINT?.trim() ||
    userCfg.hfEndpoint ||
    (desktopMode ? "https://hf-mirror.com" : "https://huggingface.co")
  ).replace(/\/+$/, "");

  const rawRole = (process.env.QI_ROLE ?? "standalone").trim().toLowerCase();
  const role: ServerRole =
    rawRole === "gateway" || rawRole === "worker" ? rawRole : "standalone";
  const port = Number(process.env.PORT ?? 8787);
  const host = process.env.HOST ?? "127.0.0.1";
  const backend = (process.env.QI_BACKEND === "cli" ? "cli" : "c_api") as "cli" | "c_api";
  const loraDir = process.env.QI_LORA_DIR ?? path.join(modelsDir, "loras");
  const fun4StepLora = path.join(loraDir, "Qwen-Image-2.1-Fun-Acc-4Step.safetensors");
  const has4StepLora = fs.existsSync(fun4StepLora);

  const candidates: ModelPreset[] = [];

  const base4StepCandidates: Array<{ dir: string; label: string }> = [
    {
      dir: path.join(modelsDir, "qwenimage21-q8sq-base-4step"),
      label: "Qwen-Image-2.1 4-Step Base Q8_SQ（默认·INT8 极速）",
    },
    {
      dir: path.join(modelsDir, "qwenimage21-q4sq-base-4step"),
      label: "Qwen-Image-2.1 4-Step Base Q4_SQ（默认·SmoothQuant 极速）",
    },
    {
      dir: path.join(modelsDir, "qwenimage21-q4-sq-base-4step"),
      label: "Qwen-Image-2.1 4-Step Base Q4_SQ（默认·SmoothQuant 极速）",
    },
    {
      dir: path.join(modelsDir, "qwenimage21-q4-base-4step"),
      label: "Qwen-Image-2.1 4-Step Base Q4（默认·官方极速）",
    },
  ];
  const base4Step = base4StepCandidates.find((c) =>
    fs.existsSync(path.join(c.dir, "transformer", "blocks.ncnn.bin"))
  );
  if (has4StepLora && base4Step) {
    candidates.push({
      id: "qwen-image-2.1-4step",
      label: base4Step.label,
      family: "qwen-image-2.1",
      modelDir: base4Step.dir,
      isTurboModel: false,
      defaultSteps: 4,
      defaultLoraPath: fun4StepLora,
      defaultLoraScale: 1.0,
    });
  }

  const turboCandidates: Array<{ dir: string; label: string }> = [
    {
      dir: path.join(modelsDir, "qwenimage21-q8sq-turbo"),
      label: "Qwen-Image-2.1 8-Step Turbo Q8_SQ（INT8 极速）",
    },
    {
      dir: path.join(modelsDir, "qwenimage21-q4sq-turbo"),
      label: "Qwen-Image-2.1 8-Step Turbo Q4_SQ（SmoothQuant 8 步）",
    },
    {
      dir: path.join(modelsDir, "qwenimage21-q4-sq-turbo"),
      label: "Qwen-Image-2.1 8-Step Turbo Q4_SQ（SmoothQuant 8 步）",
    },
    {
      dir: path.join(modelsDir, "qwenimage21-q4-turbo"),
      label: "Qwen-Image-2.1 8-Step Turbo Q4（标准 8 步）",
    },
  ];
  const turboModel = turboCandidates.find((c) =>
    fs.existsSync(path.join(c.dir, "transformer", "blocks.ncnn.bin"))
  );
  if (turboModel) {
    candidates.push({
      id: "qwen-image-2.1-turbo",
      label: turboModel.label,
      family: "qwen-image-2.1",
      modelDir: turboModel.dir,
      isTurboModel: true,
      defaultSteps: 8,
    });
  }

  const turbo4StepDir = path.join(modelsDir, "qwenimage21-q4-turbo-4step");
  if (has4StepLora && fs.existsSync(path.join(turbo4StepDir, "transformer", "blocks.ncnn.bin"))) {
    candidates.push({
      id: "qwen-image-2.1-turbo-4step",
      label: "Qwen-Image-2.1 4-Step Turbo Q4（混血 0.5）",
      family: "qwen-image-2.1",
      modelDir: turbo4StepDir,
      isTurboModel: false,
      defaultSteps: 4,
      defaultLoraPath: fun4StepLora,
      defaultLoraScale: 0.5,
    });
  }

  const zImageTurboDir = path.join(modelsDir, "z-image-turbo");
  if (fs.existsSync(path.join(zImageTurboDir, "z_image_turbo_transformer_unified.ncnn.bin"))) {
    candidates.push({
      id: "z-image-turbo",
      label: "Z-Image-Turbo 9-Step（Q8 DiT · 写实极速）",
      family: "zimage",
      modelDir: zImageTurboDir,
      isTurboModel: true,
      defaultSteps: 9,
    });
  }

  const h3ImageCandidates: Array<{ dir: string; label: string }> = [
    {
      dir: path.join(modelsDir, "h3image-direct-q8sq"),
      label: "MiniMax H3-Image 6-Step（Pure Q8_SQ · 原生 INT8 电影质感/10图编辑）",
    },
    {
      dir: path.join(modelsDir, "h3image-hybrid-q8a4f"),
      label: "MiniMax H3-Image 6-Step（Attn-Q8_SQ + FFN-Q4_SQ · 原生 INT8 电影质感/10图编辑）",
    },
    {
      dir: path.join(modelsDir, "h3image-direct-q4sq"),
      label: "MiniMax H3-Image 6-Step（Direct Q4_SQ · 原生 INT8 电影质感/10图编辑）",
    },
    {
      dir: path.join(modelsDir, "h3image-q4sq"),
      label: "MiniMax H3-Image 6-Step（Q4_SQ · INT8 电影质感/10图编辑）",
    },
    {
      dir: path.join(modelsDir, "h3image"),
      label: "MiniMax H3-Image 6-Step（Q4_1 · 电影质感/10图编辑）",
    },
  ];
  const h3Image = h3ImageCandidates.find((c) =>
    fs.existsSync(path.join(c.dir, "transformer", "transformer-core.ncnn.bin"))
  );
  if (h3Image) {
    candidates.push({
      id: "minimax-h3-image",
      label: h3Image.label,
      family: "h3image",
      modelDir: h3Image.dir,
      isTurboModel: true,
      defaultSteps: 6,
    });
  }

  const hasFlux3Model = (dir: string) =>
    fs.existsSync(path.join(dir, "transformer", "single_blocks.ncnn.bin"));
  const flux3Candidates: Array<{ dir: string; label: string }> = [
    {
      dir: path.join(modelsDir, "flux3-klein-q8sq"),
      label: "FLUX.3 Klein 16-Step（Q8_SQ · 8-bit 写实写真/2K/4K/多图编辑）",
    },
    {
      dir: path.join(modelsDir, "flux3-klein-q8"),
      label: "FLUX.3 Klein 16-Step（Q8 · 高精度写真/2K/4K/多图编辑）",
    },
    {
      dir: path.join(modelsDir, "flux3-klein-q4sq"),
      label: "FLUX.3 Klein 16-Step（Q4_SQ · 极速轻量写真/2K/4K/多图编辑）",
    },
    {
      dir: path.join(modelsDir, "flux3-klein"),
      label: "FLUX.3 Klein 16-Step（写真/2K/4K/多图编辑）",
    },
    {
      dir: path.join(modelsDir, "flux3"),
      label: "FLUX.3 Klein 16-Step（写真/2K/4K/多图编辑）",
    },
    {
      dir: path.join(modelsDir, "flux3-klein-q4"),
      label: "FLUX.3 Klein 16-Step（Q4 · 标准量化写真/2K/4K/多图编辑）",
    },
  ];
  const flux3Image = flux3Candidates.find((c) => hasFlux3Model(c.dir));
  if (flux3Image) {
    candidates.push({
      id: "flux3-klein",
      label: flux3Image.label,
      family: "flux3",
      modelDir: flux3Image.dir,
      isTurboModel: true,
      defaultSteps: 16,
    });
  }
  const flux3ExtraVariants: Array<{ id: string; dir: string; label: string }> = [
    {
      id: "flux3-klein-q4sq",
      dir: path.join(modelsDir, "flux3-klein-q4sq"),
      label: "FLUX.3 Klein 16-Step（Q4_SQ · 极速轻量写真/2K/4K/多图编辑）",
    },
    {
      id: "flux3-klein-q8",
      dir: path.join(modelsDir, "flux3-klein-q8"),
      label: "FLUX.3 Klein 16-Step（Q8 · 高精度写真/2K/4K/多图编辑）",
    },
    {
      id: "flux3-klein-q4",
      dir: path.join(modelsDir, "flux3-klein-q4"),
      label: "FLUX.3 Klein 16-Step（Q4 · 标准量化写真/2K/4K/多图编辑）",
    },
  ];
  for (const variant of flux3ExtraVariants) {
    if (flux3Image?.dir !== variant.dir && hasFlux3Model(variant.dir)) {
      candidates.push({
        id: variant.id,
        label: variant.label,
        family: "flux3",
        modelDir: variant.dir,
        isTurboModel: true,
        defaultSteps: 16,
      });
    }
  }

  const hasIdeogramModel = (dir: string) =>
    fs.existsSync(path.join(dir, "transformer", "blocks.ncnn.bin")) &&
    fs.existsSync(path.join(dir, "transformer", "time_mod.bin"));
  const ideogramCandidates: Array<{ dir: string; label: string }> = [
    {
      dir: path.join(modelsDir, "ideogram-4.6-q8sq"),
      label: "Ideogram 4.6 12-Step（Q8_SQ · 精准文字海报/全身人像/多图编辑）",
    },
    {
      dir: path.join(modelsDir, "ideogram-4.6-q4sq"),
      label: "Ideogram 4.6 12-Step（Q4_SQ · 文字海报/多图编辑）",
    },
    {
      dir: path.join(modelsDir, "ideogram-4.6"),
      label: "Ideogram 4.6 12-Step（文字海报/多图编辑）",
    },
  ];
  const ideogramModel = ideogramCandidates.find((c) => hasIdeogramModel(c.dir));
  if (ideogramModel) {
    candidates.push({
      id: "ideogram-4.6",
      label: ideogramModel.label,
      family: "ideogram",
      modelDir: ideogramModel.dir,
      isTurboModel: true,
      defaultSteps: 12,
    });
  }

  const hasH3Fl2va = (dir: string) =>
    fs.existsSync(path.join(dir, "transformer", "fl2va", "transformer-core.ncnn.bin"));
  const hasH3Ref2va = (dir: string) =>
    fs.existsSync(path.join(dir, "transformer", "ref2va", "transformer-core.ncnn.bin"));
  const hasH3VideoComplete = (dir: string) => hasH3Fl2va(dir) && hasH3Ref2va(dir);
  const hasH3VideoInDir = (dir: string) => hasH3Fl2va(dir) || hasH3Ref2va(dir);
  const h3VideoDirCandidates = [
    process.env.H3VIDEO_MODEL_DIR ?? "",
    path.join(modelsDir, "h3-turbo8-v12-q8sq"),
    path.join(modelsDir, "h3-turbo8-direct-q8sq"),
    path.join(modelsDir, "h3-turbo8-direct-q4sq"),
    path.join(modelsDir, "h3-turbo8-q4sq"),
    path.join(modelsDir, "h3-turbo8"),
    path.join(modelsDir, "h3"),
    path.join(modelsDir, "h3-turbo4-q4sq"),
    path.join(modelsDir, "h3-turbo4"),
    path.join(modelsDir, "h3-pika6-direct-q8sq"),
    path.join(modelsDir, "h3-pika6-direct-q4sq"),
    path.join(modelsDir, "h3-pika6-q4sq"),
  ].filter(Boolean);
  const h3VideoPika6DirCandidates = [
    process.env.H3VIDEO_PIKA6_MODEL_DIR ?? "",
    path.join(modelsDir, "h3-pika6-direct-q8sq"),
    path.join(modelsDir, "h3-pika6-direct-q4sq"),
    path.join(modelsDir, "h3-pika6-q4sq"),
  ].filter(Boolean);
  const h3VideoPika6ModelDir = h3VideoPika6DirCandidates.find((d) => hasH3Ref2va(d));
  // Prefer explicit env override, then the highest-priority complete (FL2VA + Ref2VA) directory,
  // falling back to any partial directory so an incomplete experimental dir never shadows a complete one.
  const h3VideoDir =
    (process.env.H3VIDEO_MODEL_DIR && hasH3VideoInDir(process.env.H3VIDEO_MODEL_DIR)
      ? process.env.H3VIDEO_MODEL_DIR
      : undefined) ??
    h3VideoDirCandidates.find((d) => hasH3VideoComplete(d)) ??
    h3VideoDirCandidates.find((d) => hasH3VideoInDir(d)) ??
    (process.env.H3VIDEO_MODEL_DIR ?? path.join(modelsDir, "h3"));
  const isWin = process.platform === "win32";
  const h3VideoExeName = isWin ? "h3-ncnn-vulkan.exe" : "h3-ncnn-vulkan";
  const h3VideoBinCandidates = [
    process.env.H3VIDEO_BIN_PATH ?? "",
    path.join(resourceDir, "bin", h3VideoExeName),
    path.join(REPO_ROOT_DIR, "bin", h3VideoExeName),
    path.join(REPO_ROOT_DIR, "h3-ncnn-vulkan", "build", h3VideoExeName),
    path.join(REPO_ROOT_DIR, "h3-ncnn-vulkan", "build", "Release", h3VideoExeName),
  ].filter(Boolean);
  const h3VideoBinPath =
    h3VideoBinCandidates.find((p) => fs.existsSync(p)) ?? path.join(resourceDir, "bin", h3VideoExeName);
  const h3UpscalerCandidates = [
    process.env.H3_LATENT_UPSCALER_DIR ?? "",
    path.join(modelsDir, "h3-latent-upscaler"),
  ].filter(Boolean);
  const h3LatentUpscalerDir = h3UpscalerCandidates.find(
    (d) =>
      fs.existsSync(path.join(d, "upscaler_in.ncnn.bin")) &&
      fs.existsSync(path.join(d, "upscaler_out.ncnn.bin"))
  );
  const h3RelayVsrWanPath = [
    process.env.H3_RELAYVSR_WAN_PATH ?? "",
    path.join(modelsDir, "relayvsr", "relayvsr_x2_lightx2v_int8_convrot.safetensors"),
  ]
    .filter(Boolean)
    .find((p) => fs.existsSync(p));
  const h3RelayVsrVaePath = [
    process.env.H3_RELAYVSR_VAE_PATH ?? "",
    path.join(modelsDir, "relayvsr", "relayvsr_flash_vae_x2_fp32.safetensors"),
  ]
    .filter(Boolean)
    .find((p) => fs.existsSync(p));

  // Pure-Rust Qwen3-TTS (qwen3-tts-candle) binary & local model discovery
  const ttsExeName = isWin ? "tts-server.exe" : "tts-server";
  const ttsBinCandidates = [
    process.env.TTS_BIN_PATH ?? "",
    path.join(resourceDir, "bin", ttsExeName),
    path.join(REPO_ROOT_DIR, "bin", ttsExeName),
    path.join(REPO_ROOT_DIR, "qwen3-tts-candle", "target", "release", ttsExeName),
    path.join(path.dirname(REPO_ROOT_DIR), "qwen3-tts-candle", "target", "release", ttsExeName),
  ].filter(Boolean);
  const ttsBinPath =
    ttsBinCandidates.find((p) => fs.existsSync(p)) ?? path.join(resourceDir, "bin", ttsExeName);
  const ttsModelsDirCandidates = [
    process.env.TTS_MODELS_DIR ?? "",
    path.join(modelsDir, "qwen3-tts"),
    path.join(REPO_ROOT_DIR, "qwen3-tts-candle", "models"),
    path.join(path.dirname(REPO_ROOT_DIR), "qwen3-tts-candle", "models"),
  ].filter(Boolean);
  const hasTtsModel = (dir: string) => fs.existsSync(path.join(dir, "model.safetensors"));
  const ttsModelsDir = ttsModelsDirCandidates.find((d) => fs.existsSync(d));
  const pickTtsModel = (envVal: string | undefined, names: string[]): string | undefined => {
    if (envVal !== undefined) {
      const trimmed = envVal.trim();
      if (!trimmed || trimmed === "none" || trimmed === "off") return undefined;
      return fs.existsSync(trimmed) ? trimmed : undefined;
    }
    if (!ttsModelsDir) return undefined;
    for (const name of names) {
      const full = path.join(ttsModelsDir, name);
      if (hasTtsModel(full)) return full;
    }
    return undefined;
  };
  const ttsBase06bDir = ttsModelsDir && hasTtsModel(path.join(ttsModelsDir, "Qwen3-TTS-12Hz-0.6B-Base"))
    ? path.join(ttsModelsDir, "Qwen3-TTS-12Hz-0.6B-Base")
    : undefined;
  const ttsBase17bDir = ttsModelsDir && hasTtsModel(path.join(ttsModelsDir, "Qwen3-TTS-12Hz-1.7B-Base"))
    ? path.join(ttsModelsDir, "Qwen3-TTS-12Hz-1.7B-Base")
    : undefined;
  const ttsCustomVoice06bDir = ttsModelsDir && hasTtsModel(path.join(ttsModelsDir, "Qwen3-TTS-12Hz-0.6B-CustomVoice"))
    ? path.join(ttsModelsDir, "Qwen3-TTS-12Hz-0.6B-CustomVoice")
    : undefined;
  const ttsCustomVoice17bDir = ttsModelsDir && hasTtsModel(path.join(ttsModelsDir, "Qwen3-TTS-12Hz-1.7B-CustomVoice"))
    ? path.join(ttsModelsDir, "Qwen3-TTS-12Hz-1.7B-CustomVoice")
    : undefined;
  const ttsBaseModelDir = pickTtsModel(process.env.TTS_BASE_MODEL, [
    "Qwen3-TTS-12Hz-0.6B-Base",
    "Qwen3-TTS-12Hz-1.7B-Base",
  ]);
  const ttsCustomVoiceModelDir = pickTtsModel(process.env.TTS_CUSTOM_VOICE_MODEL, [
    "Qwen3-TTS-12Hz-1.7B-CustomVoice",
    "Qwen3-TTS-12Hz-0.6B-CustomVoice",
  ]);
  const ttsVoiceDesignModelDir = pickTtsModel(process.env.TTS_VOICE_DESIGN_MODEL, [
    "Qwen3-TTS-12Hz-1.7B-VoiceDesign",
  ]);
  const ttsPronunciationsFile = process.env.TTS_PRONUNCIATIONS_FILE?.trim() || undefined;
  const ttsDevice = process.env.TTS_DEVICE?.trim() || (isWin ? "cuda" : "auto");
  const ttsPort = Math.max(1024, Number(process.env.TTS_PORT ?? 5001));
  const ttsIdleUnloadSec = Math.max(0, Number(process.env.QI_TTS_IDLE_UNLOAD_SEC ?? 180));
  const ttsExternalUrl = process.env.TTS_SERVER_URL?.trim().replace(/\/+$/, "") || undefined;
  const hasH3VideoModel = hasH3VideoInDir(h3VideoDir);
  const hasRelayVsr = Boolean(h3RelayVsrWanPath && h3RelayVsrVaePath);
  const vsrSuffix = hasRelayVsr ? " + RelayVSR 2x 1080P" : "";
  if (hasH3VideoModel && fs.existsSync(h3VideoBinPath)) {
    const h3DirBase = path.basename(h3VideoDir.replace(/[\\/]+$/, "")).toLowerCase();
    const isH3Q8Sq = h3DirBase.includes("q8sq");
    const isH3Q4Sq = h3DirBase.includes("q4sq");
    const isH3Pika6 = h3DirBase.includes("pika6");
    const isH3Turbo4 = h3DirBase.includes("turbo4");
    const h3DefaultSteps = isH3Pika6 ? 6 : isH3Turbo4 ? 4 : 8;
    const h3QuantTag = isH3Q8Sq ? "Q8_SQ" : isH3Q4Sq ? "Q4_SQ" : "Q4_1";
    const h3StepTag = isH3Pika6 ? "Pika 6-Step" : isH3Turbo4 ? "4-Step" : "原生 8-Step";
    candidates.push({
      id: "minimax-h3-video",
      label: `MiniMax H3-Video（${h3QuantTag} ${h3StepTag}${vsrSuffix} · T2VA/FL2VA/Ref2VA）`,
      family: "h3video",
      modelDir: h3VideoDir,
      isTurboModel: true,
      defaultSteps: h3DefaultSteps,
    });
  }
  if (h3VideoPika6ModelDir && fs.existsSync(h3VideoBinPath)) {
    const pikaBase = path.basename(h3VideoPika6ModelDir.replace(/[\\/]+$/, "")).toLowerCase();
    const pikaQuantTag = pikaBase.includes("q8sq") ? "Q8_SQ" : "Q4_SQ";
    candidates.push({
      id: "minimax-h3-video-pika6",
      label: `MiniMax H3-Video Pika（${pikaQuantTag} 6-Step${vsrSuffix} · Ref2VA 极速）`,
      family: "h3video",
      modelDir: h3VideoPika6ModelDir,
      isTurboModel: true,
      defaultSteps: 6,
    });
  }

  // Respect explicit QI_MODEL_DIR override if provided
  if (process.env.QI_MODEL_DIR) {
    const customDir = process.env.QI_MODEL_DIR;
    const norm = path.basename(customDir.replace(/[\\/]+$/, "")).toLowerCase();
    const isTurbo = norm.endsWith("-turbo");
    const customPreset: ModelPreset = {
      id: process.env.QI_MODEL_NAME ?? (isTurbo ? "qwen-image-2.1-turbo" : "qwen-image-2.1-custom"),
      label: `Custom (${path.basename(customDir)})`,
      family: "qwen-image-2.1",
      modelDir: customDir,
      isTurboModel: isTurbo,
      defaultSteps: isTurbo ? 8 : 4,
      defaultLoraPath: !isTurbo && has4StepLora ? fun4StepLora : undefined,
      defaultLoraScale: 1.0,
    };
    candidates.unshift(customPreset);
  }

  const modelsInstalled = candidates.length > 0;
  if (candidates.length === 0) {
    candidates.push({
      id: "qwen-image-2.1-4step",
      label: "尚未下载模型（点击引导下载）",
      family: "qwen-image-2.1",
      modelDir: path.join(modelsDir, "qwenimage21-q4-base-4step"),
      isTurboModel: false,
      defaultSteps: 4,
    });
  }

  const primary = candidates[0];
  const parseCsv = (val?: string) =>
    (val ?? "")
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
  const apiKeys = parseCsv(process.env.QI_API_KEYS);
  const userApiKeys = parseCsv(process.env.QI_USER_API_KEYS);
  const workerTokens = parseCsv(process.env.QI_WORKER_TOKENS);
  const publicTrialEnabled = process.env.QI_PUBLIC_TRIAL_ENABLED === "1";
  const authRequired =
    publicTrialEnabled ||
    process.env.QI_AUTH_REQUIRED === "1" ||
    (process.env.QI_AUTH_REQUIRED !== "0" && (role === "gateway" || apiKeys.length > 0 || userApiKeys.length > 0));
  const rawAdminLoginPath = (process.env.QI_ADMIN_LOGIN_PATH ?? "/admin").trim();
  const adminLoginPath = rawAdminLoginPath.startsWith("/") ? rawAdminLoginPath : `/${rawAdminLoginPath}`;
  const trustedProxiesRaw = parseCsv(process.env.QI_TRUSTED_PROXIES);
  const trustedProxies = trustedProxiesRaw.length > 0 ? trustedProxiesRaw : ["127.0.0.1", "::1", "::ffff:127.0.0.1"];
  const rawVideoRes = (process.env.QI_TRIAL_MAX_VIDEO_RES ?? "480P").trim().toUpperCase();
  const trialMaxVideoRes: "360P" | "480P" | "720P" =
    rawVideoRes === "360P" || rawVideoRes === "720P" ? rawVideoRes : "480P";
  const trialAllowedModels = parseCsv(process.env.QI_TRIAL_ALLOWED_MODELS);
  const defaultStorageMb = role === "gateway" ? 2048 : 0;

  const isMac = process.platform === "darwin";
  const exeName = isWin ? "qwenimage-ncnn-vulkan.exe" : "qwenimage-ncnn-vulkan";
  const libName = isWin ? "qwenimage_c.dll" : isMac ? "libqwenimage_c.dylib" : "libqwenimage_c.so";
  const resolveBuildArtifact = (name: string) => {
    const candidates = [
      path.join(resourceDir, "bin", name),
      path.join(resourceDir, "native", name),
      path.join(REPO_ROOT_DIR, "bin", name),
      path.join(REPO_ROOT_DIR, "server", "native", name),
      path.join(REPO_ROOT_DIR, "qwenimage-ncnn-vulkan", "build", "Release", name),
      path.join(REPO_ROOT_DIR, "qwenimage-ncnn-vulkan", "build", name),
    ];
    for (const candidate of candidates) {
      if (fs.existsSync(candidate)) return candidate;
    }
    return candidates[0];
  };

  const parseWorkerRoles = (val?: string): WorkerPipelineRole[] => {
    const valid = new Set<WorkerPipelineRole>(["full", "encode", "denoise"]);
    const items = parseCsv(val)
      .map((s) => s.toLowerCase() as WorkerPipelineRole)
      .filter((s) => valid.has(s));
    return items.length > 0 ? [...new Set(items)] : ["full"];
  };
  const detectLanIpv4 = (): string => {
    const ifaces = os.networkInterfaces();
    const candidates: string[] = [];
    for (const [name, addrs] of Object.entries(ifaces)) {
      if (!addrs) continue;
      const lower = name.toLowerCase();
      if (/vethernet|wsl|docker|hyper-v|vmware|virtualbox|utun|awdl|llw|bridge|tailscale|clash|tun/.test(lower)) {
        continue;
      }
      for (const a of addrs) {
        if (a.family !== "IPv4" || a.internal) continue;
        if (/^(192\.168\.|10\.|172\.(1[6-9]|2[0-9]|3[0-1])\.)/.test(a.address)) {
          candidates.push(a.address);
        }
      }
    }
    return candidates[0] ?? "";
  };
  const workerRoles = parseWorkerRoles(process.env.QI_WORKER_ROLES);
  const workerLanPort = Math.max(0, Number(process.env.QI_WORKER_LAN_PORT ?? 18790));
  const detectedLanIp = (process.env.QI_WORKER_LAN_HOST ?? "").trim() || detectLanIpv4();
  const inferredLanGroup = detectedLanIp
    ? detectedLanIp.split(".").slice(0, 3).join(".")
    : "";
  const workerLanGroup = (process.env.QI_WORKER_LAN_GROUP ?? "").trim() || inferredLanGroup;
  const workerLanUrl =
    (process.env.QI_WORKER_LAN_URL ?? "").trim() ||
    (detectedLanIp && workerLanPort > 0 ? `http://${detectedLanIp}:${workerLanPort}` : "");

  const ksrExeName = isWin ? "kandinsky-sr-ncnn-vulkan.exe" : "kandinsky-sr-ncnn-vulkan";
  const resolveUpscaleBin = () => {
    const ksrCandidates = [
      path.join(resourceDir, "bin", ksrExeName),
      path.join(REPO_ROOT_DIR, "bin", ksrExeName),
      path.join(REPO_ROOT_DIR, "kandinsky-sr-ncnn-vulkan", "build", "Release", ksrExeName),
      path.join(REPO_ROOT_DIR, "kandinsky-sr-ncnn-vulkan", "build", ksrExeName),
    ];
    for (const candidate of ksrCandidates) {
      if (fs.existsSync(candidate)) return candidate;
    }
    return ksrCandidates[0];
  };
  const upscaleBinPath = process.env.QI_UPSCALE_BIN_PATH ?? resolveUpscaleBin();
  const upscaleModelDir =
    process.env.QI_UPSCALE_MODEL_DIR ?? path.join(modelsDir, "kandinsky-sr-2b-q8sq");

  return {
    role,
    desktopMode,
    desktopToken,
    resourceDir,
    dataDir,
    modelsDir,
    outputRootDir,
    modelsInstalled,
    hfEndpoint,
    port,
    host,
    backend,
    modelDir: primary.modelDir,
    isTurboModel: primary.isTurboModel,
    binPath: process.env.QI_BIN_PATH ?? resolveBuildArtifact(exeName),
    dllPath: process.env.QI_DLL_PATH ?? resolveBuildArtifact(libName),
    h3VideoBinPath,
    h3VideoModelDir: h3VideoDir,
    h3VideoPika6ModelDir,
    h3LatentUpscalerDir,
    h3RelayVsrWanPath,
    h3RelayVsrVaePath,
    ttsBinPath,
    ttsModelsDir,
    ttsBaseModelDir,
    ttsBase06bDir,
    ttsBase17bDir,
    ttsCustomVoiceModelDir,
    ttsCustomVoice06bDir,
    ttsCustomVoice17bDir,
    ttsVoiceDesignModelDir,
    ttsPronunciationsFile,
    ttsDevice,
    ttsPort,
    ttsIdleUnloadSec,
    ttsExternalUrl,
    cutoutModelDir:
      process.env.QI_CUTOUT_MODEL_DIR ??
      process.env.BIREFNET_MODEL_DIR ??
      path.join(modelsDir, "birefnet-dynamic"),
    faceModelDir:
      process.env.QI_FACE_MODEL_DIR ??
      path.join(modelsDir, "face-dual-lvfaceb-glintr100-ncnn"),
    faceGpuId: process.env.QI_FACE_GPU_ID !== undefined ? Number(process.env.QI_FACE_GPU_ID) : -1,
    upscaleBinPath,
    upscaleModelDir,
    gpuId: process.env.QI_GPU_ID !== undefined ? Number(process.env.QI_GPU_ID) : undefined,
    loraDir,
    allowLocalRefFiles: process.env.QI_ALLOW_LOCAL_REF_FILES === "1",
    localRefRoot: process.env.QI_LOCAL_REF_ROOT ?? outputRootDir,
    allowRemoteRefUrls: process.env.QI_ALLOW_REMOTE_REF_URLS === "1",
    corsOrigin: process.env.QI_CORS_ORIGIN ?? `http://${host}:${port}`,
    maxQueueDepth: Math.max(1, Number(process.env.QI_MAX_QUEUE_DEPTH ?? 4)),
    idleUnloadSec: Math.max(0, Number(process.env.QI_IDLE_UNLOAD_SEC ?? (role === "worker" ? 600 : 300))),
    defaultModelName: process.env.QI_MODEL_NAME ?? primary.id,
    presets: candidates,
    publicBaseUrl: process.env.QI_PUBLIC_BASE_URL ?? `http://${host}:${port}`,
    staticDir: process.env.QI_STATIC_DIR ?? path.join(outputRootDir, "api"),
    maxStorageMb: Math.max(0, Number(process.env.QI_MAX_STORAGE_MB ?? defaultStorageMb)),
    authRequired,
    apiKeys,
    userApiKeys,
    workerTokens,
    sessionSecret: process.env.QI_SESSION_SECRET ?? "",
    sessionTtlSec: Math.max(300, Number(process.env.QI_SESSION_TTL_SEC ?? 7 * 86400)),
    publicTrialEnabled,
    adminLoginPath,
    brandName: process.env.QI_BRAND_NAME?.trim() || "NCNN AIGC Studio",
    brandTagline: process.env.QI_BRAND_TAGLINE?.trim() || "多模型 AI 影像与音画创作工作室",
    brandLogoDir: process.env.QI_BRAND_LOGO_DIR?.trim()
      ? path.resolve(process.env.QI_BRAND_LOGO_DIR.trim())
      : "",
    analyticsGaId: process.env.QI_ANALYTICS_GA_ID?.trim() || "",
    analyticsBaiduId: process.env.QI_ANALYTICS_BAIDU_ID?.trim() || "",
    telemetryEnabled: process.env.QI_TELEMETRY_ENABLED !== "0",
    shareTtlDays: Math.max(1, Math.min(90, Number(process.env.QI_SHARE_TTL_DAYS ?? 7))),
    trustedProxies,
    trialTtlHours: Math.max(1, Number(process.env.QI_TRIAL_TTL_HOURS ?? 24)),
    trialPointsPerKey: Math.max(1, Number(process.env.QI_TRIAL_POINTS_PER_KEY ?? 30)),
    trialLlmQuotaPerKey: Math.max(0, Number(process.env.QI_TRIAL_LLM_QUOTA_PER_KEY ?? 300)),
    trialVideoCostPoints: Math.max(1, Number(process.env.QI_TRIAL_VIDEO_COST_POINTS ?? 6)),
    trialMaxKeysPerIpPerChannel: Math.max(1, Number(process.env.QI_TRIAL_MAX_KEYS_PER_IP_PER_CHANNEL ?? 5)),
    trialIpDailyPointsCap: Math.max(1, Number(process.env.QI_TRIAL_IP_DAILY_POINTS_CAP ?? 90)),
    trialGlobalDailyPoints: Math.max(1, Number(process.env.QI_TRIAL_GLOBAL_DAILY_POINTS ?? 600)),
    trialGlobalLlmDailyLimit: Math.max(0, Number(process.env.QI_TRIAL_GLOBAL_LLM_DAILY_LIMIT ?? 5000)),
    trialAgentPowBaseBits: Math.max(0, Math.min(24, Number(process.env.QI_TRIAL_AGENT_POW_BASE_BITS ?? 18))),
    trialAllowedModels,
    trialMaxImagePixels: Math.max(262_144, Number(process.env.QI_TRIAL_MAX_IMAGE_PIXELS ?? 1024 * 1280)),
    trialMaxRefImages: Math.max(0, Math.min(10, Number(process.env.QI_TRIAL_MAX_REF_IMAGES ?? 4))),
    trialMaxVideoRes,
    trialMaxVideoFrames: Math.max(17, Number(process.env.QI_TRIAL_MAX_VIDEO_FRAMES ?? 81)),
    trialMaxConcurrencyPerKey: Math.max(1, Number(process.env.QI_TRIAL_MAX_CONCURRENCY_PER_KEY ?? 1)),
    trialMaxQueued: Math.max(1, Number(process.env.QI_TRIAL_MAX_QUEUED ?? 6)),
    trialLlmMaxPromptChars: Math.max(100, Number(process.env.QI_TRIAL_LLM_MAX_PROMPT_CHARS ?? 2000)),
    trialLlmRpm: Math.max(1, Number(process.env.QI_TRIAL_LLM_RPM ?? 10)),
    gatewayUrl: process.env.QI_GATEWAY_URL ?? "ws://127.0.0.1:8787/ws/worker",
    workerId: process.env.QI_WORKER_ID ?? os.hostname(),
    workerToken: process.env.QI_WORKER_TOKEN ?? workerTokens[0] ?? "",
    workerResumeGraceMs: Math.max(5000, Number(process.env.QI_WORKER_RESUME_GRACE_MS ?? 90000)),
    workerRoles,
    workerLanGroup,
    workerLanUrl,
    workerLanPort,
  };
}
