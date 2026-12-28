import fs from "node:fs";
import path from "node:path";
import { hasCutoutModelFiles } from "./config";

export const DEFAULT_HF_REPO = process.env.QI_HF_REPO || "heisir/qwen-image-2.1-ncnn-q4";

export type ModelPackStatus = "installed" | "partial" | "missing";

export interface ModelPackCatalogItem {
  id: string;
  name: string;
  description: string;
  recommended: boolean;
  downloadable: boolean;
  approxSizeGb: number;
  minVramGb: number;
  status: ModelPackStatus;
  hfRepo?: string;
}

export interface DownloadProgressState {
  active: boolean;
  packId: string | null;
  status: "idle" | "listing" | "downloading" | "linking" | "done" | "cancelled" | "error";
  hfEndpoint: string;
  currentFile: string;
  fileIndex: number;
  totalFiles: number;
  downloadedBytes: number;
  totalBytes: number;
  speedBps: number;
  etaSec: number | null;
  message: string;
  error?: string;
}

export interface DiskSpaceInfo {
  freeBytes: number | null;
  totalBytes: number | null;
}

export interface ModelCatalogResponse {
  modelsDir: string;
  hfEndpoint: string;
  disk: DiskSpaceInfo;
  packs: ModelPackCatalogItem[];
  download: DownloadProgressState;
}

export interface HfTreeEntry {
  type: "file" | "directory";
  path: string;
  size?: number;
  lfs?: { oid: string; size: number };
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  const units = ["KB", "MB", "GB", "TB"];
  let value = bytes / 1024;
  let idx = 0;
  while (value >= 1024 && idx < units.length - 1) {
    value /= 1024;
    idx++;
  }
  return `${value.toFixed(2)} ${units[idx]}`;
}

export function getDiskSpace(targetDir: string): DiskSpaceInfo {
  try {
    let checkPath = path.resolve(targetDir);
    while (!fs.existsSync(checkPath)) {
      const parent = path.dirname(checkPath);
      if (parent === checkPath) break;
      checkPath = parent;
    }
    if (typeof fs.statfsSync === "function" && fs.existsSync(checkPath)) {
      const st = fs.statfsSync(checkPath);
      const bsize = Number(st.bsize);
      const bavail = Number(st.bavail);
      const blocks = Number(st.blocks);
      return {
        freeBytes: Number.isFinite(bsize * bavail) ? bsize * bavail : null,
        totalBytes: Number.isFinite(bsize * blocks) ? bsize * blocks : null,
      };
    }
  } catch {
    // Best-effort disk query; unsupported filesystems return null.
  }
  return { freeBytes: null, totalBytes: null };
}

export async function listHfFiles(
  hfEndpoint: string,
  hfRepo: string,
  token?: string,
  signal?: AbortSignal
): Promise<HfTreeEntry[]> {
  const headers: Record<string, string> = { "User-Agent": "ncnn-image-studio-setup/1.0" };
  if (token) headers["Authorization"] = `Bearer ${token}`;

  const url = `${hfEndpoint.replace(/\/+$/, "")}/api/models/${hfRepo}/tree/main?recursive=true`;
  const res = await fetch(url, { headers, signal });
  if (!res.ok) {
    throw new Error(`Failed to list HuggingFace files from ${url} (HTTP ${res.status})`);
  }
  const items = (await res.json()) as HfTreeEntry[];
  return items.filter((item) => item.type === "file");
}

export interface ResumableDownloadOptions {
  expectedSize?: number;
  headers?: Record<string, string>;
  force?: boolean;
  signal?: AbortSignal;
  onProgress?: (downloadedInFile: number, totalInFile: number, deltaBytes: number) => void;
}

export async function downloadFileResumable(
  url: string,
  destPath: string,
  opts: ResumableDownloadOptions = {}
): Promise<{ skipped: boolean; bytes: number }> {
  const { expectedSize, headers = {}, force = false, signal, onProgress } = opts;
  fs.mkdirSync(path.dirname(destPath), { recursive: true });

  if (!force && fs.existsSync(destPath)) {
    const stat = fs.statSync(destPath);
    if (expectedSize === undefined || stat.size === expectedSize) {
      onProgress?.(stat.size, expectedSize ?? stat.size, 0);
      return { skipped: true, bytes: stat.size };
    }
  }

  const partPath = `${destPath}.part`;
  let offset = 0;
  if (!force && fs.existsSync(partPath)) {
    offset = fs.statSync(partPath).size;
    if (expectedSize !== undefined && offset > expectedSize) {
      fs.unlinkSync(partPath);
      offset = 0;
    }
  } else if (force && fs.existsSync(partPath)) {
    fs.unlinkSync(partPath);
  }

  const reqHeaders: Record<string, string> = {
    "User-Agent": "ncnn-image-studio-setup/1.0",
    ...headers,
  };
  if (offset > 0) {
    reqHeaders["Range"] = `bytes=${offset}-`;
  }

  const res = await fetch(url, { headers: reqHeaders, redirect: "follow", signal });
  if (res.status === 416 && expectedSize !== undefined && offset === expectedSize) {
    fs.renameSync(partPath, destPath);
    onProgress?.(offset, expectedSize, 0);
    return { skipped: false, bytes: offset };
  }
  if (!res.ok) {
    throw new Error(`HTTP ${res.status} ${res.statusText} while downloading ${url}`);
  }

  let writeFlags: "a" | "w" = "w";
  if (res.status === 206 && offset > 0) {
    writeFlags = "a";
  } else {
    offset = 0;
  }

  const contentLen = Number(res.headers.get("content-length") || "0");
  const totalBytes = expectedSize ?? (contentLen > 0 ? offset + contentLen : 0);

  let downloaded = offset;
  const stream = fs.createWriteStream(partPath, { flags: writeFlags });
  const reader = res.body?.getReader();
  if (!reader) {
    stream.close();
    throw new Error(`Empty response body for ${url}`);
  }

  onProgress?.(downloaded, totalBytes, 0);

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (signal?.aborted) {
        await reader.cancel().catch(() => {});
        throw new DOMException("Download cancelled", "AbortError");
      }
      if (!stream.write(value)) {
        await new Promise<void>((resolve) => stream.once("drain", resolve));
      }
      downloaded += value.byteLength;
      onProgress?.(downloaded, totalBytes, value.byteLength);
    }
    await new Promise<void>((resolve, reject) => {
      stream.end(() => resolve());
      stream.on("error", reject);
    });
  } catch (err) {
    stream.destroy();
    throw err;
  }

  const finalSize = fs.statSync(partPath).size;
  if (expectedSize !== undefined && finalSize !== expectedSize) {
    throw new Error(
      `Size mismatch for ${path.basename(destPath)}: expected ${expectedSize} bytes, got ${finalSize} bytes.`
    );
  }

  if (fs.existsSync(destPath)) fs.unlinkSync(destPath);
  fs.renameSync(partPath, destPath);
  return { skipped: false, bytes: finalSize };
}

export function linkSharedComponents(modelsDir: string): string[] {
  const baseDir = path.join(modelsDir, "qwenimage21");
  const created: string[] = [];
  if (!fs.existsSync(baseDir)) return created;

  const sharedSubs = ["processor", "vae", "vision", "text_encoder", "controlnet"];
  const presets = ["qwenimage21-q4-base-4step", "qwenimage21-q4-turbo"];

  for (const preset of presets) {
    const presetDir = path.join(modelsDir, preset);
    if (!fs.existsSync(presetDir)) continue;

    for (const sub of sharedSubs) {
      const target = path.join(baseDir, sub);
      const linkPath = path.join(presetDir, sub);
      if (!fs.existsSync(target) || fs.existsSync(linkPath)) continue;

      if (process.platform === "win32") {
        // Junctions work on Windows without Administrator / Developer Mode privileges
        fs.symlinkSync(target, linkPath, "junction");
      } else {
        const relTarget = path.relative(presetDir, target);
        fs.symlinkSync(relTarget, linkPath, "dir");
      }
      created.push(`models/${preset}/${sub} -> models/qwenimage21/${sub}`);
    }
  }
  return created;
}

function hasAnyPartFile(dir: string): boolean {
  if (!fs.existsSync(dir)) return false;
  try {
    for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
      if (entry.isFile() && entry.name.endsWith(".part")) return true;
      if (entry.isDirectory() && hasAnyPartFile(path.join(dir, entry.name))) return true;
    }
  } catch {
    return false;
  }
  return false;
}

function checkQwen4StepStatus(modelsDir: string): ModelPackStatus {
  const lora = path.join(modelsDir, "loras", "Qwen-Image-2.1-Fun-Acc-4Step.safetensors");
  const baseDir = fs.existsSync(path.join(modelsDir, "qwenimage21-q4-sq-base-4step", "transformer", "blocks.ncnn.bin"))
    ? path.join(modelsDir, "qwenimage21-q4-sq-base-4step")
    : path.join(modelsDir, "qwenimage21-q4-base-4step");
  const hasBlocks = fs.existsSync(path.join(baseDir, "transformer", "blocks.ncnn.bin"));
  const hasShared =
    fs.existsSync(path.join(baseDir, "vae")) || fs.existsSync(path.join(modelsDir, "qwenimage21", "vae"));
  if (fs.existsSync(lora) && hasBlocks && hasShared) {
    return "installed";
  }
  if (hasBlocks || fs.existsSync(lora) || hasAnyPartFile(baseDir) || hasAnyPartFile(path.join(modelsDir, "qwenimage21"))) {
    return "partial";
  }
  return "missing";
}

function checkQwenTurboStatus(modelsDir: string): ModelPackStatus {
  const turboDir = fs.existsSync(path.join(modelsDir, "qwenimage21-q4-sq-turbo", "transformer", "blocks.ncnn.bin"))
    ? path.join(modelsDir, "qwenimage21-q4-sq-turbo")
    : path.join(modelsDir, "qwenimage21-q4-turbo");
  const hasBlocks = fs.existsSync(path.join(turboDir, "transformer", "blocks.ncnn.bin"));
  const hasShared =
    fs.existsSync(path.join(turboDir, "vae")) || fs.existsSync(path.join(modelsDir, "qwenimage21", "vae"));
  if (hasBlocks && hasShared) return "installed";
  if (hasBlocks || hasAnyPartFile(turboDir)) return "partial";
  return "missing";
}

type ProgressListener = (state: DownloadProgressState) => void;

export class ModelManager {
  private abortController: AbortController | null = null;
  private listeners = new Set<ProgressListener>();
  private state: DownloadProgressState = {
    active: false,
    packId: null,
    status: "idle",
    hfEndpoint: "https://hf-mirror.com",
    currentFile: "",
    fileIndex: 0,
    totalFiles: 0,
    downloadedBytes: 0,
    totalBytes: 0,
    speedBps: 0,
    etaSec: null,
    message: "",
  };

  getState(): DownloadProgressState {
    return { ...this.state };
  }

  subscribe(listener: ProgressListener): () => void {
    this.listeners.add(listener);
    listener(this.getState());
    return () => {
      this.listeners.delete(listener);
    };
  }

  private emit(patch: Partial<DownloadProgressState>): void {
    this.state = { ...this.state, ...patch };
    const snap = this.getState();
    for (const listener of this.listeners) {
      try {
        listener(snap);
      } catch {
        // Ignore closed SSE listeners
      }
    }
  }

  getCatalog(modelsDir: string, hfEndpoint: string): ModelCatalogResponse {
    const zImageInstalled = fs.existsSync(
      path.join(modelsDir, "z-image-turbo", "z_image_turbo_transformer_unified.ncnn.bin")
    );
    const h3ImageInstalled = ["h3image-direct-q8sq", "h3image-hybrid-q8a4f", "h3image-direct-q4sq", "h3image-q4sq", "h3image"].some((sub) =>
      fs.existsSync(path.join(modelsDir, sub, "transformer", "transformer-core.ncnn.bin"))
    );
    const flux3Installed = [
      "flux3-klein-q8sq",
      "flux3-klein-q4sq",
      "flux3-klein-q8",
      "flux3-klein-q4",
      "flux3-klein",
      "flux3",
    ].some((sub) =>
      fs.existsSync(path.join(modelsDir, sub, "transformer", "single_blocks.ncnn.bin"))
    );
    const ideogramInstalled = ["ideogram-4.6-q8sq", "ideogram-4.6-q4sq", "ideogram-4.6"].some(
      (sub) =>
        fs.existsSync(path.join(modelsDir, sub, "transformer", "blocks.ncnn.bin")) &&
        fs.existsSync(path.join(modelsDir, sub, "transformer", "time_mod.bin"))
    );
    const h3VideoInstalled = [
      "h3-turbo8-v12-q8sq",
      "h3-turbo8-direct-q8sq",
      "h3-turbo8-direct-q4sq",
      "h3-pika6-direct-q8sq",
      "h3-pika6-direct-q4sq",
      "h3-turbo4",
      "h3-turbo8",
      "h3",
    ].some(
      (sub) =>
        fs.existsSync(path.join(modelsDir, sub, "transformer", "fl2va", "transformer-core.ncnn.bin")) ||
        fs.existsSync(path.join(modelsDir, sub, "transformer", "ref2va", "transformer-core.ncnn.bin"))
    );
    const cutoutInstalled = hasCutoutModelFiles(path.join(modelsDir, "birefnet-dynamic"));
    const facePackDir = path.join(modelsDir, "face-dual-lvfaceb-glintr100-ncnn");
    const faceInstalled =
      fs.existsSync(path.join(facePackDir, "det_10g.ncnn.bin")) &&
      (fs.existsSync(path.join(facePackDir, "lvface_b.ncnn.bin")) ||
        fs.existsSync(path.join(facePackDir, "glintr100.ncnn.bin")));

    const packs: ModelPackCatalogItem[] = [
      {
        id: "qwen-4step",
        name: "Qwen-Image 2.1 4-Step 极速包（推荐入门）",
        description: "包含共享编码器/VAE/ControlNet + 4-Step Base Q4 + 4-Step LoRA，4 步高速文生图/图生图/编辑。",
        recommended: true,
        downloadable: true,
        approxSizeGb: 14.4,
        minVramGb: 8,
        status: checkQwen4StepStatus(modelsDir),
        hfRepo: DEFAULT_HF_REPO,
      },
      {
        id: "qwen-turbo",
        name: "Qwen-Image 2.1 8-Step Turbo（完整包）",
        description: "在共享组件基础上补充 8-Step Turbo Q4 权重，细节表现更丰富（已装 4-Step 仅增量下载约 4.7 GB）。",
        recommended: false,
        downloadable: true,
        approxSizeGb: 19.1,
        minVramGb: 8,
        status: checkQwenTurboStatus(modelsDir),
        hfRepo: DEFAULT_HF_REPO,
      },
      {
        id: "z-image-turbo",
        name: "Z-Image-Turbo 9-Step",
        description: "写实极速 9 步生图引擎（放入 models/z-image-turbo 即可自动识别）。",
        recommended: false,
        downloadable: false,
        approxSizeGb: 6.5,
        minVramGb: 8,
        status: zImageInstalled ? "installed" : "missing",
      },
      {
        id: "minimax-h3-image",
        name: "MiniMax H3-Image 6-Step",
        description: "电影质感与多图编辑引擎（放入 models/h3image 即可自动识别）。",
        recommended: false,
        downloadable: false,
        approxSizeGb: 12.0,
        minVramGb: 12,
        status: h3ImageInstalled ? "installed" : "missing",
      },
      {
        id: "flux3-klein",
        name: "FLUX.3 Klein 16-Step",
        description: "Black Forest Labs 5.6B 高精度写真/2K/4K 与多图编辑引擎（放入 models/flux3-klein-q8sq 即可自动识别）。",
        recommended: false,
        downloadable: false,
        approxSizeGb: 6.2,
        minVramGb: 8,
        status: flux3Installed ? "installed" : "missing",
      },
      {
        id: "ideogram-4.6",
        name: "Ideogram 4.6 12-Step",
        description: "原生 Q8_SQ 精准文字排版海报、全身写真与多图重打光编辑引擎（放入 models/ideogram-4.6-q8sq 即可自动识别）。",
        recommended: false,
        downloadable: false,
        approxSizeGb: 14.3,
        minVramGb: 12,
        status: ideogramInstalled ? "installed" : "missing",
      },
      {
        id: "minimax-h3-video",
        name: "MiniMax H3-Video 音画同步视频",
        description: "文生/图生音画视频引擎（放入 models/h3 或 models/h3-turbo4 即可自动识别）。",
        recommended: false,
        downloadable: false,
        approxSizeGb: 15.0,
        minVramGb: 12,
        status: h3VideoInstalled ? "installed" : "missing",
      },
      {
        id: "birefnet-cutout",
        name: "BiRefNet 高精度本地抠图",
        description: "原生 Vulkan 背景移除模型（放入 models/birefnet-dynamic 即可自动识别）。",
        recommended: false,
        downloadable: false,
        approxSizeGb: 0.4,
        minVramGb: 4,
        status: cutoutInstalled ? "installed" : "missing",
      },
      {
        id: "face-dual-lvfaceb-glintr100",
        name: "双核跨架构人脸资产引擎（LVFace-B ViT + glintr100 CNN）",
        description: "原生 C++17 ncnn 人脸检测与双核身份门禁（默认 CPU 零显存，放入 models/face-dual-lvfaceb-glintr100-ncnn 即可自动识别）。",
        recommended: false,
        downloadable: false,
        approxSizeGb: 0.35,
        minVramGb: 0,
        status: faceInstalled ? "installed" : "missing",
      },
    ];

    return {
      modelsDir,
      hfEndpoint,
      disk: getDiskSpace(modelsDir),
      packs,
      download: this.getState(),
    };
  }

  startDownload(opts: {
    packId: string;
    modelsDir: string;
    hfEndpoint: string;
    hfRepo?: string;
    hfToken?: string;
    onComplete?: () => Promise<void> | void;
  }): void {
    if (this.state.active) {
      throw new Error("已有正在进行的模型下载任务，请等待完成或先取消当前任务");
    }
    if (opts.packId !== "qwen-4step" && opts.packId !== "qwen-turbo") {
      throw new Error(`模型包 ${opts.packId} 暂不支持一键在线下载，请手动放置到模型目录`);
    }

    const endpoint = opts.hfEndpoint.replace(/\/+$/, "");
    const repo = opts.hfRepo || DEFAULT_HF_REPO;
    const ac = new AbortController();
    this.abortController = ac;

    this.emit({
      active: true,
      packId: opts.packId,
      status: "listing",
      hfEndpoint: endpoint,
      currentFile: "",
      fileIndex: 0,
      totalFiles: 0,
      downloadedBytes: 0,
      totalBytes: 0,
      speedBps: 0,
      etaSec: null,
      message: `正在获取 ${repo} 文件清单...`,
      error: undefined,
    });

    void this.runDownloadTask(opts.packId, opts.modelsDir, endpoint, repo, opts.hfToken, ac.signal, opts.onComplete);
  }

  cancelDownload(): boolean {
    if (!this.abortController || !this.state.active) return false;
    this.abortController.abort();
    return true;
  }

  deletePack(packId: string, modelsDir: string): { deletedPaths: string[] } {
    if (this.state.active) {
      throw new Error("请先取消正在进行的下载任务再删除模型");
    }
    const deletedPaths: string[] = [];
    const removeIfExists = (relPath: string) => {
      const full = path.join(modelsDir, relPath);
      if (fs.existsSync(full)) {
        fs.rmSync(full, { recursive: true, force: true });
        deletedPaths.push(relPath);
      }
    };

    if (packId === "qwen-4step") {
      removeIfExists("qwenimage21-q4-base-4step");
      removeIfExists("qwenimage21-q4-sq-base-4step");
      if (checkQwenTurboStatus(modelsDir) === "missing") {
        removeIfExists("qwenimage21");
        removeIfExists(path.join("loras", "Qwen-Image-2.1-Fun-Acc-4Step.safetensors"));
      }
    } else if (packId === "qwen-turbo") {
      removeIfExists("qwenimage21-q4-turbo");
      removeIfExists("qwenimage21-q4-sq-turbo");
      if (checkQwen4StepStatus(modelsDir) === "missing") {
        removeIfExists("qwenimage21");
      }
    } else if (packId === "z-image-turbo") {
      removeIfExists("z-image-turbo");
    } else if (packId === "minimax-h3-image") {
      removeIfExists("h3image");
      removeIfExists("h3image-q4sq");
    } else if (packId === "flux3-klein") {
      removeIfExists("flux3-klein-q8sq");
      removeIfExists("flux3-klein-q4sq");
      removeIfExists("flux3-klein-q8");
      removeIfExists("flux3-klein-q4");
      removeIfExists("flux3-klein");
      removeIfExists("flux3");
    } else if (packId === "minimax-h3-video") {
      removeIfExists("h3");
      removeIfExists("h3-turbo4");
      removeIfExists("h3-turbo8");
    } else if (packId === "birefnet-cutout") {
      removeIfExists("birefnet-dynamic");
    } else if (packId === "face-dual-lvfaceb-glintr100") {
      removeIfExists("face-dual-lvfaceb-glintr100-ncnn");
    } else {
      throw new Error(`未知模型包: ${packId}`);
    }

    return { deletedPaths };
  }

  private async runDownloadTask(
    packId: string,
    modelsDir: string,
    hfEndpoint: string,
    hfRepo: string,
    hfToken: string | undefined,
    signal: AbortSignal,
    onComplete?: () => Promise<void> | void
  ): Promise<void> {
    try {
      fs.mkdirSync(modelsDir, { recursive: true });
      const allFiles = await listHfFiles(hfEndpoint, hfRepo, hfToken, signal);
      const files = allFiles.filter((f) => {
        if (f.path === "README.md" || f.path === ".gitattributes") return false;
        if (packId === "qwen-4step" && f.path.startsWith("qwenimage21-q4-turbo/")) return false;
        return true;
      });

      const totalBytes = files.reduce((acc, f) => acc + (f.lfs?.size ?? f.size ?? 0), 0);
      let completedBaseBytes = 0;
      for (const f of files) {
        const dest = path.join(modelsDir, ...f.path.split("/"));
        const expected = f.lfs?.size ?? f.size;
        if (fs.existsSync(dest) && (expected === undefined || fs.statSync(dest).size === expected)) {
          completedBaseBytes += expected ?? fs.statSync(dest).size;
        }
      }

      const remainingBytes = Math.max(0, totalBytes - completedBaseBytes);
      const disk = getDiskSpace(modelsDir);
      if (disk.freeBytes !== null && remainingBytes > 0 && disk.freeBytes < remainingBytes + 512 * 1024 * 1024) {
        throw new Error(
          `目标磁盘剩余空间不足：需要约 ${formatBytes(remainingBytes)}，当前可用 ${formatBytes(disk.freeBytes)}，请在设置中更换模型目录`
        );
      }

      const headers: Record<string, string> = {};
      if (hfToken) headers["Authorization"] = `Bearer ${hfToken}`;

      let finishedBytes = 0;
      let sessionDeltaBytes = 0;
      const startTime = Date.now();
      let lastEmit = 0;

      for (let i = 0; i < files.length; i++) {
        const file = files[i];
        const size = file.lfs?.size ?? file.size;
        const encodedPath = file.path.split("/").map(encodeURIComponent).join("/");
        const url = `${hfEndpoint}/${hfRepo}/resolve/main/${encodedPath}`;
        const dest = path.join(modelsDir, ...file.path.split("/"));

        this.emit({
          status: "downloading",
          currentFile: file.path,
          fileIndex: i + 1,
          totalFiles: files.length,
          totalBytes,
          message: `正在下载 (${i + 1}/${files.length}): ${file.path}`,
        });

        const res = await downloadFileResumable(url, dest, {
          expectedSize: size,
          headers,
          signal,
          onProgress: (inFile, _inFileTotal, delta) => {
            sessionDeltaBytes += delta;
            const now = Date.now();
            if (now - lastEmit < 300) return;
            lastEmit = now;
            const currentTotal = Math.min(totalBytes, finishedBytes + inFile);
            const elapsedSec = Math.max(0.2, (now - startTime) / 1000);
            const speedBps = sessionDeltaBytes / elapsedSec;
            const left = Math.max(0, totalBytes - currentTotal);
            const etaSec = speedBps > 1024 ? Math.round(left / speedBps) : null;
            this.emit({
              status: "downloading",
              downloadedBytes: currentTotal,
              totalBytes,
              speedBps,
              etaSec,
            });
          },
        });

        finishedBytes += size ?? res.bytes;
        this.emit({
          downloadedBytes: Math.min(totalBytes, finishedBytes),
          totalBytes,
        });
      }

      this.emit({
        status: "linking",
        message: "正在关联共享模型组件并热重载推理引擎...",
      });
      linkSharedComponents(modelsDir);
      await onComplete?.();

      this.emit({
        active: false,
        status: "done",
        downloadedBytes: totalBytes,
        totalBytes,
        speedBps: 0,
        etaSec: 0,
        message: "模型下载完成，已自动加载就绪！",
      });
    } catch (err) {
      const isAbort =
        signal.aborted ||
        (err instanceof Error && (err.name === "AbortError" || err.message.includes("cancelled")));
      if (isAbort) {
        this.emit({
          active: false,
          status: "cancelled",
          speedBps: 0,
          etaSec: null,
          message: "已暂停下载（保留进度，可随时续传）",
        });
      } else {
        const msg = err instanceof Error ? err.message : String(err);
        this.emit({
          active: false,
          status: "error",
          speedBps: 0,
          etaSec: null,
          message: `下载失败: ${msg}`,
          error: msg,
        });
      }
    } finally {
      this.abortController = null;
    }
  }
}
