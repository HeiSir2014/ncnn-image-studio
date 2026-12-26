import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const ROOT_DIR = path.resolve(import.meta.dir, "..", "..");
const BIN_DIR = path.join(ROOT_DIR, "bin");
const NATIVE_DIR = path.join(ROOT_DIR, "server", "native");
const MODELS_DIR = path.join(ROOT_DIR, "models");

const DEFAULT_GH_REPO = process.env.QI_GITHUB_REPO || "HeiSir2014/ncnn-image-studio";
const DEFAULT_HF_REPO = process.env.QI_HF_REPO || "heisir/qwen-image-2.1-ncnn-q4";
const DEFAULT_HF_ENDPOINT = (process.env.HF_ENDPOINT || "https://huggingface.co").replace(/\/+$/, "");

interface SetupOptions {
  role: "standalone" | "worker" | "gateway";
  preset: "full" | "4step";
  release: string;
  skipBinaries: boolean;
  skipModels: boolean;
  force: boolean;
  hfRepo: string;
  hfEndpoint: string;
  ghRepo: string;
}

function parseArgs(argv: string[]): SetupOptions {
  const opts: SetupOptions = {
    role: ((process.env.QI_ROLE || "standalone").toLowerCase() as SetupOptions["role"]),
    preset: "full",
    release: process.env.QI_RELEASE_TAG || "latest",
    skipBinaries: false,
    skipModels: false,
    force: false,
    hfRepo: DEFAULT_HF_REPO,
    hfEndpoint: DEFAULT_HF_ENDPOINT,
    ghRepo: DEFAULT_GH_REPO,
  };

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === "--help" || arg === "-h") {
      console.log(`
ncnn-image-studio setup (Zero-Python installer for prebuilt binaries & quantized models)

Usage:
  bun run setup [options]

Options:
  --role <standalone|worker|gateway>   Deployment role (default: standalone; gateway skips binaries & models)
  --preset <full|4step>                Model pack: full (~19.1 GB) or 4step (~14.4 GB, default: full)
  --release <latest|vX.Y.Z>            GitHub Release tag for prebuilt native binaries (default: latest)
  --hf-repo <owner/repo>               HuggingFace model repo (default: ${DEFAULT_HF_REPO})
  --hf-endpoint <url>                  HuggingFace endpoint/mirror (or set HF_ENDPOINT=https://hf-mirror.com)
  --skip-binaries                      Skip downloading prebuilt native binaries
  --skip-models                        Skip downloading model weights
  --force                              Re-download existing files even if size matches
  -h, --help                           Show this help message
`);
      process.exit(0);
    } else if (arg === "--role" && argv[i + 1]) {
      const v = argv[++i].toLowerCase();
      if (v === "standalone" || v === "worker" || v === "gateway") opts.role = v;
    } else if (arg === "--preset" && argv[i + 1]) {
      const v = argv[++i].toLowerCase();
      if (v === "full" || v === "4step") opts.preset = v;
    } else if (arg === "--release" && argv[i + 1]) {
      opts.release = argv[++i];
    } else if (arg === "--hf-repo" && argv[i + 1]) {
      opts.hfRepo = argv[++i];
    } else if (arg === "--hf-endpoint" && argv[i + 1]) {
      opts.hfEndpoint = argv[++i].replace(/\/+$/, "");
    } else if (arg === "--skip-binaries") {
      opts.skipBinaries = true;
    } else if (arg === "--skip-models") {
      opts.skipModels = true;
    } else if (arg === "--force") {
      opts.force = true;
    }
  }

  if (opts.role !== "standalone" && opts.role !== "worker" && opts.role !== "gateway") {
    opts.role = "standalone";
  }
  return opts;
}

function formatBytes(bytes: number): string {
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

async function downloadFileResumable(
  url: string,
  destPath: string,
  expectedSize?: number,
  headers: Record<string, string> = {},
  force = false
): Promise<void> {
  fs.mkdirSync(path.dirname(destPath), { recursive: true });

  if (!force && fs.existsSync(destPath)) {
    const stat = fs.statSync(destPath);
    if (expectedSize === undefined || stat.size === expectedSize) {
      console.log(`  [skip] ${path.relative(ROOT_DIR, destPath)} (${formatBytes(stat.size)})`);
      return;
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

  const res = await fetch(url, { headers: reqHeaders, redirect: "follow" });
  if (res.status === 416 && expectedSize !== undefined && offset === expectedSize) {
    fs.renameSync(partPath, destPath);
    return;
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

  const label = path.relative(ROOT_DIR, destPath);
  const startTime = Date.now();
  let downloaded = offset;
  let lastLog = 0;

  const stream = fs.createWriteStream(partPath, { flags: writeFlags });
  const reader = res.body?.getReader();
  if (!reader) {
    stream.close();
    throw new Error(`Empty response body for ${url}`);
  }

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (!stream.write(value)) {
        await new Promise<void>((resolve) => stream.once("drain", resolve));
      }
      downloaded += value.byteLength;
      const now = Date.now();
      if (now - lastLog >= 400) {
        lastLog = now;
        const elapsedSec = Math.max(0.1, (now - startTime) / 1000);
        const speed = (downloaded - offset) / elapsedSec;
        const pct = totalBytes > 0 ? `${((downloaded / totalBytes) * 100).toFixed(1)}%` : "...";
        process.stdout.write(
          `\r  [down] ${label}: ${formatBytes(downloaded)} / ${totalBytes > 0 ? formatBytes(totalBytes) : "?"} (${pct}, ${formatBytes(speed)}/s)   `
        );
      }
    }
    await new Promise<void>((resolve, reject) => {
      stream.end(() => resolve());
      stream.on("error", reject);
    });
  } catch (err) {
    stream.destroy();
    throw err;
  }

  process.stdout.write(
    `\r  [done] ${label}: ${formatBytes(downloaded)}${" ".repeat(24)}\n`
  );

  const finalSize = fs.statSync(partPath).size;
  if (expectedSize !== undefined && finalSize !== expectedSize) {
    throw new Error(
      `Size mismatch for ${label}: expected ${expectedSize} bytes, got ${finalSize} bytes. Re-run setup to resume.`
    );
  }

  if (fs.existsSync(destPath)) fs.unlinkSync(destPath);
  fs.renameSync(partPath, destPath);
}

function getPlatformAssetName(): { assetName: string; libName: string } {
  const p = process.platform;
  const a = process.arch;
  if (p === "win32" && a === "x64") {
    return { assetName: "ncnn-image-studio-native-win32-x64.zip", libName: "qwenimage_c.dll" };
  }
  if (p === "linux" && a === "x64") {
    return { assetName: "ncnn-image-studio-native-linux-x64.tar.gz", libName: "libqwenimage_c.so" };
  }
  if (p === "darwin" && a === "arm64") {
    return { assetName: "ncnn-image-studio-native-darwin-arm64.tar.gz", libName: "libqwenimage_c.dylib" };
  }
  throw new Error(
    `No prebuilt native package for ${p}-${a}. Please build from source using git submodule update --init --recursive.`
  );
}

async function installPrebuiltBinaries(opts: SetupOptions): Promise<void> {
  const { assetName, libName } = getPlatformAssetName();
  const targetAddon = path.join(NATIVE_DIR, "qwenimage_native.node");
  const targetLib = path.join(BIN_DIR, libName);
  const localBuildLib = path.join(
    ROOT_DIR,
    "qwenimage-ncnn-vulkan",
    "build",
    process.platform === "win32" ? "Release" : "",
    libName
  );

  if (!opts.force && fs.existsSync(targetAddon) && (fs.existsSync(targetLib) || fs.existsSync(localBuildLib))) {
    console.log(`[setup] Native binaries already present (${libName} + qwenimage_native.node). Skipping.`);
    return;
  }

  console.log(`[setup] Fetching GitHub Release (${opts.release}) from ${opts.ghRepo}...`);
  const apiUrl =
    opts.release === "latest"
      ? `https://api.github.com/repos/${opts.ghRepo}/releases/latest`
      : `https://api.github.com/repos/${opts.ghRepo}/releases/tags/${encodeURIComponent(opts.release)}`;

  const ghHeaders: Record<string, string> = {
    Accept: "application/vnd.github+json",
    "User-Agent": "ncnn-image-studio-setup/1.0",
  };
  if (process.env.GITHUB_TOKEN) {
    ghHeaders["Authorization"] = `Bearer ${process.env.GITHUB_TOKEN}`;
  }

  const res = await fetch(apiUrl, { headers: ghHeaders });
  if (!res.ok) {
    throw new Error(
      `Failed to query GitHub Release (${res.status}). If no release has been published yet, build locally or pass --skip-binaries.`
    );
  }

  const releaseJson = (await res.json()) as {
    tag_name?: string;
    assets?: Array<{ name: string; browser_download_url: string; size: number }>;
  };
  const asset = releaseJson.assets?.find((a) => a.name === assetName);
  if (!asset) {
    throw new Error(
      `Asset "${assetName}" not found in release ${releaseJson.tag_name ?? opts.release}.`
    );
  }

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "ncnn-studio-setup-"));
  const archivePath = path.join(tmpDir, assetName);
  const extractDir = path.join(tmpDir, "extract");
  fs.mkdirSync(extractDir, { recursive: true });

  try {
    console.log(`[setup] Downloading ${asset.name} (${formatBytes(asset.size)})...`);
    await downloadFileResumable(asset.browser_download_url, archivePath, asset.size, {}, true);

    console.log(`[setup] Extracting ${asset.name}...`);
    if (assetName.endsWith(".zip")) {
      let extracted = false;
      if (process.platform === "win32") {
        // Prefer built-in bsdtar (tar.exe on Windows 10/11) to avoid PowerShell 5.1/7 Expand-Archive module conflicts.
        const tarProc = Bun.spawnSync(["tar.exe", "-xf", archivePath, "-C", extractDir], {
          stdout: "inherit",
          stderr: "inherit",
        });
        if (tarProc.exitCode === 0) {
          extracted = true;
        } else {
          const psProc = Bun.spawnSync(
            [
              "powershell",
              "-NoProfile",
              "-Command",
              `$ErrorActionPreference='Stop'; Expand-Archive -Force -Path '${archivePath}' -DestinationPath '${extractDir}'`,
            ],
            { stdout: "inherit", stderr: "inherit" }
          );
          extracted = psProc.exitCode === 0;
        }
      } else {
        const proc = Bun.spawnSync(["unzip", "-o", archivePath, "-d", extractDir], {
          stdout: "inherit",
          stderr: "inherit",
        });
        extracted = proc.exitCode === 0;
      }
      if (!extracted) throw new Error(`Failed to extract ${assetName}`);
    } else {
      const proc = Bun.spawnSync(["tar", "-xzf", archivePath, "-C", extractDir], {
        stdout: "inherit",
        stderr: "inherit",
      });
      if (proc.exitCode !== 0) throw new Error(`Failed to extract ${assetName}`);
    }

    fs.mkdirSync(BIN_DIR, { recursive: true });
    fs.mkdirSync(NATIVE_DIR, { recursive: true });

    const walk = (dir: string): string[] => {
      const out: string[] = [];
      for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
        const full = path.join(dir, entry.name);
        if (entry.isDirectory()) out.push(...walk(full));
        else out.push(full);
      }
      return out;
    };

    let installedAddon = false;
    let installedLib = false;
    for (const file of walk(extractDir)) {
      const base = path.basename(file);
      if (base === "qwenimage_native.node") {
        fs.copyFileSync(file, targetAddon);
        installedAddon = true;
        console.log(`  [install] server/native/${base}`);
      } else if (
        base === libName ||
        base === "vcomp140.dll" ||
        /\.(dll|so|dylib)$/.test(base) ||
        base === "qwenimage-ncnn-vulkan" ||
        base === "qwenimage-ncnn-vulkan.exe" ||
        base === "h3-ncnn-vulkan" ||
        base === "h3-ncnn-vulkan.exe" ||
        base === "kandinsky-sr-ncnn-vulkan" ||
        base === "kandinsky-sr-ncnn-vulkan.exe" ||
        base === "tts-server" ||
        base === "tts-server.exe"
      ) {
        const dest = path.join(BIN_DIR, base);
        fs.copyFileSync(file, dest);
        if (base === libName) installedLib = true;
        if (process.platform !== "win32" && !base.endsWith(".dll")) {
          fs.chmodSync(dest, 0o755);
        }
        console.log(`  [install] bin/${base}`);
      }
    }
    if (!installedAddon || !installedLib) {
      throw new Error(
        `Archive ${assetName} did not yield required binaries (addon=${installedAddon}, ${libName}=${installedLib}).`
      );
    }
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

interface HfTreeEntry {
  type: "file" | "directory";
  path: string;
  size?: number;
  lfs?: { oid: string; size: number };
}

async function listHfFiles(hfEndpoint: string, hfRepo: string, token?: string): Promise<HfTreeEntry[]> {
  const headers: Record<string, string> = { "User-Agent": "ncnn-image-studio-setup/1.0" };
  if (token) headers["Authorization"] = `Bearer ${token}`;

  const url = `${hfEndpoint}/api/models/${hfRepo}/tree/main?recursive=true`;
  const res = await fetch(url, { headers });
  if (!res.ok) {
    throw new Error(`Failed to list HuggingFace files from ${url} (HTTP ${res.status})`);
  }
  const items = (await res.json()) as HfTreeEntry[];
  return items.filter((item) => item.type === "file");
}

function linkSharedComponents(): void {
  const baseDir = path.join(MODELS_DIR, "qwenimage21");
  if (!fs.existsSync(baseDir)) return;

  const sharedSubs = ["processor", "vae", "vision", "text_encoder", "controlnet"];
  const presets = ["qwenimage21-q4-base-4step", "qwenimage21-q4-turbo"];

  for (const preset of presets) {
    const presetDir = path.join(MODELS_DIR, preset);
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
      console.log(`  [link] models/${preset}/${sub} -> models/qwenimage21/${sub}`);
    }
  }
}

async function downloadModels(opts: SetupOptions): Promise<void> {
  console.log(`[setup] Listing model files from ${opts.hfEndpoint}/${opts.hfRepo} (preset=${opts.preset})...`);
  const token = process.env.HF_TOKEN?.trim() || undefined;
  const allFiles = await listHfFiles(opts.hfEndpoint, opts.hfRepo, token);

  const files = allFiles.filter((f) => {
    if (f.path === "README.md" || f.path === ".gitattributes") return false;
    if (opts.preset === "4step" && f.path.startsWith("qwenimage21-q4-turbo/")) return false;
    return true;
  });

  const totalBytes = files.reduce((acc, f) => acc + (f.lfs?.size ?? f.size ?? 0), 0);
  console.log(`[setup] ${files.length} files selected (${formatBytes(totalBytes)} total).`);

  const headers: Record<string, string> = {};
  if (token) headers["Authorization"] = `Bearer ${token}`;

  for (const file of files) {
    const size = file.lfs?.size ?? file.size;
    const encodedPath = file.path.split("/").map(encodeURIComponent).join("/");
    const url = `${opts.hfEndpoint}/${opts.hfRepo}/resolve/main/${encodedPath}`;
    const dest = path.join(MODELS_DIR, ...file.path.split("/"));
    await downloadFileResumable(url, dest, size, headers, opts.force);
  }

  console.log("[setup] Linking shared model components (zero-copy)...");
  linkSharedComponents();
}

function ensureEnvFile(): void {
  const envPath = path.join(ROOT_DIR, ".env");
  const examplePath = path.join(ROOT_DIR, ".env.example");
  if (!fs.existsSync(envPath) && fs.existsSync(examplePath)) {
    fs.copyFileSync(examplePath, envPath);
    console.log("[setup] Created .env from .env.example");
  }
}

async function main(): Promise<void> {
  const opts = parseArgs(process.argv.slice(2));
  console.log(`[setup] Role=${opts.role}, Preset=${opts.preset}, Release=${opts.release}`);
  ensureEnvFile();

  if (opts.role === "gateway") {
    console.log("[setup] Gateway role does not require local GPU binaries or model weights. Done!");
    return;
  }

  if (!opts.skipBinaries) {
    await installPrebuiltBinaries(opts);
  }

  if (!opts.skipModels) {
    await downloadModels(opts);
  }

  console.log("\n[setup] All ready! Start the studio from the project root with:");
  console.log(opts.role === "worker" ? "  bun run worker" : "  bun start");
}

main().catch((err) => {
  console.error(`\n[setup] Error: ${err instanceof Error ? err.message : String(err)}`);
  process.exit(1);
});
