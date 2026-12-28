import fs from "node:fs";
import path from "node:path";

const DESKTOP_DIR = path.resolve(import.meta.dir, "..");
const ROOT_DIR = path.resolve(DESKTOP_DIR, "..");
const TAURI_DIR = path.join(DESKTOP_DIR, "src-tauri");
const BINARIES_DIR = path.join(TAURI_DIR, "binaries");
const RESOURCES_DIR = path.join(TAURI_DIR, "resources");

function detectTargetTriple(): string {
  const rustc = Bun.spawnSync(["rustc", "-vV"], { stdout: "pipe", stderr: "pipe" });
  if (rustc.exitCode === 0) {
    const out = new TextDecoder().decode(rustc.stdout);
    const match = out.match(/^host:\s*(\S+)/m);
    if (match?.[1]) return match[1].trim();
  }
  const p = process.platform;
  const a = process.arch;
  if (p === "win32" && a === "x64") return "x86_64-pc-windows-msvc";
  if (p === "darwin" && a === "arm64") return "aarch64-apple-darwin";
  if (p === "darwin" && a === "x64") return "x86_64-apple-darwin";
  if (p === "linux" && a === "x64") return "x86_64-unknown-linux-gnu";
  throw new Error(`Unsupported platform/arch: ${p}/${a}`);
}

function parseArgs(argv: string[]): { target: string; nativeDir?: string; skipNative: boolean } {
  let target = detectTargetTriple();
  let nativeDir: string | undefined;
  let skipNative = false;
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === "--target" && argv[i + 1]) {
      target = argv[++i];
    } else if (arg === "--native-dir" && argv[i + 1]) {
      nativeDir = path.resolve(argv[++i]);
    } else if (arg === "--skip-native") {
      skipNative = true;
    }
  }
  return { target, nativeDir, skipNative };
}

function copyIfExists(src: string, dest: string): boolean {
  if (!fs.existsSync(src)) return false;
  fs.mkdirSync(path.dirname(dest), { recursive: true });
  fs.copyFileSync(src, dest);
  if (process.platform !== "win32" && !dest.endsWith(".dll")) {
    try {
      fs.chmodSync(dest, 0o755);
    } catch {
      // ignore chmod errors
    }
  }
  console.log(`  [stage] ${path.relative(TAURI_DIR, dest)}`);
  return true;
}

function stageNativeResources(nativeDir?: string): void {
  const resBin = path.join(RESOURCES_DIR, "bin");
  const resNative = path.join(RESOURCES_DIR, "native");
  fs.rmSync(RESOURCES_DIR, { recursive: true, force: true });
  fs.mkdirSync(resBin, { recursive: true });
  fs.mkdirSync(resNative, { recursive: true });

  let copied = 0;
  if (nativeDir && fs.existsSync(nativeDir)) {
    for (const entry of fs.readdirSync(nativeDir, { withFileTypes: true })) {
      if (!entry.isFile()) continue;
      // Desktop already ships its own Tauri sidecar (`studio-server-<triple>`), so skip standalone worker exe
      if (entry.name === "ncnn-studio-worker" || entry.name === "ncnn-studio-worker.exe") continue;
      const src = path.join(nativeDir, entry.name);
      if (entry.name === "qwenimage_native.node") {
        if (copyIfExists(src, path.join(resNative, entry.name))) copied++;
      } else {
        if (copyIfExists(src, path.join(resBin, entry.name))) copied++;
      }
    }
  } else {
    const localBin = path.join(ROOT_DIR, "bin");
    if (fs.existsSync(localBin)) {
      for (const entry of fs.readdirSync(localBin, { withFileTypes: true })) {
        if (!entry.isFile()) continue;
        if (entry.name === "ncnn-studio-worker" || entry.name === "ncnn-studio-worker.exe") continue;
        if (copyIfExists(path.join(localBin, entry.name), path.join(resBin, entry.name))) copied++;
      }
    }
    const localAddon = path.join(ROOT_DIR, "server", "native", "qwenimage_native.node");
    if (copyIfExists(localAddon, path.join(resNative, "qwenimage_native.node"))) copied++;
  }

  if (copied === 0) {
    // Keep a marker file so Tauri bundle.resources never fails on an empty directory
    fs.writeFileSync(path.join(RESOURCES_DIR, ".keep"), "ncnn-image-studio resources\n", "utf8");
    console.warn("  [warn] No native engine binaries found to stage (bundle will rely on external bin/ or CI native artifacts).");
  }
}

function compileSidecar(target: string): string {
  const serverDir = path.join(ROOT_DIR, "server");
  if (!fs.existsSync(path.join(serverDir, "node_modules", "@napi-rs", "image"))) {
    console.log("[prepare-sidecar] Installing server dependencies (including @napi-rs/image)...");
    const inst = Bun.spawnSync(["bun", "install", "--production", "--frozen-lockfile"], {
      cwd: serverDir,
      stdout: "inherit",
      stderr: "inherit",
    });
    if (inst.exitCode !== 0) {
      throw new Error(`bun install in server/ failed with exit code ${inst.exitCode}`);
    }
  }
  fs.mkdirSync(BINARIES_DIR, { recursive: true });
  const isWin = target.includes("windows");
  const outName = `studio-server-${target}${isWin ? ".exe" : ""}`;
  const outPath = path.join(BINARIES_DIR, outName);
  const entryPath = path.join(serverDir, "src", "index.ts");

  console.log(`[prepare-sidecar] Compiling ${path.relative(ROOT_DIR, entryPath)} -> ${path.relative(ROOT_DIR, outPath)}`);
  const proc = Bun.spawnSync(
    ["bun", "build", "--compile", "--minify", entryPath, "--outfile", outPath],
    {
      cwd: serverDir,
      stdout: "inherit",
      stderr: "inherit",
    }
  );
  if (proc.exitCode !== 0) {
    throw new Error(`bun build --compile failed with exit code ${proc.exitCode}`);
  }
  const stat = fs.statSync(outPath);
  console.log(`[prepare-sidecar] Sidecar ready: ${outName} (${(stat.size / 1024 / 1024).toFixed(1)} MB)`);
  return outPath;
}

const opts = parseArgs(process.argv.slice(2));
console.log(`[prepare-sidecar] Target triple: ${opts.target}`);
compileSidecar(opts.target);
if (!opts.skipNative) {
  stageNativeResources(opts.nativeDir);
}
console.log("[prepare-sidecar] Done.");
