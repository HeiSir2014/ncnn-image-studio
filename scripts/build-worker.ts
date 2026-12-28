import fs from "node:fs";
import path from "node:path";

const ROOT_DIR = path.resolve(import.meta.dir, "..");
const SERVER_DIR = path.join(ROOT_DIR, "server");

interface BuildWorkerArgs {
  outfile: string;
  target?: string;
  skipVerify: boolean;
}

function parseArgs(argv: string[]): BuildWorkerArgs {
  const defaultExe = process.platform === "win32" ? "ncnn-studio-worker.exe" : "ncnn-studio-worker";
  let outfile = path.join(ROOT_DIR, "bin", defaultExe);
  let target: string | undefined;
  let skipVerify = false;

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if ((arg === "--outfile" || arg === "-o") && argv[i + 1]) {
      outfile = path.resolve(argv[++i]);
    } else if (arg === "--target" && argv[i + 1]) {
      target = argv[++i].trim();
    } else if (arg === "--skip-verify") {
      skipVerify = true;
    } else if (arg === "--help" || arg === "-h") {
      console.log(`
Build standalone zero-Bun worker/server executable (embeds runtime + JS + @napi-rs/image)

Usage:
  bun run scripts/build-worker.ts [--outfile <path>] [--target <bun-target>] [--skip-verify]

Examples:
  bun run build:worker
  bun run scripts/build-worker.ts --outfile dist/ncnn-studio-worker.exe
`);
      process.exit(0);
    }
  }
  return { outfile, target, skipVerify };
}

function runOrFail(cmd: string[], cwd: string): void {
  const proc = Bun.spawnSync(cmd, {
    cwd,
    stdout: "inherit",
    stderr: "inherit",
  });
  if (proc.exitCode !== 0) {
    throw new Error(`Command failed (${proc.exitCode}): ${cmd.join(" ")}`);
  }
}

function main(): void {
  const opts = parseArgs(process.argv.slice(2));

  // Ensure server dependencies (including platform-specific @napi-rs/image addon) are installed
  if (!fs.existsSync(path.join(SERVER_DIR, "node_modules", "@napi-rs", "image"))) {
    console.log("[build-worker] Installing server dependencies...");
    runOrFail(["bun", "install", "--production", "--frozen-lockfile"], SERVER_DIR);
  }

  fs.mkdirSync(path.dirname(opts.outfile), { recursive: true });

  // Build to a temporary sibling first, then atomically swap (avoids half-written binaries)
  const tmpOut = `${opts.outfile}.building${process.platform === "win32" ? ".exe" : ""}`;
  const compileCmd = [
    "bun",
    "build",
    "--compile",
    "--minify",
    path.join(SERVER_DIR, "src", "index.ts"),
    "--outfile",
    tmpOut,
  ];
  if (opts.target) {
    compileCmd.push("--target", opts.target);
  }

  console.log(`[build-worker] Compiling standalone binary -> ${path.relative(ROOT_DIR, opts.outfile)}`);
  runOrFail(compileCmd, SERVER_DIR);

  if (process.platform !== "win32") {
    try {
      fs.chmodSync(tmpOut, 0o755);
    } catch {
      // ignore chmod errors on filesystems without POSIX perms
    }
  }

  if (fs.existsSync(opts.outfile)) {
    fs.unlinkSync(opts.outfile);
  }
  fs.renameSync(tmpOut, opts.outfile);

  const stat = fs.statSync(opts.outfile);
  console.log(
    `[build-worker] Ready: ${opts.outfile} (${(stat.size / 1024 / 1024).toFixed(1)} MiB, zero external Bun dependency)`
  );

  // Keep sibling qwenimage_native.node in sync if a fresher local Rust build exists in server/native/
  const freshAddon = path.join(SERVER_DIR, "native", "qwenimage_native.node");
  const siblingAddon = path.join(path.dirname(opts.outfile), "qwenimage_native.node");
  if (fs.existsSync(freshAddon) && fs.existsSync(siblingAddon)) {
    const freshMtime = fs.statSync(freshAddon).mtimeMs;
    const siblingMtime = fs.statSync(siblingAddon).mtimeMs;
    if (freshMtime > siblingMtime) {
      fs.copyFileSync(freshAddon, siblingAddon);
      console.log(`[build-worker] Synced newer qwenimage_native.node -> ${path.relative(ROOT_DIR, siblingAddon)}`);
    }
  }

  if (!opts.skipVerify && !opts.target) {
    const check = Bun.spawnSync([opts.outfile, "--version"], {
      stdout: "pipe",
      stderr: "pipe",
    });
    if (check.exitCode !== 0) {
      const errTxt = new TextDecoder().decode(check.stderr);
      throw new Error(`Compiled binary self-check (--version) failed: ${errTxt}`);
    }
    const verOut = new TextDecoder().decode(check.stdout).trim();
    console.log(`[build-worker] Self-check passed: ${verOut}`);
  }
}

main();
