import fs from "node:fs";
import path from "node:path";

const ROOT_DIR = path.resolve(import.meta.dir, "..", "..");
const SERVER_DIR = path.join(ROOT_DIR, "server");

function parseArgs(argv: string[]): { role: string; envFile: string } {
  let role = "";
  let envFile = "";
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === "--role" && argv[i + 1]) {
      role = argv[++i].trim().toLowerCase();
    } else if (arg === "--env" && argv[i + 1]) {
      envFile = argv[++i].trim();
    } else if (arg === "--help" || arg === "-h") {
      console.log(`
ncnn-image-studio launcher (cross-platform Bun entrypoint)

Usage:
  bun start                          Start in standalone mode (loads .env)
  bun run gateway                    Start in gateway mode (loads .env, QI_ROLE=gateway)
  bun run worker                     Start in GPU worker mode (loads server/.env.worker, QI_ROLE=worker)
  bun run server/src/start.ts --role <standalone|gateway|worker> [--env <path>]
`);
      process.exit(0);
    }
  }
  return { role, envFile };
}

function loadEnvFile(filePath: string): void {
  if (!fs.existsSync(filePath)) return;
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
}

function runSyncOrExit(cmd: string[], cwd: string): void {
  const proc = Bun.spawnSync(cmd, {
    cwd,
    env: process.env,
    stdin: "inherit",
    stdout: "inherit",
    stderr: "inherit",
  });
  if (proc.exitCode !== 0) {
    process.exit(proc.exitCode ?? 1);
  }
}

function hasNativeArtifacts(): boolean {
  const addonPath = path.join(SERVER_DIR, "native", "qwenimage_native.node");
  if (!fs.existsSync(addonPath)) return false;

  const isWin = process.platform === "win32";
  const isMac = process.platform === "darwin";
  const libName = isWin ? "qwenimage_c.dll" : isMac ? "libqwenimage_c.dylib" : "libqwenimage_c.so";

  const libCandidates = [
    process.env.QI_DLL_PATH,
    path.join(ROOT_DIR, "bin", libName),
    path.join(SERVER_DIR, "native", libName),
    path.join(ROOT_DIR, "qwenimage-ncnn-vulkan", "build", "Release", libName),
    path.join(ROOT_DIR, "qwenimage-ncnn-vulkan", "build", libName),
  ].filter(Boolean) as string[];

  return libCandidates.some((p) => fs.existsSync(p));
}

function hasModelWeights(): boolean {
  if (process.env.QI_MODEL_DIR && fs.existsSync(process.env.QI_MODEL_DIR)) return true;
  const candidates = [
    path.join(ROOT_DIR, "models", "qwenimage21-q4-base-4step", "transformer", "blocks.ncnn.bin"),
    path.join(ROOT_DIR, "models", "qwenimage21-q4-turbo", "transformer", "blocks.ncnn.bin"),
    path.join(ROOT_DIR, "models", "qwenimage21-q4-turbo-4step", "transformer", "blocks.ncnn.bin"),
  ];
  return candidates.some((p) => fs.existsSync(p));
}

async function main(): Promise<void> {
  const { role: argRole, envFile: argEnv } = parseArgs(process.argv.slice(2));

  const envPath = argEnv
    ? path.resolve(ROOT_DIR, argEnv)
    : argRole === "worker"
      ? path.join(SERVER_DIR, ".env.worker")
      : path.join(ROOT_DIR, ".env");

  loadEnvFile(envPath);

  if (argRole) {
    process.env.QI_ROLE = argRole;
  }

  const activeRole = (process.env.QI_ROLE || "standalone").trim().toLowerCase();

  if (activeRole === "worker" && !process.env.QI_GATEWAY_URL) {
    console.error(
      "[studio] Error: QI_GATEWAY_URL is not set. Configure it in server/.env.worker (e.g. QI_GATEWAY_URL=wss://your-gateway.example.com/ws/worker)."
    );
    process.exit(1);
  }

  if (!fs.existsSync(path.join(SERVER_DIR, "node_modules"))) {
    console.log("[studio] Installing server dependencies...");
    runSyncOrExit(["bun", "install"], SERVER_DIR);
  }

  if (activeRole !== "gateway") {
    const missingBin = !hasNativeArtifacts();
    const missingModel = !hasModelWeights();
    if (missingBin || missingModel) {
      const reasons = [missingBin ? "native binaries" : "", missingModel ? "model weights" : ""]
        .filter(Boolean)
        .join(" & ");
      console.log(`[studio] Missing ${reasons}. Running setup (--role ${activeRole})...`);
      runSyncOrExit(["bun", "run", path.join(SERVER_DIR, "src", "setup.ts"), "--role", activeRole], ROOT_DIR);
    }
  }

  if (activeRole === "worker") {
    console.log(
      `[worker] Connecting to ${process.env.QI_GATEWAY_URL} as ${process.env.QI_WORKER_ID || "(auto-hostname)"}...`
    );
  } else {
    console.log(`[studio] Starting ncnn-image-studio (role=${activeRole})...`);
  }

  const child = Bun.spawn(["bun", "run", "src/index.ts"], {
    cwd: SERVER_DIR,
    env: process.env,
    stdin: "inherit",
    stdout: "inherit",
    stderr: "inherit",
  });

  const forwardSignal = (sig: NodeJS.Signals) => {
    try {
      child.kill(sig);
    } catch {
      // ignore
    }
  };
  process.on("SIGINT", () => forwardSignal("SIGINT"));
  process.on("SIGTERM", () => forwardSignal("SIGTERM"));

  const exitCode = await child.exited;
  process.exit(exitCode);
}

main().catch((err) => {
  console.error(`[studio] Fatal: ${err instanceof Error ? err.message : String(err)}`);
  process.exit(1);
});
