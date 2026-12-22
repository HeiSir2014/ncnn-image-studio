import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, relative, resolve } from "node:path";

interface BenchCase {
  id: string;
  category: string;
  mode: "t2i" | "edit" | "controlnet";
  seed: number;
  quickSize: [number, number];
  fullSize: [number, number];
  prompt: string;
  inputs?: string[];
  controlImage?: string;
  controlScale?: number;
}

interface RunMetrics {
  exitCode: number;
  wallMs: number;
  teMs: number | null;
  vaeEncMs: number | null;
  ditMs: number | null;
  ditMsPerStep: number | null;
  vaeDecMs: number | null;
  totalMs: number | null;
  teFused: string;
  vaeEncFused: string;
  vaeDecFused: string;
  ditFused: string;
  cnFused: string;
  tileSize: string;
  outPath: string;
}

interface QualityMetrics {
  psnrAvg: number | null;
  psnrAlpha: number | null;
  mseAvg: number | null;
  ssimAll: number | null;
}

interface CaseResult {
  id: string;
  category: string;
  mode: string;
  size: string;
  steps: number;
  baseline: RunMetrics;
  optimized: RunMetrics;
  quality: QualityMetrics;
}

const SCRIPT_DIR = dirname(Bun.main);
const REPO_ROOT = resolve(SCRIPT_DIR, "../../..");

function parseArgs(argv: string[]) {
  let profile: "quick" | "full" = "quick";
  let stepsOverride: number | null = null;
  let modelOverride: string | null = null;
  let caseFilter: Set<string> | null = null;
  let outDir = resolve(SCRIPT_DIR, "out");
  let reportPath = resolve(SCRIPT_DIR, "report.md");
  let jsonPath = resolve(SCRIPT_DIR, "results.json");
  let binPath = resolve(
    REPO_ROOT,
    process.platform === "win32"
      ? "qwenimage-ncnn-vulkan/build/Release/qwenimage-ncnn-vulkan.exe"
      : "qwenimage-ncnn-vulkan/build/qwenimage-ncnn-vulkan",
  );

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === "--profile" && argv[i + 1]) {
      const val = argv[++i];
      if (val !== "quick" && val !== "full") throw new Error(`Invalid --profile: ${val}`);
      profile = val;
    } else if (arg === "--steps" && argv[i + 1]) {
      const parsed = Number(argv[++i]);
      if (!Number.isInteger(parsed) || parsed <= 0) throw new Error(`Invalid --steps: ${parsed}`);
      stepsOverride = parsed;
    } else if (arg === "--model" && argv[i + 1]) {
      modelOverride = argv[++i];
    } else if (arg === "--cases" && argv[i + 1]) {
      caseFilter = new Set(argv[++i].split(",").map((s) => s.trim()).filter(Boolean));
    } else if (arg === "--out-dir" && argv[i + 1]) {
      outDir = resolve(argv[++i]);
    } else if (arg === "--report" && argv[i + 1]) {
      reportPath = resolve(argv[++i]);
    } else if (arg === "--json" && argv[i + 1]) {
      jsonPath = resolve(argv[++i]);
    } else if (arg === "--bin" && argv[i + 1]) {
      binPath = resolve(argv[++i]);
    }
  }

  const defaultModel =
    profile === "full"
      ? "models/qwenimage21-q4-sq-turbo"
      : "models/qwenimage21-q4-sq-base-4step";
  const defaultSteps = profile === "full" ? 8 : 4;

  return {
    profile,
    steps: stepsOverride ?? defaultSteps,
    model: resolve(REPO_ROOT, modelOverride ?? defaultModel),
    caseFilter,
    outDir,
    reportPath,
    jsonPath,
    binPath,
  };
}

function matchNumber(text: string, regex: RegExp): number | null {
  const m = text.match(regex);
  return m ? Number(m[1]) : null;
}

function parseLog(log: string, wallMs: number, exitCode: number, outPath: string): RunMetrics {
  const NUM = "([0-9]+(?:\\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)";
  const NUM_NC = "(?:[0-9]+(?:\\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)";
  const teMs = matchNumber(log, new RegExp(`text encoder:\\s*${NUM}\\s*ms`));
  const vaeEncMs = matchNumber(log, new RegExp(`vae encoder:\\s*${NUM}\\s*ms`));
  const ditMs = matchNumber(log, new RegExp(`transformer:\\s*${NUM}\\s*ms`));
  const ditMsPerStep = matchNumber(log, new RegExp(`transformer_ms=${NUM_NC}\\s*\\(${NUM}\\s*ms/step\\)`));
  const vaeDecMs = matchNumber(log, new RegExp(`vae decoder:\\s*${NUM}\\s*ms`));
  const totalMs = matchNumber(log, new RegExp(`total:\\s*${NUM}\\s*ms`));

  const teFused = log.match(/\[QwenTeFused\][^\n]*/)?.[0] ?? "-";
  const vaeMatches = [...log.matchAll(/\[QwenVaeFused\][^\n]*/g)].map((m) => m[0]);
  const vaeEncFused = vaeMatches.length >= 2 ? vaeMatches[0] : "-";
  const vaeDecFused = vaeMatches.length >= 1 ? vaeMatches[vaeMatches.length - 1] : "-";

  const ditMatches = [...log.matchAll(/\[QwenFused\][^\n]*/g)].map((m) => m[0]);
  const cnFused = ditMatches.length >= 2 ? ditMatches[0] : "-";
  const ditFused = ditMatches.length >= 1 ? ditMatches[ditMatches.length - 1] : "-";

  const tileSize = log.match(/vae decoder tile size = ([0-9]+ x [0-9]+)/)?.[1] ?? "-";

  return {
    exitCode,
    wallMs,
    teMs,
    vaeEncMs,
    ditMs,
    ditMsPerStep,
    vaeDecMs,
    totalMs,
    teFused,
    vaeEncFused,
    vaeDecFused,
    ditFused,
    cnFused,
    tileSize,
    outPath,
  };
}

async function runSingle(
  binPath: string,
  modelPath: string,
  c: BenchCase,
  size: [number, number],
  steps: number,
  outPath: string,
  disableP0: boolean,
): Promise<RunMetrics> {
  const args: string[] = [
    binPath,
    "-m",
    modelPath,
    "-s",
    `${size[0]},${size[1]}`,
    "-l",
    String(steps),
    "-r",
    String(c.seed),
    "-p",
    c.prompt,
    "-o",
    outPath,
  ];

  if (c.inputs) {
    for (const img of c.inputs) {
      args.push("-i", resolve(REPO_ROOT, img));
    }
  }
  if (c.controlImage) {
    args.push("-c", resolve(REPO_ROOT, c.controlImage));
    if (c.controlScale !== undefined) {
      args.push("--control-scale", String(c.controlScale));
    }
  }

  const env: Record<string, string | undefined> = { ...process.env };
  // Disable cross-run disk cache so OFF/ON A/B timings reflect real stage compute rather than cache hits.
  env.QI_DISK_CACHE_MB = "0";
  if (disableP0) {
    env.QWEN_NO_TE_FUSE = "1";
    env.QWEN_NO_VAE_FLASH_ATTN = "1";
    env.QWEN_NO_VAE_ADD_FUSE = "1";
  } else {
    delete env.QWEN_NO_TE_FUSE;
    delete env.QWEN_NO_VAE_FLASH_ATTN;
    delete env.QWEN_NO_VAE_ADD_FUSE;
  }

  const t0 = performance.now();
  const proc = Bun.spawn(args, {
    cwd: REPO_ROOT,
    env,
    stdout: "pipe",
    stderr: "pipe",
  });
  const [stdout, stderr, exitCode] = await Promise.all([
    new Response(proc.stdout).text(),
    new Response(proc.stderr).text(),
    proc.exited,
  ]);
  const wallMs = performance.now() - t0;
  const combined = `${stdout}\n${stderr}`;
  const relOutPath = relative(REPO_ROOT, outPath).replaceAll("\\", "/");
  return parseLog(combined, wallMs, exitCode, relOutPath);
}

async function measureQuality(refPath: string, testPath: string): Promise<QualityMetrics> {
  if (!existsSync(refPath) || !existsSync(testPath)) {
    return { psnrAvg: null, psnrAlpha: null, mseAvg: null, ssimAll: null };
  }

  const psnrProc = Bun.spawn(
    ["ffmpeg", "-v", "error", "-i", refPath, "-i", testPath, "-lavfi", "psnr=stats_file=-", "-f", "null", "-"],
    { stdout: "pipe", stderr: "pipe" },
  );
  const ssimProc = Bun.spawn(
    ["ffmpeg", "-v", "error", "-i", refPath, "-i", testPath, "-lavfi", "ssim=stats_file=-", "-f", "null", "-"],
    { stdout: "pipe", stderr: "pipe" },
  );

  const [psnrOut, psnrErr, ssimOut, ssimErr, psnrExit, ssimExit] = await Promise.all([
    new Response(psnrProc.stdout).text(),
    new Response(psnrProc.stderr).text(),
    new Response(ssimProc.stdout).text(),
    new Response(ssimProc.stderr).text(),
    psnrProc.exited,
    ssimProc.exited,
  ]);
  if (psnrExit !== 0) console.error(`[bench] ffmpeg psnr failed (exit=${psnrExit}): ${psnrErr.trim()}`);
  if (ssimExit !== 0) console.error(`[bench] ffmpeg ssim failed (exit=${ssimExit}): ${ssimErr.trim()}`);

  const psnrText = `${psnrOut}\n${psnrErr}`;
  const ssimText = `${ssimOut}\n${ssimErr}`;

  const parsePsnr = (re: RegExp): number | null => {
    const m = psnrText.match(re);
    if (!m) return null;
    if (m[1] === "inf") return 999.0;
    return Number(m[1]);
  };

  return {
    psnrAvg: parsePsnr(/psnr_avg:([0-9.]+|inf)/),
    psnrAlpha: parsePsnr(/psnr_a:([0-9.]+|inf)/),
    mseAvg: matchNumber(psnrText, /mse_avg:([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)/),
    ssimAll: matchNumber(ssimText, /All:([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)/),
  };
}

function fmtMs(v: number | null): string {
  return v === null ? "-" : v.toFixed(1);
}

function fmtDelta(base: number | null, opt: number | null): string {
  if (base === null || opt === null || base <= 0) return "-";
  const pct = ((opt - base) / base) * 100;
  const sign = pct > 0 ? "+" : "";
  return `${sign}${pct.toFixed(1)}%`;
}

function fmtPsnr(v: number | null): string {
  if (v === null) return "-";
  return v >= 999 ? "inf" : `${v.toFixed(2)} dB`;
}

function mean(nums: Array<number | null>): number | null {
  const valid = nums.filter((v): v is number => v !== null && Number.isFinite(v));
  if (valid.length === 0) return null;
  return valid.reduce((a, b) => a + b, 0) / valid.length;
}

function renderReport(
  cfg: ReturnType<typeof parseArgs>,
  results: CaseResult[],
): string {
  const lines: string[] = [];
  lines.push("# Qwen-Image-2.1 底层 P0 优化深度 Benchmark 报告");
  lines.push("");
  lines.push(`- 生成时间：${new Date().toISOString()}`);
  lines.push(`- Profile：\`${cfg.profile}\`（Model: \`${relative(REPO_ROOT, cfg.model).replaceAll("\\", "/")}\`, Steps: \`${cfg.steps}\`）`);
  lines.push(`- 对照组（OFF）：\`QWEN_NO_TE_FUSE=1 QWEN_NO_VAE_FLASH_ATTN=1 QWEN_NO_VAE_ADD_FUSE=1\``);
  lines.push(`- 实验组（ON）：全量开启 P0（VAE FlashAttention + VAE 4-in-1 AddNormScaleSwish + TE 36L 图融合 + ControlNet 16L 图融合 + pack4 修复）`);
  lines.push("");

  const avgTeOff = mean(results.map((r) => r.baseline.teMs));
  const avgTeOn = mean(results.map((r) => r.optimized.teMs));
  const avgVaeEncOff = mean(results.map((r) => r.baseline.vaeEncMs));
  const avgVaeEncOn = mean(results.map((r) => r.optimized.vaeEncMs));
  const avgVaeDecOff = mean(results.map((r) => r.baseline.vaeDecMs));
  const avgVaeDecOn = mean(results.map((r) => r.optimized.vaeDecMs));
  const avgDitOff = mean(results.map((r) => r.baseline.ditMs));
  const avgDitOn = mean(results.map((r) => r.optimized.ditMs));
  const avgPsnr = mean(results.map((r) => (r.quality.psnrAvg !== null && r.quality.psnrAvg < 900 ? r.quality.psnrAvg : null)));
  const infPsnrCount = results.filter((r) => r.quality.psnrAvg !== null && r.quality.psnrAvg >= 900).length;
  const avgSsim = mean(results.map((r) => r.quality.ssimAll));
  const passedCount = results.filter((r) => r.baseline.exitCode === 0 && r.optimized.exitCode === 0).length;

  lines.push("## 1. 汇总指标（跨全部风格 / Edit / ControlNet）");
  lines.push("");
  lines.push("| 指标 | Baseline (OFF) 均值 | Optimized (ON) 均值 | 变化 |");
  lines.push("| :--- | ---: | ---: | ---: |");
  lines.push(`| 通过用例数 | ${results.filter((r) => r.baseline.exitCode === 0).length}/${results.length} | ${passedCount}/${results.length} | - |`);
  lines.push(`| Text Encoder (ms) | ${fmtMs(avgTeOff)} | ${fmtMs(avgTeOn)} | ${fmtDelta(avgTeOff, avgTeOn)} |`);
  lines.push(`| VAE Encoder (ms) | ${fmtMs(avgVaeEncOff)} | ${fmtMs(avgVaeEncOn)} | ${fmtDelta(avgVaeEncOff, avgVaeEncOn)} |`);
  lines.push(`| DiT Transformer (ms) | ${fmtMs(avgDitOff)} | ${fmtMs(avgDitOn)} | ${fmtDelta(avgDitOff, avgDitOn)} |`);
  lines.push(`| VAE Decoder (ms) | ${fmtMs(avgVaeDecOff)} | ${fmtMs(avgVaeDecOn)} | ${fmtDelta(avgVaeDecOff, avgVaeDecOn)} |`);
  const psnrSummary = infPsnrCount > 0 ? `${fmtPsnr(avgPsnr)} (${infPsnrCount}×inf)` : fmtPsnr(avgPsnr);
  lines.push(`| 画质等价性（平均 PSNR / SSIM） | Ref | ${psnrSummary} / ${avgSsim === null ? "-" : avgSsim.toFixed(4)} | 无损门禁 |`);
  lines.push("");

  lines.push("## 2. 全场景逐项明细");
  lines.push("");
  lines.push("| Case ID | 类别 | 分辨率 | TE OFF→ON (ms) | VAE Enc OFF→ON (ms) | VAE Dec OFF→ON (ms) | DiT OFF→ON (ms) | PSNR | Alpha PSNR | SSIM |");
  lines.push("| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |");
  for (const r of results) {
    const teStr = `${fmtMs(r.baseline.teMs)} → ${fmtMs(r.optimized.teMs)} (${fmtDelta(r.baseline.teMs, r.optimized.teMs)})`;
    const veStr = r.baseline.vaeEncMs === null && r.optimized.vaeEncMs === null
      ? "-"
      : `${fmtMs(r.baseline.vaeEncMs)} → ${fmtMs(r.optimized.vaeEncMs)} (${fmtDelta(r.baseline.vaeEncMs, r.optimized.vaeEncMs)})`;
    const vdStr = `${fmtMs(r.baseline.vaeDecMs)} → ${fmtMs(r.optimized.vaeDecMs)} (${fmtDelta(r.baseline.vaeDecMs, r.optimized.vaeDecMs)})`;
    const ditStr = `${fmtMs(r.baseline.ditMs)} → ${fmtMs(r.optimized.ditMs)} (${fmtDelta(r.baseline.ditMs, r.optimized.ditMs)})`;
    lines.push(
      `| \`${r.id}\` | ${r.category} | ${r.size} | ${teStr} | ${veStr} | ${vdStr} | ${ditStr} | ${fmtPsnr(r.quality.psnrAvg)} | ${fmtPsnr(r.quality.psnrAlpha)} | ${r.quality.ssimAll === null ? "-" : r.quality.ssimAll.toFixed(4)} |`,
    );
  }
  lines.push("");

  lines.push("## 3. 算子融合命中校验");
  lines.push("");
  for (const r of results) {
    lines.push(`- \`${r.id}\` (${r.category}):`);
    lines.push(`  - TE: \`${r.optimized.teFused}\``);
    if (r.optimized.vaeEncFused !== "-") lines.push(`  - VAE Enc: \`${r.optimized.vaeEncFused}\``);
    if (r.optimized.cnFused !== "-") lines.push(`  - ControlNet: \`${r.optimized.cnFused}\``);
    lines.push(`  - DiT: \`${r.optimized.ditFused}\``);
    lines.push(`  - VAE Dec: \`${r.optimized.vaeDecFused}\` (tile: \`${r.optimized.tileSize}\`)`);
  }
  lines.push("");
  return lines.join("\n");
}

async function main() {
  const cfg = parseArgs(Bun.argv.slice(2));
  if (!existsSync(cfg.binPath)) {
    throw new Error(`Benchmark binary not found: ${cfg.binPath}`);
  }
  mkdirSync(cfg.outDir, { recursive: true });

  const allCases: BenchCase[] = JSON.parse(readFileSync(resolve(SCRIPT_DIR, "cases.json"), "utf8"));
  const selected = cfg.caseFilter ? allCases.filter((c) => cfg.caseFilter!.has(c.id)) : allCases;
  if (selected.length === 0) throw new Error("No benchmark cases matched.");

  console.log(`[bench] profile=${cfg.profile} steps=${cfg.steps} cases=${selected.length} model=${cfg.model}`);
  const results: CaseResult[] = [];

  for (let i = 0; i < selected.length; i++) {
    const c = selected[i];
    const size = cfg.profile === "full" ? c.fullSize : c.quickSize;
    const sizeLabel = `${size[0]}x${size[1]}`;
    console.log(`\n[${i + 1}/${selected.length}] Running ${c.id} (${c.category}, ${sizeLabel}, steps=${cfg.steps})...`);

    const offPath = resolve(cfg.outDir, `${c.id}_off.png`);
    const onPath = resolve(cfg.outDir, `${c.id}_on.png`);

    const baseline = await runSingle(cfg.binPath, cfg.model, c, size, cfg.steps, offPath, true);
    if (baseline.exitCode !== 0) {
      console.error(`  [FAIL] baseline exit=${baseline.exitCode}`);
    }
    const optimized = await runSingle(cfg.binPath, cfg.model, c, size, cfg.steps, onPath, false);
    if (optimized.exitCode !== 0) {
      console.error(`  [FAIL] optimized exit=${optimized.exitCode}`);
    }

    const quality = await measureQuality(offPath, onPath);
    console.log(
      `  TE: ${fmtMs(baseline.teMs)} -> ${fmtMs(optimized.teMs)} ms | VAE-Dec: ${fmtMs(baseline.vaeDecMs)} -> ${fmtMs(optimized.vaeDecMs)} ms | PSNR=${fmtPsnr(quality.psnrAvg)} SSIM=${quality.ssimAll?.toFixed(4) ?? "-"}`,
    );

    results.push({
      id: c.id,
      category: c.category,
      mode: c.mode,
      size: sizeLabel,
      steps: cfg.steps,
      baseline,
      optimized,
      quality,
    });

    // Write incremental progress so partial results are always preserved
    writeFileSync(cfg.jsonPath, JSON.stringify({ profile: cfg.profile, steps: cfg.steps, results }, null, 2));
    writeFileSync(cfg.reportPath, renderReport(cfg, results));
  }

  console.log(`\n[bench] Done! Report written to ${cfg.reportPath}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
