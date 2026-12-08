#!/usr/bin/env bun
/**
 * Stage 2: Keyframe Generation (Qwen-Image-2.1 4-Step) + Real 1080P Web/UI Screenshots & Data Cards
 * Zero-Python pure Bun/TypeScript pipeline.
 */

import { spawnSync } from "bun";
import { existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from "fs";
import { join, resolve } from "path";

const WORK_DIR = resolve("outputs/showcase/vlog_3min");
const KF_DIR = join(WORK_DIR, "keyframes");
const SCREEN_DIR = join(WORK_DIR, "screens");
const HTML_DIR = join(WORK_DIR, "cards_html");
mkdirSync(KF_DIR, { recursive: true });
mkdirSync(SCREEN_DIR, { recursive: true });
mkdirSync(HTML_DIR, { recursive: true });

interface KeyframeSpec {
  id: string;
  mode: "t2i" | "edit";
  ref?: string;
  refs?: string[];
  desc: string;
  prompt: string;
}

const sb = JSON.parse(readFileSync("docs/showcase/vlog_3min/storyboard.json", "utf8")) as {
  h3_width: number;
  h3_height: number;
  keyframes: KeyframeSpec[];
};

const force = process.argv.includes("--force");
const onlyScreens = process.argv.includes("--screens-only");
const onlyKeyframes = process.argv.includes("--keyframes-only");

const qwenBinCandidates = [
  resolve("qwenimage-ncnn-vulkan/build/Release/qwenimage-ncnn-vulkan.exe"),
  resolve("bin/qwenimage-ncnn-vulkan.exe"),
  resolve("bin/qwenimage-ncnn-vulkan"),
];
const qwenBin = qwenBinCandidates.find((p) => existsSync(p));
if (!qwenBin && !onlyScreens) {
  throw new Error("qwenimage-ncnn-vulkan binary not found");
}

const modelDir = resolve("models/qwenimage21-q4-base-4step");
const loraPath = resolve("models/loras/Qwen-Image-2.1-Fun-Acc-4Step.safetensors");
const isReady = (p: string) => !force && existsSync(p) && statSync(p).size > 20_000;

// 1. Generate 6 keyframes via Qwen-Image-2.1 4-Step (1280x736, exact 32-aligned 16:9 for H3-Video)
if (!onlyScreens && qwenBin) {
  console.log("=== Stage 2A: Generating Keyframes via Qwen-Image-2.1 4-Step ===");
  for (let i = 0; i < sb.keyframes.length; i++) {
    const kf = sb.keyframes[i];
    const outPath = join(KF_DIR, `${kf.id}.png`);
    if (isReady(outPath)) {
      console.log(`>>> [skip] ${kf.id} (${outPath})`);
      continue;
    }
    const args = [
      "-m",
      modelDir,
      "--lora",
      loraPath,
      "--lora-scale",
      "1.0",
      "-l",
      "4",
      "-s",
      `${sb.h3_width},${sb.h3_height}`,
      "-r",
      String(202612 + i * 17),
      "-n",
      "低清晰度, 畸形手指, 多余肢体, 比例失调, 模糊, 文字乱码, 塑料感, 贴图感, 水印",
    ];
    if (kf.mode === "edit") {
      const refIds = kf.refs && kf.refs.length > 0 ? kf.refs : kf.ref ? [kf.ref] : [];
      for (const refId of refIds) {
        const refPath = join(KF_DIR, `${refId}.png`);
        if (!existsSync(refPath)) throw new Error(`Missing reference keyframe ${refPath}`);
        args.push("-i", refPath);
      }
    }
    args.push("-p", kf.prompt, "-o", outPath);

    console.log(`\n>>> [Qwen-Image-2.1] ${kf.id}: ${kf.desc}`);
    const t0 = performance.now();
    const res = spawnSync([qwenBin, ...args], { stdio: ["ignore", "inherit", "inherit"] });
    if (res.exitCode !== 0 || !existsSync(outPath)) {
      throw new Error(`Keyframe ${kf.id} failed (exit=${res.exitCode})`);
    }
    console.log(`<<< ${kf.id} done in ${((performance.now() - t0) / 1000).toFixed(2)}s`);
  }
}

// 2. Render 1920x1080 Data Cards & Capture Real Web/Studio UI via Edge Headless
if (!onlyKeyframes) {
  console.log("\n=== Stage 2B: Rendering 1080P Data Cards & Capturing Real UI/GitHub Screenshots ===");
  const edgeCandidates = [
    "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
    "C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe",
    "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
  ];
  const browser = edgeCandidates.find((p) => existsSync(p));
  if (!browser) throw new Error("Microsoft Edge or Chrome not found for headless screenshot");

  const captureUrl = (url: string, outPng: string, waitMs = 3500) => {
    if (isReady(outPng)) {
      console.log(`>>> [skip] ${outPng}`);
      return;
    }
    console.log(`>>> [Capture] ${url} -> ${outPng}`);
    const res = spawnSync([
      browser,
      "--headless=new",
      "--disable-gpu",
      "--hide-scrollbars",
      "--force-device-scale-factor=1",
      "--window-size=1920,1080",
      `--virtual-time-budget=${waitMs}`,
      `--screenshot=${outPng}`,
      url,
    ]);
    if (res.exitCode !== 0 || !existsSync(outPng)) {
      throw new Error(`Screenshot failed for ${url}: ${res.stderr.toString()}`);
    }
  };

  // Helper: Dark tech presentation wrapper leaving bottom-right corner clear for BiRefNet PiP
  const cardCss = `
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      width: 1920px; height: 1080px; overflow: hidden;
      background: radial-gradient(circle at 18% 12%, #eff6ff 0%, #f8fafc 55%, #f1f5f9 100%);
      color: #0f172a; font-family: "Microsoft YaHei", "Segoe UI", system-ui, sans-serif;
      padding: 64px 72px; position: relative;
    }
    .grid-bg {
      position: absolute; inset: 0; opacity: 0.45;
      background-image: linear-gradient(rgba(148,163,184,0.22) 1px, transparent 1px),
                        linear-gradient(90deg, rgba(148,163,184,0.22) 1px, transparent 1px);
      background-size: 64px 64px;
    }
    .wrap { position: relative; z-index: 2; max-width: 1360px; }
    .tag {
      display: inline-block; padding: 8px 20px; border-radius: 999px;
      background: rgba(2,132,199,0.10); border: 1px solid rgba(2,132,199,0.35);
      color: #0284c7; font-size: 22px; font-weight: 700; letter-spacing: 1px; margin-bottom: 18px;
    }
    h1 { font-size: 56px; font-weight: 800; line-height: 1.18; margin-bottom: 16px; color: #0f172a; }
    h1 span { color: #0284c7; }
    .sub { font-size: 26px; color: #475569; margin-bottom: 42px; }
    .cards { display: grid; gap: 22px; }
    .card {
      background: rgba(255,255,255,0.92); border: 1px solid rgba(148,163,184,0.32);
      border-radius: 20px; padding: 26px 32px; box-shadow: 0 8px 28px rgba(15,23,42,0.06);
    }
    .row { display: flex; align-items: center; justify-content: space-between; margin-bottom: 12px; }
    .name { font-size: 28px; font-weight: 700; color: #0f172a; }
    .badge {
      padding: 6px 16px; border-radius: 10px; font-size: 24px; font-weight: 800;
      background: rgba(5,150,105,0.10); color: #059669; border: 1px solid rgba(5,150,105,0.35);
    }
    .bar-bg { height: 22px; background: #e2e8f0; border-radius: 999px; overflow: hidden; margin: 10px 0; }
    .bar-orig { height: 100%; background: linear-gradient(90deg, #94a3b8, #64748b); border-radius: 999px; }
    .bar-new { height: 100%; background: linear-gradient(90deg, #0284c7, #10b981); border-radius: 999px; }
    .meta { display: flex; justify-content: space-between; font-size: 21px; color: #334155; font-weight: 500; }
  `;

  // Card 1: Quantization Size Compression (206GB -> 24.29GB -87%)
  const sizeHtml = `<!doctype html><html><head><meta charset="utf-8"><style>${cardCss}</style></head><body>
    <div class="grid-bg"></div>
    <div class="wrap">
      <div class="tag">VULKAN QUANTIZATION · 磁盘与显存极限瘦身</div>
      <h1>把 <span>206 GB</span> 压进单张 <span>16 GB</span> 消费级显卡</h1>
      <div class="sub">基于 ncnn / h3-ncnn-vulkan 深度量化（Q4_SQ 4.26 bpw），全引擎 0 MiB 磁盘分页常驻</div>
      <div class="cards">
        <div class="card">
          <div class="row"><div class="name">MiniMax H3-Video（T2VA / FL2VA / Ref2VA + 48kHz 音频）</div><div class="badge">-87% 体积 · Q4_SQ DiT 仅 9.99 GB</div></div>
          <div class="meta"><span>官方原版 BF16：~206.0 GB</span><span>本项目量化增量：24.29 GB</span></div>
          <div class="bar-bg"><div class="bar-orig" style="width:100%"></div></div>
          <div class="bar-bg"><div class="bar-new" style="width:12%"></div></div>
        </div>
        <div class="card">
          <div class="row"><div class="name">MiniMax H3-Image（2K 1920×1088 电影级生图）</div><div class="badge">-66% ~ -74% · DiT 9.99 GB</div></div>
          <div class="meta"><span>官方原版：93.5 ~ 119.6 GB</span><span>本项目量化：31.67 GB</span></div>
          <div class="bar-bg"><div class="bar-orig" style="width:82%"></div></div>
          <div class="bar-bg"><div class="bar-new" style="width:24%"></div></div>
        </div>
        <div class="card">
          <div class="row"><div class="name">Qwen-Image-2.1（10 图一致性编辑 & 中文排版）</div><div class="badge">-60% ~ -70% · q4-sq DiT 3.84 GB</div></div>
          <div class="meta"><span>官方原版：~29.0 GB</span><span>Dynamic-Q4 整包：11.56 GB</span></div>
          <div class="bar-bg"><div class="bar-orig" style="width:52%"></div></div>
          <div class="bar-bg"><div class="bar-new" style="width:19%"></div></div>
        </div>
      </div>
    </div>
  </body></html>`;
  writeFileSync(join(HTML_DIR, "card_quant_size.html"), sizeHtml, "utf8");
  captureUrl("file:///" + join(HTML_DIR, "card_quant_size.html").replace(/\\/g, "/"), join(SCREEN_DIR, "card_quant_size.png"), 1200);

  // Card 2: INT8 16x16x32 CoopMat + SmoothQuant Speedup
  const speedHtml = `<!doctype html><html><head><meta charset="utf-8"><style>${cardCss}
    table { width: 100%; border-collapse: collapse; margin-top: 8px; }
    th, td { padding: 17px 18px; text-align: left; border-bottom: 1px solid #e2e8f0; font-size: 22px; color: #1e293b; }
    th { color: #0284c7; font-weight: 700; font-size: 21px; }
    .hi { color: #059669; font-weight: 800; font-size: 26px; }
    .dim { color: #64748b; }
  </style></head><body>
    <div class="grid-bg"></div>
    <div class="wrap">
      <div class="tag">INT8 16×16×32 COOPMAT + SMOOTHQUANT · RTX 4070 Ti SUPER 16GB 实测</div>
      <h1>K 循环零浮点反量化：DiT 最高提速 <span>2.04×</span></h1>
      <div class="sub">直接释放 Tensor Core INT8 353 TOPS 算力（vs 88 TFLOPs FP16），画质近乎无损</div>
      <div class="card">
        <table>
          <thead><tr><th>量化引擎与实测任务</th><th>FP16 CoopMat 基线</th><th>INT8 16×16×32 新引擎</th><th>实测加速</th><th>显存 / 画质验证</th></tr></thead>
          <tbody>
            <tr><td><b>Qwen-Image 8-Step</b><br><span class="dim">1024×1024 · q8-sq</span></td><td>20.13 s</td><td class="hi">9.88 s</td><td class="hi">2.04×</td><td>SSIM <b>0.9834</b> · PSNR 34.54 dB</td></tr>
            <tr><td><b>Qwen-Image 4-Step Base</b><br><span class="dim">1024×1024 · q8-sq（默认）</span></td><td>~7.20 s</td><td class="hi">~4.30 s</td><td class="hi">1.68×</td><td>8.8 GB 100% 显存常驻</td></tr>
            <tr><td><b>MiniMax H3-Image 2K</b><br><span class="dim">1920×1088 · 6-Step · Q4_SQ</span></td><td>17.54 s</td><td class="hi">10.54 s</td><td class="hi">1.66×</td><td>DiT 11.72 → <b>9.99 GB</b></td></tr>
            <tr><td><b>MiniMax H3-Video 8-Step</b><br><span class="dim">960×544 · 56f · Q4_SQ</span></td><td>85.78 s</td><td class="hi">59.93 s</td><td class="hi">1.48×</td><td>DiT VRAM 14.4 → <b>12.0 GB</b>（省 2.34 GB）</td></tr>
            <tr><td><b>MiniMax H3-Video 4-Step</b><br><span class="dim">832×480→1248×736 · 158f · Q4_SQ</span></td><td>142.2 s</td><td class="hi">101.3 s</td><td class="hi">1.40×</td><td><b>100% 显存常驻</b> + 1.5× 3D 超分</td></tr>
          </tbody>
        </table>
      </div>
    </div>
  </body></html>`;
  writeFileSync(join(HTML_DIR, "card_quant_speed.html"), speedHtml, "utf8");
  captureUrl("file:///" + join(HTML_DIR, "card_quant_speed.html").replace(/\\/g, "/"), join(SCREEN_DIR, "card_quant_speed.png"), 1200);

  // Card 3: Behind-the-Scenes Zero-Python Pipeline Architecture
  const archHtml = `<!doctype html><html><head><meta charset="utf-8"><style>${cardCss}
    .steps { display: grid; grid-template-columns: repeat(2, 1fr); gap: 22px; }
    .step-num { font-size: 20px; color: #0284c7; font-weight: 800; margin-bottom: 8px; }
    .step-title { font-size: 28px; font-weight: 800; margin-bottom: 10px; color: #0f172a; }
    .step-desc { font-size: 21px; color: #475569; line-height: 1.5; }
  </style></head><body>
    <div class="grid-bg"></div>
    <div class="wrap">
      <div class="tag">OPEN-SOURCE WORKFLOW · docs/showcase/vlog_3min/</div>
      <h1>本条 3 分钟口播片：<span>全链路本地零 Python 自动生成</span></h1>
      <div class="sub">脚本、分镜 JSON、量化参数与 Code-Video 剪辑代码 100% 归档开源</div>
      <div class="steps">
        <div class="card"><div class="step-num">STAGE 01 · 双音色母带 + 1.7B 克隆</div><div class="step-title">Qwen3-TTS-Candle 声纹克隆</div><div class="step-desc">人声 / 猫声双母带定妆，1.7B-Base 克隆 9 段旁白，7 段全屏口播走 H3 原生音画口型同步。</div></div>
        <div class="card"><div class="step-num">STAGE 02 · 锁背景一镜变装</div><div class="step-title">Qwen-Image-2.1 Q8_SQ 编辑</div><div class="step-desc">双锚点锁定科幻实验室画布与人物坐标，实现正装 / 洛丽塔 / 汉服 / 赛博机能 / 西装猫零穿帮切换。</div></div>
        <div class="card"><div class="step-num">STAGE 03 · Q4_SQ 100% 显存常驻</div><div class="step-title">H3-Video 常驻批处理 + 1.5× 3D 超分</div><div class="step-desc">h3-turbo4-q4sq（INT8 16×16×32 CoopMat，0 PCIe 换页）+ 1.5× 3D Latent Upscaler 直出 1248×736。</div></div>
        <div class="card"><div class="step-num">STAGE 04 · 透明抠图 + Code-Video</div><div class="step-title">BiRefNet Alpha PiP + FFmpeg</div><div class="step-desc">本仓库 BiRefNet Vulkan 算子抠出右下角透明主播，代码驱动 1080P 调色压制、ASS 字幕与 3-Bus 混音。</div></div>
      </div>
    </div>
  </body></html>`;
  writeFileSync(join(HTML_DIR, "card_pipeline_arch.html"), archHtml, "utf8");
  captureUrl("file:///" + join(HTML_DIR, "card_pipeline_arch.html").replace(/\\/g, "/"), join(SCREEN_DIR, "card_pipeline_arch.png"), 1200);

  // Real GitHub Repo Screenshots (with clean fallback if GitHub is slow/blocked)
  const tryCaptureWeb = (url: string, outPng: string, fallbackHtml?: string) => {
    try {
      captureUrl(url, outPng, 6000);
      if (existsSync(outPng) && statSync(outPng).size > 25_000) return;
    } catch (e) {
      console.warn(`[Warn] Web capture failed for ${url}: ${e}`);
    }
    if (fallbackHtml) {
      const p = outPng.replace(/\.png$/, ".html");
      writeFileSync(p, fallbackHtml, "utf8");
      captureUrl("file:///" + p.replace(/\\/g, "/"), outPng, 1200);
    }
  };

  // Capture Tencent/ncnn + nihui repos & compose tribute screenshot
  const ncnnRaw = join(SCREEN_DIR, "_raw_ncnn.png");
  const nihuiRaw = join(SCREEN_DIR, "_raw_nihui_h3.png");
  tryCaptureWeb("https://github.com/Tencent/ncnn", ncnnRaw);
  tryCaptureWeb("https://github.com/nihui/h3-ncnn-vulkan", nihuiRaw);

  const tributeHtml = `<!doctype html><html><head><meta charset="utf-8"><style>${cardCss}
    .split { display: grid; grid-template-columns: 1fr 1fr; gap: 28px; margin-top: 12px; }
    .shot-box { background: #ffffff; border: 1px solid rgba(148,163,184,0.38); border-radius: 18px; overflow: hidden; box-shadow: 0 12px 34px rgba(15,23,42,0.08); }
    .shot-head { padding: 14px 20px; background: #f8fafc; font-size: 22px; font-weight: 700; color: #0284c7; border-bottom: 1px solid #e2e8f0; }
    .shot-img { width: 100%; height: 560px; object-fit: cover; object-position: top; display: block; }
  </style></head><body>
    <div class="grid-bg"></div>
    <div class="wrap" style="max-width:1460px;">
      <div class="tag">TRIBUTE TO UPSTREAM · 站在开源巨人的肩膀上</div>
      <h1>致敬 <span>Tencent/ncnn</span> 与 <span>nihui</span>（倪辉）大佬</h1>
      <div class="sub">本项目所有量化算子与推理加速，均构建于纯 C++ Vulkan ncnn 与 h3-ncnn-vulkan 开源基石之上</div>
      <div class="split">
        <div class="shot-box"><div class="shot-head">github.com/Tencent/ncnn</div><img class="shot-img" src="file:///${ncnnRaw.replace(/\\/g, "/")}"/></div>
        <div class="shot-box"><div class="shot-head">github.com/nihui/h3-ncnn-vulkan</div><img class="shot-img" src="file:///${nihuiRaw.replace(/\\/g, "/")}"/></div>
      </div>
    </div>
  </body></html>`;
  writeFileSync(join(HTML_DIR, "ui_repo_ncnn_nihui.html"), tributeHtml, "utf8");
  captureUrl("file:///" + join(HTML_DIR, "ui_repo_ncnn_nihui.html").replace(/\\/g, "/"), join(SCREEN_DIR, "ui_repo_ncnn_nihui.png"), 1500);

  // Card 4: Open-Source Reproduction Tree (docs/showcase/vlog_3min/)
  const treeHtml = `<!doctype html><html><head><meta charset="utf-8"><style>${cardCss}
    .tree { font-family: "Cascadia Code", "Consolas", monospace; font-size: 23px; line-height: 1.75; color: #0f172a; }
    .tree .dir { color: #0284c7; font-weight: 800; }
    .tree .file { color: #0f172a; font-weight: 700; }
    .tree .cmt { color: #64748b; font-family: "Microsoft YaHei", sans-serif; font-size: 21px; }
    .cmd { margin-top: 22px; background: #0f172a; color: #e2e8f0; border-radius: 14px; padding: 20px 26px; font-family: "Cascadia Code", "Consolas", monospace; font-size: 21px; line-height: 1.6; }
    .cmd span { color: #38bdf8; }
  </style></head><body>
    <div class="grid-bg"></div>
    <div class="wrap">
      <div class="tag">100% OPEN SOURCE · 零 PYTHON 完整复现包</div>
      <h1>全部脚本与分镜已归档：<span>docs/showcase/vlog_3min/</span></h1>
      <div class="sub">从配音克隆、双锚点锁脸、Q4_SQ 批量出片到 BiRefNet 抠图与 FFmpeg 混音，一键复现</div>
      <div class="card">
        <div class="tree">
          <div><span class="dir">docs/showcase/vlog_3min/</span></div>
          <div>├── <span class="file">storyboard.json</span>         <span class="cmt"># 16 镜总控脚本、双音色与 5 套变装 Prompt</span></div>
          <div>├── <span class="file">01_tts_dubbing.ts</span>       <span class="cmt"># 纯 Rust Qwen3-TTS 1.7B-Base 声纹克隆</span></div>
          <div>├── <span class="file">02_keyframes_and_ui.ts</span>  <span class="cmt"># 双锚点锁脸出图 + 1080P 亮色数据卡</span></div>
          <div>├── <span class="file">03_h3_batch_video.ts</span>    <span class="cmt"># h3-turbo4-q4sq 常驻批跑 + 1.5× 3D 超分</span></div>
          <div>├── <span class="file">04_birefnet_pip_alpha.ts</span><span class="cmt"># BiRefNet Vulkan 无绿幕透明画中画抠图</span></div>
          <div>├── <span class="file">05_compose_vlog.ts</span>      <span class="cmt"># 1080P 调色压制 + ASS 字幕 + 3-Bus 混音</span></div>
          <div>└── <span class="file">README.md</span>               <span class="cmt"># 完整实测数据与复现指南</span></div>
        </div>
        <div class="cmd"><span>git clone</span> https://github.com/HeiSir2014/ncnn-image-studio.git<br><span>bun run</span> docs/showcase/vlog_3min/03_h3_batch_video.ts</div>
      </div>
    </div>
  </body></html>`;
  writeFileSync(join(HTML_DIR, "card_open_source_tree.html"), treeHtml, "utf8");
  captureUrl("file:///" + join(HTML_DIR, "card_open_source_tree.html").replace(/\\/g, "/"), join(SCREEN_DIR, "card_open_source_tree.png"), 1200);

  // Capture HeiSir2014/ncnn-image-studio GitHub repo
  tryCaptureWeb("https://github.com/HeiSir2014/ncnn-image-studio", join(SCREEN_DIR, "ui_repo_studio.png"));

  // Capture live local Studio UI if server is listening on 8787
  try {
    const health = await fetch("http://127.0.0.1:8787/health");
    if (health.ok) {
      captureUrl("http://127.0.0.1:8787/create", join(SCREEN_DIR, "ui_studio_create.png"), 4500);
      captureUrl("http://127.0.0.1:8787/3dbox", join(SCREEN_DIR, "ui_studio_3dbox.png"), 5000);
    } else {
      console.warn("[Warn] Local server on 8787 not ready; run with server active to capture Studio UI");
    }
  } catch {
    console.warn("[Warn] Local server on 8787 not running; skipping live Studio UI screenshots for now");
  }
}

console.log("\n[Stage 2] Complete!");
