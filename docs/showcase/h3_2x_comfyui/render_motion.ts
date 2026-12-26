#!/usr/bin/env bun
/**
 * Pure-Bun + Headless Edge CDP Coding-Motion Renderer for H3 2x ComfyUI Engineering Notes.
 * Renders 1920x1080 @ 30fps RGBA PNG sequences from `motion.html` and encodes standalone or overlaid MP4s.
 */
import * as fs from "node:fs";
import * as path from "node:path";

const EDGE = process.env.EDGE_BIN || "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe";
const HTML_URL = `file:///${path.join(import.meta.dir, "motion.html").replace(/\\/g, "/")}`;

export class MotionRenderer {
  private proc: ReturnType<typeof Bun.spawn> | null = null;
  private ws: WebSocket | null = null;
  private nextId = 1;
  private pending = new Map<number, { resolve: (v: any) => void; reject: (e: any) => void }>();

  async start(port = 9235): Promise<void> {
    this.proc = Bun.spawn(
      [
        EDGE,
        "--headless=new",
        "--disable-gpu-sandbox",
        "--no-sandbox",
        `--remote-debugging-port=${port}`,
        "--window-size=1920,1080",
        "--force-device-scale-factor=1",
        HTML_URL,
      ],
      { stdout: "ignore", stderr: "ignore" }
    );
    let wsUrl = "";
    for (let i = 0; i < 30; i++) {
      await new Promise((r) => setTimeout(r, 250));
      try {
        const list = (await (await fetch(`http://127.0.0.1:${port}/json/list`)).json()) as any[];
        const page = list.find((t) => t.type === "page");
        if (page?.webSocketDebuggerUrl) {
          wsUrl = page.webSocketDebuggerUrl;
          break;
        }
      } catch {}
    }
    if (!wsUrl) throw new Error("Failed to connect to Headless Edge CDP");

    this.ws = new WebSocket(wsUrl);
    await new Promise<void>((resolve, reject) => {
      this.ws!.onopen = () => resolve();
      this.ws!.onerror = (e) => reject(e);
    });
    this.ws.onmessage = (ev) => {
      const msg = JSON.parse(String(ev.data));
      if (msg.id && this.pending.has(msg.id)) {
        const p = this.pending.get(msg.id)!;
        this.pending.delete(msg.id);
        if (msg.error) p.reject(new Error(msg.error.message));
        else p.resolve(msg.result);
      }
    };

    await this.send("Emulation.setDeviceMetricsOverride", {
      width: 1920,
      height: 1080,
      deviceScaleFactor: 1,
      mobile: false,
    });
    await this.send("Emulation.setDefaultBackgroundColorOverride", {
      color: { r: 0, g: 0, b: 0, a: 0 },
    });
    await new Promise((r) => setTimeout(r, 350));
  }

  private send(method: string, params: Record<string, any> = {}): Promise<any> {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.ws!.send(JSON.stringify({ id, method, params }));
    });
  }

  async renderSequenceToDir(sceneId: string, outDir: string, durationSec: number, fps = 30): Promise<number> {
    fs.mkdirSync(outDir, { recursive: true });
    const totalFrames = Math.max(1, Math.round(durationSec * fps));
    for (let f = 0; f < totalFrames; f++) {
      const t = f / fps;
      await this.send("Runtime.evaluate", {
        expression: `window.renderFrame(${JSON.stringify(sceneId)}, ${t.toFixed(4)}, ${durationSec.toFixed(4)})`,
      });
      const res = await this.send("Page.captureScreenshot", {
        format: "png",
        fromSurface: true,
        omitBackground: true,
      });
      fs.writeFileSync(path.join(outDir, `f_${String(f + 1).padStart(4, "0")}.png`), Buffer.from(res.data, "base64"));
    }
    return totalFrames;
  }

  async renderStandalone(
    sceneId: string,
    outMp4: string,
    durationSec: number,
    fps = 30,
    fadeInSec = 0,
    fadeOutSec = 0
  ): Promise<void> {
    const tmpDir = path.join(path.dirname(outMp4), `cm_${sceneId}`);
    await this.renderSequenceToDir(sceneId, tmpDir, durationSec, fps);
    const vfParts: string[] = [];
    if (fadeInSec > 0) vfParts.push(`fade=t=in:st=0:d=${fadeInSec.toFixed(3)}`);
    if (fadeOutSec > 0) vfParts.push(`fade=t=out:st=${Math.max(0, durationSec - fadeOutSec).toFixed(3)}:d=${fadeOutSec.toFixed(3)}`);
    const args = [
      "ffmpeg",
      "-y",
      "-framerate",
      String(fps),
      "-i",
      path.join(tmpDir, "f_%04d.png"),
    ];
    if (vfParts.length > 0) args.push("-vf", vfParts.join(","));
    args.push("-an", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", outMp4);
    const proc = Bun.spawnSync(args, { stdout: "pipe", stderr: "pipe" });
    fs.rmSync(tmpDir, { recursive: true, force: true });
    if (proc.exitCode !== 0) {
      throw new Error(`Standalone encode failed for ${sceneId}:\n${new TextDecoder().decode(proc.stderr).slice(-1200)}`);
    }
  }

  async renderOverlay(
    sceneId: string,
    bgMp4: string,
    outMp4: string,
    durationSec: number,
    fps = 30,
    bgPostFilter = "",
    bgPreFilter = "",
    fadeInSec = 0,
    fadeOutSec = 0
  ): Promise<void> {
    const tmpDir = path.join(path.dirname(outMp4), `cm_${sceneId}`);
    await this.renderSequenceToDir(sceneId, tmpDir, durationSec, fps);
    const pre = bgPreFilter ? `${bgPreFilter},` : "";
    const post = bgPostFilter ? `,${bgPostFilter}` : "";
    const fades: string[] = [];
    if (fadeInSec > 0) fades.push(`fade=t=in:st=0:d=${fadeInSec.toFixed(3)}`);
    if (fadeOutSec > 0) fades.push(`fade=t=out:st=${Math.max(0, durationSec - fadeOutSec).toFixed(3)}:d=${fadeOutSec.toFixed(3)}`);
    const fadeStr = fades.length > 0 ? `,${fades.join(",")}` : "";
    const proc = Bun.spawnSync(
      [
        "ffmpeg",
        "-y",
        "-i",
        bgMp4,
        "-framerate",
        String(fps),
        "-i",
        path.join(tmpDir, "f_%04d.png"),
        "-filter_complex",
        `[0:v]fps=${fps},${pre}scale=1920:1080:force_original_aspect_ratio=increase:flags=lanczos,crop=1920:1080,setsar=1${post},trim=0:${durationSec.toFixed(3)},setpts=PTS-STARTPTS[bg];` +
          `[1:v]format=rgba[ov];` +
          `[bg][ov]overlay=0:0:shortest=1${fadeStr}[vout]`,
        "-map",
        "[vout]",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        outMp4,
      ],
      { stdout: "pipe", stderr: "pipe" }
    );
    fs.rmSync(tmpDir, { recursive: true, force: true });
    if (proc.exitCode !== 0) {
      throw new Error(`Overlay encode failed for ${sceneId}:\n${new TextDecoder().decode(proc.stderr).slice(-1200)}`);
    }
  }

  close(): void {
    try {
      this.ws?.close();
    } catch {}
    try {
      this.proc?.kill();
    } catch {}
  }
}
