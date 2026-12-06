import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import type { ServerConfig } from "../config";
import type {
  H3VideoMode,
  VideoGenerateOptions,
  VideoProgressEvent,
  VideoRunner,
} from "../engines/h3video_driver";
import { errorResponse, jsonResponse } from "../utils";

const SAFE_STATIC_MEDIA_RE = /^[a-zA-Z0-9._-]+\.(png|jpg|jpeg|webp|mp4|webm)$/i;
const SAFE_STATIC_VIDEO_RE = /^[a-zA-Z0-9._-]+\.(mp4|webm)$/i;

function resolveStaticImageBuffer(staticDir: string, urlOrFile?: string | null): Buffer | undefined {
  if (!urlOrFile || typeof urlOrFile !== "string") return undefined;
  const trimmed = urlOrFile.trim();
  if (!trimmed) return undefined;
  let fname = trimmed;
  if (trimmed.includes("/files/")) {
    fname = trimmed.split("/files/").pop() ?? "";
  } else if (trimmed.includes("/static/")) {
    fname = trimmed.split("/static/").pop() ?? "";
  }
  fname = path.basename(fname.split("?")[0]);
  if (!SAFE_STATIC_MEDIA_RE.test(fname) || fname.includes("..")) {
    throw new Error(`Invalid static media reference: ${fname}`);
  }
  const full = path.join(staticDir, fname);
  if (!fs.existsSync(full)) {
    throw new Error(`Static media file not found: ${fname}`);
  }
  return fs.readFileSync(full);
}

async function parseVideoRequest(
  req: Request,
  cfg: ServerConfig
): Promise<{
  options: Omit<VideoGenerateOptions, "onProgress" | "signal">;
  stream: boolean;
}> {
  const ct = (req.headers.get("content-type") || "").toLowerCase();
  const acceptSse = (req.headers.get("accept") || "").toLowerCase().includes("text/event-stream");

  let mode: H3VideoMode = "t2va";
  let prompt = "";
  let width = 832;
  let height = 480;
  let frames = 56;
  let steps = 8;
  let seed: number | undefined;
  let roughMode = 0;
  let firstFrameBuffer: Buffer | undefined;
  let lastFrameBuffer: Buffer | undefined;
  const refImageBuffers: Buffer[] = [];
  let stream = acceptSse;

  if (ct.includes("multipart/form-data")) {
    const form = await req.formData();
    prompt = String(form.get("prompt") ?? "").trim();
    const rawMode = String(form.get("mode") ?? "t2va").toLowerCase();
    if (rawMode === "fl2va" || rawMode === "ref2va" || rawMode === "t2va") mode = rawMode;
    const size = String(form.get("size") ?? "").trim();
    if (size.includes("x")) {
      const [w, h] = size.split("x").map(Number);
      if (Number.isFinite(w) && Number.isFinite(h)) {
        width = w;
        height = h;
      }
    }
    if (form.get("width")) width = Number(form.get("width"));
    if (form.get("height")) height = Number(form.get("height"));
    if (form.get("frames")) frames = Number(form.get("frames"));
    if (form.get("steps")) steps = Number(form.get("steps"));
    if (form.get("seed") !== null && String(form.get("seed")).trim() !== "") {
      seed = Number(form.get("seed"));
    }
    if (form.get("rough_mode")) roughMode = Number(form.get("rough_mode"));
    if (form.get("stream") === "true" || form.get("stream") === "1") stream = true;

    const fFirst = form.get("first_frame");
    if (fFirst instanceof File && fFirst.size > 0) {
      firstFrameBuffer = Buffer.from(await fFirst.arrayBuffer());
    } else if (form.get("first_frame_url")) {
      firstFrameBuffer = resolveStaticImageBuffer(cfg.staticDir, String(form.get("first_frame_url")));
    }

    const fLast = form.get("last_frame");
    if (fLast instanceof File && fLast.size > 0) {
      lastFrameBuffer = Buffer.from(await fLast.arrayBuffer());
    } else if (form.get("last_frame_url")) {
      lastFrameBuffer = resolveStaticImageBuffer(cfg.staticDir, String(form.get("last_frame_url")));
    }

    for (const entry of form.getAll("ref_images")) {
      if (entry instanceof File && entry.size > 0) {
        refImageBuffers.push(Buffer.from(await entry.arrayBuffer()));
      }
    }
    for (const entry of form.getAll("ref_image_urls")) {
      const buf = resolveStaticImageBuffer(cfg.staticDir, String(entry));
      if (buf) refImageBuffers.push(buf);
    }
  } else {
    const body = (await req.json()) as Record<string, unknown>;
    prompt = String(body.prompt ?? "").trim();
    const rawMode = String(body.mode ?? "t2va").toLowerCase();
    if (rawMode === "fl2va" || rawMode === "ref2va" || rawMode === "t2va") mode = rawMode;
    if (typeof body.size === "string" && body.size.includes("x")) {
      const [w, h] = body.size.split("x").map(Number);
      if (Number.isFinite(w) && Number.isFinite(h)) {
        width = w;
        height = h;
      }
    }
    if (typeof body.width === "number") width = body.width;
    if (typeof body.height === "number") height = body.height;
    if (typeof body.frames === "number") frames = body.frames;
    if (typeof body.steps === "number") steps = body.steps;
    if (typeof body.seed === "number") seed = body.seed;
    if (typeof body.rough_mode === "number") roughMode = body.rough_mode;
    if (body.stream === true) stream = true;

    const firstUrl = typeof body.first_frame_url === "string"
      ? body.first_frame_url
      : typeof body.first_frame === "string"
        ? body.first_frame
        : undefined;
    if (firstUrl) {
      firstFrameBuffer = resolveStaticImageBuffer(cfg.staticDir, firstUrl);
    }
    const lastUrl = typeof body.last_frame_url === "string"
      ? body.last_frame_url
      : typeof body.last_frame === "string"
        ? body.last_frame
        : undefined;
    if (lastUrl) {
      lastFrameBuffer = resolveStaticImageBuffer(cfg.staticDir, lastUrl);
    }
    const rawRefs = Array.isArray(body.ref_image_urls)
      ? body.ref_image_urls
      : Array.isArray(body.ref_images)
        ? body.ref_images
        : [];
    for (const u of rawRefs) {
      if (typeof u === "string") {
        const buf = resolveStaticImageBuffer(cfg.staticDir, u);
        if (buf) refImageBuffers.push(buf);
      }
    }
  }

  if (!prompt) {
    throw new Error("prompt is required");
  }
  if (mode === "fl2va" && !firstFrameBuffer && !lastFrameBuffer) {
    mode = "t2va";
  }
  if (mode === "ref2va" && refImageBuffers.length === 0) {
    mode = "t2va";
  }

  return {
    stream,
    options: {
      mode,
      prompt,
      width,
      height,
      frames,
      steps,
      seed,
      roughMode,
      firstFrameBuffer,
      lastFrameBuffer,
      refImageBuffers: refImageBuffers.length > 0 ? refImageBuffers : undefined,
    },
  };
}

export async function handleVideoGeneration(
  req: Request,
  cfg: ServerConfig,
  runner: VideoRunner | null
): Promise<Response> {
  if (!runner || !runner.available) {
    return errorResponse(
      "MiniMax H3-Video engine is not available on any online worker",
      503,
      "service_unavailable"
    );
  }

  let parsed;
  try {
    parsed = await parseVideoRequest(req, cfg);
  } catch (err) {
    return errorResponse(err instanceof Error ? err.message : String(err), 400, "invalid_request_error");
  }

  fs.mkdirSync(cfg.staticDir, { recursive: true });
  const saveVideo = (videoData: Buffer): { filename: string; url: string } => {
    const isWebm = videoData.length >= 4 && videoData[0] === 0x1a && videoData[1] === 0x45 && videoData[2] === 0xdf && videoData[3] === 0xa3;
    const ext = isWebm ? "webm" : "mp4";
    const filename = `vid_${Date.now()}_${crypto.randomBytes(4).toString("hex")}.${ext}`;
    fs.writeFileSync(path.join(cfg.staticDir, filename), videoData);
    return { filename, url: `/files/${filename}` };
  };

  if (!parsed.stream) {
    try {
      const res = await runner.generate({
        ...parsed.options,
        signal: req.signal,
      });
      const saved = saveVideo(res.mp4Data);
      return jsonResponse({
        created: Math.floor(Date.now() / 1000),
        model: "minimax-h3-video",
        mode: parsed.options.mode,
        url: saved.url,
        filename: saved.filename,
        width: res.width,
        height: res.height,
        frames: res.frames,
        seed: res.seed,
        duration_ms: res.durationMs,
        backend: res.backend,
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      return errorResponse(msg, msg === "cancelled" ? 499 : 500);
    }
  }

  // SSE streaming mode for real-time step/VAE progress in Video Studio
  const encoder = new TextEncoder();
  const stream = new ReadableStream<Uint8Array>({
    async start(controller) {
      const send = (event: string, data: unknown) => {
        try {
          controller.enqueue(encoder.encode(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`));
        } catch {
          // stream closed
        }
      };
      send("progress", {
        stage: "prepare",
        pct: 1,
        message: "已提交至 H3-Video GPU 节点...",
      } as VideoProgressEvent);
      try {
        const res = await runner.generate({
          ...parsed.options,
          signal: req.signal,
          onProgress: (ev) => send("progress", ev),
        });
        const saved = saveVideo(res.mp4Data);
        send("done", {
          url: saved.url,
          filename: saved.filename,
          width: res.width,
          height: res.height,
          frames: res.frames,
          seed: res.seed,
          duration_ms: res.durationMs,
          backend: res.backend,
        });
      } catch (err) {
        send("error", { message: err instanceof Error ? err.message : String(err) });
      } finally {
        try {
          controller.close();
        } catch {
          // ignore
        }
      }
    },
  });

  return new Response(stream, {
    headers: {
      "Content-Type": "text/event-stream; charset=utf-8",
      "Cache-Control": "no-cache",
      Connection: "keep-alive",
      "Access-Control-Allow-Origin": cfg.corsOrigin,
    },
  });
}

export async function handleVideoConcat(req: Request, cfg: ServerConfig): Promise<Response> {
  let body: { clips?: unknown };
  try {
    body = (await req.json()) as { clips?: unknown };
  } catch {
    return errorResponse("Invalid JSON body", 400);
  }
  if (!Array.isArray(body.clips) || body.clips.length < 1) {
    return errorResponse("clips must be a non-empty array of /static/*.mp4 URLs", 400);
  }

  const clipPaths: string[] = [];
  for (const raw of body.clips) {
    if (typeof raw !== "string") return errorResponse("Invalid clip entry", 400);
    const tail = raw.includes("/files/")
      ? (raw.split("/files/").pop() ?? "")
      : raw.includes("/static/")
        ? (raw.split("/static/").pop() ?? "")
        : raw;
    const fname = path.basename(tail.split("?")[0]);
    if (!SAFE_STATIC_VIDEO_RE.test(fname) || fname.includes("..")) {
      return errorResponse(`Invalid video filename: ${fname}`, 400);
    }
    const full = path.join(cfg.staticDir, fname);
    if (!fs.existsSync(full)) {
      return errorResponse(`Clip not found: ${fname}`, 404, "not_found_error");
    }
    clipPaths.push(full);
  }

  const tmpDir = path.join(os.tmpdir(), `h3concat-${crypto.randomUUID().slice(0, 8)}`);
  fs.mkdirSync(tmpDir, { recursive: true });
  const listPath = path.join(tmpDir, "list.txt");
  const outName = `movie_${Date.now()}_${crypto.randomBytes(4).toString("hex")}.mp4`;
  const outPath = path.join(cfg.staticDir, outName);

  try {
    const lines = clipPaths.map((p) => `file '${p.replace(/\\/g, "/").replace(/'/g, "'\\''")}'`);
    fs.writeFileSync(listPath, lines.join("\n"), "utf8");

    const hasWebm = clipPaths.some((p) => p.toLowerCase().endsWith(".webm"));
    let code = 1;
    let proc: ReturnType<typeof Bun.spawn> | null = null;
    if (!hasWebm) {
      // Fast lossless stream-copy concat when all clips are MP4
      proc = Bun.spawn(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", listPath, "-c", "copy", outPath], {
        stdout: "ignore",
        stderr: "pipe",
      });
      code = await proc.exited;
    }
    if (code !== 0) {
      proc = Bun.spawn(
        [
          "ffmpeg",
          "-y",
          "-f",
          "concat",
          "-safe",
          "0",
          "-i",
          listPath,
          "-c:v",
          "libx264",
          "-crf",
          "18",
          "-pix_fmt",
          "yuv420p",
          "-c:a",
          "aac",
          "-b:a",
          "192k",
          "-movflags",
          "+faststart",
          outPath,
        ],
        { stdout: "ignore", stderr: "pipe" }
      );
      code = await proc.exited;
    }
    if (code !== 0 || !fs.existsSync(outPath)) {
      const errTxt = proc?.stderr ? await new Response(proc.stderr as ReadableStream).text() : "";
      return errorResponse(`FFmpeg concat failed (exit=${code}): ${errTxt.slice(-300)}`, 500);
    }
    return jsonResponse({
      url: `/files/${outName}`,
      filename: outName,
      clip_count: clipPaths.length,
    });
  } finally {
    try {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    } catch {
      // ignore
    }
  }
}
