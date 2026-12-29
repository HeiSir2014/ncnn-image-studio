import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import type { Database } from "bun:sqlite";
import type { ServerConfig } from "./config";
import type { HistoryStore } from "./history";
import { buildPublicRuntimeBootstrapSnippet, escapeHtmlText } from "./telemetry";

export interface PublicShareRecord {
  token: string;
  historyId: string;
  fileIndex: number;
  ownerId: string;
  mediaFile: string;
  mediaType: "image" | "video" | "audio";
  model: string;
  prompt: string;
  width: number;
  height: number;
  createdAt: number;
  expiresAt: number;
  views: number;
  revoked: boolean;
}

const SHARE_TOKEN_RE = /^[a-zA-Z0-9_-]{8,32}$/;
const PNG_SIG = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);

/**
 * Strips PNG tEXt / iTXt / zTXt metadata chunks before publishing an opt-in share snapshot,
 * ensuring internal worker IDs or generation notes never leak even when an Admin shares a PNG.
 */
function stripPngTextChunks(buf: Buffer): Buffer {
  if (buf.length < 16 || !buf.subarray(0, 8).equals(PNG_SIG)) return buf;
  const parts: Buffer[] = [buf.subarray(0, 8)];
  let offset = 8;
  while (offset + 12 <= buf.length) {
    const len = buf.readUInt32BE(offset);
    const chunkEnd = offset + 12 + len;
    if (chunkEnd > buf.length) return buf;
    const type = buf.subarray(offset + 4, offset + 8).toString("ascii");
    if (type !== "tEXt" && type !== "iTXt" && type !== "zTXt") {
      parts.push(buf.subarray(offset, chunkEnd));
    }
    offset = chunkEnd;
    if (type === "IEND") break;
  }
  return Buffer.concat(parts);
}

function inferMediaType(filename: string): "image" | "video" | "audio" {
  const ext = path.extname(filename).toLowerCase();
  if (ext === ".mp4" || ext === ".webm" || ext === ".mkv") return "video";
  if (ext === ".wav" || ext === ".mp3" || ext === ".ogg" || ext === ".m4a") return "audio";
  return "image";
}

export function shareMediaContentType(filename: string): string {
  const ext = path.extname(filename).toLowerCase();
  switch (ext) {
    case ".webp":
      return "image/webp";
    case ".png":
      return "image/png";
    case ".jpg":
    case ".jpeg":
      return "image/jpeg";
    case ".mp4":
      return "video/mp4";
    case ".webm":
      return "video/webm";
    case ".wav":
      return "audio/wav";
    case ".mp3":
      return "audio/mpeg";
    default:
      return "application/octet-stream";
  }
}

export class ShareStore {
  private readonly db: Database;
  private readonly sharedDir: string;
  private readonly ttlDays: number;

  constructor(db: Database, dataDir: string, ttlDays = 7) {
    this.db = db;
    this.sharedDir = path.join(dataDir, "shared");
    this.ttlDays = Math.max(1, Math.min(90, Math.round(ttlDays)));
    fs.mkdirSync(this.sharedDir, { recursive: true });
    this.initSchema();
  }

  private initSchema(): void {
    this.db.exec(`
      CREATE TABLE IF NOT EXISTS public_shares (
        token TEXT PRIMARY KEY,
        history_id TEXT NOT NULL,
        file_index INTEGER NOT NULL DEFAULT 0,
        owner_id TEXT NOT NULL,
        media_file TEXT NOT NULL,
        media_type TEXT NOT NULL DEFAULT 'image',
        model TEXT NOT NULL DEFAULT '',
        prompt TEXT NOT NULL DEFAULT '',
        width INTEGER NOT NULL DEFAULT 0,
        height INTEGER NOT NULL DEFAULT 0,
        created_at INTEGER NOT NULL,
        expires_at INTEGER NOT NULL,
        views INTEGER NOT NULL DEFAULT 0,
        revoked INTEGER NOT NULL DEFAULT 0
      );
      CREATE INDEX IF NOT EXISTS idx_shares_owner_hist ON public_shares(owner_id, history_id, file_index);
      CREATE INDEX IF NOT EXISTS idx_shares_expires ON public_shares(expires_at);
    `);
  }

  private rowToRecord(row: Record<string, unknown>): PublicShareRecord {
    return {
      token: String(row.token),
      historyId: String(row.history_id),
      fileIndex: Number(row.file_index ?? 0),
      ownerId: String(row.owner_id),
      mediaFile: String(row.media_file),
      mediaType:
        row.media_type === "video" || row.media_type === "audio" ? row.media_type : "image",
      model: String(row.model ?? ""),
      prompt: String(row.prompt ?? ""),
      width: Number(row.width ?? 0),
      height: Number(row.height ?? 0),
      createdAt: Number(row.created_at),
      expiresAt: Number(row.expires_at),
      views: Number(row.views ?? 0),
      revoked: Number(row.revoked ?? 0) === 1,
    };
  }

  /**
   * Creates (or reuses) a public share snapshot for a generation output owned by `ownerId`.
   * Copies ONLY the final output media into isolated `dataDir/shared/` so it persists for 7 days
   * independently of 24h trial cleanup and never leaks private reference images or worker metadata.
   */
  createOrGetShare(opts: {
    history: HistoryStore;
    staticDir: string;
    historyId: string;
    fileIndex?: number;
    ownerId: string;
    isAdmin: boolean;
  }): PublicShareRecord | null {
    const rec = opts.history.getById(opts.historyId, opts.isAdmin ? undefined : opts.ownerId);
    if (!rec || rec.status !== "done" || rec.files.length === 0) return null;

    const idx = Math.max(0, Math.min(rec.files.length - 1, Math.trunc(opts.fileIndex ?? 0)));
    const sourceFileName = path.basename(rec.files[idx]);
    const now = Date.now();

    const existing = this.db
      .query(
        `SELECT * FROM public_shares
         WHERE owner_id = ? AND history_id = ? AND file_index = ? AND revoked = 0 AND expires_at > ?
         LIMIT 1`
      )
      .get(rec.ownerId, rec.id, idx, now) as Record<string, unknown> | null;
    if (existing) {
      const parsed = this.rowToRecord(existing);
      if (fs.existsSync(path.join(this.sharedDir, parsed.mediaFile))) {
        return parsed;
      }
    }

    const srcFull = path.join(opts.staticDir, sourceFileName);
    if (!fs.existsSync(srcFull)) return null;

    const token = crypto.randomBytes(9).toString("base64url");
    const ext = path.extname(sourceFileName).toLowerCase() || ".png";
    const safeExt = /^\.(png|webp|jpe?g|mp4|webm|wav|mp3)$/i.test(ext) ? ext : ".png";
    const destName = `${token}${safeExt}`;
    fs.mkdirSync(this.sharedDir, { recursive: true });
    const destPath = path.join(this.sharedDir, destName);
    if (safeExt === ".png") {
      const cleaned = stripPngTextChunks(fs.readFileSync(srcFull));
      fs.writeFileSync(destPath, cleaned);
    } else {
      fs.copyFileSync(srcFull, destPath);
    }

    const expiresAt = now + this.ttlDays * 86400 * 1000;
    const mediaType = inferMediaType(destName);
    const cleanPrompt = (rec.prompt ?? "").trim().slice(0, 2000);

    this.db
      .query(
        `INSERT INTO public_shares
         (token, history_id, file_index, owner_id, media_file, media_type, model, prompt, width, height, created_at, expires_at, views, revoked)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0)`
      )
      .run(
        token,
        rec.id,
        idx,
        rec.ownerId,
        destName,
        mediaType,
        rec.model,
        cleanPrompt,
        rec.width || 0,
        rec.height || 0,
        now,
        expiresAt
      );

    return {
      token,
      historyId: rec.id,
      fileIndex: idx,
      ownerId: rec.ownerId,
      mediaFile: destName,
      mediaType,
      model: rec.model,
      prompt: cleanPrompt,
      width: rec.width || 0,
      height: rec.height || 0,
      createdAt: now,
      expiresAt,
      views: 0,
      revoked: false,
    };
  }

  getActiveShare(token: string, incrementViews = false): PublicShareRecord | null {
    if (!SHARE_TOKEN_RE.test(token)) return null;
    const now = Date.now();
    const row = this.db
      .query(`SELECT * FROM public_shares WHERE token = ? AND revoked = 0 AND expires_at > ?`)
      .get(token, now) as Record<string, unknown> | null;
    if (!row) return null;
    const rec = this.rowToRecord(row);
    if (!fs.existsSync(path.join(this.sharedDir, rec.mediaFile))) return null;
    if (incrementViews) {
      this.db.query(`UPDATE public_shares SET views = views + 1 WHERE token = ?`).run(token);
      rec.views += 1;
    }
    return rec;
  }

  getMediaFilePath(rec: PublicShareRecord): string {
    return path.join(this.sharedDir, path.basename(rec.mediaFile));
  }

  revokeShare(token: string, ownerId: string, isAdmin: boolean): boolean {
    if (!SHARE_TOKEN_RE.test(token)) return false;
    const row = this.db
      .query(`SELECT token, owner_id, media_file FROM public_shares WHERE token = ? AND revoked = 0`)
      .get(token) as { token: string; owner_id: string; media_file: string } | null;
    if (!row) return false;
    if (!isAdmin && row.owner_id !== ownerId) return false;
    this.db.query(`UPDATE public_shares SET revoked = 1 WHERE token = ?`).run(token);
    try {
      fs.unlinkSync(path.join(this.sharedDir, path.basename(row.media_file)));
    } catch {
      // already removed
    }
    return true;
  }

  purgeExpired(): number {
    const now = Date.now();
    const rows = this.db
      .query(`SELECT token, media_file FROM public_shares WHERE expires_at <= ? OR revoked = 1`)
      .all(now) as Array<{ token: string; media_file: string }>;
    for (const r of rows) {
      try {
        fs.unlinkSync(path.join(this.sharedDir, path.basename(r.media_file)));
      } catch {
        // ignore missing file
      }
    }
    if (rows.length > 0) {
      this.db.query(`DELETE FROM public_shares WHERE expires_at <= ? OR revoked = 1`).run(now);
    }
    return rows.length;
  }
}

export function renderPublicShareHtml(opts: {
  share: PublicShareRecord;
  origin: string;
  cfg: ServerConfig;
}): string {
  const { share, origin, cfg } = opts;
  const brand = escapeHtmlText(cfg.brandName);
  const tagline = escapeHtmlText(cfg.brandTagline);
  const model = escapeHtmlText(share.model || "AI Studio");
  const promptText = escapeHtmlText(share.prompt || "");
  const shortDesc = escapeHtmlText(
    (share.prompt || `${cfg.brandName} AI 创作作品`).replace(/\s+/g, " ").slice(0, 140)
  );
  const shareUrl = `${origin}/s/${encodeURIComponent(share.token)}`;
  const mediaUrl = `${origin}/s/${encodeURIComponent(share.token)}/media`;
  const remixParams = new URLSearchParams();
  if (share.prompt) remixParams.set("prompt", share.prompt);
  if (share.model) remixParams.set("model", share.model);
  if (share.width > 0 && share.height > 0) {
    const ratio = share.width / share.height;
    const aspectCandidates: Array<[string, number]> = [
      ["1:1", 1],
      ["3:4", 3 / 4],
      ["4:3", 4 / 3],
      ["2:3", 2 / 3],
      ["3:2", 3 / 2],
      ["9:16", 9 / 16],
      ["16:9", 16 / 9],
      ["21:9", 21 / 9],
    ];
    let best = aspectCandidates[0];
    let bestDiff = Math.abs(ratio - best[1]);
    for (let i = 1; i < aspectCandidates.length; i++) {
      const d = Math.abs(ratio - aspectCandidates[i][1]);
      if (d < bestDiff) {
        bestDiff = d;
        best = aspectCandidates[i];
      }
    }
    remixParams.set("aspect", best[0]);
  }
  remixParams.set("resolution", "1K");
  remixParams.set("remix", "1");
  remixParams.set("utm_source", "share");
  const remixHref = `/workbench?${remixParams.toString()}`;
  const expiresDate = new Date(share.expiresAt).toLocaleDateString("zh-CN", {
    month: "2-digit",
    day: "2-digit",
  });
  const runtimeSnippet = buildPublicRuntimeBootstrapSnippet(cfg);

  const mediaElement =
    share.mediaType === "video"
      ? `<video src="/s/${encodeURIComponent(share.token)}/media" controls playsinline webkit-playsinline="true" x5-playsinline="true" x5-video-player-type="h5-page" x5-video-orientation="portrait" loop preload="metadata"></video>`
      : share.mediaType === "audio"
        ? `<audio src="/s/${encodeURIComponent(share.token)}/media" controls preload="metadata"></audio>`
        : `<img id="share-main-img" src="/s/${encodeURIComponent(share.token)}/media" alt="${shortDesc}" ${share.width > 0 && share.height > 0 ? `width="${share.width}" height="${share.height}"` : ""} fetchpriority="high" />
        <button type="button" class="zoom-fab" id="open-lightbox-btn" aria-label="全屏放大检视">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="11" cy="11" r="8"></circle><path d="m21 21-4.3-4.3"></path><path d="M11 8v6"></path><path d="M8 11h6"></path></svg>
          <span>放大</span>
        </button>`;

  return `<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover" />
  <meta name="color-scheme" content="light dark" />
  <meta name="format-detection" content="telephone=no" />
  <script>
    (function () {
      try {
        var saved = localStorage.getItem("color-scheme");
        var val = saved === "dark" || saved === "light" ? saved : "light dark";
        var meta = document.querySelector('meta[name="color-scheme"]');
        if (meta) meta.setAttribute("content", val);
      } catch (e) {}
    })();
  </script>
  <title>${brand} · 作品分享</title>
  <meta name="description" content="${shortDesc}" />
  <meta itemprop="name" content="${brand} · ${model} 创作作品" />
  <meta itemprop="description" content="${shortDesc}" />
  ${share.mediaType === "image" ? `<meta itemprop="image" content="${escapeHtmlText(mediaUrl)}" />\n  <link rel="preload" as="image" href="/s/${encodeURIComponent(share.token)}/media" fetchpriority="high" />` : ""}
  <meta property="og:type" content="website" />
  <meta property="og:title" content="${brand} · ${model} 创作作品" />
  <meta property="og:description" content="${shortDesc}" />
  <meta property="og:url" content="${escapeHtmlText(shareUrl)}" />
  ${share.mediaType === "image" ? `<meta property="og:image" content="${escapeHtmlText(mediaUrl)}" />\n  <meta name="twitter:card" content="summary_large_image" />\n  <meta name="twitter:image" content="${escapeHtmlText(mediaUrl)}" />` : `<meta name="twitter:card" content="summary" />`}
  <link rel="icon" type="image/png" href="/assets/favicon.png" />
  ${runtimeSnippet}
  <style>
    :root {
      color-scheme: light dark;
      --bg-canvas: light-dark(#f6f6f4, #0d0e10);
      --bg-panel: light-dark(#ffffff, #141518);
      --bg-surface: light-dark(#efefec, #1b1d21);
      --bg-hover: light-dark(#e6e6e2, #2a2e36);
      --border-hairline: light-dark(rgba(17, 18, 20, 0.085), rgba(255, 255, 255, 0.085));
      --border-strong: light-dark(rgba(17, 18, 20, 0.16), rgba(255, 255, 255, 0.16));
      --specular-top: light-dark(rgba(255, 255, 255, 0.88), rgba(255, 255, 255, 0.07));
      --ink-primary: light-dark(#111214, #f4f4f5);
      --ink-secondary: light-dark(#52545c, #a1a5b0);
      --ink-muted: light-dark(#767982, #727681);
      --cta-bg: light-dark(#141518, #f4f4f5);
      --cta-bg-hover: light-dark(#27292f, #ffffff);
      --cta-ink: light-dark(#ffffff, #0d0e10);
      --accent: light-dark(#2563eb, #3b82f6);
      --accent-hover: light-dark(#1d4ed8, #60a5fa);
      --accent-soft: light-dark(rgba(37, 99, 235, 0.095), rgba(59, 130, 246, 0.16));
      --accent-border: light-dark(rgba(37, 99, 235, 0.28), rgba(59, 130, 246, 0.42));
      &:has(> head > meta[name="color-scheme"][content="dark"]) { color-scheme: dark; }
      &:has(> head > meta[name="color-scheme"][content="light"]) { color-scheme: light; }
    }
    * { box-sizing: border-box; -webkit-tap-highlight-color: transparent; }
    body {
      margin: 0;
      min-height: 100dvh;
      display: flex;
      flex-direction: column;
      background-color: var(--bg-canvas);
      color: var(--ink-primary);
      font-family: -apple-system, BlinkMacSystemFont, "Inter", "PingFang SC", "Noto Sans SC", sans-serif;
      font-size: 14px;
      line-height: 1.6;
      overflow-x: clip;
      overscroll-behavior-y: contain;
    }
    a { color: inherit; text-decoration: none; }
    button { font: inherit; color: inherit; touch-action: manipulation; }
    .topbar {
      position: sticky;
      top: 0;
      z-index: 30;
      border-bottom: 1px solid var(--border-hairline);
      background-color: var(--bg-panel);
      padding-top: env(safe-area-inset-top);
    }
    .topbar-inner {
      max-width: 1120px;
      margin: 0 auto;
      padding: 10px 18px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
    }
    .topbar-left {
      display: flex;
      align-items: center;
      gap: 10px;
      min-width: 0;
    }
    .home-back-btn {
      display: inline-flex;
      align-items: center;
      gap: 4px;
      padding: 6px 11px;
      border-radius: 999px;
      border: 1px solid var(--border-strong);
      background-color: var(--bg-surface);
      color: var(--ink-primary);
      font-size: 12px;
      font-weight: 500;
      line-height: 1.25;
      white-space: nowrap;
      flex-shrink: 0;
    }
    .home-back-btn:hover { background-color: var(--bg-hover); }
    .brand {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      font-weight: 650;
      font-size: 14px;
      white-space: nowrap;
      min-width: 0;
    }
    .brand span {
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .brand img {
      width: 26px;
      height: 26px;
      border-radius: 7px;
      object-fit: contain;
      flex-shrink: 0;
    }
    .topbar-right {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-shrink: 0;
    }
    .btn-primary, .btn-ghost {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 6px;
      padding: 8px 15px;
      border-radius: 999px;
      font-size: 13px;
      font-weight: 600;
      line-height: 1.25;
      white-space: nowrap;
      flex-shrink: 0;
      cursor: pointer;
    }
    .btn-primary {
      border: 1px solid transparent;
      background-color: var(--cta-bg);
      color: var(--cta-ink);
      box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.16), 0 3px 10px light-dark(rgba(17, 18, 20, 0.16), rgba(0, 0, 0, 0.45));
      transition: background-color 0.14s ease, transform 0.11s ease;
    }
    .btn-primary:hover { background-color: var(--cta-bg-hover); }
    .btn-primary:active, .btn-ghost:active { transform: scale(0.98); }
    .btn-ghost {
      border: 1px solid var(--border-strong);
      background-color: var(--bg-panel);
      color: var(--ink-primary);
      font-weight: 500;
      box-shadow: inset 0 1px 0 var(--specular-top), 0 1px 2px light-dark(rgba(17, 18, 20, 0.05), rgba(0, 0, 0, 0.35));
      transition: background-color 0.14s ease, transform 0.11s ease;
    }
    .btn-ghost:hover { background-color: var(--bg-surface); }
    main {
      flex: 1;
      max-width: 1120px;
      width: 100%;
      margin: 0 auto;
      padding: 24px 18px calc(36px + env(safe-area-inset-bottom));
    }
    .share-grid {
      display: grid;
      grid-template-columns: minmax(0, 1.45fr) minmax(300px, 1fr);
      gap: 22px;
      align-items: start;
    }
    .media-stage {
      position: relative;
      border-radius: 20px;
      border: 1px solid var(--border-hairline);
      background-color: var(--bg-panel);
      padding: 14px;
      display: flex;
      align-items: center;
      justify-content: center;
      min-height: 320px;
    }
    .media-stage img {
      max-width: 100%;
      max-height: 76vh;
      max-height: 76dvh;
      height: auto;
      border-radius: 12px;
      object-fit: contain;
      display: block;
      cursor: zoom-in;
      -webkit-touch-callout: default;
    }
    .media-stage video {
      max-width: 100%;
      max-height: 76vh;
      max-height: 76dvh;
      height: auto;
      border-radius: 12px;
      object-fit: contain;
      display: block;
    }
    .media-stage audio { width: 100%; }
    .zoom-fab {
      position: absolute;
      right: 24px;
      bottom: 24px;
      display: inline-flex;
      align-items: center;
      gap: 5px;
      padding: 7px 12px;
      border-radius: 999px;
      border: 1px solid rgba(255, 255, 255, 0.22);
      background-color: rgba(15, 23, 42, 0.72);
      color: #ffffff;
      font-size: 12px;
      font-weight: 500;
      line-height: 1.2;
      white-space: nowrap;
      backdrop-filter: blur(8px);
      -webkit-backdrop-filter: blur(8px);
      cursor: pointer;
    }
    .zoom-fab:hover { background-color: rgba(15, 23, 42, 0.88); }
    .meta-card {
      border-radius: 20px;
      border: 1px solid var(--border-hairline);
      background-color: var(--bg-panel);
      padding: 20px;
      display: flex;
      flex-direction: column;
      gap: 15px;
    }
    .badges {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      align-items: center;
    }
    .badge {
      padding: 4px 10px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 600;
      background-color: var(--accent-soft);
      border: 1px solid var(--accent-border);
      color: var(--accent);
      white-space: nowrap;
    }
    .badge-muted {
      padding: 4px 10px;
      border-radius: 999px;
      font-size: 12px;
      background-color: var(--bg-surface);
      border: 1px solid var(--border-hairline);
      color: var(--ink-secondary);
      white-space: nowrap;
    }
    .wx-tip {
      display: none;
      padding: 9px 12px;
      border-radius: 10px;
      background-color: var(--accent-soft);
      border: 1px solid var(--accent-border);
      color: var(--accent);
      font-size: 12px;
      line-height: 1.45;
    }
    .wx-tip.show { display: block; }
    .prompt-box {
      margin: 0;
      padding: 14px;
      border-radius: 12px;
      border: 1px solid var(--border-hairline);
      background-color: var(--bg-surface);
      color: var(--ink-primary);
      font-size: 13px;
      line-height: 1.65;
      max-height: 240px;
      overflow-y: auto;
      word-break: break-word;
    }
    .actions {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }
    .cta-banner {
      padding: 14px;
      border-radius: 14px;
      background-color: var(--bg-surface);
      border: 1px solid var(--border-hairline);
      font-size: 12px;
      color: var(--ink-secondary);
      display: flex;
      flex-direction: column;
      gap: 8px;
    }
    .cta-banner strong { color: var(--ink-primary); }
    .cta-home-link {
      color: var(--accent);
      font-weight: 600;
      display: inline-flex;
      align-items: center;
      gap: 4px;
    }
    .share-toast {
      position: fixed;
      left: 50%;
      bottom: calc(28px + env(safe-area-inset-bottom));
      transform: translateX(-50%) translateY(16px);
      z-index: 80;
      padding: 10px 16px;
      border-radius: 999px;
      background-color: rgba(15, 23, 42, 0.92);
      color: #ffffff;
      font-size: 13px;
      white-space: nowrap;
      opacity: 0;
      pointer-events: none;
      transition: opacity 0.18s ease, transform 0.18s ease;
    }
    .share-toast.show {
      opacity: 1;
      transform: translateX(-50%) translateY(0);
    }
    /* Fullscreen Touch & Pinch-to-Zoom Native Lightbox */
    dialog.share-lightbox {
      width: 100vw;
      height: 100vh;
      height: 100dvh;
      max-width: 100vw;
      max-height: 100vh;
      max-height: 100dvh;
      margin: 0;
      padding: 0;
      border: 0;
      background-color: rgba(8, 10, 15, 0.96);
      color: #f8fafc;
      overflow: hidden;
    }
    dialog.share-lightbox:modal { overscroll-behavior: contain; }
    dialog.share-lightbox::backdrop {
      background-color: rgba(8, 10, 15, 0.96);
      overflow: hidden;
      overscroll-behavior: contain;
    }
    dialog.share-lightbox[open] {
      display: flex;
      flex-direction: column;
    }
    .lb-bar {
      position: relative;
      z-index: 2;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding: calc(12px + env(safe-area-inset-top)) 16px 12px;
      background: linear-gradient(to bottom, rgba(8, 10, 15, 0.85), rgba(8, 10, 15, 0));
      user-select: none;
      -webkit-user-select: none;
    }
    .lb-controls {
      display: flex;
      align-items: center;
      gap: 6px;
    }
    .lb-btn {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      min-width: 38px;
      height: 38px;
      padding: 0 12px;
      border-radius: 999px;
      border: 1px solid rgba(255, 255, 255, 0.2);
      background-color: rgba(255, 255, 255, 0.1);
      color: #ffffff;
      font-size: 13px;
      font-weight: 500;
      white-space: nowrap;
      cursor: pointer;
    }
    .lb-btn:hover { background-color: rgba(255, 255, 255, 0.2); }
    .lb-zoom-label {
      font-variant-numeric: tabular-nums;
      font-size: 12px;
      color: rgba(248, 250, 252, 0.82);
      min-width: 44px;
      text-align: center;
    }
    .lb-canvas {
      flex: 1;
      min-height: 0;
      display: flex;
      align-items: center;
      justify-content: center;
      overflow: hidden;
      touch-action: none;
    }
    .lb-canvas img {
      max-width: 96vw;
      max-height: 82vh;
      max-height: 82dvh;
      object-fit: contain;
      transform-origin: center center;
      will-change: transform;
      user-select: auto;
      -webkit-user-select: auto;
      -webkit-touch-callout: default;
      -webkit-user-drag: none;
    }
    .lb-foot {
      position: relative;
      z-index: 2;
      padding: 10px 16px calc(14px + env(safe-area-inset-bottom));
      text-align: center;
      font-size: 12px;
      color: rgba(248, 250, 252, 0.68);
      user-select: none;
      -webkit-user-select: none;
    }
    footer {
      border-top: 1px solid var(--border-hairline);
      padding: 18px 18px calc(20px + env(safe-area-inset-bottom));
      text-align: center;
      font-size: 12px;
      color: var(--ink-muted);
    }
    @media (max-width: 860px) {
      .share-grid { grid-template-columns: 1fr; gap: 16px; }
      main { padding: 14px 14px calc(28px + env(safe-area-inset-bottom)); }
      .media-stage { padding: 10px; min-height: 240px; }
      .meta-card { padding: 16px; }
      .zoom-fab { right: 18px; bottom: 18px; }
    }
    @media (max-width: 520px) {
      .topbar-inner { padding: 8px 12px; gap: 8px; }
      .brand span { max-width: 112px; font-size: 13px; }
      .btn-primary, .btn-ghost { padding: 8px 13px; font-size: 12.5px; min-height: 36px; }
      .actions .btn-primary { flex: 1 1 100%; min-height: 42px; font-size: 14px; }
      .actions .btn-ghost { flex: 1 1 auto; min-height: 38px; }
    }
  </style>
</head>
<body>
  <header class="topbar">
    <div class="topbar-inner">
      <div class="topbar-left">
        <a href="/?utm_source=share" class="home-back-btn" id="share-home-btn">← 返回主页</a>
        <a href="/?utm_source=share" class="brand">
          <img src="/assets/logo-sm.webp" alt="${brand}" width="26" height="26" />
          <span>${brand}</span>
        </a>
      </div>
      <div class="topbar-right">
        <a href="/workbench?utm_source=share" class="btn-primary">免登录创作</a>
      </div>
    </div>
  </header>
  <main>
    <div class="share-grid">
      <div class="media-stage" id="media-stage">${mediaElement}</div>
      <aside class="meta-card">
        <div class="badges">
          <span class="badge">${model}</span>
          ${share.width > 0 && share.height > 0 ? `<span class="badge-muted">${share.width}×${share.height}</span>` : ""}
          <span class="badge-muted">有效至 ${expiresDate}</span>
        </div>
        ${share.mediaType === "image" ? `<div class="wx-tip" id="wx-save-tip">微信浏览器提示：点击图片可双指缩放检视细节，长按图片即可保存到手机相册或转发给好友。</div>` : ""}
        ${promptText ? `<p class="prompt-box" id="share-prompt">${promptText}</p>` : ""}
        <div class="actions">
          <a href="${escapeHtmlText(remixHref)}" class="btn-primary" id="share-remix-btn">一键做同款</a>
          ${promptText ? `<button type="button" class="btn-ghost" id="copy-prompt-btn">复制提示词</button>` : ""}
          <button type="button" class="btn-ghost" id="copy-link-btn">复制分享链接</button>
          <a href="/s/${encodeURIComponent(share.token)}/media" download class="btn-ghost" id="download-media-btn">下载原图</a>
        </div>
        <div class="cta-banner">
          <div>由 <strong>${brand}</strong> 实时渲染生成。免注册登录即享 30 点免费 GPU 算力与 300 次 DeepSeek 提示词润色。</div>
          <a href="/?utm_source=share" class="cta-home-link">返回主页探索更多实拍样图 →</a>
        </div>
      </aside>
    </div>
  </main>
  <footer>${brand} · ${tagline}</footer>
  <div class="share-toast" id="share-toast" role="status" aria-live="polite"></div>
  ${
    share.mediaType === "image"
      ? `<dialog class="share-lightbox" id="share-lightbox" aria-label="全屏放大检视">
    <div class="lb-bar">
      <div class="lb-controls">
        <button type="button" class="lb-btn" id="lb-zoom-out" aria-label="缩小">−</button>
        <span class="lb-zoom-label" id="lb-zoom-label">100%</span>
        <button type="button" class="lb-btn" id="lb-zoom-in" aria-label="放大">+</button>
        <button type="button" class="lb-btn" id="lb-zoom-reset">1:1</button>
      </div>
      <button type="button" class="lb-btn" id="lb-close" autofocus>关闭</button>
    </div>
    <div class="lb-canvas" id="lb-canvas">
      <img id="lb-img" src="/s/${encodeURIComponent(share.token)}/media" alt="${shortDesc}" />
    </div>
    <div class="lb-foot" id="lb-foot">双指捏合或滚轮缩放 · 双击放大 · 拖拽平移 · 下滑关闭</div>
  </dialog>`
      : ""
  }
  <script>
    (function () {
      var pubCfg = window.__STUDIO_PUBLIC_CONFIG__ || {};
      var shareModel = ${JSON.stringify(share.model).replaceAll("<", "\\u003c")};
      var isWeChat = /MicroMessenger/i.test(navigator.userAgent || "");
      var toastEl = document.getElementById("share-toast");
      var toastTimer = null;

      function showToast(msg) {
        if (!toastEl) return;
        toastEl.textContent = msg;
        toastEl.classList.add("show");
        if (toastTimer) clearTimeout(toastTimer);
        toastTimer = setTimeout(function () { toastEl.classList.remove("show"); }, 2200);
      }

      function copyText(txt, onDone) {
        var fallback = function () {
          try {
            var ta = document.createElement("textarea");
            ta.value = txt;
            ta.style.position = "fixed";
            ta.style.opacity = "0";
            document.body.appendChild(ta);
            ta.select();
            document.execCommand("copy");
            document.body.removeChild(ta);
            onDone();
          } catch (e) {}
        };
        if (navigator.clipboard && navigator.clipboard.writeText) {
          navigator.clipboard.writeText(txt).then(onDone, fallback);
        } else {
          fallback();
        }
      }

      function track(ev) {
        try {
          if (typeof window.gtag === "function" && pubCfg.gaId) {
            window.gtag("event", ev, { event_category: "share", model: shareModel });
          }
          if (Array.isArray(window._hmt) && pubCfg.baiduId) {
            window._hmt.push(["_trackEvent", "share", ev, shareModel]);
          }
          if (pubCfg.telemetryEnabled !== false) {
            var body = JSON.stringify({
              event: ev,
              path: window.location.pathname,
              model: shareModel,
              referrer: document.referrer || "",
              utm_source: "share",
              viewport_w: window.innerWidth || 0
            });
            if (navigator.sendBeacon) navigator.sendBeacon("/api/public/telemetry", new Blob([body], { type: "text/plain" }));
          }
        } catch (e) {}
      }
      track("share_view");

      var remixBtn = document.getElementById("share-remix-btn");
      if (remixBtn) remixBtn.addEventListener("click", function () { track("share_remix_click"); });

      var copyBtn = document.getElementById("copy-prompt-btn");
      var promptEl = document.getElementById("share-prompt");
      if (copyBtn && promptEl) {
        copyBtn.addEventListener("click", function () {
          copyText(promptEl.textContent || "", function () {
            copyBtn.textContent = "已复制";
            showToast("已复制提示词");
            setTimeout(function () { copyBtn.textContent = "复制提示词"; }, 1600);
          });
        });
      }

      var copyLinkBtn = document.getElementById("copy-link-btn");
      if (copyLinkBtn) {
        copyLinkBtn.addEventListener("click", function () {
          copyText(window.location.href, function () {
            copyLinkBtn.textContent = "已复制链接";
            showToast("已复制分享页链接，可直接转发");
            setTimeout(function () { copyLinkBtn.textContent = "复制分享链接"; }, 1600);
          });
        });
      }

      // Fullscreen Pinch-to-Zoom & Touch Lightbox
      var lb = document.getElementById("share-lightbox");
      var lbCanvas = document.getElementById("lb-canvas");
      var lbImg = document.getElementById("lb-img");
      var lbLabel = document.getElementById("lb-zoom-label");
      var mainImg = document.getElementById("share-main-img");
      var openLbBtn = document.getElementById("open-lightbox-btn");
      var dlBtn = document.getElementById("download-media-btn");
      var wxTip = document.getElementById("wx-save-tip");

      var scale = 1;
      var tx = 0;
      var ty = 0;
      function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }
      function applyTransform() {
        if (!lbImg) return;
        if (scale <= 1.01) { scale = 1; tx = 0; ty = 0; }
        var maxX = (window.innerWidth * (scale - 1)) * 0.55;
        var maxY = (window.innerHeight * (scale - 1)) * 0.55;
        tx = clamp(tx, -maxX, maxX);
        ty = clamp(ty, -maxY, maxY);
        lbImg.style.transform = "translate3d(" + tx.toFixed(1) + "px," + ty.toFixed(1) + "px,0) scale(" + scale.toFixed(3) + ")";
        if (lbLabel) lbLabel.textContent = Math.round(scale * 100) + "%";
      }
      function setScale(next) {
        scale = clamp(next, 1, 4.5);
        applyTransform();
      }
      function openLightbox() {
        if (!lb) return;
        scale = 1; tx = 0; ty = 0;
        applyTransform();
        if (!lb.open) lb.showModal();
      }

      if (isWeChat) {
        if (wxTip) wxTip.classList.add("show");
        var lbFoot = document.getElementById("lb-foot");
        if (lbFoot) lbFoot.textContent = "双指捏合放大 · 双击缩放 · 长按图片保存到相册 · 下滑关闭";
        if (dlBtn && lb) {
          dlBtn.textContent = "保存原图";
          dlBtn.addEventListener("click", function (ev) {
            ev.preventDefault();
            openLightbox();
            showToast("长按图片即可保存到手机相册");
          });
        }
      }

      if (mainImg) mainImg.addEventListener("click", openLightbox);
      if (openLbBtn) openLbBtn.addEventListener("click", openLightbox);

      if (lb && lbCanvas && lbImg) {
        var supportsClosedBy = typeof HTMLDialogElement !== "undefined" && "closedBy" in HTMLDialogElement.prototype;
        if (supportsClosedBy) lb.setAttribute("closedby", "any");

        document.getElementById("lb-close").addEventListener("click", function () { lb.close(); });
        document.getElementById("lb-zoom-in").addEventListener("click", function () { setScale(scale + 0.5); });
        document.getElementById("lb-zoom-out").addEventListener("click", function () { setScale(scale - 0.5); });
        document.getElementById("lb-zoom-reset").addEventListener("click", function () { setScale(1); });

        lbCanvas.addEventListener("wheel", function (ev) {
          ev.preventDefault();
          var factor = ev.deltaY < 0 ? 1.18 : 1 / 1.18;
          setScale(scale * factor);
        }, { passive: false });

        // Pointer Events: 1-finger drag pan / swipe-down close + 2-finger pinch zoom + double-tap zoom
        var pointers = new Map();
        var pinchStartDist = 0;
        var pinchStartScale = 1;
        var panStartX = 0;
        var panStartY = 0;
        var startTx = 0;
        var startTy = 0;
        var swipeStartY = 0;
        var moved = false;
        var lastTapAt = 0;

        function pairDist() {
          var vals = Array.from(pointers.values());
          var dx = vals[0].x - vals[1].x;
          var dy = vals[0].y - vals[1].y;
          return Math.hypot(dx, dy);
        }

        lbCanvas.addEventListener("pointerdown", function (ev) {
          pointers.set(ev.pointerId, { x: ev.clientX, y: ev.clientY });
          moved = false;
          if (pointers.size === 1) {
            panStartX = ev.clientX;
            panStartY = ev.clientY;
            startTx = tx;
            startTy = ty;
            swipeStartY = ev.clientY;
          } else if (pointers.size === 2) {
            pinchStartDist = pairDist();
            pinchStartScale = scale;
          }
        });

        lbCanvas.addEventListener("pointermove", function (ev) {
          if (!pointers.has(ev.pointerId)) return;
          pointers.set(ev.pointerId, { x: ev.clientX, y: ev.clientY });
          if (pointers.size === 2 && pinchStartDist > 0) {
            moved = true;
            var ratio = pairDist() / pinchStartDist;
            setScale(pinchStartScale * ratio);
          } else if (pointers.size === 1) {
            var dx = ev.clientX - panStartX;
            var dy = ev.clientY - panStartY;
            if (Math.hypot(dx, dy) > 8) moved = true;
            if (scale > 1.02) {
              tx = startTx + dx;
              ty = startTy + dy;
              applyTransform();
            }
          }
        });

        function onPointerEnd(ev) {
          if (!pointers.has(ev.pointerId)) return;
          var dy = ev.clientY - swipeStartY;
          pointers.delete(ev.pointerId);
          if (pointers.size === 0) {
            if (scale <= 1.01 && dy > 95 && Math.abs(ev.clientX - panStartX) < 80) {
              lb.close();
              return;
            }
            if (!moved) {
              var now = Date.now();
              if (now - lastTapAt < 300) {
                setScale(scale > 1.2 ? 1 : 2.5);
                lastTapAt = 0;
              } else {
                lastTapAt = now;
              }
            }
          } else if (pointers.size === 1) {
            var remaining = Array.from(pointers.values())[0];
            panStartX = remaining.x;
            panStartY = remaining.y;
            startTx = tx;
            startTy = ty;
          }
        }

        function onPointerCancel(ev) {
          // Browser/WeChat long-press-to-save fires pointercancel: clean up pointer state without closing or zooming.
          if (!pointers.has(ev.pointerId)) return;
          pointers.delete(ev.pointerId);
          moved = true;
          lastTapAt = 0;
          if (pointers.size === 1) {
            var remaining = Array.from(pointers.values())[0];
            panStartX = remaining.x;
            panStartY = remaining.y;
            startTx = tx;
            startTy = ty;
          }
        }

        lbCanvas.addEventListener("pointerup", onPointerEnd);
        lbCanvas.addEventListener("pointercancel", onPointerCancel);
      }
    })();
  </script>
</body>
</html>`;
}
