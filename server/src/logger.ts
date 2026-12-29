import fs from "node:fs";
import path from "node:path";
import type { NativeLogEntry } from "./types";

export type LogLevel = "debug" | "info" | "warn" | "error";

const LEVEL_RANK: Record<LogLevel, number> = {
  debug: 0,
  info: 1,
  warn: 2,
  error: 3,
};

export interface LoggerConfig {
  dir: string;
  prefix?: string;
  minLevel?: LogLevel;
  /** Max size per log file in bytes before rolling (default 20 MB) */
  maxSizeBytes?: number;
  /** Keep log files for at most N days (default 14) */
  maxDays?: number;
  /** Keep at most N log files total (default 50) */
  maxFiles?: number;
  /** Also echo concise lines to stdout/stderr (default true) */
  consoleOutput?: boolean;
}

export interface LogRecord {
  ts: string;
  tsMs: number;
  level: LogLevel;
  source: "app" | "cpp" | "rust";
  tag: string;
  msg: string;
  meta?: Record<string, unknown>;
}

function formatDateKey(d: Date): string {
  const y = d.getFullYear();
  const m = String(d.getMonth() + 1).padStart(2, "0");
  const day = String(d.getDate()).padStart(2, "0");
  return `${y}-${m}-${day}`;
}

function formatLocalTimestamp(d: Date): string {
  const datePart = formatDateKey(d);
  const hh = String(d.getHours()).padStart(2, "0");
  const mm = String(d.getMinutes()).padStart(2, "0");
  const ss = String(d.getSeconds()).padStart(2, "0");
  const ms = String(d.getMilliseconds()).padStart(3, "0");
  const offsetMin = -d.getTimezoneOffset();
  const sign = offsetMin >= 0 ? "+" : "-";
  const absMin = Math.abs(offsetMin);
  const oh = String(Math.floor(absMin / 60)).padStart(2, "0");
  const om = String(absMin % 60).padStart(2, "0");
  return `${datePart}T${hh}:${mm}:${ss}.${ms}${sign}${oh}:${om}`;
}

function formatMetaKV(meta?: Record<string, unknown>): string {
  if (!meta) return "";
  const parts: string[] = [];
  for (const [k, v] of Object.entries(meta)) {
    if (v === undefined) continue;
    if (typeof v === "string") {
      parts.push(/\s/.test(v) ? `${k}="${v}"` : `${k}=${v}`);
    } else if (typeof v === "number" || typeof v === "boolean" || v === null) {
      parts.push(`${k}=${String(v)}`);
    } else {
      parts.push(`${k}=${JSON.stringify(v)}`);
    }
  }
  return parts.length > 0 ? " " + parts.join(" ") : "";
}

function formatLogLine(
  tsLocal: string,
  level: LogLevel,
  source: LogRecord["source"],
  tag: string,
  msg: string,
  meta?: Record<string, unknown>
): string {
  const tsText = tsLocal.slice(0, 23).replace("T", " ");
  const lvl = level.toUpperCase().padEnd(5, " ");
  const cleanMsg = msg.replace(/\r?\n/g, " ").trim();
  return `${tsText} [${lvl}] [${source}:${tag}] ${cleanMsg}${formatMetaKV(meta)}`;
}

const LOG_LINE_RE =
  /^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{3}) \[(DEBUG|INFO |WARN |ERROR)\] \[(app|cpp|rust):([^\]]+)\] (.*)$/;

export class RotatingLogger {
  private dir: string;
  private prefix: string;
  private minLevel: LogLevel;
  private maxSizeBytes: number;
  private maxDays: number;
  private maxFiles: number;
  private consoleOutput: boolean;
  private currentDateKey = "";
  private currentFilePath = "";
  private currentSize = 0;
  private lastPruneAt = 0;

  constructor(cfg: LoggerConfig) {
    this.dir = cfg.dir;
    this.prefix = cfg.prefix ?? "studio";
    this.minLevel = cfg.minLevel ?? "info";
    this.maxSizeBytes = Math.max(1024 * 64, cfg.maxSizeBytes ?? 20 * 1024 * 1024);
    this.maxDays = Math.max(1, cfg.maxDays ?? 14);
    this.maxFiles = Math.max(2, cfg.maxFiles ?? 50);
    this.consoleOutput = cfg.consoleOutput ?? true;
    fs.mkdirSync(this.dir, { recursive: true });
    this.ensureActiveFile(new Date());
    this.pruneOldFiles();
  }

  private basePathForDate(dateKey: string): string {
    return path.join(this.dir, `${this.prefix}-${dateKey}.log`);
  }

  private ensureActiveFile(now: Date): void {
    const dateKey = formatDateKey(now);
    if (dateKey !== this.currentDateKey || !this.currentFilePath) {
      this.currentDateKey = dateKey;
      this.currentFilePath = this.basePathForDate(dateKey);
      try {
        this.currentSize = fs.existsSync(this.currentFilePath)
          ? fs.statSync(this.currentFilePath).size
          : 0;
      } catch {
        this.currentSize = 0;
      }
      this.pruneOldFiles();
    }
  }

  private rollCurrentFileIfNeeded(nextBytes: number): void {
    if (this.currentSize + nextBytes <= this.maxSizeBytes) return;
    // Find next available numeric suffix for today: studio-YYYY-MM-DD.1.log, .2.log, ...
    const base = path.join(this.dir, `${this.prefix}-${this.currentDateKey}`);
    let idx = 1;
    while (fs.existsSync(`${base}.${idx}.log`)) {
      idx++;
    }
    try {
      if (fs.existsSync(this.currentFilePath)) {
        fs.renameSync(this.currentFilePath, `${base}.${idx}.log`);
      }
      this.currentSize = 0;
      this.pruneOldFiles(true);
    } catch {
      // If rename fails (e.g. concurrent reader), keep currentSize accurate
    }
  }

  private pruneOldFiles(force = false): void {
    const nowMs = Date.now();
    if (!force && nowMs - this.lastPruneAt < 60_000) return;
    this.lastPruneAt = nowMs;

    try {
      const escapedPrefix = this.prefix.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      const pattern = new RegExp(`^${escapedPrefix}-(\\d{4}-\\d{2}-\\d{2})(?:\\.(\\d+))?\\.log$`);
      const entries = fs
        .readdirSync(this.dir)
        .map((name) => {
          const m = pattern.exec(name);
          if (!m) return null;
          const full = path.join(this.dir, name);
          try {
            const st = fs.statSync(full);
            return { name, full, mtimeMs: st.mtimeMs, dateStr: m[1] };
          } catch {
            return null;
          }
        })
        .filter((x): x is NonNullable<typeof x> => x !== null)
        .sort((a, b) => b.mtimeMs - a.mtimeMs);

      const cutoffMs = nowMs - this.maxDays * 24 * 60 * 60 * 1000;
      for (let i = 0; i < entries.length; i++) {
        const e = entries[i];
        if (e.full === this.currentFilePath) continue;
        if (i >= this.maxFiles || e.mtimeMs < cutoffMs) {
          try {
            fs.unlinkSync(e.full);
          } catch {
            // ignore
          }
        }
      }
    } catch {
      // ignore directory errors
    }
  }

  write(
    level: LogLevel,
    source: LogRecord["source"],
    tag: string,
    msg: string,
    meta?: Record<string, unknown>,
    tsMs?: number
  ): void {
    if (LEVEL_RANK[level] < LEVEL_RANK[this.minLevel]) return;
    const wallNow = new Date();
    const nowMs = tsMs && Number.isFinite(tsMs) ? Math.round(tsMs) : wallNow.getTime();
    const now = new Date(nowMs);
    this.ensureActiveFile(wallNow);

    const tsLocal = formatLocalTimestamp(now);
    const text = formatLogLine(tsLocal, level, source, tag, msg, meta);
    const line = text + "\n";
    const bytes = Buffer.byteLength(line, "utf8");
    this.rollCurrentFileIfNeeded(bytes);

    try {
      fs.appendFileSync(this.currentFilePath, line, "utf8");
      this.currentSize += bytes;
    } catch {
      // Never crash inference because of a disk log error
    }

    if (this.consoleOutput) {
      if (level === "error") console.error(text);
      else if (level === "warn") console.warn(text);
      else console.log(text);
    }
  }

  debug(tag: string, msg: string, meta?: Record<string, unknown>): void {
    this.write("debug", "app", tag, msg, meta);
  }
  info(tag: string, msg: string, meta?: Record<string, unknown>): void {
    this.write("info", "app", tag, msg, meta);
  }
  warn(tag: string, msg: string, meta?: Record<string, unknown>): void {
    this.write("warn", "app", tag, msg, meta);
  }
  error(tag: string, msg: string, meta?: Record<string, unknown>): void {
    this.write("error", "app", tag, msg, meta);
  }

  ingestNative(entry: NativeLogEntry): void {
    const level: LogLevel =
      entry.level === "debug" || entry.level === "info" || entry.level === "warn" || entry.level === "error"
        ? entry.level
        : "info";
    const source: LogRecord["source"] = entry.source === "rust" ? "rust" : "cpp";
    this.write(level, source, entry.tag || source, entry.message || "", undefined, entry.timestampMs);
  }

  readRecent(limit = 200, minLevel?: LogLevel): { file: string; items: LogRecord[] } {
    this.ensureActiveFile(new Date());
    const clamped = Math.max(1, Math.min(2000, Number.isFinite(limit) ? Math.trunc(limit) : 200));
    const safeMinLevel = minLevel && minLevel in LEVEL_RANK ? minLevel : undefined;
    if (!fs.existsSync(this.currentFilePath)) {
      return { file: path.basename(this.currentFilePath), items: [] };
    }
    try {
      const st = fs.statSync(this.currentFilePath);
      const maxReadBytes = Math.max(256 * 1024, Math.min(2 * 1024 * 1024, clamped * 512));
      const startOffset = Math.max(0, st.size - maxReadBytes);
      const readLen = st.size - startOffset;
      const buf = Buffer.alloc(readLen);
      const fd = fs.openSync(this.currentFilePath, "r");
      try {
        fs.readSync(fd, buf, 0, readLen, startOffset);
      } finally {
        fs.closeSync(fd);
      }
      let raw = buf.toString("utf8");
      if (startOffset > 0) {
        const firstNl = raw.indexOf("\n");
        if (firstNl >= 0) raw = raw.slice(firstNl + 1);
      }
      const lines = raw.trim().split("\n");
      const items: LogRecord[] = [];
      for (let i = lines.length - 1; i >= 0 && items.length < clamped; i--) {
        const line = lines[i].trim();
        if (!line) continue;
        const m = LOG_LINE_RE.exec(line);
        if (m) {
          const lvl = m[2].trim().toLowerCase() as LogLevel;
          if (safeMinLevel && LEVEL_RANK[lvl] < LEVEL_RANK[safeMinLevel]) continue;
          const tsStr = m[1];
          const tsMs = Date.parse(tsStr.replace(" ", "T"));
          const safeTsMs = Number.isFinite(tsMs) ? tsMs : 0;
          items.push({
            ts: safeTsMs > 0 ? formatLocalTimestamp(new Date(safeTsMs)) : tsStr,
            tsMs: safeTsMs,
            level: lvl,
            source: m[3] as LogRecord["source"],
            tag: m[4],
            msg: m[5],
          });
        }
      }
      items.reverse();
      return { file: path.basename(this.currentFilePath), items };
    } catch {
      return { file: path.basename(this.currentFilePath), items: [] };
    }
  }
}
