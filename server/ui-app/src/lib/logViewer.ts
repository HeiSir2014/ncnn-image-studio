export interface SystemLogEntry {
  ts?: string;
  tsMs?: number;
  level?: string;
  source?: string;
  tag?: string;
  scope?: string;
  msg?: string;
}

export type LogLevelFilter = "" | "debug" | "info" | "warn" | "error";
export type LogSortOrder = "desc" | "asc";
export type LogTimeZoneMode = "local" | "Asia/Shanghai" | "UTC";

export interface FormattedLogTime {
  date: string;
  time: string;
  full: string;
  offsetLabel: string;
  tsMs: number | null;
}

export interface LogFilterOptions {
  minLevel?: LogLevelFilter;
  tag?: string;
  search?: string;
  order?: LogSortOrder;
  timeZone?: LogTimeZoneMode;
}

const LOG_LEVEL_RANK: Record<string, number> = {
  debug: 0,
  info: 1,
  warn: 2,
  error: 3,
};

const BARE_TIMESTAMP_RE = /^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:\.\d{1,3})?$/;

export function resolveLogTag(entry: SystemLogEntry): string {
  return (entry.tag || entry.scope || entry.source || "app").trim();
}

export function resolveLogSource(entry: SystemLogEntry): string {
  return (entry.source || "app").trim();
}

export function resolveLogLevel(entry: SystemLogEntry): "debug" | "info" | "warn" | "error" {
  const raw = (entry.level || "info").trim().toLowerCase();
  if (raw === "debug" || raw === "info" || raw === "warn" || raw === "error") {
    return raw;
  }
  return "info";
}

/**
 * Resolves an unambiguous UTC epoch timestamp (ms) from a log record.
 * Prefers server-computed `tsMs`; falls back to parsing ISO-8601 `ts`
 * (or treating offset-less legacy container timestamps as UTC).
 */
export function resolveLogTimestampMs(entry: SystemLogEntry): number | null {
  if (typeof entry.tsMs === "number" && Number.isFinite(entry.tsMs) && entry.tsMs > 0) {
    return Math.round(entry.tsMs);
  }
  const raw = (entry.ts || "").trim();
  if (!raw) return null;
  const isoCandidate = BARE_TIMESTAMP_RE.test(raw) ? `${raw.replace(" ", "T")}Z` : raw.replace(" ", "T");
  const parsed = Date.parse(isoCandidate);
  return Number.isFinite(parsed) ? parsed : null;
}

export function formatUtcOffset(offsetMinutesEast: number): string {
  const sign = offsetMinutesEast >= 0 ? "+" : "-";
  const abs = Math.abs(Math.round(offsetMinutesEast));
  const hh = String(Math.floor(abs / 60)).padStart(2, "0");
  const mm = String(abs % 60).padStart(2, "0");
  return `${sign}${hh}:${mm}`;
}

export function getBrowserTimeZoneInfo(): { timeZone: string; offsetLabel: string; label: string } {
  let timeZone = "UTC";
  try {
    timeZone = Intl.DateTimeFormat().resolvedOptions().timeZone || "UTC";
  } catch {
    timeZone = "UTC";
  }
  const offsetMinEast = -new Date().getTimezoneOffset();
  const offsetLabel = formatUtcOffset(offsetMinEast);
  return {
    timeZone,
    offsetLabel,
    label: `${timeZone} (UTC${offsetLabel})`,
  };
}

function resolveTimeZoneOffsetLabel(ms: number, mode: LogTimeZoneMode): string {
  if (mode === "UTC") return "+00:00";
  if (mode === "Asia/Shanghai") return "+08:00";
  try {
    const parts = new Intl.DateTimeFormat("en-US", {
      timeZoneName: "shortOffset",
      hour: "2-digit",
    }).formatToParts(new Date(ms));
    const tzPart = parts.find((p) => p.type === "timeZoneName")?.value ?? "";
    const m = tzPart.match(/GMT([+-])(\d{1,2})(?::?(\d{2}))?/i);
    if (m) {
      const sign = m[1];
      const hh = m[2].padStart(2, "0");
      const mm = (m[3] || "00").padStart(2, "0");
      return `${sign}${hh}:${mm}`;
    }
    if (/GMT|UTC/i.test(tzPart)) return "+00:00";
  } catch {
    // fall through to JS Date offset
  }
  return formatUtcOffset(-new Date(ms).getTimezoneOffset());
}

const formatterCache = new Map<string, Intl.DateTimeFormat>();

function getPartsFormatter(mode: LogTimeZoneMode): Intl.DateTimeFormat {
  const key = mode;
  let fmt = formatterCache.get(key);
  if (!fmt) {
    const opts: Intl.DateTimeFormatOptions = {
      year: "numeric",
      month: "2-digit",
      day: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
      fractionalSecondDigits: 3,
      hour12: false,
      ...(mode === "local" ? {} : { timeZone: mode }),
    };
    fmt = new Intl.DateTimeFormat("en-CA", opts);
    formatterCache.set(key, fmt);
  }
  return fmt;
}

/**
 * Formats a log entry timestamp in the requested time zone (`local`, `Asia/Shanghai`, or `UTC`).
 */
export function formatLogTimestamp(entry: SystemLogEntry, mode: LogTimeZoneMode = "local"): FormattedLogTime {
  const tsMs = resolveLogTimestampMs(entry);
  if (tsMs === null) {
    const raw = (entry.ts || "").trim();
    return {
      date: raw.slice(0, 10),
      time: raw.slice(11, 23) || raw,
      full: raw,
      offsetLabel: "",
      tsMs: null,
    };
  }

  try {
    const parts = getPartsFormatter(mode).formatToParts(new Date(tsMs));
    const getPart = (type: Intl.DateTimeFormatPartTypes) => parts.find((p) => p.type === type)?.value ?? "";
    const y = getPart("year");
    const mo = getPart("month");
    const d = getPart("day");
    const rawHour = getPart("hour");
    // Some ICU locales represent midnight as "24" with hour12: false; normalize to "00"
    const h = rawHour === "24" ? "00" : rawHour.padStart(2, "0");
    const mi = getPart("minute").padStart(2, "0");
    const s = getPart("second").padStart(2, "0");
    const frac = getPart("fractionalSecond").padStart(3, "0");
    const date = `${y}-${mo}-${d}`;
    const time = `${h}:${mi}:${s}.${frac}`;
    const offsetLabel = resolveTimeZoneOffsetLabel(tsMs, mode);
    return {
      date,
      time,
      full: `${date} ${time}`,
      offsetLabel,
      tsMs,
    };
  } catch {
    const iso = new Date(tsMs).toISOString();
    const date = iso.slice(0, 10);
    const time = iso.slice(11, 23);
    return {
      date,
      time,
      full: `${date} ${time}`,
      offsetLabel: "+00:00",
      tsMs,
    };
  }
}

export function extractLogTags(entries: SystemLogEntry[]): string[] {
  const set = new Set<string>();
  for (const e of entries) {
    const tag = resolveLogTag(e);
    if (tag) set.add(tag);
  }
  return Array.from(set).sort((a, b) => a.localeCompare(b));
}

export function filterAndOrderLogs(
  entries: SystemLogEntry[],
  opts: LogFilterOptions = {}
): SystemLogEntry[] {
  const order: LogSortOrder = opts.order ?? "desc";
  const minRank = opts.minLevel ? (LOG_LEVEL_RANK[opts.minLevel] ?? 0) : -1;
  const tagFilter = (opts.tag || "").trim().toLowerCase();
  const query = (opts.search || "").trim().toLowerCase();
  const tzMode: LogTimeZoneMode = opts.timeZone ?? "local";

  const indexed = entries.map((entry, idx) => ({
    entry,
    idx,
    tsMs: resolveLogTimestampMs(entry) ?? 0,
  }));

  const filtered = indexed.filter(({ entry }) => {
    if (minRank >= 0) {
      const rank = LOG_LEVEL_RANK[resolveLogLevel(entry)] ?? 1;
      if (rank < minRank) return false;
    }
    if (tagFilter && resolveLogTag(entry).toLowerCase() !== tagFilter) {
      return false;
    }
    if (query) {
      const formatted = formatLogTimestamp(entry, tzMode);
      const haystack = [
        formatted.full,
        resolveLogLevel(entry),
        resolveLogSource(entry),
        resolveLogTag(entry),
        entry.msg ?? "",
      ]
        .join(" ")
        .toLowerCase();
      if (!haystack.includes(query)) return false;
    }
    return true;
  });

  filtered.sort((a, b) => {
    const delta = a.tsMs - b.tsMs;
    if (delta !== 0) return order === "desc" ? -delta : delta;
    // Preserve exact emission sequence (reversed for desc so latest same-ms log stays on top)
    return order === "desc" ? b.idx - a.idx : a.idx - b.idx;
  });

  return filtered.map((x) => x.entry);
}

export function formatLogLineForCopy(entry: SystemLogEntry, mode: LogTimeZoneMode = "local"): string {
  const t = formatLogTimestamp(entry, mode);
  const tsCol = t.offsetLabel ? `${t.full} ${t.offsetLabel}` : t.full;
  const lvl = resolveLogLevel(entry).toUpperCase().padEnd(5, " ");
  const src = resolveLogSource(entry);
  const tag = resolveLogTag(entry);
  const msg = entry.msg ?? JSON.stringify(entry);
  return `${tsCol} [${lvl}] [${src}:${tag}] ${msg}`;
}

export function formatLogsForCopy(entries: SystemLogEntry[], mode: LogTimeZoneMode = "local"): string {
  return entries.map((entry) => formatLogLineForCopy(entry, mode)).join("\n");
}
