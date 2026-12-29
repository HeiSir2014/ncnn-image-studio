import crypto from "node:crypto";
import type { Database } from "bun:sqlite";
import type { ServerConfig } from "./config";

const ALLOWED_EVENTS = new Set([
  "page_view",
  "landing_view",
  "hero_mode_select",
  "hero_idea_click",
  "hero_composer_submit",
  "showcase_filter",
  "showcase_open",
  "showcase_remix_click",
  "agent_cmd_copy",
  "theme_toggle",
  "cta_enter_workbench",
  "trial_session_init",
  "route_view",
  "generation_start",
  "generation_complete",
  "generation_error",
  "trial_modal_open",
  "trial_key_rotate",
  "remix_cache_hit",
  "share_create",
  "share_view",
  "share_remix_click",
  "web_vitals",
]);

const ALLOWED_META_KEYS = new Set([
  "target",
  "filter",
  "item_id",
  "category",
  "resumed",
  "kind",
  "cost_points",
  "lcp_ms",
  "fcp_ms",
  "cls",
  "ttfb_ms",
  "status",
]);

const GA_ID_RE = /^G-[A-Z0-9]{6,20}$/i;
const BAIDU_ID_RE = /^[a-f0-9]{16,64}$/i;

export function sanitizeGaId(raw: string): string {
  const s = (raw ?? "").trim();
  return GA_ID_RE.test(s) ? s : "";
}

export function sanitizeBaiduId(raw: string): string {
  const s = (raw ?? "").trim();
  return BAIDU_ID_RE.test(s) ? s : "";
}

export function escapeHtmlText(str: string): string {
  return str
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function safeJsonForHtmlScript(value: unknown): string {
  return JSON.stringify(value)
    .replaceAll("<", "\\u003c")
    .replaceAll(">", "\\u003e")
    .replaceAll("&", "\\u0026")
    .replaceAll("\u2028", "\\u2028")
    .replaceAll("\u2029", "\\u2029");
}

/**
 * Generates a small inline runtime config + deferred non-blocking analytics bootstrap
 * injected into public HTML pages. GA4 & Baidu Tongji are loaded strictly AFTER window load
 * so slow or blocked third-party analytics domains never delay LCP or FCP.
 */
export function buildPublicRuntimeBootstrapSnippet(cfg: ServerConfig): string {
  const gaId = sanitizeGaId(cfg.analyticsGaId);
  const baiduId = sanitizeBaiduId(cfg.analyticsBaiduId);
  const publicCfg = {
    brandName: cfg.brandName,
    brandTagline: cfg.brandTagline,
    gaId,
    baiduId,
    telemetryEnabled: cfg.telemetryEnabled,
  };

  return `<script>
(function(){
  var cfg = ${safeJsonForHtmlScript(publicCfg)};
  window.__STUDIO_PUBLIC_CONFIG__ = cfg;
  if (cfg.gaId) {
    window.dataLayer = window.dataLayer || [];
    window.gtag = window.gtag || function(){ window.dataLayer.push(arguments); };
    window.gtag("js", new Date());
    window.gtag("config", cfg.gaId, { send_page_view: true, anonymize_ip: true });
  }
  if (cfg.baiduId) {
    window._hmt = window._hmt || [];
  }
  function loadExternalAnalytics() {
    if (cfg.gaId) {
      var s1 = document.createElement("script");
      s1.async = true;
      s1.src = "https://www.googletagmanager.com/gtag/js?id=" + encodeURIComponent(cfg.gaId);
      document.head.appendChild(s1);
    }
    if (cfg.baiduId) {
      var s2 = document.createElement("script");
      s2.async = true;
      s2.src = "https://hm.baidu.com/hm.js?" + encodeURIComponent(cfg.baiduId);
      document.head.appendChild(s2);
    }
  }
  if (cfg.gaId || cfg.baiduId) {
    var schedule = function() {
      if (typeof window.requestIdleCallback === "function") {
        window.requestIdleCallback(loadExternalAnalytics, { timeout: 2500 });
      } else {
        setTimeout(loadExternalAnalytics, 350);
      }
    };
    if (document.readyState === "complete") schedule();
    else window.addEventListener("load", schedule, { once: true });
  }
})();
</script>`;
}

export interface TelemetryIngestPayload {
  event: string;
  session_id?: string;
  path?: string;
  model?: string;
  referrer?: string;
  utm_source?: string;
  utm_medium?: string;
  utm_campaign?: string;
  viewport_w?: number;
  theme?: string;
  duration_ms?: number;
  meta?: Record<string, unknown>;
}

export interface TelemetrySummary {
  windowHours: number;
  totalEvents: number;
  uniqueSessions: number;
  uniqueVisitors: number;
  funnel: {
    landingViews: number;
    composerSubmits: number;
    enterWorkbenchClicks: number;
    trialSessionsInit: number;
    generationsStarted: number;
    generationsCompleted: number;
  };
  webVitals: {
    samples: number;
    lcpP50Ms: number | null;
    lcpP75Ms: number | null;
    fcpP50Ms: number | null;
    clsP75: number | null;
  };
  topEvents: Array<{ event: string; count: number }>;
  topPaths: Array<{ path: string; count: number }>;
  topModels: Array<{ model: string; count: number }>;
  topReferrers: Array<{ host: string; count: number }>;
  utmSources: Array<{ source: string; count: number }>;
  devices: Array<{ device: string; count: number }>;
  themes: Array<{ theme: string; count: number }>;
  hourlySeries: Array<{ hour: string; events: number; sessions: number }>;
}

function classifyDevice(viewportW: number, ua: string): string {
  if (viewportW > 0) {
    if (viewportW < 640) return "mobile";
    if (viewportW < 1024) return "tablet";
    return "desktop";
  }
  if (/mobile|iphone|android/i.test(ua)) return "mobile";
  if (/ipad|tablet/i.test(ua)) return "tablet";
  return "desktop";
}

function parseReferrerHost(rawRef: string | undefined): string {
  const s = (rawRef ?? "").trim();
  if (!s) return "(direct)";
  try {
    const u = new URL(s);
    return u.hostname.toLowerCase().slice(0, 120) || "(direct)";
  } catch {
    return "(direct)";
  }
}

function percentile(sorted: number[], p: number): number | null {
  if (sorted.length === 0) return null;
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.floor((sorted.length - 1) * p)));
  return sorted[idx];
}

export class TelemetryStore {
  private readonly db: Database;
  private readonly secret: string;
  private readonly rateHits = new Map<string, number[]>();

  constructor(db: Database, secret: string) {
    this.db = db;
    this.secret = secret || "ncnn-studio-telemetry-salt";
    this.initSchema();
  }

  private initSchema(): void {
    this.db.exec(`
      CREATE TABLE IF NOT EXISTS telemetry_events (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts INTEGER NOT NULL,
        session_hash TEXT NOT NULL,
        ip_hash TEXT NOT NULL,
        event TEXT NOT NULL,
        path TEXT NOT NULL DEFAULT '/',
        model TEXT NOT NULL DEFAULT '',
        referrer_host TEXT NOT NULL DEFAULT '(direct)',
        utm_source TEXT NOT NULL DEFAULT '',
        utm_medium TEXT NOT NULL DEFAULT '',
        utm_campaign TEXT NOT NULL DEFAULT '',
        device TEXT NOT NULL DEFAULT 'desktop',
        viewport_w INTEGER NOT NULL DEFAULT 0,
        theme TEXT NOT NULL DEFAULT '',
        duration_ms INTEGER NOT NULL DEFAULT 0,
        meta_json TEXT NOT NULL DEFAULT '{}'
      );
      CREATE INDEX IF NOT EXISTS idx_telemetry_ts ON telemetry_events(ts);
      CREATE INDEX IF NOT EXISTS idx_telemetry_event_ts ON telemetry_events(event, ts);
    `);
  }

  private hmac(prefix: string, val: string): string {
    return crypto.createHmac("sha256", this.secret).update(`${prefix}:${val}`).digest("hex").slice(0, 24);
  }

  private checkRateLimit(ipHash: string, now: number): boolean {
    const windowMs = 60_000;
    const maxPerMin = 60;
    const prev = this.rateHits.get(ipHash) ?? [];
    const recent = prev.filter((t) => now - t < windowMs);
    if (recent.length >= maxPerMin) {
      this.rateHits.set(ipHash, recent);
      return false;
    }
    recent.push(now);
    this.rateHits.set(ipHash, recent);
    if (this.rateHits.size > 4096) {
      for (const [k, v] of this.rateHits) {
        if (v.length === 0 || now - v[v.length - 1] >= windowMs) {
          this.rateHits.delete(k);
        }
      }
    }
    return true;
  }

  ingest(payload: TelemetryIngestPayload, clientIp: string, userAgent: string): boolean {
    const event = String(payload.event ?? "").trim().toLowerCase();
    if (!ALLOWED_EVENTS.has(event)) return false;

    const now = Date.now();
    const ipHash = this.hmac("ip", clientIp || "unknown");
    if (!this.checkRateLimit(ipHash, now)) return false;

    const rawSession = String(payload.session_id ?? "").trim().slice(0, 96);
    const sessionHash = rawSession ? this.hmac("sid", rawSession) : ipHash;
    const cleanPath = String(payload.path ?? "/").trim().slice(0, 120) || "/";
    const cleanModel = String(payload.model ?? "").trim().slice(0, 64);
    const refHost = parseReferrerHost(payload.referrer);
    const utmSource = String(payload.utm_source ?? "").trim().slice(0, 64);
    const utmMedium = String(payload.utm_medium ?? "").trim().slice(0, 64);
    const utmCampaign = String(payload.utm_campaign ?? "").trim().slice(0, 64);
    const viewportW = Number.isFinite(Number(payload.viewport_w))
      ? Math.max(0, Math.min(10000, Math.round(Number(payload.viewport_w))))
      : 0;
    const device = classifyDevice(viewportW, userAgent);
    const rawTheme = String(payload.theme ?? "").trim().toLowerCase();
    const theme = rawTheme === "light" || rawTheme === "dark" || rawTheme === "system" ? rawTheme : "";
    const durationMs = Number.isFinite(Number(payload.duration_ms))
      ? Math.max(0, Math.min(600_000, Math.round(Number(payload.duration_ms))))
      : 0;

    // Strictly allowlist scalar meta keys (zero prompt text, zero PII)
    const safeMeta: Record<string, string | number | boolean> = {};
    if (payload.meta && typeof payload.meta === "object" && !Array.isArray(payload.meta)) {
      for (const [k, v] of Object.entries(payload.meta)) {
        if (!ALLOWED_META_KEYS.has(k)) continue;
        if (typeof v === "number" && Number.isFinite(v)) {
          safeMeta[k] = Math.round(v * 1000) / 1000;
        } else if (typeof v === "boolean") {
          safeMeta[k] = v;
        } else if (typeof v === "string") {
          safeMeta[k] = v.trim().slice(0, 80);
        }
      }
    }

    this.db
      .query(
        `INSERT INTO telemetry_events
         (ts, session_hash, ip_hash, event, path, model, referrer_host, utm_source, utm_medium, utm_campaign, device, viewport_w, theme, duration_ms, meta_json)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
      )
      .run(
        now,
        sessionHash,
        ipHash,
        event,
        cleanPath,
        cleanModel,
        refHost,
        utmSource,
        utmMedium,
        utmCampaign,
        device,
        viewportW,
        theme,
        durationMs,
        JSON.stringify(safeMeta)
      );
    return true;
  }

  pruneOlderThan(days = 30): number {
    const cutoff = Date.now() - Math.max(1, days) * 86400 * 1000;
    const res = this.db.query(`DELETE FROM telemetry_events WHERE ts < ?`).run(cutoff);
    return res.changes;
  }

  summarize(windowHours = 24): TelemetrySummary {
    const hours = Math.max(1, Math.min(720, Math.round(windowHours)));
    const since = Date.now() - hours * 3600 * 1000;

    const totals = this.db
      .query(
        `SELECT COUNT(*) AS events, COUNT(DISTINCT session_hash) AS sessions, COUNT(DISTINCT ip_hash) AS visitors
         FROM telemetry_events WHERE ts >= ?`
      )
      .get(since) as { events: number; sessions: number; visitors: number } | null;

    const eventRows = this.db
      .query(`SELECT event, COUNT(*) AS count FROM telemetry_events WHERE ts >= ? GROUP BY event ORDER BY count DESC LIMIT 20`)
      .all(since) as Array<{ event: string; count: number }>;

    const countByEvent = new Map(eventRows.map((r) => [r.event, r.count]));

    const pathRows = this.db
      .query(`SELECT path, COUNT(*) AS count FROM telemetry_events WHERE ts >= ? GROUP BY path ORDER BY count DESC LIMIT 15`)
      .all(since) as Array<{ path: string; count: number }>;

    const modelRows = this.db
      .query(`SELECT model, COUNT(*) AS count FROM telemetry_events WHERE ts >= ? AND model != '' GROUP BY model ORDER BY count DESC LIMIT 15`)
      .all(since) as Array<{ model: string; count: number }>;

    const refRows = this.db
      .query(`SELECT referrer_host AS host, COUNT(*) AS count FROM telemetry_events WHERE ts >= ? GROUP BY referrer_host ORDER BY count DESC LIMIT 15`)
      .all(since) as Array<{ host: string; count: number }>;

    const utmRows = this.db
      .query(`SELECT utm_source AS source, COUNT(*) AS count FROM telemetry_events WHERE ts >= ? AND utm_source != '' GROUP BY utm_source ORDER BY count DESC LIMIT 15`)
      .all(since) as Array<{ source: string; count: number }>;

    const deviceRows = this.db
      .query(`SELECT device, COUNT(*) AS count FROM telemetry_events WHERE ts >= ? GROUP BY device ORDER BY count DESC`)
      .all(since) as Array<{ device: string; count: number }>;

    const themeRows = this.db
      .query(`SELECT theme, COUNT(*) AS count FROM telemetry_events WHERE ts >= ? AND theme != '' GROUP BY theme ORDER BY count DESC`)
      .all(since) as Array<{ theme: string; count: number }>;

    const vitalsRows = this.db
      .query(`SELECT meta_json FROM telemetry_events WHERE ts >= ? AND event = 'web_vitals' ORDER BY ts DESC LIMIT 1000`)
      .all(since) as Array<{ meta_json: string }>;

    const lcpVals: number[] = [];
    const fcpVals: number[] = [];
    const clsVals: number[] = [];
    for (const row of vitalsRows) {
      try {
        const m = JSON.parse(row.meta_json) as Record<string, unknown>;
        if (typeof m.lcp_ms === "number" && m.lcp_ms > 0) lcpVals.push(m.lcp_ms);
        if (typeof m.fcp_ms === "number" && m.fcp_ms > 0) fcpVals.push(m.fcp_ms);
        if (typeof m.cls === "number" && m.cls >= 0) clsVals.push(m.cls);
      } catch {
        // ignore malformed row
      }
    }
    lcpVals.sort((a, b) => a - b);
    fcpVals.sort((a, b) => a - b);
    clsVals.sort((a, b) => a - b);

    const hourlyRows = this.db
      .query(
        `SELECT strftime('%Y-%m-%d %H:00', ts / 1000, 'unixepoch') AS hour,
                COUNT(*) AS events,
                COUNT(DISTINCT session_hash) AS sessions
         FROM telemetry_events
         WHERE ts >= ?
         GROUP BY hour
         ORDER BY hour ASC`
      )
      .all(since) as Array<{ hour: string; events: number; sessions: number }>;

    return {
      windowHours: hours,
      totalEvents: totals?.events ?? 0,
      uniqueSessions: totals?.sessions ?? 0,
      uniqueVisitors: totals?.visitors ?? 0,
      funnel: {
        landingViews: countByEvent.get("landing_view") ?? 0,
        composerSubmits: countByEvent.get("hero_composer_submit") ?? 0,
        enterWorkbenchClicks:
          (countByEvent.get("cta_enter_workbench") ?? 0) + (countByEvent.get("showcase_remix_click") ?? 0),
        trialSessionsInit: countByEvent.get("trial_session_init") ?? 0,
        generationsStarted: countByEvent.get("generation_start") ?? 0,
        generationsCompleted: countByEvent.get("generation_complete") ?? 0,
      },
      webVitals: {
        samples: vitalsRows.length,
        lcpP50Ms: percentile(lcpVals, 0.5),
        lcpP75Ms: percentile(lcpVals, 0.75),
        fcpP50Ms: percentile(fcpVals, 0.5),
        clsP75: percentile(clsVals, 0.75),
      },
      topEvents: eventRows,
      topPaths: pathRows,
      topModels: modelRows,
      topReferrers: refRows,
      utmSources: utmRows,
      devices: deviceRows,
      themes: themeRows,
      hourlySeries: hourlyRows,
    };
  }
}
