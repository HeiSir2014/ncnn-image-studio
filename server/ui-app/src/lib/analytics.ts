export interface StudioPublicRuntimeConfig {
  brandName: string;
  brandTagline: string;
  gaId: string;
  baiduId: string;
  telemetryEnabled: boolean;
}

const DEFAULT_BRAND_NAME = "NCNN AIGC Studio";
const DEFAULT_BRAND_TAGLINE = "多模型 AI 影像与音画创作工作室";

export function getPublicRuntimeConfig(): StudioPublicRuntimeConfig {
  const cfg = typeof window !== "undefined" ? window.__STUDIO_PUBLIC_CONFIG__ : undefined;
  return {
    brandName: cfg?.brandName?.trim() || DEFAULT_BRAND_NAME,
    brandTagline: cfg?.brandTagline?.trim() || DEFAULT_BRAND_TAGLINE,
    gaId: cfg?.gaId?.trim() || "",
    baiduId: cfg?.baiduId?.trim() || "",
    telemetryEnabled: cfg?.telemetryEnabled !== false,
  };
}

export function getBrandName(): string {
  return getPublicRuntimeConfig().brandName;
}

function getTelemetrySessionId(): string {
  try {
    let sid = sessionStorage.getItem("studio_sid");
    if (!sid) {
      sid =
        typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
          ? crypto.randomUUID()
          : `${Date.now()}-${Math.random().toString(16).slice(2)}`;
      sessionStorage.setItem("studio_sid", sid);
    }
    return sid;
  } catch {
    return `${Date.now()}`;
  }
}

function currentResolvedTheme(): "light" | "dark" {
  try {
    const saved = localStorage.getItem("color-scheme");
    if (saved === "light" || saved === "dark") return saved;
  } catch {
    // ignore storage errors
  }
  return typeof window !== "undefined" && window.matchMedia("(prefers-color-scheme: dark)").matches
    ? "dark"
    : "light";
}

export function trackStudioEvent(
  event: string,
  opts?: {
    path?: string;
    model?: string;
    durationMs?: number;
    meta?: Record<string, string | number | boolean>;
  }
): void {
  if (typeof window === "undefined") return;
  const cfg = getPublicRuntimeConfig();
  const path = opts?.path ?? window.location.pathname;
  try {
    if (cfg.gaId && typeof window.gtag === "function") {
      window.gtag("event", event, {
        event_category: "studio",
        page_path: path,
        model: opts?.model || undefined,
        ...(opts?.meta ?? {}),
      });
    }
    if (cfg.baiduId && Array.isArray(window._hmt)) {
      const label = opts?.model || path;
      window._hmt.push(["_trackEvent", "studio", event, label]);
    }
    if (cfg.telemetryEnabled) {
      const sp = new URLSearchParams(window.location.search);
      const payload = JSON.stringify({
        event,
        session_id: getTelemetrySessionId(),
        path,
        model: opts?.model ?? "",
        referrer: document.referrer || "",
        utm_source: sp.get("utm_source") || "",
        utm_medium: sp.get("utm_medium") || "",
        utm_campaign: sp.get("utm_campaign") || "",
        viewport_w: window.innerWidth || 0,
        theme: currentResolvedTheme(),
        duration_ms: opts?.durationMs ?? 0,
        meta: opts?.meta ?? {},
      });
      if (typeof navigator.sendBeacon === "function") {
        navigator.sendBeacon("/api/public/telemetry", new Blob([payload], { type: "text/plain" }));
      } else {
        void fetch("/api/public/telemetry", { method: "POST", body: payload, keepalive: true }).catch(() => {});
      }
    }
  } catch {
    // telemetry must never break user interaction
  }
}

export function trackStudioRouteView(routePath: string): void {
  if (typeof window === "undefined") return;
  const cfg = getPublicRuntimeConfig();
  try {
    if (cfg.gaId && typeof window.gtag === "function") {
      window.gtag("event", "page_view", { page_path: routePath });
    }
    if (cfg.baiduId && Array.isArray(window._hmt)) {
      window._hmt.push(["_trackPageview", routePath]);
    }
  } catch {
    // ignore
  }
  trackStudioEvent("route_view", { path: routePath });
}
