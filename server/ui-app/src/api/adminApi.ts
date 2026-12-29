import type { ClusterWorkersResponse, DashboardResponse, LoraOverrideRecord, SettingsResponse } from "./types";
import { requestJson } from "./client";

/**
 * Admin-only cluster, node telemetry, logs, and global system settings APIs.
 * Kept strictly separate from `client.ts` so the public trial bundle (`dist-public`)
 * never imports or embeds admin endpoint paths.
 */
export const adminApi = {
  getClusterWorkers(): Promise<ClusterWorkersResponse> {
    return requestJson("/api/cluster/workers");
  },

  workerAction(
    workerId: string,
    action: "unload" | "drain" | "reconnect",
    body?: Record<string, unknown>
  ): Promise<{ ok: boolean }> {
    return requestJson(`/api/cluster/workers/${encodeURIComponent(workerId)}/${action}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body ?? {}),
    });
  },

  getDashboard(params?: {
    granularity?: "day" | "week" | "month";
    range?: "7d" | "30d" | "90d" | "all";
  }): Promise<DashboardResponse> {
    const sp = new URLSearchParams();
    if (params?.granularity) sp.set("granularity", params.granularity);
    if (params?.range) sp.set("range", params.range);
    const qs = sp.toString();
    return requestJson(`/api/dashboard${qs ? `?${qs}` : ""}`);
  },

  getRecentLogs(
    limit = 120,
    level?: "debug" | "info" | "warn" | "error"
  ): Promise<{
    file?: string;
    items: Array<{
      ts?: string;
      tsMs?: number;
      level?: string;
      source?: string;
      tag?: string;
      scope?: string;
      msg?: string;
    }>;
  }> {
    const qs = new URLSearchParams({ limit: String(limit) });
    if (level) qs.set("level", level);
    return requestJson(`/api/logs/recent?${qs.toString()}`).then((raw) => {
      if (Array.isArray(raw)) {
        return { items: raw };
      }
      if (raw && typeof raw === "object" && Array.isArray((raw as { items?: unknown }).items)) {
        return raw as {
          file?: string;
          items: Array<{
            ts?: string;
            tsMs?: number;
            level?: string;
            source?: string;
            tag?: string;
            scope?: string;
            msg?: string;
          }>;
        };
      }
      return { items: [] };
    });
  },

  getSettings(): Promise<SettingsResponse> {
    return requestJson("/api/settings");
  },

  saveSettings(payload: {
    apiKey?: string;
    clearApiKey?: boolean;
    baseUrl?: string;
    model?: string;
  }): Promise<{ ok: boolean; llm: SettingsResponse["llm"] }> {
    return requestJson("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  },

  saveLoraOverride(payload: {
    loraId: string;
    coverUrl?: string | null;
    customScale?: number | null;
    notes?: string;
    triggerWords?: string[];
  }): Promise<{ ok: boolean; item: LoraOverrideRecord }> {
    return requestJson("/api/lora-overrides", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  },

  unloadVram(): Promise<{ ok: boolean }> {
    return requestJson("/api/unload", { method: "POST" });
  },
};
