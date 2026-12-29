import { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { BookOpen, Check, ChevronDown, ChevronUp, Copy, Download, Play, Search } from "lucide-react";
import { api, resolveMediaUrl } from "../api/client";
import { copyText as copyToClipboard } from "../lib/clipboard";
import { showToast } from "../stores/toastStore";

interface TryResult {
  loading: boolean;
  status?: number;
  ms?: number;
  body?: string;
  open: boolean;
}

export function DocsPage() {
  const [query, setQuery] = useState("");
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [tryResults, setTryResults] = useState<Record<string, TryResult>>({});

  const specQuery = useQuery({
    queryKey: ["openapi-spec"],
    queryFn: () => api.getOpenApiSpec(),
    staleTime: 60_000,
  });

  const lorasQuery = useQuery({
    queryKey: ["loras-guide"],
    queryFn: () => api.getLorasGuide(),
    staleTime: 60_000,
  });

  const endpoints = useMemo(() => {
    const paths = (specQuery.data?.paths ?? {}) as Record<
      string,
      Record<string, { summary?: string; description?: string; tags?: string[] }>
    >;
    const list: Array<{ method: string; path: string; summary: string; description: string }> = [];
    for (const [p, methods] of Object.entries(paths)) {
      for (const [m, info] of Object.entries(methods)) {
        list.push({
          method: m.toUpperCase(),
          path: p,
          summary: info.summary || "",
          description: info.description || "",
        });
      }
    }
    const q = query.trim().toLowerCase();
    if (!q) return list;
    return list.filter(
      (e) =>
        e.path.toLowerCase().includes(q) ||
        e.summary.toLowerCase().includes(q) ||
        e.description.toLowerCase().includes(q)
    );
  }, [specQuery.data, query]);

  const origin = typeof window !== "undefined" ? window.location.origin : "http://127.0.0.1:8787";

  const copyText = (id: string, text: string) => {
    void copyToClipboard(text).then((ok) => {
      if (ok) {
        setCopiedId(id);
        showToast("已复制到剪贴板", "ok", 1800);
        setTimeout(() => setCopiedId(null), 1400);
      } else {
        showToast("复制失败，请手动选中复制", "warn", 2000);
      }
    });
  };

  const runLiveTry = async (key: string, path: string) => {
    setTryResults((prev) => ({ ...prev, [key]: { loading: true, open: true } }));
    const t0 = performance.now();
    try {
      const res = await fetch(resolveMediaUrl(path), { credentials: "include" });
      const ms = Math.round(performance.now() - t0);
      const raw = await res.text();
      let formatted = raw;
      try {
        formatted = JSON.stringify(JSON.parse(raw), null, 2);
      } catch {
        // plain text response (e.g., SSE or HTML)
      }
      if (formatted.length > 12_000) {
        formatted = `${formatted.slice(0, 12_000)}\n…（响应较长，已截断显示前 12KB）`;
      }
      setTryResults((prev) => ({
        ...prev,
        [key]: { loading: false, status: res.status, ms, body: formatted, open: true },
      }));
    } catch (err) {
      const ms = Math.round(performance.now() - t0);
      setTryResults((prev) => ({
        ...prev,
        [key]: {
          loading: false,
          status: 0,
          ms,
          body: err instanceof Error ? err.message : String(err),
          open: true,
        },
      }));
    }
  };

  const quickCurl = `curl -X POST ${origin}/v1/images/generations \\
  -H "Authorization: Bearer sk-your-key" \\
  -H "Content-Type: application/json" \\
  -d '{
    "model": "qwen-image-2.1-turbo",
    "prompt": "清晨窗边自然光人像摄影",
    "aspect_ratio": "3:4",
    "resolution": "1K",
    "lora_path": "lenovo.safetensors",
    "lora_scale": 0.85,
    "sr_scale": 2,
    "sr_creativity": 4,
    "response_format": "url"
  }'`;

  const hasPublicTrial = Boolean(
    (typeof __PUBLIC_BUILD__ !== "undefined" && __PUBLIC_BUILD__) ||
      ((specQuery.data?.paths as Record<string, unknown> | undefined)?.["/v1/trial/register"])
  );

  const agentTrialSnippet = `# 1. 获取 PoW 挑战（免 API Key）
# 2. 计算 SHA-256(salt + ":" + nonce) 满足 difficulty_bits 个前导 0 位
# 3. 提交 POST /v1/trial/register 领取临时 sk-trial-... Key
curl -s ${origin}/llms.txt`;

  return (
    <div className="min-h-0 flex-1 overflow-y-auto p-4">
      <div className="mx-auto max-w-5xl space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <BookOpen className="h-4 w-4 text-[var(--accent)]" />
            <div>
              <h1 className="text-sm font-semibold text-[var(--ink-primary)]">OpenAPI 3.1 开发者文档与 Agent 接入指南</h1>
              <p className="text-xs text-[var(--ink-secondary)]">
                OpenAI Images 兼容接口 + LoRA 选型指南 + Kandinsky-SR ×1/×2 + H3 音画视频 + Qwen3-TTS。
              </p>
            </div>
          </div>
          <div className="flex items-center gap-2">
            {hasPublicTrial && (
              <a
                href="/llms.txt"
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1.5 rounded-md border border-[var(--accent-border)] bg-[var(--accent-soft)] px-3 py-1.5 text-xs font-medium text-[var(--accent)] hover:bg-[var(--accent)] hover:text-white"
              >
                查看 llms.txt
              </a>
            )}
            <a
              href="/openapi.json"
              download="openapi.json"
              className="inline-flex items-center gap-1.5 rounded-md border border-[var(--border-strong)] bg-[var(--bg-panel)] px-3 py-1.5 text-xs font-medium text-[var(--ink-primary)] hover:border-[var(--accent)]"
            >
              <Download className="h-3.5 w-3.5" />
              导出 OpenAPI JSON
            </a>
          </div>
        </div>

        {hasPublicTrial && (
          <section className="space-y-2 rounded-xl border border-[var(--accent-border)] bg-[var(--accent-soft)]/40 p-4">
            <div className="flex items-center justify-between text-xs">
              <span className="font-semibold text-[var(--ink-primary)]">
                AI Agent 免 API Key 公开试用注册（PoW 防刷 · 严格租户隔离）
              </span>
              <button
                type="button"
                onClick={() => copyText("agent-trial", agentTrialSnippet)}
                className="inline-flex items-center gap-1 rounded border border-[var(--accent-border)] bg-[var(--bg-panel)] px-2 py-0.5 text-[11px] text-[var(--accent)] hover:bg-[var(--accent)] hover:text-white"
              >
                {copiedId === "agent-trial" ? <Check className="h-3 w-3 text-[var(--ok)]" /> : <Copy className="h-3 w-3" />}
                复制
              </button>
            </div>
            <pre className="overflow-x-auto rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-stage)] p-3 font-mono-num text-[11px] leading-relaxed text-[var(--ink-primary)]">
              {agentTrialSnippet}
            </pre>
          </section>
        )}

        {/* Quick Start cURL */}
        <section className="space-y-2 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-4">
          <div className="flex items-center justify-between text-xs">
            <span className="font-semibold text-[var(--ink-primary)]">一行示例：生图 + LoRA + Kandinsky-SR ×2 串联直出</span>
            <button
              type="button"
              onClick={() => copyText("quick-curl", quickCurl)}
              className="inline-flex items-center gap-1 rounded border border-[var(--border-hairline)] px-2 py-0.5 text-[11px] text-[var(--ink-secondary)] hover:text-[var(--accent)]"
            >
              {copiedId === "quick-curl" ? <Check className="h-3 w-3 text-[var(--ok)]" /> : <Copy className="h-3 w-3" />}
              复制
            </button>
          </div>
          <pre className="overflow-x-auto rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-stage)] p-3 font-mono-num text-[11px] leading-relaxed text-[var(--ink-primary)]">
            {quickCurl}
          </pre>
        </section>

        {/* Live LoRA & Kandinsky-SR Agent Selection Guide */}
        {lorasQuery.data?.selection_guide && (
          <section className="space-y-2 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-4">
            <h2 className="text-xs font-semibold text-[var(--ink-primary)]">实时在线 LoRA 选型指南（/v1/loras）</h2>
            <pre className="max-h-56 overflow-auto whitespace-pre-wrap rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3 font-mono-num text-[11px] leading-relaxed text-[var(--ink-secondary)]">
              {lorasQuery.data.selection_guide}
            </pre>
          </section>
        )}

        {/* Searchable Endpoints Catalog */}
        <section className="space-y-3 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-xs font-semibold text-[var(--ink-primary)]">
              接口目录 ({endpoints.length})
            </h2>
            <div className="relative w-64">
              <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--ink-muted)]" />
              <input
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="筛选接口路径或说明…"
                className="w-full rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] py-1 pl-8 pr-2.5 text-xs"
              />
            </div>
          </div>

          <div className="space-y-2">
            {endpoints.map((ep) => {
              const key = `${ep.method}:${ep.path}`;
              const canTry = ep.method === "GET" && !ep.path.includes("{") && !ep.path.includes("events");
              const res = tryResults[key];
              return (
                <div
                  key={key}
                  className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex min-w-0 flex-wrap items-center gap-2">
                      <span
                        className={`font-mono-num rounded px-1.5 py-0.5 text-[10px] font-bold ${
                          ep.method === "POST"
                            ? "bg-[var(--accent)] text-white"
                            : ep.method === "DELETE"
                              ? "bg-[var(--danger-soft)] text-[var(--danger)]"
                              : "bg-[var(--ok-soft)] text-[var(--ok)]"
                        }`}
                      >
                        {ep.method}
                      </span>
                      <code className="font-mono-num text-xs font-semibold text-[var(--ink-primary)]">
                        {ep.path}
                      </code>
                      <span className="text-xs text-[var(--ink-secondary)]">{ep.summary}</span>
                    </div>
                    {canTry && (
                      <div className="flex items-center gap-1.5">
                        <button
                          type="button"
                          disabled={res?.loading}
                          onClick={() => void runLiveTry(key, ep.path)}
                          className="inline-flex items-center gap-1 rounded-md border border-[var(--accent-border)] bg-[var(--accent-soft)] px-2.5 py-1 text-[11px] font-medium text-[var(--accent)] hover:bg-[var(--accent)] hover:text-white disabled:opacity-50"
                        >
                          <Play className="h-3 w-3 fill-current" />
                          {res?.loading ? "请求中…" : "在线试调"}
                        </button>
                        {res && !res.loading && (
                          <button
                            type="button"
                            onClick={() =>
                              setTryResults((prev) => ({
                                ...prev,
                                [key]: { ...prev[key], open: !prev[key].open },
                              }))
                            }
                            aria-label="展开或收起响应结果"
                            className="rounded border border-[var(--border-hairline)] p-1 text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)]"
                          >
                            {res.open ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
                          </button>
                        )}
                      </div>
                    )}
                  </div>
                  {ep.description && (
                    <p className="mt-1.5 whitespace-pre-wrap text-[11px] leading-relaxed text-[var(--ink-muted)]">
                      {ep.description}
                    </p>
                  )}
                  {res && res.open && (
                    <div className="mt-2.5 space-y-1.5 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-stage)] p-2.5">
                      <div className="flex items-center justify-between font-mono-num text-[11px]">
                        <span
                          className={
                            res.status && res.status >= 200 && res.status < 300
                              ? "font-semibold text-[var(--ok)]"
                              : "font-semibold text-[var(--danger)]"
                          }
                        >
                          {res.loading ? "正在调用实时接口…" : `HTTP ${res.status ?? "ERR"} · ${res.ms ?? 0}ms`}
                        </span>
                        {res.body && (
                          <button
                            type="button"
                            onClick={() => copyText(`try-${key}`, res.body!)}
                            className="inline-flex items-center gap-1 text-[var(--ink-secondary)] hover:text-[var(--accent)]"
                          >
                            <Copy className="h-3 w-3" />
                            复制 JSON
                          </button>
                        )}
                      </div>
                      {res.body && (
                        <pre className="max-h-64 overflow-auto font-mono-num text-[11px] leading-relaxed text-[var(--ink-primary)]">
                          {res.body}
                        </pre>
                      )}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </section>
      </div>
    </div>
  );
}
