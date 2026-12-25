import { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { BookOpen, Check, Copy, Download, Search } from "lucide-react";
import { api } from "../api/client";

export function DocsPage() {
  const [query, setQuery] = useState("");
  const [copiedId, setCopiedId] = useState<string | null>(null);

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
    void navigator.clipboard.writeText(text);
    setCopiedId(id);
    setTimeout(() => setCopiedId(null), 1400);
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

  return (
    <div className="min-h-0 flex-1 overflow-y-auto p-4">
      <div className="mx-auto max-w-5xl space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <BookOpen className="h-4 w-4 text-[var(--accent)]" />
            <div>
              <h1 className="text-sm font-semibold text-[var(--ink-primary)]">OpenAPI 3.1 开发者文档与 Agent 接入指南</h1>
              <p className="text-xs text-[var(--ink-secondary)]">
                OpenAI Images 兼容接口 + LoRA 选型指南 + Kandinsky-SR ×1/×2/×4 + H3 音画视频 + Qwen3-TTS。
              </p>
            </div>
          </div>
          <a
            href="/openapi.json"
            download="openapi.json"
            className="inline-flex items-center gap-1.5 rounded-md border border-[var(--border-strong)] bg-[var(--bg-panel)] px-3 py-1.5 text-xs font-medium text-[var(--ink-primary)] hover:border-[var(--accent)]"
          >
            <Download className="h-3.5 w-3.5" />
            导出 OpenAPI JSON
          </a>
        </div>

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
            {endpoints.map((ep) => (
              <div
                key={`${ep.method}:${ep.path}`}
                className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3"
              >
                <div className="flex flex-wrap items-center gap-2">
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
                {ep.description && (
                  <p className="mt-1.5 whitespace-pre-wrap text-[11px] leading-relaxed text-[var(--ink-muted)]">
                    {ep.description}
                  </p>
                )}
              </div>
            ))}
          </div>
        </section>
      </div>
    </div>
  );
}
