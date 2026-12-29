import { useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Activity,
  BarChart3,
  Cpu,
  PauseCircle,
  PlayCircle,
  RefreshCw,
  Terminal,
  Trash2,
} from "lucide-react";
import { adminApi } from "../api/adminApi";

export function NodesPage() {
  const qc = useQueryClient();
  const [tab, setTab] = useState<"nodes" | "analytics" | "logs">("nodes");
  const [range, setRange] = useState<"7d" | "30d" | "90d" | "all">("30d");
  const [logLevel, setLogLevel] = useState<"" | "info" | "warn" | "error">("");
  const [busyWorker, setBusyWorker] = useState<string | null>(null);

  const clusterQuery = useQuery({
    queryKey: ["cluster-workers"],
    queryFn: () => adminApi.getClusterWorkers(),
    refetchInterval: 8_000,
  });

  const dashboardQuery = useQuery({
    queryKey: ["dashboard", range],
    queryFn: () => adminApi.getDashboard({ granularity: "day", range }),
    enabled: tab === "analytics",
  });

  const logsQuery = useQuery({
    queryKey: ["logs-recent", logLevel],
    queryFn: () => adminApi.getRecentLogs(200, logLevel || undefined),
    enabled: tab === "logs",
    refetchInterval: tab === "logs" ? 5_000 : false,
  });

  const runAction = async (workerId: string, action: "unload" | "drain" | "reconnect", body?: Record<string, unknown>) => {
    setBusyWorker(workerId);
    try {
      await adminApi.workerAction(workerId, action, body);
      void qc.invalidateQueries({ queryKey: ["cluster-workers"] });
      void qc.invalidateQueries({ queryKey: ["health"] });
    } finally {
      setBusyWorker(null);
    }
  };

  const cluster = clusterQuery.data;
  const dash = dashboardQuery.data;

  return (
    <div className="flex min-h-0 flex-1 flex-col overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--border-hairline)] bg-[var(--bg-panel)] px-4 py-2.5">
        <div className="flex items-center gap-2">
          <Activity className="h-4 w-4 text-[var(--accent)]" />
          <div className="inline-flex rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-0.5 text-xs">
            {(
              [
                { id: "nodes", label: "GPU 算力节点", icon: <Cpu className="h-3.5 w-3.5" /> },
                { id: "analytics", label: "效能统计看板", icon: <BarChart3 className="h-3.5 w-3.5" /> },
                { id: "logs", label: "实时系统日志", icon: <Terminal className="h-3.5 w-3.5" /> },
              ] as const
            ).map((t) => (
              <button
                key={t.id}
                type="button"
                onClick={() => setTab(t.id)}
                className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1 font-medium transition-colors ${
                  tab === t.id ? "bg-[var(--accent)] text-white" : "text-[var(--ink-secondary)]"
                }`}
              >
                {t.icon}
                {t.label}
              </button>
            ))}
          </div>
        </div>

        <button
          type="button"
          onClick={() => void adminApi.unloadVram().then(() => void qc.invalidateQueries({ queryKey: ["cluster-workers"] }))}
          className="inline-flex items-center gap-1.5 rounded-md border border-[var(--border-strong)] bg-[var(--bg-surface)] px-3 py-1.5 text-xs font-medium text-[var(--ink-primary)] hover:border-[var(--warn)] hover:text-[var(--warn)]"
        >
          <Trash2 className="h-3.5 w-3.5" />
          全部节点释放显存
        </button>
      </div>

      <div className="min-h-0 flex-1 overflow-y-auto p-4">
        {tab === "nodes" && (
          <div className="mx-auto max-w-6xl space-y-4">
            {/* Cluster Summary KPIs */}
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
              {[
                { label: "在线节点", val: `${cluster?.onlineWorkers ?? 0} 台`, accent: "text-[var(--ok)]" },
                { label: "可调度 GPU", val: `${cluster?.activeSchedulableWorkers ?? 0} 台`, accent: "text-[var(--accent)]" },
                { label: "累计完成任务", val: String(cluster?.totalCompletedJobs ?? 0), accent: "text-[var(--ink-primary)]" },
                { label: "累计生成作品", val: String(cluster?.totalImages ?? 0), accent: "text-[var(--ink-primary)]" },
              ].map((kpi) => (
                <div
                  key={kpi.label}
                  className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-3.5"
                >
                  <div className="text-[11px] text-[var(--ink-muted)]">{kpi.label}</div>
                  <div className={`font-mono-num mt-1 text-xl font-semibold ${kpi.accent}`}>{kpi.val}</div>
                </div>
              ))}
            </div>

            {/* Worker Cards */}
            {(cluster?.workers ?? []).length === 0 ? (
              <div className="rounded-xl border border-dashed border-[var(--border-strong)] py-12 text-center text-xs text-[var(--ink-muted)]">
                暂无在线 GPU Worker 节点。请检查 Worker 是否连接至 <code className="font-mono-num">{cluster?.gatewayWsUrl}</code>。
              </div>
            ) : (
              <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
                {(cluster?.workers ?? []).map((w) => {
                  const vramPct =
                    w.vramTotalMb && w.vramUsedMb ? Math.min(100, Math.round((w.vramUsedMb / w.vramTotalMb) * 100)) : null;
                  const busy = busyWorker === w.workerId;
                  return (
                    <div
                      key={w.workerId}
                      className="flex flex-col justify-between gap-3 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-4"
                    >
                      <div className="space-y-2.5">
                        <div className="flex items-start justify-between gap-2">
                          <div>
                            <div className="flex items-center gap-2">
                              <span
                                className={`h-2 w-2 rounded-full ${
                                  w.draining
                                    ? "bg-[var(--warn)]"
                                    : w.state === "online"
                                      ? "bg-[var(--ok)]"
                                      : "bg-[var(--danger)]"
                                }`}
                              />
                              <span className="font-mono-num text-sm font-semibold text-[var(--ink-primary)]">
                                {w.workerId}
                              </span>
                              {w.draining && (
                                <span className="rounded bg-[var(--warn-soft)] px-1.5 py-0.5 text-[10px] font-semibold text-[var(--warn)]">
                                  暂停接单
                                </span>
                              )}
                            </div>
                            <p className="mt-0.5 text-xs text-[var(--ink-secondary)]">
                              {w.gpuName || "Vulkan GPU"} · {w.platform}/{w.arch}
                            </p>
                          </div>
                          <span className="font-mono-num rounded bg-[var(--bg-surface)] px-2 py-0.5 text-[11px] text-[var(--ink-secondary)]">
                            RTT {w.rttMs ?? 0}ms
                          </span>
                        </div>

                        {vramPct !== null && (
                          <div className="space-y-1">
                            <div className="flex justify-between font-mono-num text-[11px] text-[var(--ink-secondary)]">
                              <span>显存占用</span>
                              <span>
                                {Math.round(w.vramUsedMb ?? 0)} / {Math.round(w.vramTotalMb ?? 0)} MiB ({vramPct}%)
                              </span>
                            </div>
                            <div className="h-1.5 overflow-hidden rounded-full bg-[var(--bg-surface)]">
                              <div
                                className={`h-full rounded-full ${vramPct > 88 ? "bg-[var(--warn)]" : "bg-[var(--accent)]"}`}
                                style={{ width: `${vramPct}%` }}
                              />
                            </div>
                          </div>
                        )}

                        <div className="flex flex-wrap gap-1">
                          {(w.roles ?? []).map((r) => (
                            <span
                              key={r}
                              className="font-mono-num rounded bg-[var(--accent-soft)] px-1.5 py-0.5 text-[10px] font-medium text-[var(--accent)]"
                            >
                              role:{r}
                            </span>
                          ))}
                          {(w.presets ?? []).map((p) => (
                            <span
                              key={p}
                              className={`font-mono-num rounded px-1.5 py-0.5 text-[10px] ${
                                w.activeModelId === p
                                  ? "bg-[var(--ok-soft)] font-semibold text-[var(--ok)]"
                                  : "bg-[var(--bg-surface)] text-[var(--ink-secondary)]"
                              }`}
                            >
                              {p}
                            </span>
                          ))}
                        </div>

                        <div className="grid grid-cols-3 gap-2 rounded-lg bg-[var(--bg-surface)] p-2 font-mono-num text-[11px]">
                          <div>
                            <div className="text-[10px] text-[var(--ink-muted)]">完成 / 失败</div>
                            <div>
                              {w.completedJobs ?? 0} / <span className="text-[var(--danger)]">{w.failedJobs ?? 0}</span>
                            </div>
                          </div>
                          <div>
                            <div className="text-[10px] text-[var(--ink-muted)]">均耗时</div>
                            <div>{w.avgJobMs ? `${(w.avgJobMs / 1000).toFixed(1)}s` : "-"}</div>
                          </div>
                          <div>
                            <div className="text-[10px] text-[var(--ink-muted)]">排队数</div>
                            <div>{w.queuedJobs ?? 0}</div>
                          </div>
                        </div>
                      </div>

                      {cluster?.role === "gateway" && (
                        <div className="flex flex-wrap items-center gap-1.5 border-t border-[var(--border-hairline)] pt-2.5 text-xs">
                          <button
                            type="button"
                            disabled={busy}
                            onClick={() => void runAction(w.workerId, "drain", { draining: !w.draining })}
                            className="inline-flex items-center gap-1 rounded-md border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2.5 py-1 text-[11px] font-medium hover:border-[var(--accent)]"
                          >
                            {w.draining ? <PlayCircle className="h-3.5 w-3.5 text-[var(--ok)]" /> : <PauseCircle className="h-3.5 w-3.5 text-[var(--warn)]" />}
                            {w.draining ? "恢复接单" : "暂停接单"}
                          </button>
                          <button
                            type="button"
                            disabled={busy}
                            onClick={() => void runAction(w.workerId, "unload")}
                            className="inline-flex items-center gap-1 rounded-md border border-[var(--border-hairline)] px-2.5 py-1 text-[11px] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                            卸载显存
                          </button>
                          <button
                            type="button"
                            disabled={busy}
                            onClick={() => void runAction(w.workerId, "reconnect")}
                            className="inline-flex items-center gap-1 rounded-md border border-[var(--border-hairline)] px-2.5 py-1 text-[11px] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                          >
                            <RefreshCw className="h-3.5 w-3.5" />
                            重连会话
                          </button>
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        )}

        {tab === "analytics" && (
          <div className="mx-auto max-w-6xl space-y-4">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold">集群生图效能与 DeepSeek 成本统计</h2>
              <div className="inline-flex rounded-md border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-0.5 text-xs">
                {(["7d", "30d", "90d", "all"] as const).map((r) => (
                  <button
                    key={r}
                    type="button"
                    onClick={() => setRange(r)}
                    className={`rounded px-2.5 py-1 font-mono-num text-[11px] ${
                      range === r ? "bg-[var(--accent)] text-white" : "text-[var(--ink-secondary)]"
                    }`}
                  >
                    {r}
                  </button>
                ))}
              </div>
            </div>

            {dash && (
              <>
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                  <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-3.5">
                    <div className="text-[11px] text-[var(--ink-muted)]">任务成功率</div>
                    <div className="font-mono-num mt-1 text-xl font-semibold text-[var(--ok)]">
                      {dash.summary.successRate}%
                    </div>
                    <div className="font-mono-num text-[10px] text-[var(--ink-muted)]">
                      {dash.summary.doneJobs} / {dash.summary.totalJobs} 任务
                    </div>
                  </div>
                  <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-3.5">
                    <div className="text-[11px] text-[var(--ink-muted)]">P50 / P95 推理耗时</div>
                    <div className="font-mono-num mt-1 text-xl font-semibold">
                      {(dash.summary.p50WallMs / 1000).toFixed(1)}s / {(dash.summary.p95WallMs / 1000).toFixed(1)}s
                    </div>
                    <div className="font-mono-num text-[10px] text-[var(--ink-muted)]">
                      TE {(dash.summary.stageAvgs.textEncoderMs / 1000).toFixed(1)}s · DiT{" "}
                      {(dash.summary.stageAvgs.transformerMs / 1000).toFixed(1)}s
                    </div>
                  </div>
                  <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-3.5">
                    <div className="text-[11px] text-[var(--ink-muted)]">总产出图像</div>
                    <div className="font-mono-num mt-1 text-xl font-semibold text-[var(--accent)]">
                      {dash.summary.totalImages}
                    </div>
                    <div className="font-mono-num text-[10px] text-[var(--ink-muted)]">
                      T2I {dash.summary.t2iImages} · Edit {dash.summary.editImages} · Cutout {dash.summary.cutoutCount}
                    </div>
                  </div>
                  <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-3.5">
                    <div className="text-[11px] text-[var(--ink-muted)]">DeepSeek 润色消耗</div>
                    <div className="font-mono-num mt-1 text-xl font-semibold">
                      ¥{dash.summary.optimizer.totalCostCny.toFixed(3)}
                    </div>
                    <div className="font-mono-num text-[10px] text-[var(--ink-muted)]">
                      {dash.summary.optimizer.totalCalls} 次 · {Math.round(dash.summary.optimizer.totalTokens / 1000)}k tok
                    </div>
                  </div>
                </div>

                {/* Daily Throughput Bar Chart */}
                <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-4">
                  <div className="mb-3 text-xs font-semibold text-[var(--ink-secondary)]">每日出图趋势</div>
                  {dash.series.length === 0 ? (
                    <p className="py-8 text-center text-xs text-[var(--ink-muted)]">暂无统计区间数据</p>
                  ) : (
                    <div className="flex h-40 items-end gap-1.5 overflow-x-auto pt-4">
                      {(() => {
                        const maxVal = Math.max(1, ...dash.series.map((s) => s.images));
                        return dash.series.map((pt) => (
                          <div key={pt.bucket} className="flex min-w-[28px] flex-1 flex-col items-center gap-1">
                            <span className="font-mono-num text-[9px] text-[var(--ink-muted)]">
                              {pt.images > 0 ? pt.images : ""}
                            </span>
                            <div
                              className="w-full max-w-[28px] rounded-t bg-[var(--accent)]/85 transition-all hover:bg-[var(--accent)]"
                              style={{ height: `${Math.max(4, Math.round((pt.images / maxVal) * 100))}px` }}
                              title={`${pt.bucket}: ${pt.images} 张 / ${pt.jobs} 任务`}
                            />
                            <span className="font-mono-num text-[9px] text-[var(--ink-muted)]">
                              {pt.bucket.slice(-5)}
                            </span>
                          </div>
                        ));
                      })()}
                    </div>
                  )}
                </div>

                {/* Model Breakdown */}
                <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-4">
                  <div className="mb-2 text-xs font-semibold text-[var(--ink-secondary)]">模型调用分布</div>
                  <div className="space-y-2">
                    {dash.models.map((m) => (
                      <div key={m.model} className="flex items-center justify-between text-xs">
                        <span className="font-mono-num font-medium">{m.model}</span>
                        <span className="font-mono-num text-[var(--ink-secondary)]">
                          {m.images} 图 · {m.jobs} 任务 · 均耗时 {(m.avgInferMs / 1000).toFixed(1)}s
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              </>
            )}
          </div>
        )}

        {tab === "logs" && (
          <div className="mx-auto max-w-6xl space-y-3 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-3.5">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-hairline)] pb-2.5 text-xs">
              <div className="flex items-center gap-2">
                <span className="font-semibold text-[var(--ink-primary)]">实时系统日志</span>
                {logsQuery.data?.file && (
                  <span className="font-mono-num rounded bg-[var(--bg-surface)] px-2 py-0.5 text-[11px] text-[var(--ink-muted)]">
                    {logsQuery.data.file}
                  </span>
                )}
              </div>
              <div className="flex items-center gap-1.5">
                {(
                  [
                    { id: "", label: "全部" },
                    { id: "info", label: "INFO+" },
                    { id: "warn", label: "WARN+" },
                    { id: "error", label: "ERROR" },
                  ] as const
                ).map((lv) => (
                  <button
                    key={lv.id || "all"}
                    type="button"
                    onClick={() => setLogLevel(lv.id)}
                    className={`rounded-md px-2.5 py-1 text-[11px] font-medium ${
                      logLevel === lv.id
                        ? "bg-[var(--accent)] text-white"
                        : "border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)]"
                    }`}
                  >
                    {lv.label}
                  </button>
                ))}
                <button
                  type="button"
                  onClick={() => void logsQuery.refetch()}
                  className="inline-flex items-center gap-1 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1 text-[11px] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                >
                  <RefreshCw className={`h-3 w-3 ${logsQuery.isFetching ? "animate-spin" : ""}`} />
                  刷新
                </button>
              </div>
            </div>
            {logsQuery.isError && (
              <div className="rounded-lg border border-[var(--danger)]/40 bg-[var(--danger-soft)] px-3 py-2 text-xs text-[var(--danger)]">
                加载日志失败：{logsQuery.error instanceof Error ? logsQuery.error.message : String(logsQuery.error)}
              </div>
            )}
            <div className="max-h-[70vh] space-y-1 overflow-auto font-mono-num text-[11px]">
              {(logsQuery.data?.items ?? []).length === 0 ? (
                <p className="py-8 text-center text-[var(--ink-muted)]">
                  {logsQuery.isLoading ? "加载系统日志中…" : "暂无最近日志"}
                </p>
              ) : (
                (logsQuery.data?.items ?? []).map((entry, idx) => (
                  <div
                    key={`${entry.tsMs ?? idx}-${idx}`}
                    className="flex gap-2 border-b border-[var(--border-hairline)]/50 py-1 last:border-none"
                  >
                    <span className="shrink-0 text-[var(--ink-muted)]">{entry.ts?.slice(11, 19) ?? ""}</span>
                    <span
                      className={`w-12 shrink-0 font-semibold ${
                        entry.level === "error"
                          ? "text-[var(--danger)]"
                          : entry.level === "warn"
                            ? "text-[var(--warn)]"
                            : "text-[var(--accent)]"
                      }`}
                    >
                      {(entry.level ?? "info").toUpperCase()}
                    </span>
                    <span className="shrink-0 text-[var(--ink-secondary)]">
                      [{entry.tag ?? entry.scope ?? entry.source ?? "app"}]
                    </span>
                    <span className="break-all text-[var(--ink-primary)]">{entry.msg ?? JSON.stringify(entry)}</span>
                  </div>
                ))
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
