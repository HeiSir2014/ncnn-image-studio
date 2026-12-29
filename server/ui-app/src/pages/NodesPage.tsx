import { useEffect, useMemo, useRef, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Activity,
  AlertCircle,
  ArrowDownWideNarrow,
  ArrowUpNarrowWide,
  BarChart3,
  Check,
  Clock,
  Copy,
  Cpu,
  Pause,
  PauseCircle,
  Play,
  PlayCircle,
  RefreshCw,
  Search,
  Terminal,
  Trash2,
  X,
} from "lucide-react";
import { adminApi } from "../api/adminApi";
import { copyText } from "../lib/clipboard";
import {
  extractLogTags,
  filterAndOrderLogs,
  formatLogLineForCopy,
  formatLogsForCopy,
  formatLogTimestamp,
  getBrowserTimeZoneInfo,
  resolveLogLevel,
  resolveLogSource,
  resolveLogTag,
  type LogLevelFilter,
  type LogSortOrder,
  type LogTimeZoneMode,
} from "../lib/logViewer";
import { showToast } from "../stores/toastStore";

export function NodesPage() {
  const qc = useQueryClient();
  const [tab, setTab] = useState<"nodes" | "analytics" | "logs">("nodes");
  const [range, setRange] = useState<"7d" | "30d" | "90d" | "all">("30d");
  const [logLevel, setLogLevel] = useState<LogLevelFilter>("");
  const [logTag, setLogTag] = useState<string>("");
  const [logSearch, setLogSearch] = useState<string>("");
  const [logOrder, setLogOrder] = useState<LogSortOrder>("desc");
  const [logTimeZone, setLogTimeZone] = useState<LogTimeZoneMode>("local");
  const [logLimit, setLogLimit] = useState<200 | 500 | 1000>(200);
  const [logAutoRefresh, setLogAutoRefresh] = useState<boolean>(true);
  const [copyAllState, setCopyAllState] = useState<"idle" | "copied" | "failed">("idle");
  const [copiedRowKey, setCopiedRowKey] = useState<{ key: string; state: "copied" | "failed" } | null>(null);
  const [logStatusMessage, setLogStatusMessage] = useState<string>("");
  const [busyWorker, setBusyWorker] = useState<string | null>(null);

  const copyAllTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const copyRowTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const lastLiveMsgRef = useRef<string>("");
  const logToolbarRef = useRef<HTMLDivElement | null>(null);

  const browserTz = useMemo(() => getBrowserTimeZoneInfo(), []);

  const announceLogStatus = (msg: string) => {
    const next = msg === lastLiveMsgRef.current ? `${msg}\u00A0` : msg;
    lastLiveMsgRef.current = next;
    setLogStatusMessage(next);
  };

  useEffect(() => {
    return () => {
      if (copyAllTimerRef.current) clearTimeout(copyAllTimerRef.current);
      if (copyRowTimerRef.current) clearTimeout(copyRowTimerRef.current);
    };
  }, []);

  // Progressive roving-tabindex fallback for role="toolbar" when native focusgroup is unsupported
  useEffect(() => {
    if (tab !== "logs") return;
    const bar = logToolbarRef.current;
    if (!bar) return;
    if (typeof HTMLElement !== "undefined" && "focusGroup" in HTMLElement.prototype) return;

    const getControls = () =>
      Array.from(bar.querySelectorAll<HTMLElement>("button, select, input"));
    const initControls = getControls();
    initControls.forEach((el, i) => {
      el.tabIndex = i === 0 ? 0 : -1;
    });

    const onFocusIn = (ev: FocusEvent) => {
      const target = ev.target instanceof HTMLElement ? ev.target : null;
      if (!target) return;
      const controls = getControls();
      if (!controls.includes(target)) return;
      controls.forEach((el) => {
        el.tabIndex = el === target ? 0 : -1;
      });
    };

    const onKeyDown = (ev: KeyboardEvent) => {
      const active = document.activeElement instanceof HTMLElement ? document.activeElement : null;
      if (!active || active.tagName === "INPUT" || active.tagName === "SELECT") return;
      const controls = getControls();
      const idx = controls.indexOf(active);
      if (idx < 0) return;
      const rtl = getComputedStyle(bar).direction === "rtl";
      let nextIdx = -1;
      if (ev.key === "ArrowRight") nextIdx = (idx + (rtl ? -1 : 1) + controls.length) % controls.length;
      else if (ev.key === "ArrowLeft") nextIdx = (idx + (rtl ? 1 : -1) + controls.length) % controls.length;
      else if (ev.key === "Home") nextIdx = 0;
      else if (ev.key === "End") nextIdx = controls.length - 1;
      if (nextIdx >= 0) {
        ev.preventDefault();
        controls[nextIdx]?.focus();
      }
    };

    bar.addEventListener("focusin", onFocusIn);
    bar.addEventListener("keydown", onKeyDown);
    return () => {
      bar.removeEventListener("focusin", onFocusIn);
      bar.removeEventListener("keydown", onKeyDown);
    };
  }, [tab]);

  const clusterQuery = useQuery({
    queryKey: ["cluster-workers"],
    queryFn: () => adminApi.getClusterWorkers(),
    staleTime: 8_000,
    refetchInterval: 12_000,
    refetchIntervalInBackground: false,
    refetchOnWindowFocus: false,
  });

  const dashboardQuery = useQuery({
    queryKey: ["dashboard", range],
    queryFn: () => adminApi.getDashboard({ granularity: "day", range }),
    enabled: tab === "analytics",
    staleTime: 30_000,
    refetchOnWindowFocus: false,
  });

  const logsQuery = useQuery({
    queryKey: ["logs-recent", logLevel, logLimit],
    queryFn: () => adminApi.getRecentLogs(logLimit, logLevel || undefined),
    enabled: tab === "logs",
    refetchInterval: tab === "logs" && logAutoRefresh ? 5_000 : false,
    refetchIntervalInBackground: false,
    refetchOnWindowFocus: false,
  });

  const rawLogItems = logsQuery.data?.items ?? [];
  const availableLogTags = useMemo(() => extractLogTags(rawLogItems), [rawLogItems]);
  const filteredLogItems = useMemo(
    () =>
      filterAndOrderLogs(rawLogItems, {
        minLevel: logLevel,
        tag: logTag,
        search: logSearch,
        order: logOrder,
        timeZone: logTimeZone,
      }),
    [rawLogItems, logLevel, logTag, logSearch, logOrder, logTimeZone]
  );

  const formattedLogRows = useMemo(() => {
    const rows = filteredLogItems.map((entry, idx) => {
      const time = formatLogTimestamp(entry, logTimeZone);
      const level = resolveLogLevel(entry);
      const source = resolveLogSource(entry);
      const tag = resolveLogTag(entry);
      const key = `${entry.tsMs ?? 0}-${level}-${tag}-${idx}`;
      return { entry, time, level, source, tag, key };
    });
    const dates = new Set(rows.map((r) => r.time.date).filter(Boolean));
    return { rows, spansMultipleDates: dates.size > 1 };
  }, [filteredLogItems, logTimeZone]);

  const activeTzDisplay =
    logTimeZone === "local"
      ? browserTz.label
      : logTimeZone === "Asia/Shanghai"
        ? "Asia/Shanghai (UTC+08:00)"
        : "UTC (UTC+00:00)";

  const handleCopyFilteredLogs = async () => {
    if (filteredLogItems.length === 0) return;
    const text = formatLogsForCopy(filteredLogItems, logTimeZone);
    const ok = await copyText(text);
    if (copyAllTimerRef.current) clearTimeout(copyAllTimerRef.current);
    setCopyAllState(ok ? "copied" : "failed");
    if (ok) {
      announceLogStatus(`已复制 ${filteredLogItems.length} 条日志`);
      showToast(`已复制当前过滤后的 ${filteredLogItems.length} 条日志（${activeTzDisplay}）`, "ok", 2200);
    } else {
      announceLogStatus("复制日志失败");
      showToast("复制失败，请检查浏览器剪贴板权限", "error", 2400);
    }
    copyAllTimerRef.current = setTimeout(() => {
      setCopyAllState("idle");
      setLogStatusMessage("");
    }, 2200);
  };

  const handleCopySingleLog = async (rowKey: string, entry: (typeof filteredLogItems)[number]) => {
    const ok = await copyText(formatLogLineForCopy(entry, logTimeZone));
    if (copyRowTimerRef.current) clearTimeout(copyRowTimerRef.current);
    setCopiedRowKey({ key: rowKey, state: ok ? "copied" : "failed" });
    announceLogStatus(ok ? "已复制单条日志" : "复制失败");
    copyRowTimerRef.current = setTimeout(() => {
      setCopiedRowKey(null);
      setLogStatusMessage("");
    }, 1800);
  };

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
        <div className="no-scrollbar flex max-w-full items-center gap-2 overflow-x-auto">
          <Activity className="h-4 w-4 shrink-0 text-[var(--accent)]" />
          <div className="inline-flex shrink-0 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-0.5 text-xs">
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
                className={`inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap rounded-md px-2.5 py-1 font-medium transition-colors sm:px-3 ${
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
            {/* Header & meta strip */}
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-hairline)] pb-2.5 text-xs">
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-semibold text-[var(--ink-primary)]">实时系统日志</span>
                {logsQuery.data?.file && (
                  <span className="font-mono-num rounded bg-[var(--bg-surface)] px-2 py-0.5 text-[11px] text-[var(--ink-muted)]">
                    {logsQuery.data.file}
                  </span>
                )}
                <span className="font-mono-num inline-flex items-center gap-1 rounded bg-[var(--bg-surface)] px-2 py-0.5 text-[11px] text-[var(--ink-secondary)]">
                  <Clock className="h-3 w-3 text-[var(--accent)]" aria-hidden="true" />
                  {activeTzDisplay}
                </span>
                <span className="font-mono-num text-[11px] text-[var(--ink-muted)]">
                  显示 {filteredLogItems.length} / {rawLogItems.length} 条
                </span>
              </div>

              <div className="flex flex-wrap items-center gap-1.5">
                <button
                  type="button"
                  aria-pressed={logOrder === "desc"}
                  onClick={() => setLogOrder((prev) => (prev === "desc" ? "asc" : "desc"))}
                  title={logOrder === "desc" ? "当前倒序（最新在前），点击切换正序" : "当前正序（时间顺序），点击切换倒序"}
                  className="log-toolbar-btn inline-flex items-center gap-1 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1 text-[11px] font-medium text-[var(--ink-secondary)] hover:border-[var(--border-strong)] hover:text-[var(--ink-primary)]"
                >
                  {logOrder === "desc" ? (
                    <ArrowDownWideNarrow className="h-3.5 w-3.5" aria-hidden="true" />
                  ) : (
                    <ArrowUpNarrowWide className="h-3.5 w-3.5" aria-hidden="true" />
                  )}
                  {logOrder === "desc" ? "最新在前" : "时间正序"}
                </button>

                <button
                  type="button"
                  aria-pressed={logAutoRefresh}
                  onClick={() => setLogAutoRefresh((v) => !v)}
                  title={logAutoRefresh ? "每 5 秒自动刷新，点击暂停便于复制排查" : "已暂停自动刷新，点击恢复"}
                  className="log-toolbar-btn inline-flex items-center gap-1 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1 text-[11px] font-medium text-[var(--ink-secondary)] hover:border-[var(--border-strong)] hover:text-[var(--ink-primary)]"
                >
                  {logAutoRefresh ? (
                    <Pause className="h-3 w-3" aria-hidden="true" />
                  ) : (
                    <Play className="h-3 w-3" aria-hidden="true" />
                  )}
                  {logAutoRefresh ? "自动刷新" : "已暂停"}
                </button>

                <button
                  type="button"
                  onClick={() => void logsQuery.refetch()}
                  className="log-toolbar-btn inline-flex items-center gap-1 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1 text-[11px] font-medium text-[var(--ink-secondary)] hover:border-[var(--border-strong)] hover:text-[var(--ink-primary)]"
                >
                  <RefreshCw className={`h-3 w-3 ${logsQuery.isFetching ? "animate-spin" : ""}`} aria-hidden="true" />
                  刷新
                </button>

                <button
                  type="button"
                  aria-disabled={filteredLogItems.length === 0 ? "true" : undefined}
                  data-copied={copyAllState === "copied" ? "" : undefined}
                  data-failed={copyAllState === "failed" ? "" : undefined}
                  onClick={() => {
                    if (filteredLogItems.length === 0) return;
                    void handleCopyFilteredLogs();
                  }}
                  title="复制当前已过滤、已转换时区的全部日志行"
                  className={`log-toolbar-btn inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-[11px] font-medium transition-colors ${
                    copyAllState === "copied"
                      ? "border-[var(--ok)] bg-[var(--ok-soft)] text-[var(--ok)]"
                      : copyAllState === "failed"
                        ? "border-[var(--danger)] bg-[var(--danger-soft)] text-[var(--danger)]"
                        : "border-[var(--ink-primary)] bg-[var(--ink-primary)] text-[var(--bg-canvas)] hover:opacity-90"
                  }`}
                >
                  {copyAllState === "copied" ? (
                    <Check className="h-3.5 w-3.5" aria-hidden="true" />
                  ) : copyAllState === "failed" ? (
                    <AlertCircle className="h-3.5 w-3.5" aria-hidden="true" />
                  ) : (
                    <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                  )}
                  {copyAllState === "copied"
                    ? `已复制 ${filteredLogItems.length} 条`
                    : copyAllState === "failed"
                      ? "复制失败"
                      : `一键复制 (${filteredLogItems.length})`}
                </button>
              </div>
            </div>

            {/* Filter & View Toolbar */}
            <div
              ref={logToolbarRef}
              role="toolbar"
              aria-label="日志筛选与时区控制工具栏"
              aria-controls="system-logs-viewport"
              className="flex flex-wrap items-center gap-2 text-xs"
            >
              {/* Level filter group */}
              <div role="group" aria-label="日志级别" className="inline-flex items-center gap-1">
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
                    aria-pressed={logLevel === lv.id}
                    onClick={() => setLogLevel(lv.id)}
                    className="log-toolbar-btn log-level-btn rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1 text-[11px] font-medium text-[var(--ink-secondary)] hover:border-[var(--border-strong)] hover:text-[var(--ink-primary)]"
                  >
                    {lv.label}
                  </button>
                ))}
              </div>

              <span
                role="separator"
                aria-orientation="vertical"
                className="hidden h-5 border-l border-[var(--border-hairline)] sm:inline-block"
              />

              {/* Tag, Timezone & Limit selectors */}
              <div role="group" aria-label="模块与时区筛选" className="flex flex-wrap items-center gap-1.5">
                <select
                  aria-label="按模块筛选"
                  value={logTag}
                  onChange={(e) => setLogTag(e.target.value)}
                  className="h-7 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 text-[11px] text-[var(--ink-primary)]"
                >
                  <option value="">全部模块</option>
                  {availableLogTags.map((t) => (
                    <option key={t} value={t}>
                      [{t}]
                    </option>
                  ))}
                </select>

                <select
                  aria-label="显示时区"
                  value={logTimeZone}
                  onChange={(e) => setLogTimeZone(e.target.value as LogTimeZoneMode)}
                  className="h-7 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 text-[11px] text-[var(--ink-primary)]"
                >
                  <option value="local">本地时区 ({browserTz.offsetLabel})</option>
                  <option value="Asia/Shanghai">北京时间 (UTC+08:00)</option>
                  <option value="UTC">UTC (UTC+00:00)</option>
                </select>

                <select
                  aria-label="拉取条数"
                  value={logLimit}
                  onChange={(e) => setLogLimit(Number(e.target.value) as 200 | 500 | 1000)}
                  className="h-7 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 font-mono-num text-[11px] text-[var(--ink-primary)]"
                >
                  <option value={200}>最近 200 条</option>
                  <option value={500}>最近 500 条</option>
                  <option value={1000}>最近 1000 条</option>
                </select>
              </div>

              {/* Keyword search */}
              <div className="relative min-w-[180px] flex-1 sm:max-w-xs">
                <Search
                  className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--ink-muted)]"
                  aria-hidden="true"
                />
                <input
                  type="search"
                  value={logSearch}
                  onChange={(e) => setLogSearch(e.target.value)}
                  placeholder="搜索关键词 / JobID / 节点 / 时间…"
                  aria-label="搜索系统日志"
                  className="h-7 w-full rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] pl-7 pr-7 text-[11px] text-[var(--ink-primary)] placeholder:text-[var(--ink-muted)]"
                />
                {logSearch && (
                  <button
                    type="button"
                    aria-label="清空搜索"
                    onClick={() => setLogSearch("")}
                    className="absolute right-1.5 top-1/2 inline-flex h-5 w-5 -translate-y-1/2 items-center justify-center rounded text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
                  >
                    <X className="h-3 w-3" aria-hidden="true" />
                  </button>
                )}
              </div>

              {(logLevel || logTag || logSearch) && (
                <button
                  type="button"
                  onClick={() => {
                    setLogLevel("");
                    setLogTag("");
                    setLogSearch("");
                  }}
                  className="log-toolbar-btn rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1 text-[11px] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                >
                  重置筛选
                </button>
              )}
            </div>

            {/* Dedicated live region outside toolbar/buttons for screen-reader copy feedback */}
            <p role="status" className="sr-only">
              {logStatusMessage}
            </p>

            {logsQuery.isError && (
              <div className="rounded-lg border border-[var(--danger)]/40 bg-[var(--danger-soft)] px-3 py-2 text-xs text-[var(--danger)]">
                加载日志失败：{logsQuery.error instanceof Error ? logsQuery.error.message : String(logsQuery.error)}
              </div>
            )}

            <div
              id="system-logs-viewport"
              className="max-h-[70vh] divide-y divide-[var(--border-hairline)]/50 overflow-auto rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)]/50 font-mono-num text-[11px]"
            >
              {formattedLogRows.rows.length === 0 ? (
                <p className="py-10 text-center text-[var(--ink-muted)]">
                  {logsQuery.isLoading
                    ? "加载系统日志中…"
                    : rawLogItems.length > 0
                      ? "没有匹配当前筛选条件的日志"
                      : "暂无最近日志"}
                </p>
              ) : (
                formattedLogRows.rows.map(({ entry, time, level, source, tag, key }) => {
                  const rowCopyState = copiedRowKey?.key === key ? copiedRowKey.state : null;
                  const tsDisplay = formattedLogRows.spansMultipleDates
                    ? `${time.date.slice(5)} ${time.time}`
                    : time.time;
                  const rowTint =
                    level === "error"
                      ? "bg-[var(--danger-soft)]/45"
                      : level === "warn"
                        ? "bg-[var(--warn-soft)]/35"
                        : "";
                  return (
                    <div
                      key={key}
                      className={`log-row group flex flex-col gap-1 px-2.5 py-2 transition-colors hover:bg-[var(--bg-hover)]/70 sm:flex-row sm:items-start sm:gap-2 sm:py-1.5 ${rowTint}`}
                    >
                      <div className="flex items-center gap-2 sm:contents">
                        <span
                          className="shrink-0 select-all text-[var(--ink-muted)]"
                          title={`${time.full} ${time.offsetLabel}`.trim()}
                        >
                          {tsDisplay}
                        </span>
                        <span
                          className={`w-11 shrink-0 font-semibold ${
                            level === "error"
                              ? "text-[var(--danger)]"
                              : level === "warn"
                                ? "text-[var(--warn)]"
                                : level === "debug"
                                  ? "text-[var(--ink-muted)]"
                                  : "text-[var(--accent)]"
                          }`}
                        >
                          {level.toUpperCase()}
                        </span>
                        <button
                          type="button"
                          onClick={() => setLogTag((cur) => (cur === tag ? "" : tag))}
                          title={logTag === tag ? "点击取消该模块筛选" : `点击仅看 [${tag}] 模块日志`}
                          className="shrink-0 rounded px-1 text-[var(--ink-secondary)] hover:bg-[var(--bg-panel)] hover:text-[var(--accent)]"
                        >
                          [{source}:{tag}]
                        </button>
                        <button
                          type="button"
                          aria-label={`复制 ${time.time} 的 ${level.toUpperCase()} 日志`}
                          title="复制此行日志"
                          data-copied={rowCopyState === "copied" ? "" : undefined}
                          data-failed={rowCopyState === "failed" ? "" : undefined}
                          onClick={() => void handleCopySingleLog(key, entry)}
                          className="log-row-copy-btn ml-auto shrink-0 sm:order-last sm:ml-0"
                        >
                          {rowCopyState === "copied" ? (
                            <Check className="h-3 w-3" aria-hidden="true" />
                          ) : rowCopyState === "failed" ? (
                            <AlertCircle className="h-3 w-3" aria-hidden="true" />
                          ) : (
                            <Copy className="h-3 w-3" aria-hidden="true" />
                          )}
                        </button>
                      </div>
                      <span className="min-w-0 flex-1 break-words text-[var(--ink-primary)] sm:break-all">
                        {entry.msg ?? JSON.stringify(entry)}
                      </span>
                    </div>
                  );
                })
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
