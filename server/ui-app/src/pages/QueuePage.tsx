import {
  ArrowDown,
  ArrowUp,
  Copy,
  Pause,
  PencilLine,
  Play,
  RotateCcw,
  Square,
  Trash2,
} from "lucide-react";
import { api } from "../api/client";
import type { HistoryRecord } from "../api/types";
import { useQueueStore } from "../stores/queueStore";
import { useWorkbenchStore } from "../stores/workbenchStore";

interface QueuePageProps {
  recentHistory: HistoryRecord[];
}

export function QueuePage({ recentHistory }: QueuePageProps) {
  const queue = useQueueStore();
  const wb = useWorkbenchStore();

  return (
    <div className="flex min-h-0 flex-1 flex-col gap-4 overflow-y-auto p-4">
      {/* Local Persistent Queue */}
      <section className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-4">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h1 className="text-sm font-semibold text-[var(--ink-primary)]">本地可控生成队列</h1>
            <p className="text-xs text-[var(--ink-secondary)]">
              支持暂停/恢复、上下调序、复制重跑与保留完整 LoRA / 超分参数重试。
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => queue.togglePause()}
              className="inline-flex items-center gap-1.5 rounded-md border border-[var(--border-strong)] bg-[var(--bg-surface)] px-3 py-1.5 text-xs font-medium text-[var(--ink-primary)] hover:bg-[var(--bg-hover)]"
            >
              {queue.paused ? <Play className="h-3.5 w-3.5 text-[var(--ok)]" /> : <Pause className="h-3.5 w-3.5" />}
              {queue.paused ? "恢复队列" : "暂停队列"}
            </button>
            {queue.runningId && (
              <button
                type="button"
                onClick={() => void queue.cancelRunning()}
                className="inline-flex items-center gap-1.5 rounded-md bg-[var(--danger)] px-3 py-1.5 text-xs font-medium text-white"
              >
                <Square className="h-3 w-3 fill-current" />
                中止当前
              </button>
            )}
            <button
              type="button"
              onClick={() => queue.clearCompleted()}
              className="rounded-md border border-[var(--border-hairline)] px-2.5 py-1.5 text-xs text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
            >
              清理已完成
            </button>
          </div>
        </div>

        {queue.items.length === 0 ? (
          <div className="rounded-lg border border-dashed border-[var(--border-strong)] py-8 text-center text-xs text-[var(--ink-muted)]">
            本地队列为空。在工作台提交生成任务时会自动进入此队列并持久化保存。
          </div>
        ) : (
          <div className="space-y-2">
            {queue.items.map((item, idx) => (
              <div
                key={item.id}
                className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3"
              >
                <div className="min-w-0 flex-1 space-y-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <span
                      className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                        item.status === "running"
                          ? "bg-[var(--accent)] text-white"
                          : item.status === "done"
                            ? "bg-[var(--ok-soft)] text-[var(--ok)]"
                            : item.status === "error"
                              ? "bg-[var(--danger-soft)] text-[var(--danger)]"
                              : "bg-[var(--bg-panel)] text-[var(--ink-secondary)]"
                      }`}
                    >
                      {item.status}
                    </span>
                    <span className="font-mono-num text-[11px] font-medium text-[var(--ink-primary)]">
                      {item.payload.model}
                    </span>
                    {item.payload.lora_path && (
                      <span className="font-mono-num rounded bg-[var(--accent-soft)] px-1.5 py-0.5 text-[10px] text-[var(--accent)]">
                        {item.payload.lora_path} ({item.payload.lora_scale ?? 0.85})
                      </span>
                    )}
                    {item.payload.sr_scale ? (
                      <span className="font-mono-num rounded bg-[var(--ok-soft)] px-1.5 py-0.5 text-[10px] text-[var(--ok)]">
                        KSR ×{item.payload.sr_scale}
                      </span>
                    ) : null}
                  </div>
                  <p className="line-clamp-1 text-xs text-[var(--ink-primary)]">{item.payload.prompt}</p>
                  {(item.progressText || item.errorMessage) && (
                    <p
                      className={`text-[11px] ${
                        item.errorMessage ? "text-[var(--danger)]" : "text-[var(--ink-muted)]"
                      }`}
                    >
                      {item.errorMessage || item.progressText}
                    </p>
                  )}
                </div>

                <div className="flex items-center gap-1">
                  {item.status === "queued" && (
                    <>
                      <button
                        type="button"
                        disabled={idx === 0}
                        onClick={() => queue.moveItem(item.id, -1)}
                        aria-label="上移"
                        className="rounded border border-[var(--border-hairline)] p-1 text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] disabled:opacity-30"
                      >
                        <ArrowUp className="h-3.5 w-3.5" />
                      </button>
                      <button
                        type="button"
                        disabled={idx === queue.items.length - 1}
                        onClick={() => queue.moveItem(item.id, 1)}
                        aria-label="下移"
                        className="rounded border border-[var(--border-hairline)] p-1 text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] disabled:opacity-30"
                      >
                        <ArrowDown className="h-3.5 w-3.5" />
                      </button>
                    </>
                  )}
                  <button
                    type="button"
                    onClick={() => {
                      const p = item.payload;
                      const sizeMatch = p.size?.match(/^(\d+)\s*x\s*(\d+)$/i);
                      wb.patch({
                        model: p.model,
                        prompt: p.prompt,
                        negativePrompt: p.negative_prompt ?? "",
                        useCustomSize: Boolean(sizeMatch),
                        customWidth: sizeMatch ? Number(sizeMatch[1]) : wb.customWidth,
                        customHeight: sizeMatch ? Number(sizeMatch[2]) : wb.customHeight,
                        aspectRatio: p.aspect_ratio ?? wb.aspectRatio,
                        resolution: (p.resolution as "512" | "1K" | "2K") ?? wb.resolution,
                        seed: p.seed ? String(p.seed) : "",
                        loraPath: p.lora_path ?? null,
                        loraScale: p.lora_scale ?? 0.85,
                        srScale: (p.sr_scale ?? 0) as 0 | 1 | 2 | 4,
                        srCreativity: p.sr_creativity ?? 4,
                      });
                      wb.setRoute("workbench");
                    }}
                    title="载回工作台修改参数"
                    className="rounded border border-[var(--border-hairline)] p-1 text-[var(--ink-secondary)] hover:text-[var(--accent)]"
                  >
                    <PencilLine className="h-3.5 w-3.5" />
                  </button>
                  <button
                    type="button"
                    onClick={() => queue.duplicateItem(item.id)}
                    title="复制并重新排队"
                    className="rounded border border-[var(--border-hairline)] p-1 text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                  >
                    <Copy className="h-3.5 w-3.5" />
                  </button>
                  {(item.status === "error" || item.status === "cancelled" || item.status === "done") && (
                    <button
                      type="button"
                      onClick={() => queue.retryItem(item.id)}
                      title="原参数重试"
                      className="rounded border border-[var(--border-hairline)] p-1 text-[var(--ink-secondary)] hover:text-[var(--accent)]"
                    >
                      <RotateCcw className="h-3.5 w-3.5" />
                    </button>
                  )}
                  {item.status !== "running" && (
                    <button
                      type="button"
                      onClick={() => queue.removeItem(item.id)}
                      title="删除条目"
                      className="rounded border border-[var(--border-hairline)] p-1 text-[var(--ink-muted)] hover:text-[var(--danger)]"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  )}
                </div>
              </div>
            ))}
          </div>
        )}
      </section>

      {/* Server Cluster Recent Tasks Ledger */}
      <section className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-4">
        <h2 className="mb-3 text-sm font-semibold text-[var(--ink-primary)]">集群任务实况流水（SSE 实时同步）</h2>
        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-[var(--border-hairline)] text-[11px] text-[var(--ink-secondary)]">
                <th className="py-2 pr-3 font-medium">状态</th>
                <th className="py-2 pr-3 font-medium">模型 / LoRA</th>
                <th className="py-2 pr-3 font-medium">提示词</th>
                <th className="py-2 pr-3 font-medium">节点</th>
                <th className="py-2 pr-3 font-medium">耗时</th>
                <th className="py-2 text-right font-medium">操作</th>
              </tr>
            </thead>
            <tbody>
              {recentHistory.slice(0, 40).map((rec) => (
                <tr key={rec.id} className="border-b border-[var(--border-hairline)] last:border-none">
                  <td className="py-2 pr-3">
                    <span
                      className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                        rec.status === "done"
                          ? "bg-[var(--ok-soft)] text-[var(--ok)]"
                          : rec.status === "running"
                            ? "bg-[var(--accent-soft)] text-[var(--accent)]"
                            : "bg-[var(--danger-soft)] text-[var(--danger)]"
                      }`}
                    >
                      {rec.status}
                    </span>
                  </td>
                  <td className="py-2 pr-3 font-mono-num text-[11px]">
                    <div>{rec.model}</div>
                    {rec.loraPath && (
                      <div className="text-[10px] text-[var(--accent)]">
                        {rec.loraPath.replace(/\.safetensors$/i, "")} ({rec.loraScale ?? "-"})
                      </div>
                    )}
                  </td>
                  <td className="max-w-md py-2 pr-3">
                    <p className="line-clamp-1 text-[var(--ink-primary)]">{rec.prompt}</p>
                    {rec.errorMessage && (
                      <p className="line-clamp-1 text-[10px] text-[var(--danger)]">{rec.errorMessage}</p>
                    )}
                  </td>
                  <td className="py-2 pr-3 font-mono-num text-[11px] text-[var(--ink-secondary)]">
                    {rec.workerId || rec.backend}
                  </td>
                  <td className="py-2 pr-3 font-mono-num text-[11px] text-[var(--ink-secondary)]">
                    {rec.timings?.totalMs ? `${(rec.timings.totalMs / 1000).toFixed(1)}s` : "-"}
                  </td>
                  <td className="py-2 text-right">
                    <div className="inline-flex items-center gap-1.5">
                      {rec.status === "running" && (
                        <button
                          type="button"
                          onClick={() => void api.cancelJob(rec.id)}
                          className="rounded border border-[var(--danger)]/40 px-2 py-0.5 text-[11px] text-[var(--danger)] hover:bg-[var(--danger-soft)]"
                        >
                          取消
                        </button>
                      )}
                      <button
                        type="button"
                        onClick={() => wb.applyHistoryRecord(rec)}
                        className="rounded border border-[var(--border-hairline)] px-2 py-0.5 text-[11px] text-[var(--ink-primary)] hover:border-[var(--accent)] hover:text-[var(--accent)]"
                      >
                        复用
                      </button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
