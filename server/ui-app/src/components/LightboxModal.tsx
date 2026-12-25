import { useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Check,
  Columns2,
  Copy,
  Download,
  FolderPlus,
  GitBranch,
  Heart,
  ImagePlus,
  RotateCcw,
  Sparkles,
  Trash2,
} from "lucide-react";
import { api } from "../api/client";
import type { BoardRecord, HistoryRecord } from "../api/types";
import { useWorkbenchStore } from "../stores/workbenchStore";
import { ModalDialog } from "./ModalDialog";

interface LightboxModalProps {
  record: HistoryRecord | null;
  onClose: () => void;
  onSelectRecord: (rec: HistoryRecord) => void;
  boards: BoardRecord[];
  upscaleAvailable: boolean;
}

export function LightboxModal({
  record,
  onClose,
  onSelectRecord,
  boards,
  upscaleAvailable,
}: LightboxModalProps) {
  const qc = useQueryClient();
  const wb = useWorkbenchStore();
  const [srCreativity, setSrCreativity] = useState(4);
  const [srBusy, setSrBusy] = useState<string | null>(null);
  const [srResultUrl, setSrResultUrl] = useState<string | null>(null);
  const [splitPct, setSplitPct] = useState(50);
  const [copiedSeed, setCopiedSeed] = useState(false);
  const [activeFileIdx, setActiveFileIdx] = useState(0);

  const { data: lineage } = useQuery({
    queryKey: ["lineage", record?.id],
    queryFn: () => api.getLineage(record!.id),
    enabled: Boolean(record?.id),
  });

  if (!record) return null;

  const safeIdx = activeFileIdx < record.files.length ? activeFileIdx : 0;
  const baseUrl = record.files[safeIdx] ? `/files/${record.files[safeIdx]}` : "";
  const activeUrl = srResultUrl || baseUrl;
  const activeSeed = record.items[safeIdx]?.seed ?? record.seed;

  const handleInPlaceUpscale = async (scale: 1 | 2) => {
    if (!baseUrl || srBusy) return;
    setSrBusy(`Kandinsky-SR ×${scale} 处理中…`);
    try {
      const res = await api.upscaleImage({
        image_url: baseUrl,
        scale,
        creativity: srCreativity,
        parent_id: record.id,
        prompt: record.prompt,
      });
      const out = res.data?.[0]?.url;
      if (out) {
        setSrResultUrl(out);
        void qc.invalidateQueries({ queryKey: ["history"] });
        void qc.invalidateQueries({ queryKey: ["lineage", record.id] });
      }
    } finally {
      setSrBusy(null);
    }
  };

  const toggleBoardMembership = async (boardId: string) => {
    const inBoard = record.boardIds.includes(boardId);
    if (inBoard) {
      await api.removeFromBoard(boardId, record.id);
    } else {
      await api.addToBoard(boardId, record.id);
    }
    void qc.invalidateQueries({ queryKey: ["history"] });
    void qc.invalidateQueries({ queryKey: ["boards"] });
    onSelectRecord({
      ...record,
      boardIds: inBoard ? record.boardIds.filter((b) => b !== boardId) : [...record.boardIds, boardId],
    });
  };

  const lineageChain: HistoryRecord[] = lineage
    ? [...lineage.ancestors, ...(lineage.current ? [lineage.current] : []), ...lineage.descendants]
    : [record];

  return (
    <ModalDialog
      open={Boolean(record)}
      onClose={() => {
        setSrResultUrl(null);
        onClose();
      }}
      title={record.source === "upscale" ? "超分作品详情" : "作品检视与血缘追踪"}
      subtitle={`${record.model} · ${record.width}×${record.height}${record.seed ? ` · Seed ${record.seed}` : ""}`}
      widthClass="w-[min(95vw,1180px)]"
      headerExtra={
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => {
              void api.toggleFavorite(record.id).then((r) => {
                onSelectRecord({ ...record, favorite: r.favorite });
                void qc.invalidateQueries({ queryKey: ["history"] });
              });
            }}
            className={`inline-flex items-center gap-1 rounded-md border border-[var(--border-hairline)] px-2.5 py-1 text-xs ${
              record.favorite ? "text-rose-500" : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
            }`}
          >
            <Heart className={`h-3.5 w-3.5 ${record.favorite ? "fill-current" : ""}`} />
            {record.favorite ? "已收藏" : "收藏"}
          </button>
          <a
            href={activeUrl}
            download
            className="inline-flex items-center gap-1 rounded-md border border-[var(--border-hairline)] px-2.5 py-1 text-xs text-[var(--ink-primary)] hover:bg-[var(--bg-hover)]"
          >
            <Download className="h-3.5 w-3.5" />
            下载
          </a>
        </div>
      }
    >
      <div className="grid grid-cols-1 lg:grid-cols-[1fr_340px]">
        {/* Left: Optical Stage with zero-jump in-place SR split curtain */}
        <div className="flex flex-col bg-[var(--bg-stage)]">
          <div className="relative flex min-h-[420px] flex-1 items-center justify-center p-4">
            {srResultUrl && baseUrl ? (
              <div className="relative inline-block max-h-[64vh] overflow-hidden rounded-lg select-none shadow-2xl">
                <img src={srResultUrl} alt="Upscaled" className="block max-h-[62vh] max-w-full object-contain" />
                <div
                  className="pointer-events-none absolute inset-0 overflow-hidden"
                  style={{ clipPath: `inset(0 ${100 - splitPct}% 0 0)` }}
                >
                  <img src={baseUrl} alt="Original" className="block h-full w-full object-contain" />
                </div>
                <div
                  className="pointer-events-none absolute inset-y-0 w-0.5 bg-white shadow"
                  style={{ left: `${splitPct}%` }}
                />
                <span className="pointer-events-none absolute left-2 top-2 rounded bg-black/70 px-2 py-0.5 text-[10px] text-white">
                  原图
                </span>
                <span className="pointer-events-none absolute right-2 top-2 rounded bg-[var(--accent)] px-2 py-0.5 text-[10px] text-white">
                  超分结果
                </span>
                <input
                  type="range"
                  min={0}
                  max={100}
                  value={splitPct}
                  aria-label="原图与超分结果对比"
                  onChange={(e) => setSplitPct(Number(e.target.value))}
                  className="absolute inset-0 h-full w-full cursor-ew-resize opacity-0"
                />
              </div>
            ) : (
              <img
                src={baseUrl}
                alt={record.prompt}
                className="max-h-[64vh] max-w-full rounded-lg border border-[var(--border-hairline)] object-contain shadow-2xl"
              />
            )}

            {record.files.length > 1 && (
              <div className="absolute bottom-3 left-1/2 flex -translate-x-1/2 items-center gap-1.5 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-panel)]/95 p-1.5 shadow-lg backdrop-blur">
                {record.files.map((fname, idx) => (
                  <button
                    key={fname}
                    type="button"
                    onClick={() => {
                      setSrResultUrl(null);
                      setActiveFileIdx(idx);
                    }}
                    className={`h-10 w-10 overflow-hidden rounded border ${
                      safeIdx === idx
                        ? "border-[var(--accent)] ring-1 ring-[var(--accent)]"
                        : "border-[var(--border-hairline)] opacity-75 hover:opacity-100"
                    }`}
                  >
                    <img src={`/files/${fname}`} alt={`Item ${idx + 1}`} className="h-full w-full object-cover" />
                  </button>
                ))}
              </div>
            )}

            {srBusy && (
              <div className="absolute left-1/2 top-4 flex -translate-x-1/2 items-center gap-2 rounded-full border border-[var(--accent-border)] bg-[var(--bg-panel)]/95 px-4 py-1.5 text-xs font-medium shadow-lg">
                <span className="h-2 w-2 animate-pulse rounded-full bg-[var(--accent)]" />
                {srBusy}
              </div>
            )}
          </div>

          {/* Zero-jump In-Place Upscale Bar */}
          {upscaleAvailable && (
            <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border-hairline)] bg-[var(--bg-panel)] px-4 py-2.5">
              <div className="flex items-center gap-2 text-xs">
                <Sparkles className="h-3.5 w-3.5 text-[var(--accent)]" />
                <span className="font-medium text-[var(--ink-primary)]">就地超分（不跳出画廊）</span>
                {srResultUrl && (
                  <button
                    type="button"
                    onClick={() => setSrResultUrl(null)}
                    className="inline-flex items-center gap-1 rounded border border-[var(--border-hairline)] px-2 py-0.5 text-[11px] text-[var(--ink-secondary)]"
                  >
                    <Columns2 className="h-3 w-3" />
                    退出对比
                  </button>
                )}
              </div>
              <div className="flex items-center gap-1.5">
                <select
                  aria-label="超分重绘强度"
                  value={srCreativity}
                  onChange={(e) => setSrCreativity(Number(e.target.value))}
                  className="font-mono-num rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1 text-[11px]"
                >
                  <option value={2}>强度 2 (动漫/文字)</option>
                  <option value={4}>强度 4 (人像均衡)</option>
                  <option value={5}>强度 5 (珠宝微距)</option>
                  <option value={6}>强度 6 (强细节)</option>
                </select>
                <button
                  type="button"
                  disabled={Boolean(srBusy)}
                  onClick={() => void handleInPlaceUpscale(1)}
                  className="rounded-md border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2.5 py-1 text-xs font-medium text-[var(--ink-primary)] hover:bg-[var(--bg-hover)] disabled:opacity-40"
                >
                  精修 ×1
                </button>
                <button
                  type="button"
                  disabled={Boolean(srBusy)}
                  onClick={() => void handleInPlaceUpscale(2)}
                  className="rounded-md bg-[var(--accent)] px-3 py-1 text-xs font-medium text-white hover:bg-[var(--accent-hover)] disabled:opacity-40"
                >
                  超清 ×2
                </button>
              </div>
            </div>
          )}
        </div>

        {/* Right: Metadata, Boards, Lineage Tree & Actions */}
        <div className="flex flex-col justify-between gap-4 border-t border-[var(--border-hairline)] bg-[var(--bg-panel)] p-4 lg:border-l lg:border-t-0">
          <div className="space-y-4">
            {/* Prompt */}
            <div className="space-y-1">
              <div className="text-[11px] font-semibold text-[var(--ink-secondary)]">提示词</div>
              <p className="max-h-36 overflow-y-auto rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2.5 text-xs leading-relaxed text-[var(--ink-primary)]">
                {record.prompt}
              </p>
            </div>

            {/* Structured Params */}
            <div className="grid grid-cols-2 gap-1.5 text-[11px]">
              <div className="rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2">
                <div className="text-[10px] text-[var(--ink-muted)]">模型</div>
                <div className="font-mono-num truncate font-medium">{record.model}</div>
              </div>
              <div className="rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2">
                <div className="text-[10px] text-[var(--ink-muted)]">分辨率 / 耗时</div>
                <div className="font-mono-num truncate font-medium">
                  {record.width}×{record.height}
                  {record.timings?.totalMs ? ` · ${(record.timings.totalMs / 1000).toFixed(1)}s` : ""}
                </div>
              </div>
              <div className="rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2">
                <div className="text-[10px] text-[var(--ink-muted)]">LoRA</div>
                <div className="font-mono-num truncate font-medium">
                  {record.loraPath ? `${record.loraPath.replace(/\.safetensors$/i, "")} (${record.loraScale ?? "-"})` : "无"}
                </div>
              </div>
              <div className="flex items-center justify-between rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2">
                <div className="min-w-0">
                  <div className="text-[10px] text-[var(--ink-muted)]">Seed</div>
                  <div className="font-mono-num truncate font-medium">{activeSeed ?? "-"}</div>
                </div>
                {activeSeed != null && activeSeed > 0 && (
                  <button
                    type="button"
                    onClick={() => {
                      void navigator.clipboard.writeText(String(activeSeed));
                      setCopiedSeed(true);
                      setTimeout(() => setCopiedSeed(false), 1200);
                    }}
                    aria-label="复制 Seed"
                    className="text-[var(--ink-muted)] hover:text-[var(--accent)]"
                  >
                    {copiedSeed ? <Check className="h-3.5 w-3.5 text-[var(--ok)]" /> : <Copy className="h-3.5 w-3.5" />}
                  </button>
                )}
              </div>
            </div>

            {/* Boards Assignment */}
            {boards.length > 0 && (
              <div className="space-y-1.5">
                <div className="flex items-center gap-1 text-[11px] font-semibold text-[var(--ink-secondary)]">
                  <FolderPlus className="h-3.5 w-3.5" />
                  归类到画板 (Boards)
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {boards.map((b) => {
                    const active = record.boardIds.includes(b.id);
                    return (
                      <button
                        key={b.id}
                        type="button"
                        onClick={() => void toggleBoardMembership(b.id)}
                        className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-medium transition-colors ${
                          active
                            ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                            : "border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                        }`}
                      >
                        <span className="h-2 w-2 rounded-full" style={{ backgroundColor: b.color }} />
                        {b.name}
                      </button>
                    );
                  })}
                </div>
              </div>
            )}

            {/* Lineage Derivation Tree */}
            <div className="space-y-1.5">
              <div className="flex items-center gap-1 text-[11px] font-semibold text-[var(--ink-secondary)]">
                <GitBranch className="h-3.5 w-3.5 text-[var(--accent)]" />
                作品派生血缘 ({lineageChain.length})
              </div>
              <div className="flex items-center gap-1.5 overflow-x-auto pb-1">
                {lineageChain.map((node, idx) => {
                  const isCurrent = node.id === record.id;
                  const thumb = node.files[0] ? `/files/${node.files[0]}` : null;
                  return (
                    <div key={node.id} className="flex shrink-0 items-center gap-1.5">
                      {idx > 0 && <span className="text-[var(--ink-muted)]">→</span>}
                      <button
                        type="button"
                        onClick={() => {
                          setSrResultUrl(null);
                          onSelectRecord(node);
                        }}
                        className={`flex w-16 flex-col overflow-hidden rounded-md border text-left ${
                          isCurrent
                            ? "border-[var(--accent)] ring-1 ring-[var(--accent)]"
                            : "border-[var(--border-hairline)] opacity-80 hover:opacity-100"
                        }`}
                      >
                        <div className="aspect-square bg-[var(--bg-stage)]">
                          {thumb && <img src={thumb} alt={node.source} className="h-full w-full object-cover" />}
                        </div>
                        <span className="truncate bg-[var(--bg-surface)] px-1 py-0.5 text-center text-[9px] font-medium">
                          {node.source === "upscale" ? "SR超分" : node.refCount > 0 ? "编辑" : "原图"}
                        </span>
                      </button>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>

          {/* Bottom Actions */}
          <div className="space-y-2 border-t border-[var(--border-hairline)] pt-3">
            <div className="grid grid-cols-2 gap-2">
              <button
                type="button"
                onClick={() => {
                  wb.applyHistoryRecord(record);
                  onClose();
                }}
                className="inline-flex items-center justify-center gap-1.5 rounded-md bg-[var(--accent)] px-3 py-2 text-xs font-medium text-white hover:bg-[var(--accent-hover)]"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                复用全套参数
              </button>
              <button
                type="button"
                onClick={() => {
                  wb.sendToEdit(activeUrl, record.id);
                  onClose();
                }}
                className="inline-flex items-center justify-center gap-1.5 rounded-md border border-[var(--border-strong)] bg-[var(--bg-surface)] px-3 py-2 text-xs font-medium text-[var(--ink-primary)] hover:bg-[var(--bg-hover)]"
              >
                <ImagePlus className="h-3.5 w-3.5" />
                送去编辑
              </button>
            </div>
            <button
              type="button"
              onClick={() => {
                if (!confirm("确认永久删除该作品记录及其文件？")) return;
                void api.deleteHistory(record.id).then(() => {
                  void qc.invalidateQueries({ queryKey: ["history"] });
                  onClose();
                });
              }}
              className="inline-flex w-full items-center justify-center gap-1.5 rounded-md border border-[var(--border-hairline)] py-1.5 text-xs text-[var(--danger)] hover:bg-[var(--danger-soft)]"
            >
              <Trash2 className="h-3.5 w-3.5" />
              删除作品
            </button>
          </div>
        </div>
      </div>
    </ModalDialog>
  );
}
