import { useState } from "react";
import { Columns2, LayoutGrid, ZoomIn } from "lucide-react";
import { resolveMediaUrl } from "../api/client";
import type { HistoryRecord } from "../api/types";
import { ModalDialog } from "./ModalDialog";
import { SplitCompareStage } from "./SplitCompareStage";

interface CompareDiffModalProps {
  open: boolean;
  onClose: () => void;
  left: HistoryRecord | null;
  right: HistoryRecord | null;
}

const BACKDROPS = {
  dark: { label: "深黑", cls: "bg-[#07090e]" },
  gray: { label: "18%灰", cls: "bg-[#7f838a]" },
  light: { label: "纯白", cls: "bg-[#f3f4f6]" },
  checker: { label: "棋盘", cls: "bg-checker" },
} as const;

export function CompareDiffModal({ open, onClose, left, right }: CompareDiffModalProps) {
  const [mode, setMode] = useState<"side" | "curtain">("side");
  const [syncZoom2x, setSyncZoom2x] = useState(false);
  const [loupe, setLoupe] = useState<{ x: number; y: number } | null>(null);
  const [backdrop, setBackdrop] = useState<keyof typeof BACKDROPS>("dark");

  if (!left || !right) return null;

  const leftUrl = left.files[0] ? `/files/${left.files[0]}` : "";
  const rightUrl = right.files[0] ? `/files/${right.files[0]}` : "";

  const rows: Array<{ label: string; a: string; b: string }> = [
    { label: "模型 Model", a: left.model, b: right.model },
    {
      label: "LoRA",
      a: left.loraPath ? `${left.loraPath} (${left.loraScale ?? "-"})` : "无",
      b: right.loraPath ? `${right.loraPath} (${right.loraScale ?? "-"})` : "无",
    },
    { label: "尺寸 Size", a: `${left.width}×${left.height}`, b: `${right.width}×${right.height}` },
    { label: "Seed", a: left.seed ? String(left.seed) : "-", b: right.seed ? String(right.seed) : "-" },
    { label: "步数 Steps", a: left.steps ? String(left.steps) : "-", b: right.steps ? String(right.steps) : "-" },
    {
      label: "总耗时",
      a: left.timings?.totalMs ? `${(left.timings.totalMs / 1000).toFixed(2)}s` : "-",
      b: right.timings?.totalMs ? `${(right.timings.totalMs / 1000).toFixed(2)}s` : "-",
    },
    { label: "执行节点", a: left.workerId || left.backend, b: right.workerId || right.backend },
    { label: "提示词", a: left.prompt, b: right.prompt },
  ];

  return (
    <ModalDialog
      open={open}
      onClose={onClose}
      title="双图对比与参数 Diff"
      subtitle="高亮显示不同参数，支持并排浏览与卷帘像素级对齐检视"
      widthClass="w-[min(95vw,1160px)]"
      headerExtra={
        <div className="flex shrink-0 items-center gap-1.5 whitespace-nowrap">
          <div className="inline-flex shrink-0 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-0.5">
            {(Object.keys(BACKDROPS) as Array<keyof typeof BACKDROPS>).map((bk) => (
              <button
                key={bk}
                type="button"
                onClick={() => setBackdrop(bk)}
                className={`rounded px-2 py-1 text-[11px] font-medium ${
                  backdrop === bk ? "bg-[var(--accent)] text-white" : "text-[var(--ink-secondary)]"
                }`}
              >
                {BACKDROPS[bk].label}
              </button>
            ))}
          </div>
          {mode === "side" && (
            <button
              type="button"
              onClick={() => setSyncZoom2x((z) => !z)}
              className={`hidden shrink-0 items-center gap-1 rounded-md border px-2.5 py-1 text-[11px] font-medium sm:inline-flex ${
                syncZoom2x
                  ? "border-[var(--accent)] bg-[var(--accent)] text-white"
                  : "border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)]"
              }`}
            >
              <ZoomIn className="h-3.5 w-3.5" />
              同步 2× 放大镜
            </button>
          )}
          <div className="inline-flex rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-0.5">
            <button
              type="button"
              onClick={() => setMode("side")}
              className={`inline-flex items-center gap-1 rounded px-2 py-1 text-[11px] font-medium ${
                mode === "side" ? "bg-[var(--accent)] text-white" : "text-[var(--ink-secondary)]"
              }`}
            >
              <LayoutGrid className="h-3 w-3" />
              并排对比
            </button>
            <button
              type="button"
              onClick={() => setMode("curtain")}
              className={`inline-flex items-center gap-1 rounded px-2 py-1 text-[11px] font-medium ${
                mode === "curtain" ? "bg-[var(--accent)] text-white" : "text-[var(--ink-secondary)]"
              }`}
            >
              <Columns2 className="h-3 w-3" />
              卷帘对比
            </button>
          </div>
        </div>
      }
    >
      <div className="space-y-4 p-4">
        {mode === "side" ? (
          <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
            {[
              { tag: "A", rec: left, url: leftUrl },
              { tag: "B", rec: right, url: rightUrl },
            ].map((side) => (
              <div
                key={side.tag}
                className={`overflow-hidden rounded-lg border border-[var(--border-hairline)] ${BACKDROPS[backdrop].cls}`}
              >
                <div className="flex items-center justify-between border-b border-[var(--border-hairline)] bg-[var(--bg-panel)] px-3 py-1.5 text-xs">
                  <span className="font-semibold text-[var(--accent)]">图 {side.tag}</span>
                  <span className="font-mono-num text-[11px] text-[var(--ink-secondary)]">
                    {side.rec.model} · {side.rec.width}×{side.rec.height}
                  </span>
                </div>
                <div
                  className="flex h-[46vh] items-center justify-center overflow-hidden p-2"
                  onMouseMove={(e) => {
                    if (!syncZoom2x) return;
                    const rect = e.currentTarget.getBoundingClientRect();
                    setLoupe({
                      x: ((e.clientX - rect.left) / rect.width) * 100,
                      y: ((e.clientY - rect.top) / rect.height) * 100,
                    });
                  }}
                  onMouseLeave={() => setLoupe(null)}
                >
                  {side.url && (
                    <img
                      src={resolveMediaUrl(side.url)}
                      alt={`Compare ${side.tag}`}
                      style={
                        syncZoom2x && loupe
                          ? { transform: "scale(2.2)", transformOrigin: `${loupe.x}% ${loupe.y}%` }
                          : undefined
                      }
                      className="max-h-full max-w-full object-contain transition-transform duration-75"
                    />
                  )}
                </div>
              </div>
            ))}
          </div>
        ) : (
          <div className={`rounded-lg border border-[var(--border-hairline)] p-3 ${BACKDROPS[backdrop].cls}`}>
            <SplitCompareStage
              beforeSrc={resolveMediaUrl(leftUrl)}
              afterSrc={resolveMediaUrl(rightUrl)}
              beforeAlt="Compare A"
              afterAlt="Compare B"
              beforeLabel={`A · ${left.model}`}
              afterLabel={`B · ${right.model}`}
              ariaLabel="双图卷帘位置"
              className="h-[54vh] min-h-[320px] w-full"
            />
          </div>
        )}

        {/* Parameter Diff Table */}
        <div className="overflow-hidden rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-panel)]">
          <table className="w-full border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[11px] text-[var(--ink-secondary)]">
                <th className="w-32 px-3 py-2 font-medium">参数项</th>
                <th className="px-3 py-2 font-medium">图 A</th>
                <th className="px-3 py-2 font-medium">图 B</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => {
                const diff = r.a !== r.b;
                return (
                  <tr
                    key={r.label}
                    className={`border-b border-[var(--border-hairline)] last:border-none ${
                      diff ? "bg-[var(--accent-soft)]/50" : ""
                    }`}
                  >
                    <td className="px-3 py-2 font-medium text-[var(--ink-secondary)]">
                      {r.label}
                      {diff && (
                        <span className="ml-1.5 rounded bg-[var(--accent)] px-1 py-0.5 text-[9px] text-white">
                          差异
                        </span>
                      )}
                    </td>
                    <td className="max-w-xs break-words px-3 py-2 font-mono-num text-[11px] text-[var(--ink-primary)]">
                      {r.a}
                    </td>
                    <td className="max-w-xs break-words px-3 py-2 font-mono-num text-[11px] text-[var(--ink-primary)]">
                      {r.b}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </ModalDialog>
  );
}
