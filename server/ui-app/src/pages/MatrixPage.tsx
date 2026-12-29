import { useEffect, useState } from "react";
import { ArrowUpRight, Download, Grid3x3, ListPlus, Play, RotateCcw, Square, Trash2 } from "lucide-react";
import { resolveMediaUrl, resolveThumbUrl } from "../api/client";
import { isPresetAvailable, type HealthResponse } from "../api/types";
import { ModalDialog } from "../components/ModalDialog";
import { SmartImage } from "../components/SmartImage";
import {
  parseMatrixAxisValues,
  useMatrixStore,
  type AxisKind,
  type MatrixCell,
} from "../stores/matrixStore";
import { useQueueStore } from "../stores/queueStore";
import { showToast } from "../stores/toastStore";
import { useWorkbenchStore } from "../stores/workbenchStore";

interface MatrixPageProps {
  health?: HealthResponse;
}

const AXIS_OPTIONS: Array<{ value: AxisKind; label: string; placeholder: string }> = [
  { value: "none", label: "不使用", placeholder: "" },
  { value: "prompt_sr", label: "Prompt S/R (搜索替换词)", placeholder: "自然散射光, 黄昏逆光, 霓虹冷光" },
  { value: "model", label: "模型 (Model)", placeholder: "qwen-image-2.1-turbo, ideogram-4.6, flux3-klein" },
  { value: "lora", label: "风格 LoRA", placeholder: "none, lenovo.safetensors, canon.safetensors" },
  { value: "lora_scale", label: "LoRA 权重", placeholder: "0.5, 0.7, 0.85, 1.0" },
  { value: "seed", label: "随机种子 (Seed)", placeholder: "1001, 2002, 3003" },
  { value: "sr_creativity", label: "超分重绘强度 (×2)", placeholder: "2, 4, 5" },
  { value: "size", label: "尺寸 (W×H)", placeholder: "768x1024, 1024x1024" },
];

export function MatrixPage({ health }: MatrixPageProps) {
  const wb = useWorkbenchStore();
  const queue = useQueueStore();
  const matrix = useMatrixStore();

  const [batchEnqueued, setBatchEnqueued] = useState<number | null>(null);
  const [exporting, setExporting] = useState(false);
  const [previewCell, setPreviewCell] = useState<MatrixCell | null>(null);

  // Sync valid default model once health presets arrive (without overriding active runs)
  useEffect(() => {
    const presets = health?.presets ?? [];
    if (!matrix.running && presets.length > 0 && !presets.some((p) => p.id === matrix.baseModel)) {
      const preferred = presets.find((p) => isPresetAvailable(p)) ?? presets[0];
      if (preferred) matrix.patch({ baseModel: preferred.id });
    }
  }, [health?.presets, matrix.baseModel, matrix.running]);

  const cellList = Object.values(matrix.cells);
  const completedCount = cellList.filter((c) => c.status === "done" && c.url).length;
  const errorCount = cellList.filter((c) => c.status === "error").length;
  const gridTotal = matrix.gridMeta.xs.length * matrix.gridMeta.ys.length * matrix.gridMeta.zs.length;
  const incompleteCount = cellList.filter((c) => c.status !== "done").length;

  const exportContactSheetPng = async () => {
    if (completedCount === 0 || exporting) return;
    setExporting(true);
    try {
      const cellW = 420;
      const cellH = 520;
      const headerH = 48;
      const rowLabelW = 160;
      const pad = 12;
      const canvas = document.createElement("canvas");
      canvas.width = rowLabelW + matrix.gridMeta.xs.length * (cellW + pad) + pad;
      canvas.height = headerH + matrix.gridMeta.ys.length * (cellH + pad) + pad;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;

      ctx.fillStyle = "#0b0d11";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.font = "600 16px sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillStyle = "#9aa4b8";
      matrix.gridMeta.xs.forEach((x, xi) => {
        const cx = rowLabelW + pad + xi * (cellW + pad) + cellW / 2;
        ctx.fillText(x, cx, headerH / 2);
      });

      const loadImage = (src: string) =>
        new Promise<HTMLImageElement>((resolve, reject) => {
          const img = new Image();
          img.crossOrigin = "anonymous";
          img.onload = () => resolve(img);
          img.onerror = reject;
          img.src = src;
        });

      for (let yi = 0; yi < matrix.gridMeta.ys.length; yi++) {
        const cy = headerH + pad + yi * (cellH + pad) + cellH / 2;
        ctx.fillStyle = "#eef2f8";
        ctx.textAlign = "center";
        ctx.fillText(matrix.gridMeta.ys[yi].slice(0, 18), rowLabelW / 2, cy);

        for (let xi = 0; xi < matrix.gridMeta.xs.length; xi++) {
          const cell = matrix.cells[`${matrix.activeZIdx}:${yi}:${xi}`];
          const x0 = rowLabelW + pad + xi * (cellW + pad);
          const y0 = headerH + pad + yi * (cellH + pad);
          ctx.fillStyle = "#12151b";
          ctx.fillRect(x0, y0, cellW, cellH);
          if (cell?.url) {
            try {
              const img = await loadImage(resolveMediaUrl(cell.url));
              const scale = Math.min(cellW / img.width, cellH / img.height);
              const dw = img.width * scale;
              const dh = img.height * scale;
              ctx.drawImage(img, x0 + (cellW - dw) / 2, y0 + (cellH - dh) / 2, dw, dh);
            } catch {
              // skip failed cell draw
            }
          }
        }
      }

      const link = document.createElement("a");
      link.download = `matrix_${Date.now()}.png`;
      link.href = canvas.toDataURL("image/png");
      link.click();
    } finally {
      setExporting(false);
    }
  };

  const xs = matrix.xAxis === "none" ? ["默认"] : parseMatrixAxisValues(matrix.xValuesRaw);
  const ys = matrix.yAxis === "none" ? ["默认"] : parseMatrixAxisValues(matrix.yValuesRaw);
  const zs = matrix.zAxis === "none" ? ["默认"] : parseMatrixAxisValues(matrix.zValuesRaw);
  const totalCells = xs.length * ys.length * zs.length;

  const handleStartMatrix = () => {
    if (!matrix.prompt.trim() || totalCells === 0 || matrix.running) return;
    if (totalCells > 24 && !confirm(`本次将连续生成 ${totalCells} 张对比图，确定开始吗？`)) return;
    void matrix.startMatrix();
  };

  const fillQuickValues = (target: "x" | "y" | "z", kind: AxisKind) => {
    const presetVal =
      kind === "prompt_sr"
        ? "自然散射光, 黄昏侧逆光, 影棚柔和轮廓光"
        : kind === "model"
          ? (health?.presets ?? [])
              .filter((p) => isPresetAvailable(p))
              .slice(0, 3)
              .map((p) => p.id)
              .join(", ") || "qwen-image-2.1-turbo, flux3-klein"
          : kind === "lora"
            ? ["none", ...(health?.loras ?? []).slice(0, 3).map((l) => l.id)].join(", ")
            : kind === "lora_scale"
              ? "0.5, 0.7, 0.85, 1.0"
              : kind === "seed"
                ? "1001, 2002, 3003"
                : kind === "sr_creativity"
                  ? "2, 4, 5"
                  : kind === "size"
                    ? "768x1024, 1024x1024"
                    : "";
    if (target === "x") matrix.patch({ xValuesRaw: presetVal });
    else if (target === "y") matrix.patch({ yValuesRaw: presetVal });
    else matrix.patch({ zValuesRaw: presetVal });
  };

  const parsedBatchPrompts = matrix.batchLines
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0 && !l.startsWith("#"));

  const enqueueBatchPrompts = () => {
    if (parsedBatchPrompts.length === 0) return;
    for (const line of parsedBatchPrompts) {
      queue.enqueue(
        {
          model: matrix.baseModel,
          prompt: line,
          size: matrix.baseSize,
          n: 1,
          output_format: "png",
          response_format: "url",
          stream: true,
          ...(matrix.baseLora ? { lora_path: matrix.baseLora, lora_scale: 0.85 } : {}),
          ...(matrix.batchSrScale > 0 ? { sr_scale: matrix.batchSrScale, sr_creativity: 4 } : {}),
        },
        line.slice(0, 44)
      );
    }
    setBatchEnqueued(parsedBatchPrompts.length);
    showToast(`已将 ${parsedBatchPrompts.length} 条提示词批量加入队列`, "ok");
    setTimeout(() => setBatchEnqueued(null), 3500);
  };

  return (
    <div className="flex min-h-0 flex-1 flex-col overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-hairline)] bg-[var(--bg-panel)] px-4 py-2.5">
        <div className="inline-flex rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-0.5 text-xs">
          <button
            type="button"
            onClick={() => matrix.patch({ labTab: "xyz" })}
            className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1 font-medium ${
              matrix.labTab === "xyz" ? "bg-[var(--accent)] text-white" : "text-[var(--ink-secondary)]"
            }`}
          >
            <Grid3x3 className="h-3.5 w-3.5" />
            X/Y/Z 参数矩阵（含 Prompt S/R）
          </button>
          <button
            type="button"
            onClick={() => matrix.patch({ labTab: "batch" })}
            className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1 font-medium ${
              matrix.labTab === "batch" ? "bg-[var(--accent)] text-white" : "text-[var(--ink-secondary)]"
            }`}
          >
            <ListPlus className="h-3.5 w-3.5" />
            多行批量 Prompt 跑批
          </button>
        </div>

        {matrix.running && gridTotal > 0 && (
          <div className="inline-flex items-center gap-2 rounded-full border border-[var(--accent-border)] bg-[var(--accent-soft)] px-3 py-1 text-[11px] font-medium text-[var(--accent)]">
            <span className="h-2 w-2 animate-pulse rounded-full bg-[var(--accent)]" />
            <span>
              后台持续生成中（{completedCount}/{gridTotal}）· 切换其他页面不会丢失进度
            </span>
          </div>
        )}
      </div>

      {matrix.labTab === "batch" ? (
        <div className="min-h-0 flex-1 overflow-y-auto p-5">
          <div className="mx-auto max-w-4xl space-y-4 rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-5">
            <div>
              <h2 className="text-base font-semibold">多行批量提示词投递队列（A1111 Prompts from File）</h2>
              <p className="mt-0.5 text-xs text-[var(--ink-secondary)]">
                每行一条提示词（以 <code className="font-mono-num">#</code> 开头的注释行自动忽略），一键批量进入可视化队列顺序出图。
              </p>
            </div>
            <div className="grid grid-cols-2 gap-3 text-xs sm:grid-cols-4">
              <label className="space-y-1">
                <span className="text-[var(--ink-secondary)]">模型</span>
                <select
                  value={matrix.baseModel}
                  onChange={(e) => matrix.patch({ baseModel: e.target.value })}
                  className="w-full rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-2 text-xs"
                >
                  {(health?.presets ?? []).map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.label}
                    </option>
                  ))}
                </select>
              </label>
              <label className="space-y-1">
                <span className="text-[var(--ink-secondary)]">LoRA</span>
                <select
                  value={matrix.baseLora}
                  onChange={(e) => matrix.patch({ baseLora: e.target.value })}
                  className="w-full rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-2 text-xs"
                >
                  <option value="">无 LoRA</option>
                  {(health?.loras ?? []).map((l) => (
                    <option key={l.id} value={l.id}>
                      {l.name}
                    </option>
                  ))}
                </select>
              </label>
              <label className="space-y-1">
                <span className="text-[var(--ink-secondary)]">尺寸</span>
                <input
                  type="text"
                  value={matrix.baseSize}
                  onChange={(e) => matrix.patch({ baseSize: e.target.value })}
                  className="font-mono-num w-full rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-2 text-xs"
                />
              </label>
              <label className="space-y-1">
                <span className="text-[var(--ink-secondary)]">自动 Kandinsky-SR</span>
                <select
                  value={matrix.batchSrScale}
                  onChange={(e) => matrix.patch({ batchSrScale: Number(e.target.value) as 0 | 2 })}
                  className="w-full rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-2 text-xs"
                >
                  <option value={0}>关闭</option>
                  <option value={2}>自动超清 ×2</option>
                </select>
              </label>
            </div>
            <textarea
              rows={10}
              value={matrix.batchLines}
              onChange={(e) => matrix.patch({ batchLines: e.target.value })}
              placeholder="每行输入一条提示词…"
              className="w-full rounded-xl border border-[var(--border-strong)] bg-[var(--bg-surface)] p-3.5 text-sm leading-relaxed outline-none focus:border-[var(--accent)]"
            />
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="font-mono-num text-xs text-[var(--ink-secondary)]">
                共识别 <strong>{parsedBatchPrompts.length}</strong> 条有效提示词
                {batchEnqueued !== null && (
                  <span className="ml-2 font-semibold text-[var(--ok)]">
                    ✓ 已成功加入队列（{batchEnqueued} 条），可切到「队列」查看实时缩略图进度
                  </span>
                )}
              </span>
              <button
                type="button"
                disabled={parsedBatchPrompts.length === 0}
                onClick={enqueueBatchPrompts}
                className="btn-primary-glow inline-flex items-center gap-1.5 rounded-lg px-5 py-2 text-xs font-semibold disabled:opacity-40"
              >
                <ListPlus className="h-4 w-4" />
                批量投递 {parsedBatchPrompts.length} 条到队列
              </button>
            </div>
          </div>
        </div>
      ) : (
        <div className="flex min-h-0 flex-1 flex-col overflow-y-auto p-4 lg:flex-row lg:gap-4">
          {/* Left Configuration Panel */}
          <div className="w-full shrink-0 space-y-3 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-4 lg:w-80 lg:overflow-y-auto">
            <div className="flex items-center gap-2">
              <Grid3x3 className="h-4 w-4 text-[var(--accent)]" />
              <h1 className="text-sm font-semibold text-[var(--ink-primary)]">X/Y/Z 参数矩阵实验室</h1>
            </div>
            <p className="text-xs text-[var(--ink-secondary)]">
              锁定 Seed 与基准提示词，按 X × Y 笛卡尔积后台跑批；切换导航页面不中断进度。
            </p>

            <label className="block space-y-1 text-xs">
              <span className="font-medium text-[var(--ink-secondary)]">基准提示词</span>
              <textarea
                rows={4}
                value={matrix.prompt}
                onChange={(e) => matrix.patch({ prompt: e.target.value })}
                className="w-full rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2 text-xs text-[var(--ink-primary)] outline-none focus:border-[var(--accent)]"
              />
            </label>

            <div className="grid grid-cols-2 gap-2 text-xs">
              <label className="space-y-1">
                <span className="text-[11px] text-[var(--ink-secondary)]">基准模型</span>
                <select
                  value={matrix.baseModel}
                  onChange={(e) => matrix.patch({ baseModel: e.target.value })}
                  className="w-full rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1.5 text-xs"
                >
                  {(health?.presets ?? []).map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.label}
                    </option>
                  ))}
                </select>
              </label>
              <label className="space-y-1">
                <span className="text-[11px] text-[var(--ink-secondary)]">基准 LoRA</span>
                <select
                  value={matrix.baseLora}
                  onChange={(e) => matrix.patch({ baseLora: e.target.value })}
                  className="w-full rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1.5 text-xs"
                >
                  <option value="">无 LoRA</option>
                  {(health?.loras ?? []).map((l) => (
                    <option key={l.id} value={l.id}>
                      {l.name}
                    </option>
                  ))}
                </select>
              </label>
              <label className="space-y-1">
                <span className="text-[11px] text-[var(--ink-secondary)]">固定 Seed</span>
                <input
                  type="text"
                  value={matrix.baseSeed}
                  onChange={(e) => matrix.patch({ baseSeed: e.target.value.replace(/[^\d]/g, "") })}
                  className="font-mono-num w-full rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1.5 text-xs"
                />
              </label>
              <label className="space-y-1">
                <span className="text-[11px] text-[var(--ink-secondary)]">基准尺寸</span>
                <input
                  type="text"
                  value={matrix.baseSize}
                  onChange={(e) => matrix.patch({ baseSize: e.target.value })}
                  className="font-mono-num w-full rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1.5 text-xs"
                />
              </label>
            </div>

            {/* X Axis */}
            <div className="space-y-1.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2.5">
              <div className="flex items-center justify-between text-xs">
                <span className="font-semibold text-[var(--accent)]">X 轴（列）</span>
                <button
                  type="button"
                  onClick={() => fillQuickValues("x", matrix.xAxis)}
                  className="text-[11px] text-[var(--accent)] hover:underline"
                >
                  自动填推荐值
                </button>
              </div>
              <select
                value={matrix.xAxis}
                onChange={(e) => {
                  const next = e.target.value as AxisKind;
                  matrix.patch({ xAxis: next });
                  fillQuickValues("x", next);
                }}
                className="w-full rounded border border-[var(--border-hairline)] bg-[var(--bg-panel)] px-2 py-1 text-xs"
              >
                {AXIS_OPTIONS.map((o) => (
                  <option key={o.value} value={o.value}>
                    {o.label}
                  </option>
                ))}
              </select>
              {matrix.xAxis !== "none" && (
                <input
                  type="text"
                  value={matrix.xValuesRaw}
                  onChange={(e) => matrix.patch({ xValuesRaw: e.target.value })}
                  placeholder={AXIS_OPTIONS.find((o) => o.value === matrix.xAxis)?.placeholder}
                  className="font-mono-num w-full rounded border border-[var(--border-hairline)] bg-[var(--bg-panel)] px-2 py-1.5 text-xs"
                />
              )}
            </div>

            {/* Y Axis */}
            <div className="space-y-1.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2.5">
              <div className="flex items-center justify-between text-xs">
                <span className="font-semibold text-[var(--ok)]">Y 轴（行）</span>
                <button
                  type="button"
                  onClick={() => fillQuickValues("y", matrix.yAxis)}
                  className="text-[11px] text-[var(--accent)] hover:underline"
                >
                  自动填推荐值
                </button>
              </div>
              <select
                value={matrix.yAxis}
                onChange={(e) => {
                  const next = e.target.value as AxisKind;
                  matrix.patch({ yAxis: next });
                  fillQuickValues("y", next);
                }}
                className="w-full rounded border border-[var(--border-hairline)] bg-[var(--bg-panel)] px-2 py-1 text-xs"
              >
                {AXIS_OPTIONS.map((o) => (
                  <option key={o.value} value={o.value}>
                    {o.label}
                  </option>
                ))}
              </select>
              {matrix.yAxis !== "none" && (
                <input
                  type="text"
                  value={matrix.yValuesRaw}
                  onChange={(e) => matrix.patch({ yValuesRaw: e.target.value })}
                  placeholder={AXIS_OPTIONS.find((o) => o.value === matrix.yAxis)?.placeholder}
                  className="font-mono-num w-full rounded border border-[var(--border-hairline)] bg-[var(--bg-panel)] px-2 py-1.5 text-xs"
                />
              )}
            </div>

            {/* Z Axis */}
            <div className="space-y-1.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2.5">
              <div className="flex items-center justify-between text-xs">
                <span className="font-semibold text-[var(--warn)]">Z 轴（分页，可选）</span>
                <button
                  type="button"
                  onClick={() => fillQuickValues("z", matrix.zAxis)}
                  className="text-[11px] text-[var(--accent)] hover:underline"
                >
                  自动填推荐值
                </button>
              </div>
              <select
                value={matrix.zAxis}
                onChange={(e) => {
                  const next = e.target.value as AxisKind;
                  matrix.patch({ zAxis: next });
                  fillQuickValues("z", next);
                }}
                className="w-full rounded border border-[var(--border-hairline)] bg-[var(--bg-panel)] px-2 py-1 text-xs"
              >
                {AXIS_OPTIONS.map((o) => (
                  <option key={o.value} value={o.value}>
                    {o.label}
                  </option>
                ))}
              </select>
              {matrix.zAxis !== "none" && (
                <input
                  type="text"
                  value={matrix.zValuesRaw}
                  onChange={(e) => matrix.patch({ zValuesRaw: e.target.value })}
                  placeholder={AXIS_OPTIONS.find((o) => o.value === matrix.zAxis)?.placeholder}
                  className="font-mono-num w-full rounded border border-[var(--border-hairline)] bg-[var(--bg-panel)] px-2 py-1.5 text-xs"
                />
              )}
            </div>

            <div className="flex items-center justify-between text-xs text-[var(--ink-secondary)]">
              <span>预计生成网格</span>
              <span className="font-mono-num font-semibold text-[var(--ink-primary)]">
                {xs.length} × {ys.length} × {zs.length} = {totalCells} 格
              </span>
            </div>

            {matrix.running ? (
              <button
                type="button"
                onClick={() => void matrix.stopMatrix()}
                className="inline-flex w-full items-center justify-center gap-1.5 rounded-lg bg-[var(--danger)] px-3 py-2 text-xs font-semibold text-white"
              >
                <Square className="h-3.5 w-3.5 fill-current" />
                停止矩阵跑批
              </button>
            ) : (
              <div className="space-y-2">
                <button
                  type="button"
                  disabled={!matrix.prompt.trim() || totalCells === 0}
                  onClick={handleStartMatrix}
                  className="inline-flex w-full items-center justify-center gap-1.5 rounded-lg bg-[var(--accent)] px-3 py-2 text-xs font-semibold text-white hover:bg-[var(--accent-hover)] disabled:opacity-40"
                >
                  <Play className="h-3.5 w-3.5 fill-current" />
                  运行 X/Y 对比矩阵
                </button>
                {gridTotal > 0 && incompleteCount > 0 && completedCount > 0 && (
                  <button
                    type="button"
                    onClick={() => void matrix.resumeIncomplete()}
                    className="inline-flex w-full items-center justify-center gap-1.5 rounded-lg border border-[var(--accent-border)] bg-[var(--accent-soft)] px-3 py-1.5 text-xs font-medium text-[var(--accent)] hover:bg-[var(--accent)] hover:text-white"
                  >
                    <RotateCcw className="h-3.5 w-3.5" />
                    续跑剩余 {incompleteCount} 格
                  </button>
                )}
              </div>
            )}
          </div>

          {/* Right Interactive Matrix Output */}
          <div className="mt-4 flex min-w-0 flex-1 flex-col overflow-auto rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-4 lg:mt-0">
            {matrix.gridMeta.xs.length === 0 ? (
              <div className="flex flex-1 flex-col items-center justify-center gap-2 py-16 text-center">
                <Grid3x3 className="h-9 w-9 text-[var(--ink-muted)]" />
                <p className="text-sm font-semibold text-[var(--ink-primary)]">尚未运行对比矩阵</p>
                <p className="max-w-md text-xs text-[var(--ink-secondary)]">
                  在左侧选择 X 轴与 Y 轴变量（如「LoRA 权重 0.5 / 0.7 / 0.85」×「不同 LoRA」或「Qwen 2.1 vs FLUX.3」），点击运行即可后台持续生成，切到其他页面再切回也会完整保留进度。
                </p>
              </div>
            ) : (
              <div className="space-y-3 overflow-auto">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="font-mono-num text-xs text-[var(--ink-secondary)]">
                      已完成 <strong className="text-[var(--ink-primary)]">{completedCount}</strong> / {gridTotal} 格
                      {errorCount > 0 && (
                        <span className="ml-1.5 text-[var(--danger)]">（{errorCount} 失败）</span>
                      )}
                    </span>
                    {matrix.gridMeta.zs.length > 1 && (
                      <div className="inline-flex rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-0.5 text-xs">
                        {matrix.gridMeta.zs.map((zLabel, zi) => (
                          <button
                            key={zLabel}
                            type="button"
                            onClick={() => matrix.patch({ activeZIdx: zi })}
                            className={`rounded px-2.5 py-0.5 font-mono-num text-[11px] ${
                              matrix.activeZIdx === zi ? "bg-[var(--accent)] text-white" : "text-[var(--ink-secondary)]"
                            }`}
                          >
                            Z: {zLabel}
                          </button>
                        ))}
                      </div>
                    )}
                  </div>
                  <div className="flex items-center gap-2">
                    {!matrix.running && (
                      <button
                        type="button"
                        onClick={() => matrix.clearResults()}
                        className="inline-flex items-center gap-1 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1 text-xs text-[var(--ink-secondary)] hover:border-[var(--danger)] hover:text-[var(--danger)]"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                        清空结果
                      </button>
                    )}
                    <button
                      type="button"
                      disabled={completedCount === 0 || exporting}
                      onClick={() => void exportContactSheetPng()}
                      className="inline-flex items-center gap-1.5 rounded-md border border-[var(--border-strong)] bg-[var(--bg-surface)] px-3 py-1 text-xs font-medium text-[var(--ink-primary)] hover:border-[var(--accent)] hover:text-[var(--accent)] disabled:opacity-40"
                    >
                      <Download className="h-3.5 w-3.5" />
                      {exporting ? "合成中…" : "导出当前页矩阵对比图 PNG"}
                    </button>
                  </div>
                </div>

                {/* Live progress bar */}
                {gridTotal > 0 && (matrix.running || completedCount < gridTotal) && (
                  <div className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--bg-surface)]">
                    <div
                      className="h-full rounded-full bg-[var(--accent)] transition-[width] duration-300"
                      style={{ width: `${Math.min(100, Math.round((completedCount / gridTotal) * 100))}%` }}
                    />
                  </div>
                )}

                <table className="w-full border-collapse">
                  <thead>
                    <tr>
                      <th className="w-32 border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2 text-left text-[11px] font-semibold text-[var(--ink-secondary)]">
                        Y \ X
                      </th>
                      {matrix.gridMeta.xs.map((x) => (
                        <th
                          key={x}
                          className="min-w-[200px] border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2 text-center font-mono-num text-xs font-semibold text-[var(--accent)]"
                        >
                          {x}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {matrix.gridMeta.ys.map((y, yi) => (
                      <tr key={y}>
                        <td className="border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2 font-mono-num text-xs font-semibold text-[var(--ok)]">
                          {y}
                        </td>
                        {matrix.gridMeta.xs.map((x, xi) => {
                          const cellKey = `${matrix.activeZIdx}:${yi}:${xi}`;
                          const cell = matrix.cells[cellKey];
                          return (
                            <td
                              key={`${yi}:${xi}`}
                              className="border border-[var(--border-hairline)] bg-[var(--bg-stage)] p-2 align-top"
                            >
                              <div className="group relative aspect-[3/4] overflow-hidden rounded-md bg-[var(--bg-canvas)]">
                                {cell?.url ? (
                                  <>
                                    <SmartImage
                                      src={resolveThumbUrl(cell.url)}
                                      fallbackSrc={resolveMediaUrl(cell.url)}
                                      alt={`${y} / ${x}`}
                                      onClick={() => setPreviewCell(cell)}
                                      title="点击放大查看原图与完整参数"
                                      className="h-full w-full cursor-zoom-in object-contain"
                                    />
                                    <button
                                      type="button"
                                      onClick={() => {
                                        wb.patch({
                                          model: cell.payload.model,
                                          prompt: cell.payload.prompt,
                                          loraPath: cell.payload.lora_path ?? null,
                                          loraScale: cell.payload.lora_scale ?? 0.85,
                                          seed: cell.payload.seed ? String(cell.payload.seed) : "",
                                          srScale: (cell.payload.sr_scale ?? 0) as 0 | 1 | 2 | 4,
                                          srCreativity: cell.payload.sr_creativity ?? 4,
                                        });
                                        wb.setStage({ activeImageUrl: cell.url, compareMode: false });
                                        wb.setRoute("workbench");
                                        showToast(`已采用矩阵格参数（${cell.yLabel} / ${cell.xLabel}）`, "ok");
                                      }}
                                      className="absolute bottom-2 right-2 inline-flex items-center gap-1 rounded bg-black/75 px-2 py-1 text-[10px] font-medium text-white opacity-100 transition-opacity hover:bg-[var(--accent)] lg:opacity-0 lg:group-hover:opacity-100"
                                    >
                                      采用此格参数
                                      <ArrowUpRight className="h-3 w-3" />
                                    </button>
                                  </>
                                ) : cell?.status === "running" ? (
                                  <div className="flex h-full flex-col items-center justify-center gap-1.5 px-2 text-center text-xs text-[var(--accent)]">
                                    <span className="h-2.5 w-2.5 animate-ping rounded-full bg-[var(--accent)]" />
                                    <span>{cell.progressText || "推理中…"}</span>
                                  </div>
                                ) : cell?.status === "error" ? (
                                  <div className="flex h-full flex-col items-center justify-center gap-2 p-3 text-center text-[11px] text-[var(--danger)]">
                                    <span>{cell.error || "失败"}</span>
                                    {!matrix.running && (
                                      <button
                                        type="button"
                                        onClick={() => void matrix.retryCell(cellKey)}
                                        className="inline-flex items-center gap-1 rounded border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2 py-1 text-[10px] font-medium text-[var(--ink-primary)] hover:border-[var(--accent)] hover:text-[var(--accent)]"
                                      >
                                        <RotateCcw className="h-3 w-3" />
                                        重试此格
                                      </button>
                                    )}
                                  </div>
                                ) : (
                                  <div className="flex h-full flex-col items-center justify-center gap-1.5 text-[11px] text-[var(--ink-muted)]">
                                    <span>等待中</span>
                                    {!matrix.running && cell && (
                                      <button
                                        type="button"
                                        onClick={() => void matrix.retryCell(cellKey)}
                                        className="rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-0.5 text-[10px] text-[var(--ink-secondary)] hover:border-[var(--accent)] hover:text-[var(--accent)]"
                                      >
                                        单独生成
                                      </button>
                                    )}
                                  </div>
                                )}
                              </div>
                              {cell?.elapsedMs && (
                                <div className="mt-1 text-right font-mono-num text-[10px] text-[var(--ink-muted)]">
                                  {(cell.elapsedMs / 1000).toFixed(1)}s
                                </div>
                              )}
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      )}

      {/* Matrix Cell Full-Resolution Inspection Modal */}
      <ModalDialog
        open={Boolean(previewCell?.url)}
        onClose={() => setPreviewCell(null)}
        title={previewCell ? `矩阵格检视 · ${previewCell.yLabel} / ${previewCell.xLabel}` : "矩阵格检视"}
        subtitle={
          previewCell
            ? `${previewCell.payload.model}${previewCell.payload.lora_path ? ` · ${previewCell.payload.lora_path}` : ""}${previewCell.payload.seed ? ` · Seed ${previewCell.payload.seed}` : ""}`
            : undefined
        }
        widthClass="w-[min(94vw,920px)]"
      >
        {previewCell?.url && (
          <div className="space-y-3 p-4">
            <div className="flex max-h-[60dvh] items-center justify-center overflow-hidden rounded-xl bg-[var(--bg-stage)] p-2">
              <img
                src={resolveMediaUrl(previewCell.url)}
                alt={previewCell.payload.prompt}
                className="max-h-[58dvh] max-w-full rounded-lg object-contain"
              />
            </div>
            <p className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3 text-xs leading-relaxed text-[var(--ink-primary)]">
              {previewCell.payload.prompt}
            </p>
            <div className="flex flex-wrap items-center justify-end gap-2">
              <a
                href={resolveMediaUrl(previewCell.url)}
                download
                className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border-strong)] px-3 py-1.5 text-xs font-medium text-[var(--ink-primary)] hover:bg-[var(--bg-hover)]"
              >
                <Download className="h-3.5 w-3.5" />
                下载原图
              </a>
              <button
                type="button"
                onClick={() => {
                  wb.patch({
                    model: previewCell.payload.model,
                    prompt: previewCell.payload.prompt,
                    loraPath: previewCell.payload.lora_path ?? null,
                    loraScale: previewCell.payload.lora_scale ?? 0.85,
                    seed: previewCell.payload.seed ? String(previewCell.payload.seed) : "",
                    srScale: (previewCell.payload.sr_scale ?? 0) as 0 | 1 | 2 | 4,
                    srCreativity: previewCell.payload.sr_creativity ?? 4,
                  });
                  wb.setStage({ activeImageUrl: previewCell.url!, compareMode: false });
                  setPreviewCell(null);
                  wb.setRoute("workbench");
                  showToast("已采用该矩阵格全套参数", "ok");
                }}
                className="inline-flex items-center gap-1.5 rounded-lg bg-[var(--accent)] px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-[var(--accent-hover)]"
              >
                <ArrowUpRight className="h-3.5 w-3.5" />
                采用此格参数并去工作台
              </button>
            </div>
          </div>
        )}
      </ModalDialog>
    </div>
  );
}
