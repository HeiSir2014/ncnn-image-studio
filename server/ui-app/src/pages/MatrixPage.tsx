import { useEffect, useRef, useState } from "react";
import { ArrowUpRight, Download, Grid3x3, ListPlus, Play, Square } from "lucide-react";
import { api, resolveMediaUrl } from "../api/client";
import type { GenerateRequestPayload, HealthResponse } from "../api/types";
import { ModalDialog } from "../components/ModalDialog";
import { useQueueStore } from "../stores/queueStore";
import { showToast } from "../stores/toastStore";
import { useWorkbenchStore } from "../stores/workbenchStore";

interface MatrixPageProps {
  health?: HealthResponse;
}

type AxisKind = "none" | "prompt_sr" | "model" | "lora" | "lora_scale" | "seed" | "sr_creativity" | "size";

interface MatrixCell {
  key: string;
  xLabel: string;
  yLabel: string;
  zLabel: string;
  status: "idle" | "running" | "done" | "error";
  url?: string;
  elapsedMs?: number;
  error?: string;
  payload: GenerateRequestPayload;
}

const AXIS_OPTIONS: Array<{ value: AxisKind; label: string; placeholder: string }> = [
  { value: "none", label: "不使用", placeholder: "" },
  { value: "prompt_sr", label: "Prompt S/R (搜索替换词)", placeholder: "自然散射光, 黄昏逆光, 霓虹冷光" },
  { value: "model", label: "模型 (Model)", placeholder: "qwen-image-2.1-turbo, flux3-klein" },
  { value: "lora", label: "风格 LoRA", placeholder: "none, lenovo.safetensors, canon.safetensors" },
  { value: "lora_scale", label: "LoRA 权重", placeholder: "0.5, 0.7, 0.85, 1.0" },
  { value: "seed", label: "随机种子 (Seed)", placeholder: "1001, 2002, 3003" },
  { value: "sr_creativity", label: "超分重绘强度 (×2)", placeholder: "2, 4, 5" },
  { value: "size", label: "尺寸 (W×H)", placeholder: "768x1024, 1024x1024" },
];

function applyAxis(
  payload: GenerateRequestPayload,
  kind: AxisKind,
  rawVal: string,
  allValues: string[]
): GenerateRequestPayload {
  const val = rawVal.trim();
  const next = { ...payload };
  if (kind === "prompt_sr" && val && allValues[0]) {
    const searchTerm = allValues[0].trim();
    if (searchTerm && next.prompt.includes(searchTerm)) {
      next.prompt = next.prompt.split(searchTerm).join(val);
    } else {
      next.prompt = `${next.prompt}，${val}`;
    }
  } else if (kind === "model" && val) {
    next.model = val;
  } else if (kind === "lora") {
    if (!val || val.toLowerCase() === "none" || val.toLowerCase() === "off") {
      delete next.lora_path;
      delete next.lora_scale;
    } else {
      next.lora_path = val;
      next.lora_scale = next.lora_scale ?? 0.85;
    }
  } else if (kind === "lora_scale") {
    const n = Number(val);
    if (Number.isFinite(n) && n > 0) next.lora_scale = n;
  } else if (kind === "seed") {
    const n = Number(val);
    if (Number.isFinite(n) && n > 0) next.seed = Math.trunc(n);
  } else if (kind === "sr_creativity") {
    const n = Number(val);
    if (Number.isFinite(n)) {
      next.sr_scale = 2;
      next.sr_creativity = Math.max(0, Math.min(8, Math.round(n)));
    }
  } else if (kind === "size" && val) {
    next.size = val;
    delete next.aspect_ratio;
    delete next.resolution;
  }
  return next;
}

export function MatrixPage({ health }: MatrixPageProps) {
  const wb = useWorkbenchStore();
  const queue = useQueueStore();
  const abortRef = useRef<AbortController | null>(null);

  const [labTab, setLabTab] = useState<"xyz" | "batch">("xyz");
  const [batchLines, setBatchLines] = useState(
    "清晨窗边自然散射光下的年轻东亚女性中近景肖像，胶片人像\n黄昏逆光下的江南古镇青石拱桥，电影胶片色调\n2D 日系手绘赛璐璐动画风格，夏日海边电车站少女"
  );
  const [batchSrScale, setBatchSrScale] = useState<0 | 2>(0);
  const [batchEnqueued, setBatchEnqueued] = useState<number | null>(null);

  const [prompt, setPrompt] = useState(
    wb.prompt || "清晨窗边自然散射光下的年轻东亚女性中近景肖像，浅灰素色墙面，米白粗针织开衫，自然哑光肤质与细碎发丝，胶片人像摄影"
  );
  const [baseModel, setBaseModel] = useState(wb.model || "qwen-image-2.1-turbo");
  const [baseLora, setBaseLora] = useState(wb.loraPath || "");
  const [baseSeed, setBaseSeed] = useState(wb.seed || "42001");
  const [baseSize, setBaseSize] = useState("864x1152");

  const [xAxis, setXAxis] = useState<AxisKind>("prompt_sr");
  const [xValuesRaw, setXValuesRaw] = useState("自然散射光, 黄昏侧逆光, 影棚柔和轮廓光");
  const [yAxis, setYAxis] = useState<AxisKind>("lora");
  const [yValuesRaw, setYValuesRaw] = useState(
    health?.loras?.slice(0, 2).map((l) => l.id).join(", ") || "none, lenovo.safetensors"
  );
  const [zAxis, setZAxis] = useState<AxisKind>("none");
  const [zValuesRaw, setZValuesRaw] = useState("");
  const [activeZIdx, setActiveZIdx] = useState(0);

  const [running, setRunning] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [cells, setCells] = useState<Record<string, MatrixCell>>({});
  const [previewCell, setPreviewCell] = useState<MatrixCell | null>(null);
  const [gridMeta, setGridMeta] = useState<{ xs: string[]; ys: string[]; zs: string[] }>({ xs: [], ys: [], zs: ["默认"] });

  useEffect(() => {
    const presets = health?.presets ?? [];
    if (presets.length > 0 && !presets.some((p) => p.id === baseModel)) {
      const preferred = presets.find((p) => p.onlineWorkers > 0) ?? presets[0];
      if (preferred) setBaseModel(preferred.id);
    }
  }, [health?.presets, baseModel]);

  const completedCount = Object.values(cells).filter((c) => c.status === "done" && c.url).length;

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
      canvas.width = rowLabelW + gridMeta.xs.length * (cellW + pad) + pad;
      canvas.height = headerH + gridMeta.ys.length * (cellH + pad) + pad;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;

      ctx.fillStyle = "#0b0d11";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.font = "600 16px sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillStyle = "#9aa4b8";
      gridMeta.xs.forEach((x, xi) => {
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

      for (let yi = 0; yi < gridMeta.ys.length; yi++) {
        const cy = headerH + pad + yi * (cellH + pad) + cellH / 2;
        ctx.fillStyle = "#eef2f8";
        ctx.textAlign = "center";
        ctx.fillText(gridMeta.ys[yi].slice(0, 18), rowLabelW / 2, cy);

        for (let xi = 0; xi < gridMeta.xs.length; xi++) {
          const cell = cells[`${activeZIdx}:${yi}:${xi}`];
          const x0 = rowLabelW + pad + xi * (cellW + pad);
          const y0 = headerH + pad + yi * (cellH + pad);
          ctx.fillStyle = "#12151b";
          ctx.fillRect(x0, y0, cellW, cellH);
          if (cell?.url) {
            try {
              const img = await loadImage(cell.url);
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

  const parseList = (raw: string): string[] =>
    raw
      .split(/[,，\n]+/)
      .map((s) => s.trim())
      .filter(Boolean)
      .slice(0, 6);

  const xs = xAxis === "none" ? ["默认"] : parseList(xValuesRaw);
  const ys = yAxis === "none" ? ["默认"] : parseList(yValuesRaw);
  const zs = zAxis === "none" ? ["默认"] : parseList(zValuesRaw);
  const totalCells = xs.length * ys.length * zs.length;

  const startMatrix = async () => {
    if (!prompt.trim() || totalCells === 0 || running) return;
    if (totalCells > 24 && !confirm(`本次将连续生成 ${totalCells} 张对比图，确定开始吗？`)) return;

    const ac = new AbortController();
    abortRef.current = ac;
    setRunning(true);
    setActiveZIdx(0);
    setGridMeta({ xs, ys, zs });

    const basePayload: GenerateRequestPayload = {
      model: baseModel,
      prompt: prompt.trim(),
      size: baseSize,
      seed: Number(baseSeed) || 42001,
      n: 1,
      output_format: "png",
      response_format: "url",
      stream: true,
      ...(baseLora ? { lora_path: baseLora, lora_scale: 0.85 } : {}),
    };

    const initialCells: Record<string, MatrixCell> = {};
    const orderedKeys: string[] = [];
    for (let zi = 0; zi < zs.length; zi++) {
      for (let yi = 0; yi < ys.length; yi++) {
        for (let xi = 0; xi < xs.length; xi++) {
          const key = `${zi}:${yi}:${xi}`;
          let p = { ...basePayload };
          if (xAxis !== "none") p = applyAxis(p, xAxis, xs[xi], xs);
          if (yAxis !== "none") p = applyAxis(p, yAxis, ys[yi], ys);
          if (zAxis !== "none") p = applyAxis(p, zAxis, zs[zi], zs);
          initialCells[key] = {
            key,
            xLabel: xs[xi],
            yLabel: ys[yi],
            zLabel: zs[zi],
            status: "idle",
            payload: p,
          };
          orderedKeys.push(key);
        }
      }
    }
    setCells(initialCells);

    for (const key of orderedKeys) {
      if (ac.signal.aborted) break;
      const cell = initialCells[key];
      setCells((prev) => ({ ...prev, [key]: { ...prev[key], status: "running" } }));
      try {
        const res = await api.streamGenerate(cell.payload, { signal: ac.signal });
        const first = res.items[0];
        setCells((prev) => ({
          ...prev,
          [key]: {
            ...prev[key],
            status: first?.url ? "done" : "error",
            url: first?.url,
            elapsedMs: first?.elapsed_ms,
            error: first?.url ? undefined : "未返回图像",
          },
        }));
      } catch (err) {
        if (ac.signal.aborted) break;
        setCells((prev) => ({
          ...prev,
          [key]: {
            ...prev[key],
            status: "error",
            error: err instanceof Error ? err.message : String(err),
          },
        }));
      }
    }

    abortRef.current = null;
    setRunning(false);
    window.dispatchEvent(new CustomEvent("studio:history-refresh"));
  };

  const fillQuickValues = (target: "x" | "y" | "z", kind: AxisKind) => {
    const presetVal =
      kind === "prompt_sr"
        ? "自然散射光, 黄昏侧逆光, 影棚柔和轮廓光"
        : kind === "model"
          ? (health?.presets ?? [])
              .filter((p) => p.onlineWorkers > 0)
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
    if (target === "x") setXValuesRaw(presetVal);
    else if (target === "y") setYValuesRaw(presetVal);
    else setZValuesRaw(presetVal);
  };

  const parsedBatchPrompts = batchLines
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0 && !l.startsWith("#"));

  const enqueueBatchPrompts = () => {
    if (parsedBatchPrompts.length === 0) return;
    for (const line of parsedBatchPrompts) {
      queue.enqueue(
        {
          model: baseModel,
          prompt: line,
          size: baseSize,
          n: 1,
          output_format: "png",
          response_format: "url",
          stream: true,
          ...(baseLora ? { lora_path: baseLora, lora_scale: 0.85 } : {}),
          ...(batchSrScale > 0 ? { sr_scale: batchSrScale, sr_creativity: 4 } : {}),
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
      <div className="flex items-center justify-between border-b border-[var(--border-hairline)] bg-[var(--bg-panel)] px-4 py-2.5">
        <div className="inline-flex rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-0.5 text-xs">
          <button
            type="button"
            onClick={() => setLabTab("xyz")}
            className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1 font-medium ${
              labTab === "xyz" ? "bg-[var(--accent)] text-white" : "text-[var(--ink-secondary)]"
            }`}
          >
            <Grid3x3 className="h-3.5 w-3.5" />
            X/Y/Z 参数矩阵（含 Prompt S/R）
          </button>
          <button
            type="button"
            onClick={() => setLabTab("batch")}
            className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1 font-medium ${
              labTab === "batch" ? "bg-[var(--accent)] text-white" : "text-[var(--ink-secondary)]"
            }`}
          >
            <ListPlus className="h-3.5 w-3.5" />
            多行批量 Prompt 跑批
          </button>
        </div>
      </div>

      {labTab === "batch" ? (
        <div className="min-h-0 flex-1 overflow-y-auto p-5">
          <div className="mx-auto max-w-4xl space-y-4 rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-5">
            <div>
              <h2 className="text-base font-semibold">多行批量提示词投递队列（A1111 Prompts from File）</h2>
              <p className="mt-0.5 text-xs text-[var(--ink-secondary)]">
                每行一条提示词（以 <code className="font-mono-num">#</code> 开头的注释行自动忽略），一键批量进入可视化队列顺序出图。
              </p>
            </div>
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 text-xs">
              <label className="space-y-1">
                <span className="text-[var(--ink-secondary)]">模型</span>
                <select
                  value={baseModel}
                  onChange={(e) => setBaseModel(e.target.value)}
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
                  value={baseLora}
                  onChange={(e) => setBaseLora(e.target.value)}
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
                  value={baseSize}
                  onChange={(e) => setBaseSize(e.target.value)}
                  className="font-mono-num w-full rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-2 text-xs"
                />
              </label>
              <label className="space-y-1">
                <span className="text-[var(--ink-secondary)]">自动 Kandinsky-SR</span>
                <select
                  value={batchSrScale}
                  onChange={(e) => setBatchSrScale(Number(e.target.value) as 0 | 2)}
                  className="w-full rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-2 text-xs"
                >
                  <option value={0}>关闭</option>
                  <option value={2}>自动超清 ×2</option>
                </select>
              </label>
            </div>
            <textarea
              rows={10}
              value={batchLines}
              onChange={(e) => setBatchLines(e.target.value)}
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
          锁定 Seed 与基准提示词，按 X × Y 笛卡尔积自动跑批并生成带标签的横评对比矩阵（A1111 经典评测范式）。
        </p>

        <label className="block space-y-1 text-xs">
          <span className="font-medium text-[var(--ink-secondary)]">基准提示词</span>
          <textarea
            rows={4}
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            className="w-full rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2 text-xs text-[var(--ink-primary)] outline-none focus:border-[var(--accent)]"
          />
        </label>

        <div className="grid grid-cols-2 gap-2 text-xs">
          <label className="space-y-1">
            <span className="text-[11px] text-[var(--ink-secondary)]">基准模型</span>
            <select
              value={baseModel}
              onChange={(e) => setBaseModel(e.target.value)}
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
              value={baseLora}
              onChange={(e) => setBaseLora(e.target.value)}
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
              value={baseSeed}
              onChange={(e) => setBaseSeed(e.target.value.replace(/[^\d]/g, ""))}
              className="font-mono-num w-full rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1.5 text-xs"
            />
          </label>
          <label className="space-y-1">
            <span className="text-[11px] text-[var(--ink-secondary)]">基准尺寸</span>
            <input
              type="text"
              value={baseSize}
              onChange={(e) => setBaseSize(e.target.value)}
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
              onClick={() => fillQuickValues("x", xAxis)}
              className="text-[11px] text-[var(--accent)] hover:underline"
            >
              自动填推荐值
            </button>
          </div>
          <select
            value={xAxis}
            onChange={(e) => {
              const next = e.target.value as AxisKind;
              setXAxis(next);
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
          {xAxis !== "none" && (
            <input
              type="text"
              value={xValuesRaw}
              onChange={(e) => setXValuesRaw(e.target.value)}
              placeholder={AXIS_OPTIONS.find((o) => o.value === xAxis)?.placeholder}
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
              onClick={() => fillQuickValues("y", yAxis)}
              className="text-[11px] text-[var(--accent)] hover:underline"
            >
              自动填推荐值
            </button>
          </div>
          <select
            value={yAxis}
            onChange={(e) => {
              const next = e.target.value as AxisKind;
              setYAxis(next);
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
          {yAxis !== "none" && (
            <input
              type="text"
              value={yValuesRaw}
              onChange={(e) => setYValuesRaw(e.target.value)}
              placeholder={AXIS_OPTIONS.find((o) => o.value === yAxis)?.placeholder}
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
              onClick={() => fillQuickValues("z", zAxis)}
              className="text-[11px] text-[var(--accent)] hover:underline"
            >
              自动填推荐值
            </button>
          </div>
          <select
            value={zAxis}
            onChange={(e) => {
              const next = e.target.value as AxisKind;
              setZAxis(next);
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
          {zAxis !== "none" && (
            <input
              type="text"
              value={zValuesRaw}
              onChange={(e) => setZValuesRaw(e.target.value)}
              placeholder={AXIS_OPTIONS.find((o) => o.value === zAxis)?.placeholder}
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

        {running ? (
          <button
            type="button"
            onClick={() => abortRef.current?.abort()}
            className="inline-flex w-full items-center justify-center gap-1.5 rounded-lg bg-[var(--danger)] px-3 py-2 text-xs font-semibold text-white"
          >
            <Square className="h-3.5 w-3.5 fill-current" />
            停止矩阵跑批
          </button>
        ) : (
          <button
            type="button"
            disabled={!prompt.trim() || totalCells === 0}
            onClick={() => void startMatrix()}
            className="inline-flex w-full items-center justify-center gap-1.5 rounded-lg bg-[var(--accent)] px-3 py-2 text-xs font-semibold text-white hover:bg-[var(--accent-hover)] disabled:opacity-40"
          >
            <Play className="h-3.5 w-3.5 fill-current" />
            运行 X/Y 对比矩阵
          </button>
        )}
      </div>

      {/* Right Interactive Matrix Output */}
      <div className="mt-4 flex min-w-0 flex-1 flex-col overflow-auto rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-4 lg:mt-0">
        {gridMeta.xs.length === 0 ? (
          <div className="flex flex-1 flex-col items-center justify-center gap-2 py-16 text-center">
            <Grid3x3 className="h-9 w-9 text-[var(--ink-muted)]" />
            <p className="text-sm font-semibold text-[var(--ink-primary)]">尚未运行对比矩阵</p>
            <p className="max-w-md text-xs text-[var(--ink-secondary)]">
              在左侧选择 X 轴与 Y 轴变量（如「LoRA 权重 0.5 / 0.7 / 0.85」×「不同 LoRA」或「Qwen 2.1 vs FLUX.3」），点击运行即可生成可点击复用的评测矩阵。
            </p>
          </div>
        ) : (
          <div className="space-y-3 overflow-auto">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-mono-num text-xs text-[var(--ink-secondary)]">
                  已完成 {completedCount} / {gridMeta.xs.length * gridMeta.ys.length * gridMeta.zs.length} 格
                </span>
                {gridMeta.zs.length > 1 && (
                  <div className="inline-flex rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-0.5 text-xs">
                    {gridMeta.zs.map((zLabel, zi) => (
                      <button
                        key={zLabel}
                        type="button"
                        onClick={() => setActiveZIdx(zi)}
                        className={`rounded px-2.5 py-0.5 font-mono-num text-[11px] ${
                          activeZIdx === zi ? "bg-[var(--accent)] text-white" : "text-[var(--ink-secondary)]"
                        }`}
                      >
                        Z: {zLabel}
                      </button>
                    ))}
                  </div>
                )}
              </div>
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
            <table className="w-full border-collapse">
              <thead>
                <tr>
                  <th className="w-32 border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2 text-left text-[11px] font-semibold text-[var(--ink-secondary)]">
                    Y \ X
                  </th>
                  {gridMeta.xs.map((x) => (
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
                {gridMeta.ys.map((y, yi) => (
                  <tr key={y}>
                    <td className="border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2 font-mono-num text-xs font-semibold text-[var(--ok)]">
                      {y}
                    </td>
                    {gridMeta.xs.map((x, xi) => {
                      const cell = cells[`${activeZIdx}:${yi}:${xi}`];
                      return (
                        <td
                          key={`${yi}:${xi}`}
                          className="border border-[var(--border-hairline)] bg-[var(--bg-stage)] p-2 align-top"
                        >
                          <div className="group relative aspect-[3/4] overflow-hidden rounded-md bg-[var(--bg-canvas)]">
                            {cell?.url ? (
                              <>
                                <img
                                  src={resolveMediaUrl(cell.url)}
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
                              <div className="flex h-full flex-col items-center justify-center gap-1.5 text-xs text-[var(--accent)]">
                                <span className="h-2.5 w-2.5 animate-ping rounded-full bg-[var(--accent)]" />
                                <span>推理中…</span>
                              </div>
                            ) : cell?.status === "error" ? (
                              <div className="flex h-full items-center justify-center p-3 text-center text-[11px] text-[var(--danger)]">
                                {cell.error || "失败"}
                              </div>
                            ) : (
                              <div className="flex h-full items-center justify-center text-[11px] text-[var(--ink-muted)]">
                                等待中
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
