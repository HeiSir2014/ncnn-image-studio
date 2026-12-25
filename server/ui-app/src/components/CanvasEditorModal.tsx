import { useEffect, useRef, useState } from "react";
import {
  Eraser,
  Expand,
  Eye,
  EyeOff,
  Hand,
  ImagePlus,
  Layers,
  PaintBucket,
  Paintbrush,
  Pipette,
  Redo2,
  Square,
  Trash2,
  Undo2,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { api, resolveMediaUrl } from "../api/client";
import { ModalDialog } from "./ModalDialog";

interface CanvasEditorModalProps {
  open: boolean;
  onClose: () => void;
  sourceImageUrl: string | null;
  onExportAsRef: (uploadedUrl: string) => void;
  onExportAsControl: (uploadedUrl: string) => void;
}

type ToolKind = "brush" | "rect" | "fill" | "eyedropper" | "eraser" | "pan";

const COLORS = ["#ff3b30", "#6366f1", "#10b981", "#f59e0b", "#ffffff", "#000000"];

function hexToRgba(hex: string, alpha: number): [number, number, number, number] {
  const clean = hex.replace("#", "");
  const r = parseInt(clean.slice(0, 2), 16) || 0;
  const g = parseInt(clean.slice(2, 4), 16) || 0;
  const b = parseInt(clean.slice(4, 6), 16) || 0;
  return [r, g, b, Math.round(alpha * 255)];
}

export function CanvasEditorModal({
  open,
  onClose,
  sourceImageUrl,
  onExportAsRef,
  onExportAsControl,
}: CanvasEditorModalProps) {
  const bgCanvasRef = useRef<HTMLCanvasElement>(null);
  const drawCanvasRef = useRef<HTMLCanvasElement>(null);

  const [tool, setTool] = useState<ToolKind>("brush");
  const [color, setColor] = useState(COLORS[0]);
  const [brushSize, setBrushSize] = useState(16);
  const [opacity, setOpacity] = useState(0.85);
  const [showBg, setShowBg] = useState(true);
  const [showOverlay, setShowOverlay] = useState(true);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [canvasSize, setCanvasSize] = useState<{ w: number; h: number }>({ w: 864, h: 864 });
  const [exporting, setExporting] = useState(false);

  const historyStack = useRef<ImageData[]>([]);
  const redoStack = useRef<ImageData[]>([]);
  const drawing = useRef(false);
  const panOrigin = useRef<{ x: number; y: number } | null>(null);
  const rectStart = useRef<{ x: number; y: number } | null>(null);
  const rectSnapshot = useRef<ImageData | null>(null);

  useEffect(() => {
    if (!open) return;
    setZoom(1);
    setPan({ x: 0, y: 0 });
    const bgCanvas = bgCanvasRef.current;
    const drawCanvas = drawCanvasRef.current;
    if (!bgCanvas || !drawCanvas) return;

    const initEmpty = (w: number, h: number) => {
      bgCanvas.width = w;
      bgCanvas.height = h;
      drawCanvas.width = w;
      drawCanvas.height = h;
      setCanvasSize({ w, h });
      const dCtx = drawCanvas.getContext("2d");
      if (dCtx) {
        dCtx.clearRect(0, 0, w, h);
        historyStack.current = [dCtx.getImageData(0, 0, w, h)];
        redoStack.current = [];
      }
    };

    if (!sourceImageUrl) {
      initEmpty(864, 864);
      const bCtx = bgCanvas.getContext("2d");
      if (bCtx) {
        bCtx.fillStyle = "#141820";
        bCtx.fillRect(0, 0, 864, 864);
      }
      return;
    }

    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      const maxEdge = 1024;
      const scale = Math.min(1, maxEdge / Math.max(img.width, img.height));
      const w = Math.max(256, Math.round(img.width * scale));
      const h = Math.max(256, Math.round(img.height * scale));
      initEmpty(w, h);
      const bCtx = bgCanvas.getContext("2d");
      if (bCtx) {
        bCtx.clearRect(0, 0, w, h);
        bCtx.drawImage(img, 0, 0, w, h);
      }
    };
    img.src = resolveMediaUrl(sourceImageUrl);
  }, [open, sourceImageUrl]);

  const toCanvasPoint = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = drawCanvasRef.current!;
    const rect = canvas.getBoundingClientRect();
    return {
      x: ((e.clientX - rect.left) / rect.width) * canvas.width,
      y: ((e.clientY - rect.top) / rect.height) * canvas.height,
    };
  };

  const pushSnapshot = () => {
    const drawCanvas = drawCanvasRef.current;
    const ctx = drawCanvas?.getContext("2d");
    if (!drawCanvas || !ctx) return;
    historyStack.current.push(ctx.getImageData(0, 0, drawCanvas.width, drawCanvas.height));
    if (historyStack.current.length > 30) historyStack.current.shift();
    redoStack.current = [];
  };

  const handleUndo = () => {
    const drawCanvas = drawCanvasRef.current;
    const ctx = drawCanvas?.getContext("2d");
    if (!drawCanvas || !ctx || historyStack.current.length <= 1) return;
    const current = historyStack.current.pop()!;
    redoStack.current.push(current);
    ctx.putImageData(historyStack.current[historyStack.current.length - 1], 0, 0);
  };

  const handleRedo = () => {
    const drawCanvas = drawCanvasRef.current;
    const ctx = drawCanvas?.getContext("2d");
    if (!drawCanvas || !ctx || redoStack.current.length === 0) return;
    const next = redoStack.current.pop()!;
    historyStack.current.push(next);
    ctx.putImageData(next, 0, 0);
  };

  const handleClear = () => {
    const drawCanvas = drawCanvasRef.current;
    const ctx = drawCanvas?.getContext("2d");
    if (!drawCanvas || !ctx) return;
    ctx.clearRect(0, 0, drawCanvas.width, drawCanvas.height);
    pushSnapshot();
  };

  // Iterative scanline flood-fill on annotation layer (inspired by forge-neo-remi canvas/core/flood-fill.ts)
  const floodFillAt = (startX: number, startY: number) => {
    const drawCanvas = drawCanvasRef.current;
    const ctx = drawCanvas?.getContext("2d");
    if (!drawCanvas || !ctx) return;
    const w = drawCanvas.width;
    const h = drawCanvas.height;
    const sx = Math.max(0, Math.min(w - 1, Math.floor(startX)));
    const sy = Math.max(0, Math.min(h - 1, Math.floor(startY)));
    const imgData = ctx.getImageData(0, 0, w, h);
    const data = imgData.data;
    const startIdx = (sy * w + sx) * 4;
    const [tr, tg, tb, ta] = [data[startIdx], data[startIdx + 1], data[startIdx + 2], data[startIdx + 3]];
    const [fr, fg, fb, fa] = hexToRgba(color, opacity);
    if (Math.abs(tr - fr) < 4 && Math.abs(tg - fg) < 4 && Math.abs(tb - fb) < 4 && Math.abs(ta - fa) < 4) return;

    const visited = new Uint8Array(w * h);
    const stack: number[] = [sx, sy];
    const match = (idx: number) =>
      Math.abs(data[idx] - tr) <= 24 &&
      Math.abs(data[idx + 1] - tg) <= 24 &&
      Math.abs(data[idx + 2] - tb) <= 24 &&
      Math.abs(data[idx + 3] - ta) <= 24;

    while (stack.length > 0) {
      const y = stack.pop()!;
      const x = stack.pop()!;
      const p = y * w + x;
      if (x < 0 || x >= w || y < 0 || y >= h || visited[p]) continue;
      const idx = p * 4;
      if (!match(idx)) continue;
      visited[p] = 1;
      data[idx] = fr;
      data[idx + 1] = fg;
      data[idx + 2] = fb;
      data[idx + 3] = fa;
      stack.push(x + 1, y, x - 1, y, x, y + 1, x, y - 1);
    }
    ctx.putImageData(imgData, 0, 0);
    pushSnapshot();
  };

  // Outpaint canvas expander (extends canvas 15% on chosen edge for Qwen Edit outpainting)
  const expandOutpaint = (edge: "left" | "right" | "top" | "bottom") => {
    const bgCanvas = bgCanvasRef.current;
    const drawCanvas = drawCanvasRef.current;
    if (!bgCanvas || !drawCanvas) return;
    const padX = edge === "left" || edge === "right" ? Math.round(canvasSize.w * 0.2) : 0;
    const padY = edge === "top" || edge === "bottom" ? Math.round(canvasSize.h * 0.2) : 0;
    const newW = Math.min(1600, canvasSize.w + padX);
    const newH = Math.min(1600, canvasSize.h + padY);
    const offsetX = edge === "left" ? newW - canvasSize.w : 0;
    const offsetY = edge === "top" ? newH - canvasSize.h : 0;

    const tmpBg = document.createElement("canvas");
    tmpBg.width = canvasSize.w;
    tmpBg.height = canvasSize.h;
    tmpBg.getContext("2d")?.drawImage(bgCanvas, 0, 0);

    const tmpDraw = document.createElement("canvas");
    tmpDraw.width = canvasSize.w;
    tmpDraw.height = canvasSize.h;
    tmpDraw.getContext("2d")?.drawImage(drawCanvas, 0, 0);

    bgCanvas.width = newW;
    bgCanvas.height = newH;
    const bCtx = bgCanvas.getContext("2d")!;
    bCtx.fillStyle = "#ffffff";
    bCtx.fillRect(0, 0, newW, newH);
    bCtx.drawImage(tmpBg, offsetX, offsetY);

    drawCanvas.width = newW;
    drawCanvas.height = newH;
    const dCtx = drawCanvas.getContext("2d")!;
    dCtx.clearRect(0, 0, newW, newH);
    dCtx.drawImage(tmpDraw, offsetX, offsetY);
    setCanvasSize({ w: newW, h: newH });
    pushSnapshot();
  };

  const onPointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (tool === "pan") {
      panOrigin.current = { x: e.clientX - pan.x, y: e.clientY - pan.y };
      return;
    }
    const drawCanvas = drawCanvasRef.current;
    const bgCanvas = bgCanvasRef.current;
    const ctx = drawCanvas?.getContext("2d");
    if (!drawCanvas || !ctx) return;
    const pt = toCanvasPoint(e);

    if (tool === "eyedropper" && bgCanvas) {
      const bCtx = bgCanvas.getContext("2d");
      const px = bCtx?.getImageData(Math.floor(pt.x), Math.floor(pt.y), 1, 1).data;
      if (px) {
        const hex = `#${[px[0], px[1], px[2]].map((v) => v.toString(16).padStart(2, "0")).join("")}`;
        setColor(hex);
        setTool("brush");
      }
      return;
    }

    if (tool === "fill") {
      floodFillAt(pt.x, pt.y);
      return;
    }

    drawCanvas.setPointerCapture(e.pointerId);
    drawing.current = true;

    if (tool === "rect") {
      rectStart.current = pt;
      rectSnapshot.current = ctx.getImageData(0, 0, drawCanvas.width, drawCanvas.height);
      return;
    }

    ctx.save();
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.lineWidth = brushSize;
    if (tool === "eraser") {
      ctx.globalCompositeOperation = "destination-out";
      ctx.strokeStyle = "rgba(0,0,0,1)";
    } else {
      ctx.globalCompositeOperation = "source-over";
      ctx.globalAlpha = opacity;
      ctx.strokeStyle = color;
    }
    ctx.beginPath();
    ctx.moveTo(pt.x, pt.y);
    ctx.lineTo(pt.x + 0.1, pt.y + 0.1);
    ctx.stroke();
    ctx.restore();
  };

  const onPointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (tool === "pan" && panOrigin.current) {
      setPan({ x: e.clientX - panOrigin.current.x, y: e.clientY - panOrigin.current.y });
      return;
    }
    if (!drawing.current) return;
    const drawCanvas = drawCanvasRef.current;
    const ctx = drawCanvas?.getContext("2d");
    if (!drawCanvas || !ctx) return;
    const pt = toCanvasPoint(e);

    if (tool === "rect" && rectStart.current && rectSnapshot.current) {
      ctx.putImageData(rectSnapshot.current, 0, 0);
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = Math.max(3, brushSize / 2);
      ctx.globalAlpha = opacity;
      ctx.strokeRect(
        rectStart.current.x,
        rectStart.current.y,
        pt.x - rectStart.current.x,
        pt.y - rectStart.current.y
      );
      ctx.restore();
      return;
    }

    ctx.save();
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.lineWidth = brushSize;
    if (tool === "eraser") {
      ctx.globalCompositeOperation = "destination-out";
      ctx.strokeStyle = "rgba(0,0,0,1)";
    } else {
      ctx.globalCompositeOperation = "source-over";
      ctx.globalAlpha = opacity;
      ctx.strokeStyle = color;
    }
    ctx.lineTo(pt.x, pt.y);
    ctx.stroke();
    ctx.restore();
  };

  const onPointerUp = () => {
    panOrigin.current = null;
    if (!drawing.current) return;
    drawing.current = false;
    rectStart.current = null;
    rectSnapshot.current = null;
    pushSnapshot();
  };

  const exportComposite = async (mode: "ref" | "control") => {
    const bgCanvas = bgCanvasRef.current;
    const drawCanvas = drawCanvasRef.current;
    if (!bgCanvas || !drawCanvas || exporting) return;
    setExporting(true);
    try {
      const merged = document.createElement("canvas");
      merged.width = canvasSize.w;
      merged.height = canvasSize.h;
      const mCtx = merged.getContext("2d")!;
      if (showBg) mCtx.drawImage(bgCanvas, 0, 0);
      if (showOverlay) mCtx.drawImage(drawCanvas, 0, 0);
      const blob = await new Promise<Blob | null>((resolve) => merged.toBlob(resolve, "image/png"));
      if (!blob) return;
      const file = new File([blob], `canvas_${mode}_${Date.now()}.png`, { type: "image/png" });
      const uploaded = await api.uploadRefFile(file);
      if (mode === "ref") onExportAsRef(uploaded.url);
      else onExportAsControl(uploaded.url);
      onClose();
    } finally {
      setExporting(false);
    }
  };

  return (
    <ModalDialog
      open={open}
      onClose={onClose}
      title="专业图层遮罩与扩图编辑器（Forge-Neo Canvas）"
      subtitle="支持缩放平移、画笔/矩形/油漆桶填充/吸管、双层独立显隐与四边 Outpaint 扩图延展"
      widthClass="w-[min(95vw,1160px)]"
    >
      <div className="flex flex-col">
        {/* Top Tool Strip */}
        <div className="no-scrollbar flex items-center justify-between gap-2 overflow-x-auto border-b border-[var(--border-hairline)] bg-[var(--bg-panel)] px-3 py-2 text-xs sm:flex-wrap sm:px-4 sm:py-2.5">
          <div className="flex shrink-0 items-center gap-1.5 sm:flex-wrap">
            {(
              [
                { id: "brush", label: "画笔", icon: <Paintbrush className="h-3.5 w-3.5" /> },
                { id: "rect", label: "红框", icon: <Square className="h-3.5 w-3.5" /> },
                { id: "fill", label: "填充", icon: <PaintBucket className="h-3.5 w-3.5" /> },
                { id: "eyedropper", label: "吸管", icon: <Pipette className="h-3.5 w-3.5" /> },
                { id: "eraser", label: "橡皮", icon: <Eraser className="h-3.5 w-3.5" /> },
                { id: "pan", label: "平移", icon: <Hand className="h-3.5 w-3.5" /> },
              ] as const
            ).map((t) => (
              <button
                key={t.id}
                type="button"
                onClick={() => setTool(t.id)}
                className={`inline-flex items-center gap-1 rounded-lg px-2.5 py-1.5 font-medium ${
                  tool === t.id
                    ? "bg-[var(--accent)] text-white"
                    : "border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                }`}
              >
                {t.icon}
                {t.label}
              </button>
            ))}

            <div className="mx-1 h-4 w-px bg-[var(--border-hairline)]" />

            <div className="flex items-center gap-1">
              {COLORS.map((c) => (
                <button
                  key={c}
                  type="button"
                  onClick={() => {
                    setColor(c);
                    if (tool === "eraser" || tool === "pan") setTool("brush");
                  }}
                  aria-label={`颜色 ${c}`}
                  className={`h-5 w-5 rounded-full border border-[var(--border-strong)] ${
                    color === c && tool !== "eraser" ? "ring-2 ring-[var(--accent)]" : ""
                  }`}
                  style={{ backgroundColor: c }}
                />
              ))}
            </div>

            <div className="mx-1 h-4 w-px bg-[var(--border-hairline)]" />

            <label className="flex items-center gap-1.5 text-xs text-[var(--ink-secondary)]">
              <span>粗细</span>
              <input
                type="range"
                min={2}
                max={64}
                value={brushSize}
                onChange={(e) => setBrushSize(Number(e.target.value))}
                className="studio-range w-20"
              />
              <span className="font-mono-num w-6">{brushSize}</span>
            </label>

            <label className="flex items-center gap-1.5 text-xs text-[var(--ink-secondary)]">
              <span>不透明度</span>
              <input
                type="range"
                min={0.15}
                max={1}
                step={0.05}
                value={opacity}
                onChange={(e) => setOpacity(Number(e.target.value))}
                className="studio-range w-16"
              />
            </label>
          </div>

          <div className="flex items-center gap-1">
            <button
              type="button"
              onClick={() => setZoom((z) => Math.max(0.5, Number((z - 0.25).toFixed(2))))}
              aria-label="缩小画布"
              className="rounded border border-[var(--border-hairline)] p-1.5 text-[var(--ink-secondary)]"
            >
              <ZoomOut className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={() => {
                setZoom(1);
                setPan({ x: 0, y: 0 });
              }}
              className="font-mono-num rounded border border-[var(--border-hairline)] px-2 py-1 text-xs"
            >
              {Math.round(zoom * 100)}%
            </button>
            <button
              type="button"
              onClick={() => setZoom((z) => Math.min(3, Number((z + 0.25).toFixed(2))))}
              aria-label="放大画布"
              className="rounded border border-[var(--border-hairline)] p-1.5 text-[var(--ink-secondary)]"
            >
              <ZoomIn className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={handleUndo}
              title="撤销"
              className="rounded border border-[var(--border-hairline)] p-1.5 text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
            >
              <Undo2 className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={handleRedo}
              title="重做"
              className="rounded border border-[var(--border-hairline)] p-1.5 text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
            >
              <Redo2 className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={handleClear}
              title="清空涂鸦层"
              className="rounded border border-[var(--border-hairline)] p-1.5 text-[var(--ink-secondary)] hover:text-[var(--danger)]"
            >
              <Trash2 className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>

        {/* Layers + Outpaint Quick Strip */}
        <div className="no-scrollbar flex items-center justify-between gap-2 overflow-x-auto border-b border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 py-1.5 text-xs sm:flex-wrap sm:px-4">
          <div className="flex shrink-0 items-center gap-2 whitespace-nowrap">
            <span className="font-medium text-[var(--ink-secondary)]">图层显隐：</span>
            <button
              type="button"
              onClick={() => setShowBg((v) => !v)}
              className={`inline-flex items-center gap-1 rounded px-2 py-0.5 text-xs ${
                showBg ? "bg-[var(--accent-soft)] text-[var(--accent)]" : "text-[var(--ink-muted)]"
              }`}
            >
              {showBg ? <Eye className="h-3 w-3" /> : <EyeOff className="h-3 w-3" />}
              底图
            </button>
            <button
              type="button"
              onClick={() => setShowOverlay((v) => !v)}
              className={`inline-flex items-center gap-1 rounded px-2 py-0.5 text-xs ${
                showOverlay ? "bg-[var(--accent-soft)] text-[var(--accent)]" : "text-[var(--ink-muted)]"
              }`}
            >
              {showOverlay ? <Eye className="h-3 w-3" /> : <EyeOff className="h-3 w-3" />}
              标注/遮罩层
            </button>
          </div>
          <div className="flex items-center gap-1.5">
            <Expand className="h-3.5 w-3.5 text-[var(--accent)]" />
            <span className="text-[var(--ink-secondary)]">Outpaint 扩图延展 (+20%):</span>
            {(
              [
                { edge: "left", label: "向左" },
                { edge: "right", label: "向右" },
                { edge: "top", label: "向上" },
                { edge: "bottom", label: "向下" },
              ] as const
            ).map((item) => (
              <button
                key={item.edge}
                type="button"
                onClick={() => expandOutpaint(item.edge)}
                className="rounded border border-[var(--border-hairline)] bg-[var(--bg-panel)] px-2 py-0.5 text-xs hover:border-[var(--accent)] hover:text-[var(--accent)]"
              >
                {item.label}
              </button>
            ))}
          </div>
        </div>

        {/* Dual-Layer Zoomable Canvas Viewport */}
        <div
          className="flex max-h-[54dvh] min-h-[260px] items-center justify-center overflow-hidden bg-checker p-3 sm:min-h-[380px] sm:p-4"
          onWheel={(e) => {
            e.preventDefault();
            const d = e.deltaY < 0 ? 0.15 : -0.15;
            setZoom((z) => Math.max(0.5, Math.min(3, Number((z + d).toFixed(2)))));
          }}
        >
          <div
            className="relative inline-block overflow-hidden rounded-lg border border-[var(--border-strong)] shadow-2xl"
            style={{ transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})` }}
          >
            <canvas
              ref={bgCanvasRef}
              className={`block max-h-[52vh] max-w-full object-contain ${showBg ? "opacity-100" : "opacity-0"}`}
              style={{ width: "auto", height: "auto", maxHeight: "52vh", maxWidth: "100%" }}
            />
            <canvas
              ref={drawCanvasRef}
              onPointerDown={onPointerDown}
              onPointerMove={onPointerMove}
              onPointerUp={onPointerUp}
              className={`absolute inset-0 h-full w-full touch-none ${
                tool === "pan" ? "cursor-grab" : "cursor-crosshair"
              } ${showOverlay ? "opacity-100" : "opacity-0"}`}
            />
          </div>
        </div>

        {/* Export Footer */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border-hairline)] bg-[var(--bg-panel)] px-4 py-3 text-xs">
          <span className="font-mono-num text-[var(--ink-muted)]">
            画布 {canvasSize.w}×{canvasSize.h} · 滚轮缩放 · 扩图后可直接用 Qwen Edit 补全白边区域
          </span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={exporting}
              onClick={() => void exportComposite("control")}
              className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface)] px-3.5 py-2 font-medium text-[var(--ink-primary)] hover:bg-[var(--bg-hover)] disabled:opacity-40"
            >
              <Layers className="h-4 w-4" />
              导出为 ControlNet 引导图
            </button>
            <button
              type="button"
              disabled={exporting}
              onClick={() => void exportComposite("ref")}
              className="btn-primary-glow inline-flex items-center gap-1.5 rounded-lg px-4 py-2 font-semibold disabled:opacity-40"
            >
              <ImagePlus className="h-4 w-4" />
              {exporting ? "上传中…" : "导出为编辑参考图"}
            </button>
          </div>
        </div>
      </div>
    </ModalDialog>
  );
}
