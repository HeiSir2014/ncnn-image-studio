import { useEffect, useRef, useState } from "react";
import {
  Eraser,
  Eye,
  EyeOff,
  ImagePlus,
  Layers,
  Paintbrush,
  Redo2,
  Square,
  Trash2,
  Undo2,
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

type ToolKind = "brush" | "rect" | "eraser";

const COLORS = ["#ff3b30", "#4f6ef7", "#22c55e", "#f59e0b", "#ffffff", "#000000"];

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
  const [brushSize, setBrushSize] = useState(14);
  const [opacity, setOpacity] = useState(0.85);
  const [showOverlay, setShowOverlay] = useState(true);
  const [canvasSize, setCanvasSize] = useState<{ w: number; h: number }>({ w: 864, h: 864 });
  const [exporting, setExporting] = useState(false);

  const historyStack = useRef<ImageData[]>([]);
  const redoStack = useRef<ImageData[]>([]);
  const drawing = useRef(false);
  const rectStart = useRef<{ x: number; y: number } | null>(null);
  const rectSnapshot = useRef<ImageData | null>(null);

  // Load source image onto background layer when modal opens
  useEffect(() => {
    if (!open) return;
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
    const prev = historyStack.current[historyStack.current.length - 1];
    ctx.putImageData(prev, 0, 0);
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

  const onPointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const drawCanvas = drawCanvasRef.current;
    const ctx = drawCanvas?.getContext("2d");
    if (!drawCanvas || !ctx) return;
    drawCanvas.setPointerCapture(e.pointerId);
    drawing.current = true;
    const pt = toCanvasPoint(e);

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
      mCtx.drawImage(bgCanvas, 0, 0);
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
      title="图层遮罩与标注编辑器（Canvas Inpaint / ControlNet）"
      subtitle="绘制红框局部编辑区域或遮罩引导图，一键回传工作台参考图 / ControlNet 槽位"
      widthClass="w-[min(95vw,1060px)]"
    >
      <div className="flex flex-col">
        {/* Top Tool Strip */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-hairline)] bg-[var(--bg-panel)] px-4 py-2 text-xs">
          <div className="flex flex-wrap items-center gap-1.5">
            {(
              [
                { id: "brush", label: "画笔", icon: <Paintbrush className="h-3.5 w-3.5" /> },
                { id: "rect", label: "矩形框选", icon: <Square className="h-3.5 w-3.5" /> },
                { id: "eraser", label: "橡皮擦", icon: <Eraser className="h-3.5 w-3.5" /> },
              ] as const
            ).map((t) => (
              <button
                key={t.id}
                type="button"
                onClick={() => setTool(t.id)}
                className={`inline-flex items-center gap-1 rounded-md px-2.5 py-1 font-medium ${
                  tool === t.id
                    ? "bg-[var(--accent)] text-white"
                    : "border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)]"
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
                    if (tool === "eraser") setTool("brush");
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

            <label className="flex items-center gap-1.5 text-[11px] text-[var(--ink-secondary)]">
              <span>粗细</span>
              <input
                type="range"
                min={2}
                max={48}
                value={brushSize}
                onChange={(e) => setBrushSize(Number(e.target.value))}
                className="studio-range w-20"
              />
              <span className="font-mono-num w-6">{brushSize}</span>
            </label>

            <label className="flex items-center gap-1.5 text-[11px] text-[var(--ink-secondary)]">
              <span>透明度</span>
              <input
                type="range"
                min={0.2}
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
              onClick={() => setShowOverlay((v) => !v)}
              title="显示/隐藏涂鸦图层"
              className="rounded border border-[var(--border-hairline)] p-1.5 text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
            >
              {showOverlay ? <Eye className="h-3.5 w-3.5" /> : <EyeOff className="h-3.5 w-3.5" />}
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
              title="清空标注图层"
              className="rounded border border-[var(--border-hairline)] p-1.5 text-[var(--ink-secondary)] hover:text-[var(--danger)]"
            >
              <Trash2 className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>

        {/* Dual-Layer Canvas Viewport */}
        <div className="flex max-h-[62vh] min-h-[380px] items-center justify-center overflow-auto bg-[var(--bg-stage)] p-4">
          <div className="relative inline-block overflow-hidden rounded-lg border border-[var(--border-strong)] shadow-2xl">
            <canvas
              ref={bgCanvasRef}
              className="block max-h-[56vh] max-w-full object-contain"
              style={{ width: "auto", height: "auto", maxHeight: "56vh", maxWidth: "100%" }}
            />
            <canvas
              ref={drawCanvasRef}
              onPointerDown={onPointerDown}
              onPointerMove={onPointerMove}
              onPointerUp={onPointerUp}
              className={`absolute inset-0 h-full w-full cursor-crosshair touch-none ${
                showOverlay ? "opacity-100" : "opacity-0"
              }`}
            />
          </div>
        </div>

        {/* Export Footer */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border-hairline)] bg-[var(--bg-panel)] px-4 py-2.5 text-xs">
          <span className="font-mono-num text-[11px] text-[var(--ink-muted)]">
            画布尺寸 {canvasSize.w}×{canvasSize.h} · 支持在提示词中描述「修改红框区域内的…」
          </span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={exporting}
              onClick={() => void exportComposite("control")}
              className="inline-flex items-center gap-1.5 rounded-md border border-[var(--border-strong)] bg-[var(--bg-surface)] px-3 py-1.5 font-medium text-[var(--ink-primary)] hover:bg-[var(--bg-hover)] disabled:opacity-40"
            >
              <Layers className="h-3.5 w-3.5" />
              导出为 ControlNet 引导图
            </button>
            <button
              type="button"
              disabled={exporting}
              onClick={() => void exportComposite("ref")}
              className="inline-flex items-center gap-1.5 rounded-md bg-[var(--accent)] px-3.5 py-1.5 font-semibold text-white hover:bg-[var(--accent-hover)] disabled:opacity-40"
            >
              <ImagePlus className="h-3.5 w-3.5" />
              {exporting ? "上传中…" : "导出为编辑参考图"}
            </button>
          </div>
        </div>
      </div>
    </ModalDialog>
  );
}
