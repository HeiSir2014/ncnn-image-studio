import { useEffect, useRef, useState } from "react";
import {
  Check,
  Crop,
  Download,
  Eraser,
  Expand,
  Eye,
  EyeOff,
  FlipHorizontal2,
  Hand,
  ImagePlus,
  Layers,
  Loader2,
  PaintBucket,
  Paintbrush,
  Pipette,
  Redo2,
  RotateCw,
  ScanFace,
  Square,
  Trash2,
  Undo2,
  X,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { api, resolveMediaUrl } from "../api/client";
import { clampCropRect, computeSafeFaceCropRect, type CropRect, type FaceBox } from "../lib/faceCropMath";
import { detectFacesOnCanvas } from "../lib/faceLandmarker";
import { showToast } from "../stores/toastStore";
import { ModalDialog } from "./ModalDialog";

interface CanvasEditorModalProps {
  open: boolean;
  onClose: () => void;
  sourceImageUrl: string | null;
  /** Optional label (e.g. `<image1>`) when editing an existing reference slot in place. */
  editingRefLabel?: string | null;
  onReplaceRef?: (uploadedUrl: string) => void;
  onExportAsRef: (uploadedUrl: string) => void;
  onExportAsControl: (uploadedUrl: string) => void;
}

type ToolKind = "brush" | "rect" | "fill" | "eyedropper" | "eraser" | "crop" | "pan";
type CropHandle = "move" | "nw" | "n" | "ne" | "e" | "se" | "s" | "sw" | "w";

interface DualSnapshot {
  w: number;
  h: number;
  bg: ImageData;
  draw: ImageData;
}

const COLORS = ["#ff3b30", "#6366f1", "#10b981", "#f59e0b", "#ffffff", "#000000"];

const CROP_ASPECTS: Array<{ label: string; value: number | null }> = [
  { label: "自由", value: null },
  { label: "1:1", value: 1 },
  { label: "3:4", value: 3 / 4 },
  { label: "4:3", value: 4 / 3 },
  { label: "9:16", value: 9 / 16 },
  { label: "16:9", value: 16 / 9 },
];

const FACE_MARGIN_PRESETS = [
  { label: "紧贴特写 30%", value: 30 },
  { label: "标准人像 55%", value: 55 },
  { label: "半身宽松 90%", value: 90 },
];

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
  editingRefLabel = null,
  onReplaceRef,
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

  // Interactive crop + MediaPipe FaceLandmarker v2 state
  const [cropRect, setCropRect] = useState<CropRect | null>(null);
  const [cropAspect, setCropAspect] = useState<number | null>(null);
  const [faceDetecting, setFaceDetecting] = useState(false);
  const [faceError, setFaceError] = useState<string | null>(null);
  const [detectedFaces, setDetectedFaces] = useState<FaceBox[]>([]);
  const [selectedFaceIdx, setSelectedFaceIdx] = useState(0);
  const [faceMarginPct, setFaceMarginPct] = useState(55);

  const historyStack = useRef<DualSnapshot[]>([]);
  const redoStack = useRef<DualSnapshot[]>([]);
  const drawing = useRef(false);
  const panOrigin = useRef<{ x: number; y: number } | null>(null);
  const rectStart = useRef<{ x: number; y: number } | null>(null);
  const rectSnapshot = useRef<ImageData | null>(null);
  const cropDragRef = useRef<{
    handle: CropHandle;
    startClientX: number;
    startClientY: number;
    startRect: CropRect;
    scaleX: number;
    scaleY: number;
  } | null>(null);

  const captureDualSnapshot = (): DualSnapshot | null => {
    const bg = bgCanvasRef.current;
    const draw = drawCanvasRef.current;
    const bCtx = bg?.getContext("2d");
    const dCtx = draw?.getContext("2d");
    if (!bg || !draw || !bCtx || !dCtx || bg.width === 0 || bg.height === 0) return null;
    return {
      w: bg.width,
      h: bg.height,
      bg: bCtx.getImageData(0, 0, bg.width, bg.height),
      draw: dCtx.getImageData(0, 0, draw.width, draw.height),
    };
  };

  const restoreDualSnapshot = (snap: DualSnapshot) => {
    const bg = bgCanvasRef.current;
    const draw = drawCanvasRef.current;
    if (!bg || !draw) return;
    bg.width = snap.w;
    bg.height = snap.h;
    draw.width = snap.w;
    draw.height = snap.h;
    bg.getContext("2d")?.putImageData(snap.bg, 0, 0);
    draw.getContext("2d")?.putImageData(snap.draw, 0, 0);
    setCanvasSize({ w: snap.w, h: snap.h });
    setCropRect(null);
    setDetectedFaces([]);
  };

  const pushSnapshot = () => {
    const snap = captureDualSnapshot();
    if (!snap) return;
    historyStack.current.push(snap);
    if (historyStack.current.length > 24) historyStack.current.shift();
    redoStack.current = [];
  };

  useEffect(() => {
    if (!open) return;
    setZoom(1);
    setPan({ x: 0, y: 0 });
    setCropRect(null);
    setDetectedFaces([]);
    setSelectedFaceIdx(0);
    setFaceError(null);
    setTool("brush");
    const bgCanvas = bgCanvasRef.current;
    const drawCanvas = drawCanvasRef.current;
    if (!bgCanvas || !drawCanvas) return;

    const initEmpty = (w: number, h: number, fillBg?: string) => {
      bgCanvas.width = w;
      bgCanvas.height = h;
      drawCanvas.width = w;
      drawCanvas.height = h;
      setCanvasSize({ w, h });
      const bCtx = bgCanvas.getContext("2d");
      const dCtx = drawCanvas.getContext("2d");
      if (bCtx && fillBg) {
        bCtx.fillStyle = fillBg;
        bCtx.fillRect(0, 0, w, h);
      }
      if (dCtx) {
        dCtx.clearRect(0, 0, w, h);
      }
    };

    if (!sourceImageUrl) {
      initEmpty(864, 864, "#141820");
      const snap = captureDualSnapshot();
      historyStack.current = snap ? [snap] : [];
      redoStack.current = [];
      return;
    }

    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      const maxEdge = 1280;
      const scale = Math.min(1, maxEdge / Math.max(img.width, img.height));
      const w = Math.max(256, Math.round(img.width * scale));
      const h = Math.max(256, Math.round(img.height * scale));
      initEmpty(w, h);
      const bCtx = bgCanvas.getContext("2d");
      if (bCtx) {
        bCtx.clearRect(0, 0, w, h);
        bCtx.drawImage(img, 0, 0, w, h);
      }
      const snap = captureDualSnapshot();
      historyStack.current = snap ? [snap] : [];
      redoStack.current = [];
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

  const handleUndo = () => {
    if (historyStack.current.length <= 1) return;
    const current = historyStack.current.pop()!;
    redoStack.current.push(current);
    restoreDualSnapshot(historyStack.current[historyStack.current.length - 1]);
  };

  const handleRedo = () => {
    if (redoStack.current.length === 0) return;
    const next = redoStack.current.pop()!;
    historyStack.current.push(next);
    restoreDualSnapshot(next);
  };

  const handleClear = () => {
    const drawCanvas = drawCanvasRef.current;
    const ctx = drawCanvas?.getContext("2d");
    if (!drawCanvas || !ctx) return;
    ctx.clearRect(0, 0, drawCanvas.width, drawCanvas.height);
    pushSnapshot();
  };

  const enterManualCropMode = (aspect: number | null = cropAspect) => {
    setTool("crop");
    setFaceError(null);
    if (detectedFaces.length > 0 && detectedFaces[selectedFaceIdx]) {
      setCropRect(
        computeSafeFaceCropRect(detectedFaces[selectedFaceIdx], canvasSize.w, canvasSize.h, {
          marginPct: faceMarginPct,
          aspectRatio: aspect,
        })
      );
      return;
    }
    const baseW = Math.round(canvasSize.w * 0.8);
    const baseH = Math.round(canvasSize.h * 0.8);
    let w = baseW;
    let h = baseH;
    if (aspect && aspect > 0) {
      if (w / h > aspect) w = Math.round(h * aspect);
      else h = Math.round(w / aspect);
    }
    setCropRect(
      clampCropRect(
        { x: Math.round((canvasSize.w - w) / 2), y: Math.round((canvasSize.h - h) / 2), width: w, height: h },
        canvasSize.w,
        canvasSize.h
      )
    );
  };

  const handleAspectChange = (nextAspect: number | null) => {
    setCropAspect(nextAspect);
    if (detectedFaces.length > 0 && detectedFaces[selectedFaceIdx]) {
      setCropRect(
        computeSafeFaceCropRect(detectedFaces[selectedFaceIdx], canvasSize.w, canvasSize.h, {
          marginPct: faceMarginPct,
          aspectRatio: nextAspect,
        })
      );
      return;
    }
    if (cropRect && nextAspect) {
      const cx = cropRect.x + cropRect.width / 2;
      const cy = cropRect.y + cropRect.height / 2;
      let w = cropRect.width;
      let h = Math.round(w / nextAspect);
      if (h > canvasSize.h) {
        h = canvasSize.h;
        w = Math.round(h * nextAspect);
      }
      if (w > canvasSize.w) {
        w = canvasSize.w;
        h = Math.round(w / nextAspect);
      }
      setCropRect(clampCropRect({ x: cx - w / 2, y: cy - h / 2, width: w, height: h }, canvasSize.w, canvasSize.h));
    }
  };

  const handleFaceMarginChange = (nextMargin: number) => {
    setFaceMarginPct(nextMargin);
    if (detectedFaces.length > 0 && detectedFaces[selectedFaceIdx]) {
      setCropRect(
        computeSafeFaceCropRect(detectedFaces[selectedFaceIdx], canvasSize.w, canvasSize.h, {
          marginPct: nextMargin,
          aspectRatio: cropAspect,
        })
      );
    }
  };

  const handleSelectFace = (idx: number) => {
    setSelectedFaceIdx(idx);
    const face = detectedFaces[idx];
    if (face) {
      setCropRect(
        computeSafeFaceCropRect(face, canvasSize.w, canvasSize.h, {
          marginPct: faceMarginPct,
          aspectRatio: cropAspect,
        })
      );
    }
  };

  // Run MediaPipe FaceLandmarker v2 directly in-browser
  const handleDetectFaces = async () => {
    const bgCanvas = bgCanvasRef.current;
    if (!bgCanvas || faceDetecting) return;
    setFaceDetecting(true);
    setFaceError(null);
    try {
      const faces = await detectFacesOnCanvas(bgCanvas);
      setTool("crop");
      if (faces.length === 0) {
        setDetectedFaces([]);
        enterManualCropMode(cropAspect);
        const msg = "未检测到清晰人脸，已切换为手动框选裁切";
        setFaceError(msg);
        showToast(msg, "warn");
        return;
      }
      setDetectedFaces(faces);
      setSelectedFaceIdx(0);
      const safeRect = computeSafeFaceCropRect(faces[0], canvasSize.w, canvasSize.h, {
        marginPct: faceMarginPct,
        aspectRatio: cropAspect,
      });
      setCropRect(safeRect);
      showToast(
        `FaceLandmarker v2 检测到 ${faces.length} 张人脸（已加 ${faceMarginPct}% 安全边缘）`,
        "ok"
      );
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setFaceError(msg);
      enterManualCropMode(cropAspect);
      showToast(msg, "warn");
    } finally {
      setFaceDetecting(false);
    }
  };

  const applyCropToCanvases = (rect: CropRect): boolean => {
    const bgCanvas = bgCanvasRef.current;
    const drawCanvas = drawCanvasRef.current;
    if (!bgCanvas || !drawCanvas) return false;
    const safe = clampCropRect(rect, canvasSize.w, canvasSize.h, 32);

    const tmpBg = document.createElement("canvas");
    tmpBg.width = safe.width;
    tmpBg.height = safe.height;
    tmpBg.getContext("2d")?.drawImage(bgCanvas, safe.x, safe.y, safe.width, safe.height, 0, 0, safe.width, safe.height);

    const tmpDraw = document.createElement("canvas");
    tmpDraw.width = safe.width;
    tmpDraw.height = safe.height;
    tmpDraw.getContext("2d")?.drawImage(drawCanvas, safe.x, safe.y, safe.width, safe.height, 0, 0, safe.width, safe.height);

    bgCanvas.width = safe.width;
    bgCanvas.height = safe.height;
    bgCanvas.getContext("2d")?.drawImage(tmpBg, 0, 0);

    drawCanvas.width = safe.width;
    drawCanvas.height = safe.height;
    drawCanvas.getContext("2d")?.drawImage(tmpDraw, 0, 0);

    setCanvasSize({ w: safe.width, h: safe.height });
    setCropRect(null);
    setDetectedFaces([]);
    setSelectedFaceIdx(0);
    setZoom(1);
    setPan({ x: 0, y: 0 });
    setTool("brush");
    pushSnapshot();
    return true;
  };

  const handleApplyCrop = () => {
    if (!cropRect) return;
    if (applyCropToCanvases(cropRect)) {
      showToast(`已裁切为 ${cropRect.width}×${cropRect.height}`, "ok", 1800);
    }
  };

  const handleCropAndExportRef = async () => {
    if (!cropRect || exporting) return;
    if (applyCropToCanvases(cropRect)) {
      await exportComposite(onReplaceRef ? "replace" : "ref");
    }
  };

  const transformCanvases = (kind: "rotate90" | "flipH") => {
    const bgCanvas = bgCanvasRef.current;
    const drawCanvas = drawCanvasRef.current;
    if (!bgCanvas || !drawCanvas) return;
    const oldW = bgCanvas.width;
    const oldH = bgCanvas.height;
    const nextW = kind === "rotate90" ? oldH : oldW;
    const nextH = kind === "rotate90" ? oldW : oldH;

    const applyToOne = (src: HTMLCanvasElement) => {
      const tmp = document.createElement("canvas");
      tmp.width = nextW;
      tmp.height = nextH;
      const tCtx = tmp.getContext("2d");
      if (!tCtx) return;
      tCtx.save();
      if (kind === "rotate90") {
        tCtx.translate(nextW, 0);
        tCtx.rotate(Math.PI / 2);
      } else {
        tCtx.translate(nextW, 0);
        tCtx.scale(-1, 1);
      }
      tCtx.drawImage(src, 0, 0);
      tCtx.restore();
      src.width = nextW;
      src.height = nextH;
      src.getContext("2d")?.drawImage(tmp, 0, 0);
    };

    applyToOne(bgCanvas);
    applyToOne(drawCanvas);
    setCanvasSize({ w: nextW, h: nextH });
    setCropRect(null);
    setDetectedFaces([]);
    pushSnapshot();
  };

  // Keyboard Undo/Redo shortcuts (Cmd/Ctrl+Z and Cmd/Ctrl+Shift+Z) while modal is open
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "z") {
        e.preventDefault();
        if (e.shiftKey) handleRedo();
        else handleUndo();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  // Interactive crop box pointer drag / 8-handle resize
  const startCropDrag = (handle: CropHandle, e: React.PointerEvent) => {
    e.preventDefault();
    e.stopPropagation();
    const bg = bgCanvasRef.current;
    if (!bg || !cropRect) return;
    const domRect = bg.getBoundingClientRect();
    if (domRect.width <= 0 || domRect.height <= 0) return;
    cropDragRef.current = {
      handle,
      startClientX: e.clientX,
      startClientY: e.clientY,
      startRect: { ...cropRect },
      scaleX: canvasSize.w / domRect.width,
      scaleY: canvasSize.h / domRect.height,
    };

    const onMove = (ev: PointerEvent) => {
      const drag = cropDragRef.current;
      if (!drag) return;
      const dx = (ev.clientX - drag.startClientX) * drag.scaleX;
      const dy = (ev.clientY - drag.startClientY) * drag.scaleY;
      const s = drag.startRect;
      const minPx = 32;

      if (drag.handle === "move") {
        setCropRect(
          clampCropRect({ x: s.x + dx, y: s.y + dy, width: s.width, height: s.height }, canvasSize.w, canvasSize.h, minPx)
        );
        return;
      }

      let x1 = s.x;
      let y1 = s.y;
      let x2 = s.x + s.width;
      let y2 = s.y + s.height;

      if (drag.handle.includes("w")) x1 = Math.max(0, Math.min(x2 - minPx, s.x + dx));
      if (drag.handle.includes("e")) x2 = Math.min(canvasSize.w, Math.max(x1 + minPx, s.x + s.width + dx));
      if (drag.handle.includes("n")) y1 = Math.max(0, Math.min(y2 - minPx, s.y + dy));
      if (drag.handle.includes("s")) y2 = Math.min(canvasSize.h, Math.max(y1 + minPx, s.y + s.height + dy));

      let w = x2 - x1;
      let h = y2 - y1;
      if (cropAspect && cropAspect > 0) {
        if (drag.handle === "n" || drag.handle === "s") {
          w = h * cropAspect;
          const cx = (x1 + x2) / 2;
          x1 = cx - w / 2;
        } else {
          h = w / cropAspect;
          if (drag.handle.includes("n")) y1 = y2 - h;
        }
        if (w > canvasSize.w) {
          w = canvasSize.w;
          h = w / cropAspect;
        }
        if (h > canvasSize.h) {
          h = canvasSize.h;
          w = h * cropAspect;
        }
      }

      setCropRect(clampCropRect({ x: x1, y: y1, width: w, height: h }, canvasSize.w, canvasSize.h, minPx));
    };

    const onUp = () => {
      cropDragRef.current = null;
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
    };

    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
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

  // Outpaint canvas expander (extends canvas 20% on chosen edge for Qwen Edit outpainting)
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
    setCropRect(null);
    setDetectedFaces([]);
    pushSnapshot();
  };

  const onPointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (tool === "crop") return;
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
    if (tool === "crop") return;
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

  const buildCompositeBlob = async (): Promise<Blob | null> => {
    if (tool === "crop" && cropRect) {
      applyCropToCanvases(cropRect);
    }
    const bgCanvas = bgCanvasRef.current;
    const drawCanvas = drawCanvasRef.current;
    if (!bgCanvas || !drawCanvas) return null;
    const merged = document.createElement("canvas");
    merged.width = bgCanvas.width;
    merged.height = bgCanvas.height;
    const mCtx = merged.getContext("2d")!;
    if (showBg) mCtx.drawImage(bgCanvas, 0, 0);
    if (showOverlay) mCtx.drawImage(drawCanvas, 0, 0);
    return new Promise<Blob | null>((resolve) => merged.toBlob(resolve, "image/png"));
  };

  const handleDownloadPng = async () => {
    if (exporting) return;
    setExporting(true);
    try {
      const blob = await buildCompositeBlob();
      if (!blob) return;
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `studio-edited-${Date.now()}.png`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      showToast("已导出保存 PNG 到本地", "ok", 1800);
    } finally {
      setExporting(false);
    }
  };

  const exportComposite = async (mode: "replace" | "ref" | "control") => {
    if (exporting) return;
    setExporting(true);
    try {
      const blob = await buildCompositeBlob();
      if (!blob) return;
      const file = new File([blob], `canvas_${mode}_${Date.now()}.png`, { type: "image/png" });
      const uploaded = await api.uploadRefFile(file);
      if (mode === "replace" && onReplaceRef) {
        onReplaceRef(uploaded.url);
        showToast(`已替换更新参考图${editingRefLabel ? ` ${editingRefLabel}` : ""}`, "ok");
      } else if (mode === "ref") {
        onExportAsRef(uploaded.url);
        showToast("已追加到工作台参考图槽位", "ok");
      } else {
        onExportAsControl(uploaded.url);
        showToast("已导出为 ControlNet 引导图", "ok");
      }
      onClose();
    } finally {
      setExporting(false);
    }
  };

  return (
    <ModalDialog
      open={open}
      onClose={onClose}
      title="专业图层标注、人脸智能裁切与扩图编辑器"
      subtitle="支持手动/比例裁切、MediaPipe FaceLandmarker v2 浏览器端人脸检测一键裁剪（带安全边缘）、标注遮罩与四边扩图"
      widthClass="w-[min(95vw,1180px)]"
    >
      <div className="flex flex-col">
        {/* Top Tool Strip */}
        <div className="no-scrollbar flex items-center justify-between gap-2 overflow-x-auto border-b border-[var(--border-hairline)] bg-[var(--bg-panel)] px-3 py-2 text-xs sm:flex-wrap sm:overflow-visible sm:px-4 sm:py-2.5">
          <div className="flex shrink-0 items-center gap-1.5 sm:min-w-0 sm:flex-1 sm:shrink sm:flex-wrap">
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
                onClick={() => {
                  setTool(t.id);
                  if (cropRect) setCropRect(null);
                }}
                className={`inline-flex shrink-0 items-center gap-1 rounded-lg px-2.5 py-1.5 font-medium ${
                  tool === t.id
                    ? "bg-[var(--accent)] text-white"
                    : "border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                }`}
              >
                {t.icon}
                {t.label}
              </button>
            ))}

            <button
              type="button"
              onClick={() => {
                if (tool === "crop" && cropRect) {
                  setTool("brush");
                  setCropRect(null);
                } else {
                  enterManualCropMode(cropAspect);
                }
              }}
              className={`inline-flex shrink-0 items-center gap-1 rounded-lg px-2.5 py-1.5 font-medium ${
                tool === "crop"
                  ? "bg-[var(--accent)] text-white"
                  : "border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
              }`}
            >
              <Crop className="h-3.5 w-3.5" />
              裁切
            </button>

            <button
              type="button"
              disabled={faceDetecting}
              onClick={() => void handleDetectFaces()}
              title="使用浏览器端 MediaPipe FaceLandmarker v2 自动识别人脸并套用可调安全冗余边缘"
              className="inline-flex shrink-0 items-center gap-1.5 rounded-lg border border-[var(--ok)]/50 bg-[var(--ok-soft)] px-2.5 py-1.5 font-semibold text-[var(--ok)] transition-colors hover:bg-[var(--ok)] hover:text-white disabled:opacity-50"
            >
              {faceDetecting ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <ScanFace className="h-3.5 w-3.5" />}
              {faceDetecting ? "人脸检测中…" : "AI 人脸裁切"}
            </button>

            {tool !== "crop" && (
              <>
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

                <label className="flex shrink-0 items-center gap-1.5 whitespace-nowrap text-xs text-[var(--ink-secondary)]">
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

                <label className="flex shrink-0 items-center gap-1.5 whitespace-nowrap text-xs text-[var(--ink-secondary)]">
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
              </>
            )}
          </div>

          <div className="flex shrink-0 items-center gap-1">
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
              onClick={() => transformCanvases("rotate90")}
              title="顺时针旋转 90°"
              className="rounded border border-[var(--border-hairline)] p-1.5 text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
            >
              <RotateCw className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={() => transformCanvases("flipH")}
              title="水平镜像翻转"
              className="rounded border border-[var(--border-hairline)] p-1.5 text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
            >
              <FlipHorizontal2 className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={handleUndo}
              title="撤销 (⌘Z)"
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

        {/* Interactive Crop & FaceLandmarker Safe-Margin Control Bar (shown in Crop mode) */}
        {tool === "crop" && cropRect ? (
          <div className="space-y-2 border-b border-[var(--accent-border)] bg-[var(--accent-soft)]/70 px-3 py-2 text-xs sm:px-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="font-semibold text-[var(--ink-primary)]">比例锁定：</span>
                {CROP_ASPECTS.map((ar) => (
                  <button
                    key={ar.label}
                    type="button"
                    onClick={() => handleAspectChange(ar.value)}
                    className={`rounded-md px-2 py-0.5 text-[11px] font-medium ${
                      cropAspect === ar.value
                        ? "bg-[var(--accent)] text-white"
                        : "border border-[var(--border-hairline)] bg-[var(--bg-panel)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                    }`}
                  >
                    {ar.label}
                  </button>
                ))}
                <span className="font-mono-num ml-1 rounded bg-[var(--bg-panel)] px-2 py-0.5 text-[11px] font-semibold text-[var(--accent)]">
                  选区 {cropRect.width}×{cropRect.height}
                </span>
              </div>

              <div className="flex flex-wrap items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => {
                    setCropRect(null);
                    setDetectedFaces([]);
                    setTool("brush");
                  }}
                  className="inline-flex items-center gap-1 rounded-md border border-[var(--border-strong)] bg-[var(--bg-panel)] px-2.5 py-1 text-[11px] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                >
                  <X className="h-3.5 w-3.5" />
                  取消
                </button>
                <button
                  type="button"
                  onClick={handleApplyCrop}
                  className="inline-flex items-center gap-1 rounded-md border border-[var(--accent)] bg-[var(--bg-panel)] px-2.5 py-1 text-[11px] font-semibold text-[var(--accent)] hover:bg-[var(--accent)] hover:text-white"
                >
                  <Check className="h-3.5 w-3.5" />
                  应用裁切
                </button>
                <button
                  type="button"
                  disabled={exporting}
                  onClick={() => void handleCropAndExportRef()}
                  className="inline-flex items-center gap-1 rounded-md bg-[var(--accent)] px-3 py-1 text-[11px] font-semibold text-white hover:bg-[var(--accent-hover)] disabled:opacity-50"
                >
                  <ImagePlus className="h-3.5 w-3.5" />
                  {exporting ? "上传中…" : onReplaceRef ? `裁切并替换 ${editingRefLabel || "参考图"}` : "一键裁切并设为参考图"}
                </button>
              </div>
            </div>

            {detectedFaces.length > 0 && (
              <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border-hairline)] pt-2">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="inline-flex items-center gap-1 font-semibold text-[var(--ok)]">
                    <ScanFace className="h-3.5 w-3.5" />
                    已检出 {detectedFaces.length} 张人脸
                  </span>
                  {detectedFaces.length > 1 && (
                    <div className="flex items-center gap-1">
                      {detectedFaces.map((_f, idx) => (
                        <button
                          key={idx}
                          type="button"
                          onClick={() => handleSelectFace(idx)}
                          className={`rounded-md px-2 py-0.5 text-[11px] font-medium ${
                            selectedFaceIdx === idx
                              ? "bg-[var(--ok)] text-white"
                              : "border border-[var(--border-hairline)] bg-[var(--bg-panel)] text-[var(--ink-secondary)]"
                          }`}
                        >
                          人脸 #{idx + 1}
                        </button>
                      ))}
                    </div>
                  )}
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  <label className="flex shrink-0 items-center gap-1.5 whitespace-nowrap text-[11px] text-[var(--ink-primary)]">
                    <span className="font-medium">安全冗余边缘</span>
                    <input
                      type="range"
                      min={20}
                      max={120}
                      step={5}
                      value={faceMarginPct}
                      onChange={(e) => handleFaceMarginChange(Number(e.target.value))}
                      className="studio-range w-24"
                    />
                    <span className="font-mono-num w-10 font-semibold text-[var(--accent)]">{faceMarginPct}%</span>
                  </label>
                  <div className="flex items-center gap-1">
                    {FACE_MARGIN_PRESETS.map((p) => (
                      <button
                        key={p.value}
                        type="button"
                        onClick={() => handleFaceMarginChange(p.value)}
                        className={`rounded px-2 py-0.5 text-[10px] font-medium ${
                          faceMarginPct === p.value
                            ? "bg-[var(--accent)] text-white"
                            : "border border-[var(--border-hairline)] bg-[var(--bg-panel)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                        }`}
                      >
                        {p.label}
                      </button>
                    ))}
                  </div>
                </div>
              </div>
            )}

            {faceError && <p className="text-[11px] text-[var(--warn)]">{faceError}</p>}
          </div>
        ) : (
          /* Layers + Outpaint Quick Strip */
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
            <div className="flex shrink-0 items-center gap-1.5 whitespace-nowrap">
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
        )}

        {/* Show face detection notice even if triggered before entering crop mode */}
        {faceError && !(tool === "crop" && cropRect) && (
          <div className="border-b border-[var(--warn)]/40 bg-[var(--warn-soft)] px-4 py-1.5 text-xs text-[var(--warn)]">
            {faceError}
          </div>
        )}

        {/* Dual-Layer Zoomable Canvas Viewport + Interactive Crop & Face Overlay */}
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
                tool === "pan" ? "cursor-grab" : tool === "crop" ? "pointer-events-none" : "cursor-crosshair"
              } ${showOverlay ? "opacity-100" : "opacity-0"}`}
            />

            {/* Detected FaceLandmarker v2 landmark boxes (clickable when multiple faces present) */}
            {tool === "crop" &&
              detectedFaces.map((face, idx) => (
                <button
                  key={idx}
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation();
                    handleSelectFace(idx);
                  }}
                  title={`点击聚焦裁切人脸 #${idx + 1} (${face.landmarkCount} 关键点)`}
                  style={{
                    left: `${(face.x / canvasSize.w) * 100}%`,
                    top: `${(face.y / canvasSize.h) * 100}%`,
                    width: `${(face.width / canvasSize.w) * 100}%`,
                    height: `${(face.height / canvasSize.h) * 100}%`,
                  }}
                  className={`absolute z-10 rounded border-2 border-dashed transition-colors ${
                    selectedFaceIdx === idx
                      ? "border-emerald-400 bg-emerald-400/10"
                      : "border-amber-300/80 bg-amber-300/10 hover:border-emerald-300"
                  }`}
                >
                  <span className="font-mono-num absolute -top-5 left-0 rounded bg-emerald-600/90 px-1.5 py-0.5 text-[10px] font-semibold text-white">
                    #{idx + 1}
                  </span>
                </button>
              ))}

            {/* Interactive Crop Selection Box with Rule-of-Thirds Grid & 8 Resize Handles */}
            {tool === "crop" && cropRect && (
              <div
                onPointerDown={(e) => startCropDrag("move", e)}
                style={{
                  left: `${(cropRect.x / canvasSize.w) * 100}%`,
                  top: `${(cropRect.y / canvasSize.h) * 100}%`,
                  width: `${(cropRect.width / canvasSize.w) * 100}%`,
                  height: `${(cropRect.height / canvasSize.h) * 100}%`,
                  boxShadow: "0 0 0 9999px rgba(0, 0, 0, 0.56)",
                }}
                className="absolute z-20 cursor-move touch-none border-2 border-white"
              >
                {/* Rule-of-thirds subtle guides */}
                <div className="pointer-events-none absolute inset-x-0 top-1/3 h-px bg-white/35" />
                <div className="pointer-events-none absolute inset-x-0 top-2/3 h-px bg-white/35" />
                <div className="pointer-events-none absolute inset-y-0 left-1/3 w-px bg-white/35" />
                <div className="pointer-events-none absolute inset-y-0 left-2/3 w-px bg-white/35" />

                {/* 4 Corner Handles + 4 Edge Handles */}
                {(
                  [
                    { h: "nw", cls: "-left-1.5 -top-1.5 cursor-nwse-resize" },
                    { h: "ne", cls: "-right-1.5 -top-1.5 cursor-nesw-resize" },
                    { h: "sw", cls: "-bottom-1.5 -left-1.5 cursor-nesw-resize" },
                    { h: "se", cls: "-bottom-1.5 -right-1.5 cursor-nwse-resize" },
                    { h: "n", cls: "-top-1.5 left-1/2 -translate-x-1/2 cursor-ns-resize" },
                    { h: "s", cls: "-bottom-1.5 left-1/2 -translate-x-1/2 cursor-ns-resize" },
                    { h: "w", cls: "-left-1.5 top-1/2 -translate-y-1/2 cursor-ew-resize" },
                    { h: "e", cls: "-right-1.5 top-1/2 -translate-y-1/2 cursor-ew-resize" },
                  ] as const
                ).map((item) => (
                  <div
                    key={item.h}
                    onPointerDown={(e) => startCropDrag(item.h, e)}
                    className={`absolute h-3.5 w-3.5 rounded-sm border border-[var(--accent)] bg-white shadow ${item.cls}`}
                  />
                ))}
              </div>
            )}
          </div>
        </div>

        {/* Export Footer */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border-hairline)] bg-[var(--bg-panel)] px-4 py-3 text-xs">
          <span className="font-mono-num text-[var(--ink-muted)]">
            画布 {canvasSize.w}×{canvasSize.h} · 滚轮缩放 · ⌘Z 撤销 · 支持 AI 人脸裁切与本地导出
          </span>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              disabled={exporting}
              onClick={() => void handleDownloadPng()}
              className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 py-2 font-medium text-[var(--ink-primary)] hover:border-[var(--accent)] hover:text-[var(--accent)] disabled:opacity-40"
            >
              <Download className="h-4 w-4" />
              保存 PNG
            </button>
            <button
              type="button"
              disabled={exporting}
              onClick={() => void exportComposite("control")}
              className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface)] px-3 py-2 font-medium text-[var(--ink-primary)] hover:bg-[var(--bg-hover)] disabled:opacity-40"
            >
              <Layers className="h-4 w-4" />
              设为控图
            </button>
            {onReplaceRef && (
              <button
                type="button"
                disabled={exporting}
                onClick={() => void exportComposite("ref")}
                className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface)] px-3 py-2 font-medium text-[var(--ink-primary)] hover:bg-[var(--bg-hover)] disabled:opacity-40"
              >
                <ImagePlus className="h-4 w-4" />
                另存为新参考
              </button>
            )}
            <button
              type="button"
              disabled={exporting}
              onClick={() => void exportComposite(onReplaceRef ? "replace" : "ref")}
              className="btn-primary-glow inline-flex items-center gap-1.5 rounded-lg px-4 py-2 font-semibold disabled:opacity-40"
            >
              <ImagePlus className="h-4 w-4" />
              {exporting
                ? "处理中…"
                : onReplaceRef
                  ? `保存并替换 ${editingRefLabel || "当前参考图"}`
                  : "导出为编辑参考图"}
            </button>
          </div>
        </div>
      </div>
    </ModalDialog>
  );
}
