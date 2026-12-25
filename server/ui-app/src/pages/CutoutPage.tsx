import { useEffect, useRef, useState } from "react";
import { Download, ImagePlus, Layers, Scissors, Upload } from "lucide-react";
import { api, resolveMediaUrl } from "../api/client";
import type { CutoutResponse, HealthResponse } from "../api/types";
import { showToast } from "../stores/toastStore";
import { useWorkbenchStore } from "../stores/workbenchStore";

interface CutoutPageProps {
  health?: HealthResponse;
}

export function CutoutPage({ health }: CutoutPageProps) {
  const wb = useWorkbenchStore();
  const fileRef = useRef<HTMLInputElement>(null);

  const [sourceUrl, setSourceUrl] = useState<string | null>(wb.cutoutDraftImage);
  const [bgMode, setBgMode] = useState<"transparent" | "white">("transparent");
  const [returnMask, setReturnMask] = useState(true);
  const [previewMode, setPreviewMode] = useState<"curtain" | "result" | "mask">("curtain");
  const [splitPct, setSplitPct] = useState(50);
  const [busy, setBusy] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<CutoutResponse | null>(null);

  useEffect(() => {
    if (wb.cutoutDraftImage) {
      setSourceUrl(wb.cutoutDraftImage);
      wb.patch({ cutoutDraftImage: null });
    }
  }, [wb]);

  const cutoutAvailable = Boolean(health?.cutoutAvailable ?? health?.cluster?.cutoutAvailable);

  const handleUpload = async (file: File) => {
    setError(null);
    try {
      const uploaded = await api.uploadRefFile(file);
      setSourceUrl(uploaded.url);
      setResult(null);
      showToast("已载入待抠图源图", "ok", 1800);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setError(`上传失败：${msg}`);
      showToast(`上传失败：${msg}`, "error");
    }
  };

  // Global clipboard paste (Cmd+V / Ctrl+V) to load image directly into Cutout (Legacy parity!)
  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      const items = e.clipboardData?.items;
      if (!items) return;
      for (const it of Array.from(items)) {
        if (it.type.startsWith("image/")) {
          const f = it.getAsFile();
          if (f) {
            e.preventDefault();
            void handleUpload(f);
            return;
          }
        }
      }
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, []);

  const runCutout = async () => {
    if (!sourceUrl || busy) return;
    setBusy(true);
    setError(null);
    try {
      const res = await api.cutoutImage({
        image_url: sourceUrl,
        bg: bgMode,
        output_format: bgMode === "white" ? "jpeg" : "png",
        return_mask: returnMask,
      });
      setResult(res);
      window.dispatchEvent(new CustomEvent("studio:history-refresh"));
      showToast(`BiRefNet 抠图完成（${res.inference_ms}ms）`, "ok");
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const resultUrl =
    result?.url ||
    (result?.b64_json ? `data:${result.content_type || "image/png"};base64,${result.b64_json}` : null);
  const maskUrl = result?.mask_b64 ? `data:image/png;base64,${result.mask_b64}` : null;

  return (
    <div className="flex min-h-0 flex-1 flex-col overflow-y-auto lg:flex-row lg:overflow-hidden">
      {/* Left Control Panel */}
      <aside className="w-full shrink-0 space-y-4 border-b border-[var(--border-hairline)] bg-[var(--bg-panel)] p-4 lg:w-80 lg:overflow-y-auto lg:border-b-0 lg:border-r">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Scissors className="h-4 w-4 text-[var(--accent)]" />
            <h1 className="text-sm font-semibold">BiRefNet 智能抠图</h1>
          </div>
          <span
            className={`font-mono-num rounded px-1.5 py-0.5 text-[10px] font-medium ${
              cutoutAvailable ? "bg-[var(--ok-soft)] text-[var(--ok)]" : "bg-[var(--warn-soft)] text-[var(--warn)]"
            }`}
          >
            {cutoutAvailable ? "在线" : "离线"}
          </span>
        </div>

        <p className="text-xs text-[var(--ink-secondary)]">
          原生 Vulkan FP16 BiRefNet_dynamic 发丝级高精度抠图，支持透明 RGBA PNG、纯白电商底与 Alpha Mask 检视。
        </p>

        <button
          type="button"
          onClick={() => fileRef.current?.click()}
          onDragOver={(e) => {
            if (e.dataTransfer.types.includes("Files")) {
              e.preventDefault();
              setDragging(true);
            }
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            const f = Array.from(e.dataTransfer.files ?? []).find((x) => x.type.startsWith("image/"));
            if (f) void handleUpload(f);
          }}
          className={`flex w-full flex-col items-center justify-center gap-1 rounded-lg border-2 border-dashed py-5 text-xs font-medium transition-colors ${
            dragging
              ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
              : "border-[var(--border-strong)] bg-[var(--bg-surface)] text-[var(--ink-primary)] hover:border-[var(--accent)]"
          }`}
        >
          <span className="inline-flex items-center gap-2">
            <Upload className="h-4 w-4 text-[var(--accent)]" />
            {dragging ? "松手即可载入图片" : "点击或拖入待抠图源图"}
          </span>
          <span className="text-[11px] font-normal text-[var(--ink-muted)]">支持 Cmd+V 粘贴剪贴板图片</span>
        </button>
        <input
          ref={fileRef}
          type="file"
          accept="image/*"
          className="hidden"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) void handleUpload(f);
          }}
        />

        <div className="space-y-2">
          <span className="text-xs font-medium text-[var(--ink-secondary)]">输出背景模式</span>
          <div className="grid grid-cols-2 gap-1.5 text-xs">
            <button
              type="button"
              onClick={() => setBgMode("transparent")}
              className={`rounded-md border py-1.5 font-medium ${
                bgMode === "transparent"
                  ? "border-[var(--accent)] bg-[var(--accent)] text-white"
                  : "border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)]"
              }`}
            >
              透明底 PNG
            </button>
            <button
              type="button"
              onClick={() => setBgMode("white")}
              className={`rounded-md border py-1.5 font-medium ${
                bgMode === "white"
                  ? "border-[var(--accent)] bg-[var(--accent)] text-white"
                  : "border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)]"
              }`}
            >
              纯白底 JPEG
            </button>
          </div>
        </div>

        <label className="flex cursor-pointer items-center justify-between rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 py-2 text-xs">
          <span>同时返回 Alpha Mask 蒙版</span>
          <input
            type="checkbox"
            checked={returnMask}
            onChange={(e) => setReturnMask(e.target.checked)}
            className="accent-[var(--accent)]"
          />
        </label>

        <button
          type="button"
          disabled={!sourceUrl || busy || !cutoutAvailable}
          onClick={() => void runCutout()}
          className="inline-flex w-full items-center justify-center gap-1.5 rounded-lg bg-[var(--accent)] py-2 text-xs font-semibold text-white hover:bg-[var(--accent-hover)] disabled:opacity-40"
        >
          <Scissors className="h-3.5 w-3.5" />
          {busy ? "抠图推理中…" : "立即抠图"}
        </button>

        {error && (
          <div className="rounded-md border border-[var(--danger)]/40 bg-[var(--danger-soft)] p-2.5 text-xs text-[var(--danger)]">
            {error}
          </div>
        )}

        {result && (
          <div className="space-y-1.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3 font-mono-num text-[11px]">
            <div className="flex justify-between">
              <span className="text-[var(--ink-muted)]">分辨率</span>
              <span>
                {result.width}×{result.height}
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-[var(--ink-muted)]">前景占比</span>
              <span>{(result.foreground_ratio * 100).toFixed(1)}%</span>
            </div>
            <div className="flex justify-between">
              <span className="text-[var(--ink-muted)]">推理耗时</span>
              <span className="text-[var(--ok)]">{result.inference_ms} ms</span>
            </div>
          </div>
        )}
      </aside>

      {/* Optical Checkerboard Stage */}
      <main className="flex min-h-[48dvh] min-w-0 flex-1 flex-col overflow-hidden bg-checker lg:min-h-0">
        {resultUrl && (
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-hairline)] bg-[var(--bg-panel)] px-4 py-2 text-xs">
            <div className="inline-flex rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-0.5">
              {(
                [
                  { id: "curtain", label: "前后卷帘" },
                  { id: "result", label: "抠图结果" },
                  ...(maskUrl ? [{ id: "mask", label: "Alpha Mask" }] : []),
                ] as Array<{ id: "curtain" | "result" | "mask"; label: string }>
              ).map((m) => (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => setPreviewMode(m.id)}
                  className={`rounded px-2.5 py-1 text-[11px] font-medium ${
                    previewMode === m.id ? "bg-[var(--accent)] text-white" : "text-[var(--ink-secondary)]"
                  }`}
                >
                  {m.label}
                </button>
              ))}
            </div>
            <div className="flex items-center gap-2">
              {result?.url && (
                <button
                  type="button"
                  onClick={() => wb.sendToEdit(result.url!)}
                  className="inline-flex items-center gap-1 rounded-md border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2.5 py-1 text-xs font-medium text-[var(--ink-primary)]"
                >
                  <ImagePlus className="h-3.5 w-3.5" />
                  送去工作台合成
                </button>
              )}
              <a
                href={resolveMediaUrl(resultUrl)}
                download={`cutout_${Date.now()}.${bgMode === "white" ? "jpg" : "png"}`}
                className="inline-flex items-center gap-1 rounded-md bg-[var(--accent)] px-3 py-1 text-xs font-medium text-white"
              >
                <Download className="h-3.5 w-3.5" />
                下载结果
              </a>
            </div>
          </div>
        )}

        <div className="flex min-h-0 flex-1 items-center justify-center p-6">
          {sourceUrl && resultUrl && previewMode === "curtain" ? (
            <div className="relative inline-block max-h-[72vh] overflow-hidden rounded-lg border border-[var(--border-strong)] select-none shadow-2xl">
              <img src={resolveMediaUrl(resultUrl)} alt="Cutout" className="block max-h-[70vh] max-w-full object-contain" />
              <div
                className="pointer-events-none absolute inset-0 overflow-hidden"
                style={{ clipPath: `inset(0 ${100 - splitPct}% 0 0)` }}
              >
                <img src={resolveMediaUrl(sourceUrl)} alt="Original" className="block h-full w-full object-contain" />
              </div>
              <div className="pointer-events-none absolute inset-y-0 w-0.5 bg-white shadow" style={{ left: `${splitPct}%` }} />
              <input
                type="range"
                min={0}
                max={100}
                value={splitPct}
                aria-label="抠图前后对比"
                onChange={(e) => setSplitPct(Number(e.target.value))}
                className="absolute inset-0 h-full w-full cursor-ew-resize opacity-0"
              />
            </div>
          ) : previewMode === "mask" && maskUrl ? (
            <img src={maskUrl} alt="Alpha Mask" className="max-h-[72vh] max-w-full rounded-lg border border-[var(--border-strong)] object-contain shadow-2xl" />
          ) : resultUrl ? (
            <img src={resolveMediaUrl(resultUrl)} alt="Cutout Result" className="max-h-[72vh] max-w-full rounded-lg object-contain shadow-2xl" />
          ) : sourceUrl ? (
            <img src={resolveMediaUrl(sourceUrl)} alt="Source" className="max-h-[72vh] max-w-full rounded-lg border border-[var(--border-hairline)] object-contain shadow-2xl" />
          ) : (
            <div className="flex flex-col items-center gap-2 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-panel)]/90 px-8 py-6 text-center backdrop-blur">
              <Layers className="h-8 w-8 text-[var(--ink-muted)]" />
              <p className="text-xs font-semibold text-[var(--ink-primary)]">上传图片或从工作台「抠图」进入</p>
            </div>
          )}
        </div>
      </main>
    </div>
  );
}
