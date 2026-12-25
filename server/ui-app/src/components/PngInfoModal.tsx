import { useEffect, useRef, useState } from "react";
import { ArrowDownToLine, FileImage, Upload } from "lucide-react";
import { api } from "../api/client";
import type { ParsedPngInfo } from "../api/types";
import { showToast } from "../stores/toastStore";
import { useWorkbenchStore } from "../stores/workbenchStore";
import { ModalDialog } from "./ModalDialog";

interface PngInfoModalProps {
  open: boolean;
  onClose: () => void;
  initialInfo?: ParsedPngInfo | null;
}

export function PngInfoModal({ open, onClose, initialInfo }: PngInfoModalProps) {
  const wb = useWorkbenchStore();
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [info, setInfo] = useState<ParsedPngInfo | null>(initialInfo ?? null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);

  // Sync incoming initialInfo and clear stale state whenever modal re-opens for another image
  useEffect(() => {
    if (open) {
      setInfo(initialInfo ?? null);
      setPreviewUrl(null);
      setError(null);
    }
  }, [open, initialInfo]);

  const inspectFile = async (file: File) => {
    setError(null);
    setLoading(true);
    setPreviewUrl(URL.createObjectURL(file));
    try {
      const parsed = await api.parsePngInfoFile(file);
      setInfo(parsed);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  };

  const activeInfo = info ?? initialInfo ?? null;

  return (
    <ModalDialog
      open={open}
      onClose={onClose}
      title="PNG Info 参数解析器"
      subtitle="拖入任意由 NCNN Studio / A1111 / Forge 生成的 PNG 原图，自动提取完整生成配方与 Seed"
      widthClass="w-[min(92vw,820px)]"
    >
      <div className="space-y-4 p-4">
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            const file = e.dataTransfer.files[0];
            if (file) void inspectFile(file);
          }}
          onClick={() => fileInputRef.current?.click()}
          className={`flex cursor-pointer flex-col items-center justify-center gap-2 rounded-lg border-2 border-dashed px-6 py-7 transition-colors ${
            dragging
              ? "border-[var(--accent)] bg-[var(--accent-soft)]"
              : "border-[var(--border-strong)] bg-[var(--bg-panel)] hover:border-[var(--accent)]"
          }`}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept="image/png"
            className="hidden"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) void inspectFile(f);
            }}
          />
          <Upload className="h-5 w-5 text-[var(--accent)]" />
          <p className="text-xs font-medium text-[var(--ink-primary)]">
            {loading ? "正在解析 PNG 元数据块…" : "点击或拖放 PNG 原图到此处"}
          </p>
          <p className="text-[11px] text-[var(--ink-muted)]">
            支持 ncnn_studio_params (UTF-8 iTXt) 与 AUTOMATIC1111 / Forge parameters 格式
          </p>
        </div>

        {error && (
          <div className="rounded-md border border-[var(--danger)]/40 bg-[var(--danger-soft)] px-3 py-2 text-xs text-[var(--danger)]">
            {error}
          </div>
        )}

        {activeInfo && (
          <div className="grid grid-cols-1 gap-4 md:grid-cols-[200px_1fr]">
            <div className="space-y-2">
              {previewUrl ? (
                <img
                  src={previewUrl}
                  alt="PNG preview"
                  className="aspect-[3/4] w-full rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-stage)] object-contain"
                />
              ) : (
                <div className="flex aspect-square items-center justify-center rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-muted)]">
                  <FileImage className="h-8 w-8" />
                </div>
              )}
              <div className="rounded-md border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-2.5 text-[11px]">
                <div className="flex justify-between">
                  <span className="text-[var(--ink-muted)]">元数据来源</span>
                  <span className="font-mono-num font-semibold text-[var(--accent)]">{activeInfo.source}</span>
                </div>
                {activeInfo.width && activeInfo.height && (
                  <div className="mt-1 flex justify-between">
                    <span className="text-[var(--ink-muted)]">尺寸</span>
                    <span className="font-mono-num">
                      {activeInfo.width}×{activeInfo.height}
                    </span>
                  </div>
                )}
              </div>
            </div>

            <div className="space-y-3">
              <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
                {[
                  { k: "Model", v: activeInfo.model },
                  { k: "Seed", v: activeInfo.seed !== undefined ? String(activeInfo.seed) : undefined },
                  { k: "Steps", v: activeInfo.steps !== undefined ? String(activeInfo.steps) : undefined },
                  { k: "CFG", v: activeInfo.cfg !== undefined ? String(activeInfo.cfg) : undefined },
                  {
                    k: "LoRA",
                    v: activeInfo.loraPath
                      ? `${activeInfo.loraPath}${activeInfo.loraScale ? ` (${activeInfo.loraScale})` : ""}`
                      : undefined,
                  },
                  {
                    k: "Kandinsky-SR",
                    v: activeInfo.srScale ? `×${activeInfo.srScale} (强度 ${activeInfo.srCreativity ?? 4})` : undefined,
                  },
                ]
                  .filter((x) => x.v)
                  .map((item) => (
                    <div
                      key={item.k}
                      className="rounded-md border border-[var(--border-hairline)] bg-[var(--bg-panel)] px-2.5 py-1.5"
                    >
                      <div className="text-[10px] text-[var(--ink-muted)]">{item.k}</div>
                      <div className="font-mono-num truncate text-xs font-medium text-[var(--ink-primary)]">
                        {item.v}
                      </div>
                    </div>
                  ))}
              </div>

              {activeInfo.prompt && (
                <div className="rounded-md border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-2.5">
                  <div className="mb-1 text-[11px] font-medium text-[var(--ink-secondary)]">正向提示词</div>
                  <p className="max-h-32 overflow-y-auto whitespace-pre-wrap text-xs text-[var(--ink-primary)]">
                    {activeInfo.prompt}
                  </p>
                </div>
              )}

              {activeInfo.rawText && !activeInfo.prompt && (
                <div className="rounded-md border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-2.5">
                  <div className="mb-1 text-[11px] font-medium text-[var(--ink-secondary)]">原始元数据块</div>
                  <pre className="max-h-36 overflow-auto whitespace-pre-wrap font-mono-num text-[11px] text-[var(--ink-secondary)]">
                    {activeInfo.rawText}
                  </pre>
                </div>
              )}

              <div className="flex justify-end gap-2 pt-1">
                <button
                  type="button"
                  disabled={!activeInfo.prompt && !activeInfo.model}
                  onClick={() => {
                    wb.applyPngInfo(activeInfo);
                    showToast("已将 PNG Info 配方填入工作台", "ok");
                    onClose();
                  }}
                  className="inline-flex items-center gap-1.5 rounded-md bg-[var(--accent)] px-3.5 py-1.5 text-xs font-medium text-white hover:bg-[var(--accent-hover)] disabled:opacity-40"
                >
                  <ArrowDownToLine className="h-3.5 w-3.5" />
                  一键填入工作台
                </button>
              </div>
            </div>
          </div>
        )}
      </div>
    </ModalDialog>
  );
}
