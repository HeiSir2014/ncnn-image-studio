import { useState } from "react";
import {
  Bot,
  Check,
  Copy,
  Film,
  ScanEye,
  Send,
  Sparkles,
  Wand2,
  X,
} from "lucide-react";
import { api, resolveMediaUrl } from "../api/client";
import type { HealthResponse } from "../api/types";
import { copyText } from "../lib/clipboard";
import { useWorkbenchStore } from "../stores/workbenchStore";

interface FloatingDirectorProps {
  health?: HealthResponse;
  open?: boolean;
  onOpenChange?: (open: boolean) => void;
}

export function FloatingDirector({ health, open: controlledOpen, onOpenChange }: FloatingDirectorProps) {
  const wb = useWorkbenchStore();
  const [uncontrolledOpen, setUncontrolledOpen] = useState(false);
  const open = controlledOpen !== undefined ? controlledOpen : uncontrolledOpen;
  const setOpen = (next: boolean) => {
    if (onOpenChange) onOpenChange(next);
    else setUncontrolledOpen(next);
  };
  const [mode, setMode] = useState<"director" | "qa">("director");
  const [targetKind, setTargetKind] = useState<"image" | "video">("image");
  const [brief, setBrief] = useState("");
  const [qaFocus, setQaFocus] = useState("检查构图平衡、人物手部/五官自然度、肤质与光影一致性，并给出可直接执行的精修提示词");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [resultPrompt, setResultPrompt] = useState<string>("");
  const [resultReasoning, setResultReasoning] = useState<string>("");
  const [copied, setCopied] = useState(false);

  const activeImageUrl = wb.stage.activeImageUrl;

  const runDirector = async () => {
    if (!brief.trim() || busy) return;
    setBusy(true);
    setError(null);
    try {
      if (targetKind === "video") {
        const res = await api.optimizeVideoPrompt({
          prompt: brief.trim(),
          model: "minimax-h3-video",
          mode: activeImageUrl ? "fl2va" : "t2va",
          resolution: "720P",
          language: "zh",
          first_frame_url: activeImageUrl ?? undefined,
        });
        if (!res.prompt.trim()) {
          throw new Error("DeepSeek 未返回有效的视频导演提示词");
        }
        setResultPrompt(res.prompt);
        const videoMeta = [
          res.camera_move ? `运镜：${res.camera_move}` : "",
          res.audio_summary ? `声景：${res.audio_summary}` : "",
          res.notes || "",
        ]
          .filter(Boolean)
          .join(" · ");
        setResultReasoning(videoMeta || "已生成 H3 音画同步运镜导演词。");
      } else {
        const res = await api.optimizePrompt({
          prompt: brief.trim(),
          aspect: wb.aspectRatio || "3:4",
          model_id: wb.model || "qwen-image-2.1-turbo",
          language: "zh",
        });
        if (!res.prompt.trim()) {
          throw new Error("DeepSeek 未返回有效的生图提示词");
        }
        setResultPrompt(res.prompt);
        setResultReasoning(res.notes || "已结合当前基座模型最佳实践扩展画面、材质与布光细节。");
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const runVisualQa = async () => {
    if (!activeImageUrl || busy) return;
    setBusy(true);
    setError(null);
    try {
      const res = await api.optimizePrompt({
        prompt: `对 <image1> 进行专业电影审片与高保真精修。审片重点：${qaFocus.trim() || "检查构图、肤质、发丝、手部与光影"}。保持原图主体人物与核心构图一致，仅修复发现的瑕疵并提升胶片真实质感。`,
        aspect: wb.aspectRatio || "3:4",
        model_id: "qwen-image-2.1-turbo",
        language: "zh",
        images: [activeImageUrl],
      });
      if (!res.prompt.trim()) {
        throw new Error("DeepSeek 未返回有效的视觉审片修复词");
      }
      setResultPrompt(res.prompt);
      setResultReasoning(res.notes || "已完成成图视觉质检，并生成针对性高保真修复提示词。");
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const copyResult = () => {
    if (!resultPrompt) return;
    void copyText(resultPrompt).then((ok) => {
      if (!ok) return;
      setCopied(true);
      setTimeout(() => setCopied(false), 1400);
    });
  };

  if (!open) return null;

  return (
    <>
      <div
        className="fixed inset-0 z-40 bg-black/45 backdrop-blur-[2px] lg:hidden"
        onClick={() => setOpen(false)}
      />
      <div className="fixed inset-x-3 bottom-3 z-50 safe-bottom lg:inset-x-auto lg:bottom-4 lg:right-4 lg:p-0">
        <div className="flex w-full flex-col overflow-hidden rounded-2xl border border-[var(--border-strong)] bg-[var(--bg-panel)] shadow-2xl lg:w-[390px]">
          {/* Header */}
          <div className="flex items-center justify-between border-b border-[var(--border-hairline)] bg-[var(--bg-surface)] px-4 py-3">
            <div className="flex items-center gap-2">
              <div className="flex h-7 w-7 items-center justify-center rounded-lg bg-[var(--accent-soft)] text-[var(--accent)]">
                <Bot className="h-4 w-4" />
              </div>
              <div>
                <h2 className="text-sm font-semibold text-[var(--ink-primary)]">AI 导演与视觉审片</h2>
                <p className="text-[11px] text-[var(--ink-muted)]">
                  {health?.deepseekConfigured ? "DeepSeek 导演引擎已就绪" : "请先在设置页配置 DeepSeek API Key"}
                </p>
              </div>
            </div>
            <button
              type="button"
              onClick={() => setOpen(false)}
              aria-label="收起 AI 导演"
              className="rounded-lg p-1.5 text-[var(--ink-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink-primary)]"
            >
              <X className="h-4 w-4" />
            </button>
          </div>

          {/* Mode Tabs */}
          <div className="grid grid-cols-2 gap-1 border-b border-[var(--border-hairline)] bg-[var(--bg-panel)] p-2 text-xs">
            <button
              type="button"
              onClick={() => setMode("director")}
              className={`inline-flex items-center justify-center gap-1.5 rounded-lg py-1.5 font-medium transition-colors ${
                mode === "director"
                  ? "bg-[var(--accent-soft)] text-[var(--accent)]"
                  : "text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)]"
              }`}
            >
              <Sparkles className="h-3.5 w-3.5" />
              灵感与运镜导演
            </button>
            <button
              type="button"
              onClick={() => setMode("qa")}
              className={`inline-flex items-center justify-center gap-1.5 rounded-lg py-1.5 font-medium transition-colors ${
                mode === "qa"
                  ? "bg-[var(--accent-soft)] text-[var(--accent)]"
                  : "text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)]"
              }`}
            >
              <ScanEye className="h-3.5 w-3.5" />
              成图 AI 审片 (QA)
            </button>
          </div>

          {/* Body */}
          <div className="max-h-[70vh] space-y-3 overflow-y-auto p-4">
            {mode === "director" ? (
              <>
                <div className="flex items-center gap-1.5 text-xs">
                  <button
                    type="button"
                    onClick={() => setTargetKind("image")}
                    className={`rounded-md border px-2.5 py-1 font-medium ${
                      targetKind === "image"
                        ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                        : "border-[var(--border-hairline)] text-[var(--ink-secondary)]"
                    }`}
                  >
                    生图/精修提示词
                  </button>
                  <button
                    type="button"
                    onClick={() => setTargetKind("video")}
                    className={`rounded-md border px-2.5 py-1 font-medium ${
                      targetKind === "video"
                        ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                        : "border-[var(--border-hairline)] text-[var(--ink-secondary)]"
                    }`}
                  >
                    H3 音画运镜词
                  </button>
                </div>

                <textarea
                  rows={3}
                  value={brief}
                  onChange={(e) => setBrief(e.target.value)}
                  placeholder="输入一句话创意，如：江南细雨中回眸一笑的宋制汉服少女，电影胶片感…"
                  className="w-full resize-none rounded-xl border border-[var(--border-strong)] bg-[var(--bg-surface)] p-2.5 text-xs text-[var(--ink-primary)] outline-none focus:border-[var(--accent)]"
                />

                <button
                  type="button"
                  disabled={busy || !brief.trim() || !health?.deepseekConfigured}
                  onClick={() => void runDirector()}
                  className="btn-primary-glow flex w-full items-center justify-center gap-1.5 rounded-xl py-2 text-xs font-semibold text-white disabled:opacity-40"
                >
                  <Send className="h-3.5 w-3.5" />
                  {busy ? "导演思考与撰写中…" : "生成导演级提示词"}
                </button>
              </>
            ) : (
              <>
                {activeImageUrl ? (
                  <div className="flex items-center gap-3 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2.5">
                    <img
                      src={resolveMediaUrl(activeImageUrl)}
                      alt="当前待审片成图"
                      className="h-16 w-16 shrink-0 rounded-lg border border-[var(--border-hairline)] object-cover"
                    />
                    <div className="min-w-0 flex-1">
                      <p className="text-xs font-semibold text-[var(--ink-primary)]">已锁定当前舞台成图</p>
                      <p className="mt-0.5 truncate text-[11px] text-[var(--ink-muted)]">
                        将结合原图做构图/光影/肤质与瑕疵审片
                      </p>
                    </div>
                  </div>
                ) : (
                  <div className="rounded-xl border border-dashed border-[var(--border-strong)] p-4 text-center text-xs text-[var(--ink-muted)]">
                    当前主舞台尚未选中作品。请在工作台生成一张图，或在画廊点击任意作品后再启动 AI 审片。
                  </div>
                )}

                <textarea
                  rows={2}
                  value={qaFocus}
                  onChange={(e) => setQaFocus(e.target.value)}
                  placeholder="审片关注点（如皮肤质感、手指结构、霓虹反光逻辑…）"
                  className="w-full resize-none rounded-xl border border-[var(--border-strong)] bg-[var(--bg-surface)] p-2.5 text-xs text-[var(--ink-primary)] outline-none focus:border-[var(--accent)]"
                />

                <button
                  type="button"
                  disabled={busy || !activeImageUrl || !health?.deepseekConfigured}
                  onClick={() => void runVisualQa()}
                  className="btn-primary-glow flex w-full items-center justify-center gap-1.5 rounded-xl py-2 text-xs font-semibold text-white disabled:opacity-40"
                >
                  <ScanEye className="h-3.5 w-3.5" />
                  {busy ? "AI 审片分析中…" : "启动成图 AI 审片并生成修复词"}
                </button>
              </>
            )}

            {error && (
              <div className="rounded-lg border border-[var(--danger)]/40 bg-[var(--danger-soft)] px-3 py-2 text-xs text-[var(--danger)]">
                {error}
              </div>
            )}

            {resultPrompt && (
              <div className="space-y-2 rounded-xl border border-[var(--accent)]/40 bg-[var(--bg-surface)] p-3">
                {resultReasoning && (
                  <p className="text-[11px] leading-relaxed text-[var(--ink-secondary)]">
                    <strong className="text-[var(--accent)]">导演建议：</strong>
                    {resultReasoning}
                  </p>
                )}
                <textarea
                  rows={5}
                  value={resultPrompt}
                  onChange={(e) => setResultPrompt(e.target.value)}
                  aria-label="编辑生成的导演提示词"
                  className="w-full resize-y rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-2.5 text-xs leading-relaxed text-[var(--ink-primary)] outline-none focus:border-[var(--accent)]"
                />
                <div className="flex flex-wrap items-center gap-1.5 pt-1">
                  {mode === "qa" && activeImageUrl ? (
                    <button
                      type="button"
                      onClick={() => {
                        wb.sendToEdit(activeImageUrl, wb.stage.activeRecordId ?? undefined, resultPrompt);
                        setOpen(false);
                      }}
                      className="inline-flex flex-1 items-center justify-center gap-1 rounded-lg bg-[var(--accent)] px-2.5 py-1.5 text-xs font-semibold text-white hover:bg-[var(--accent-hover)]"
                    >
                      <Wand2 className="h-3.5 w-3.5" />
                      按建议送去精修
                    </button>
                  ) : (
                    <>
                      <button
                        type="button"
                        onClick={() => {
                          wb.patch({ prompt: resultPrompt });
                          wb.setRoute("workbench");
                          setOpen(false);
                        }}
                        className="inline-flex flex-1 items-center justify-center gap-1 rounded-lg bg-[var(--accent)] px-2.5 py-1.5 text-xs font-semibold text-white hover:bg-[var(--accent-hover)]"
                      >
                        <Sparkles className="h-3.5 w-3.5" />
                        填入工作台
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          wb.patch({ videoDraftPrompt: resultPrompt });
                          wb.setRoute("video");
                          setOpen(false);
                        }}
                        className="inline-flex items-center gap-1 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-panel)] px-2.5 py-1.5 text-xs text-[var(--ink-primary)] hover:border-[var(--accent)]"
                      >
                        <Film className="h-3.5 w-3.5" />
                        进视频
                      </button>
                    </>
                  )}
                  <button
                    type="button"
                    onClick={copyResult}
                    className="inline-flex items-center gap-1 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-panel)] px-2 py-1.5 text-xs text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                  >
                    {copied ? <Check className="h-3.5 w-3.5 text-[var(--ok)]" /> : <Copy className="h-3.5 w-3.5" />}
                  </button>
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </>
  );
}
