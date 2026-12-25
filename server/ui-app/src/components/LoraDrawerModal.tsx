import { useMemo, useState } from "react";
import { Check, Search, Sparkles, XCircle } from "lucide-react";
import type { LoraCatalogItem, ModelPresetInfo } from "../api/types";
import { ModalDialog } from "./ModalDialog";

interface LoraDrawerModalProps {
  open: boolean;
  onClose: () => void;
  loras: LoraCatalogItem[];
  activeModel?: ModelPresetInfo;
  selectedLora: string | null;
  selectedScale: number;
  onSelect: (loraId: string | null, scale: number) => void;
  onInsertTriggerWord?: (word: string) => void;
}

const CATEGORY_LABELS: Record<string, string> = {
  all: "全部",
  photography: "写实摄影",
  style: "艺术风格",
  edit: "修图编辑",
  portrait: "人像质感",
  custom: "自定义",
};

export function LoraDrawerModal({
  open,
  onClose,
  loras,
  activeModel,
  selectedLora,
  selectedScale,
  onSelect,
  onInsertTriggerWord,
}: LoraDrawerModalProps) {
  const [query, setQuery] = useState("");
  const [category, setCategory] = useState("all");

  const categories = useMemo(() => {
    const set = new Set<string>(["all"]);
    for (const l of loras) {
      if (l.category) set.add(l.category);
    }
    return [...set];
  }, [loras]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return loras.filter((l) => {
      if (category !== "all" && l.category !== category) return false;
      if (!q) return true;
      return (
        l.id.toLowerCase().includes(q) ||
        l.name.toLowerCase().includes(q) ||
        l.summary.toLowerCase().includes(q) ||
        (l.recommended_for ?? []).some((t) => t.toLowerCase().includes(q))
      );
    });
  }, [loras, query, category]);

  const modelSupportsLora = activeModel?.supportsRuntimeLora ?? true;

  return (
    <ModalDialog
      open={open}
      onClose={onClose}
      title="风格与编辑 LoRA 资产库"
      subtitle={
        activeModel
          ? `当前模型：${activeModel.label}${modelSupportsLora ? " · 支持运行时动态挂载" : " · 不支持运行时 LoRA"}`
          : "选择要挂载的 LoRA 权重"
      }
      widthClass="w-[min(94vw,880px)]"
      headerExtra={
        selectedLora ? (
          <button
            type="button"
            onClick={() => {
              onSelect(null, 0.85);
              onClose();
            }}
            className="inline-flex items-center gap-1.5 rounded-md border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2.5 py-1 text-xs font-medium text-[var(--ink-primary)] hover:bg-[var(--bg-hover)]"
          >
            <XCircle className="h-3.5 w-3.5 text-[var(--danger)]" />
            卸载当前 LoRA
          </button>
        ) : null
      }
    >
      <div className="space-y-4 p-4">
        {!modelSupportsLora && (
          <div className="rounded-lg border border-[var(--warn)]/40 bg-[var(--warn-soft)] px-3 py-2 text-xs text-[var(--ink-primary)]">
            当前所选模型（{activeModel?.label}）暂不支持运行时挂载风格 LoRA。选择卡片前请先切换至 <strong>Qwen-Image-2.1 Turbo</strong>。
          </div>
        )}

        <div className="flex flex-wrap items-center gap-2">
          <div className="relative flex-1 min-w-[200px]">
            <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--ink-muted)]" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="搜索 LoRA 名称、风格关键词或文件名…"
              className="w-full rounded-md border border-[var(--border-hairline)] bg-[var(--bg-panel)] py-1.5 pl-8 pr-3 text-xs text-[var(--ink-primary)] outline-none focus:border-[var(--accent)]"
            />
          </div>
          <div className="flex flex-wrap items-center gap-1">
            {categories.map((cat) => (
              <button
                key={cat}
                type="button"
                onClick={() => setCategory(cat)}
                className={`rounded-md px-2.5 py-1 text-xs font-medium transition-colors ${
                  category === cat
                    ? "bg-[var(--accent)] text-white"
                    : "border border-[var(--border-hairline)] bg-[var(--bg-panel)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                }`}
              >
                {CATEGORY_LABELS[cat] ?? cat}
              </button>
            ))}
          </div>
        </div>

        {filtered.length === 0 ? (
          <div className="rounded-lg border border-dashed border-[var(--border-strong)] py-12 text-center text-xs text-[var(--ink-muted)]">
            未找到匹配的 LoRA，请检查集群节点 `models/loras/` 目录或清空筛选词。
          </div>
        ) : (
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            {filtered.map((item) => {
              const isSelected = selectedLora === item.id;
              const compatible = !activeModel || item.compatible_models.includes(activeModel.id);
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => {
                    onSelect(item.id, isSelected ? selectedScale : item.recommended_scale);
                    onClose();
                  }}
                  className={`group flex flex-col justify-between rounded-lg border p-3.5 text-left transition-all ${
                    isSelected
                      ? "border-[var(--accent)] bg-[var(--accent-soft)]"
                      : "border-[var(--border-hairline)] bg-[var(--bg-panel)] hover:border-[var(--border-strong)] hover:bg-[var(--bg-surface)]"
                  }`}
                >
                  <div className="space-y-1.5">
                    <div className="flex items-start justify-between gap-2">
                      <div className="min-w-0">
                        <div className="flex items-center gap-1.5">
                          <Sparkles className="h-3.5 w-3.5 shrink-0 text-[var(--accent)]" />
                          <span className="truncate text-sm font-semibold text-[var(--ink-primary)]">
                            {item.name}
                          </span>
                        </div>
                        <p className="font-mono-num mt-0.5 truncate text-[11px] text-[var(--ink-muted)]">
                          {item.id}
                        </p>
                      </div>
                      <div className="flex shrink-0 items-center gap-1.5">
                        <span className="font-mono-num rounded bg-[var(--bg-surface)] px-1.5 py-0.5 text-[11px] font-medium text-[var(--ink-secondary)]">
                          推荐 {item.recommended_scale}
                        </span>
                        {isSelected && (
                          <span className="inline-flex h-5 w-5 items-center justify-center rounded-full bg-[var(--accent)] text-white">
                            <Check className="h-3 w-3" />
                          </span>
                        )}
                      </div>
                    </div>

                    <p className="text-xs leading-relaxed text-[var(--ink-secondary)]">{item.summary}</p>
                    {item.trigger_words && item.trigger_words.length > 0 && (
                      <div className="flex flex-wrap items-center gap-1 pt-1">
                        <span className="text-[10px] text-[var(--ink-muted)]">触发词:</span>
                        {item.trigger_words.slice(0, 3).map((tw) => (
                          <span
                            key={tw}
                            onClick={(e) => {
                              e.stopPropagation();
                              onInsertTriggerWord?.(tw);
                            }}
                            title="点击插入触发词到提示词"
                            className="font-mono-num cursor-pointer rounded border border-[var(--accent-border)] bg-[var(--accent-soft)] px-1.5 py-0.5 text-[10px] text-[var(--accent)] hover:bg-[var(--accent)] hover:text-white"
                          >
                            + {tw}
                          </span>
                        ))}
                      </div>
                    )}
                  </div>

                  <div className="mt-3 flex flex-wrap items-center justify-between gap-1.5 border-t border-[var(--border-hairline)] pt-2">
                    <div className="flex flex-wrap items-center gap-1">
                      {item.mode && (
                        <span className="rounded bg-[var(--bg-hover)] px-1.5 py-0.5 text-[10px] font-medium text-[var(--ink-primary)]">
                          {item.mode === "edit" ? "修图专用" : item.mode === "t2i" ? "文生图" : "通用"}
                        </span>
                      )}
                      {(item.recommended_for ?? []).slice(0, 2).map((tag) => (
                        <span
                          key={tag}
                          className="rounded bg-[var(--bg-surface)] px-1.5 py-0.5 text-[10px] text-[var(--ink-secondary)]"
                        >
                          {tag}
                        </span>
                      ))}
                    </div>
                    <span
                      className={`text-[10px] font-medium ${
                        compatible ? "text-[var(--ok)]" : "text-[var(--warn)]"
                      }`}
                    >
                      {compatible ? "兼容当前模型" : "需切换 Qwen 2.1"}
                    </span>
                  </div>
                </button>
              );
            })}
          </div>
        )}
      </div>
    </ModalDialog>
  );
}
