import { useMemo, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Check, Pencil, Search, Sparkles, XCircle } from "lucide-react";
import { api, resolveMediaUrl } from "../api/client";
import type { LoraCatalogItem, LoraOverrideRecord, ModelPresetInfo } from "../api/types";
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
  const qc = useQueryClient();
  const [query, setQuery] = useState("");
  const [category, setCategory] = useState("all");
  const [editingMetaId, setEditingMetaId] = useState<string | null>(null);
  const [editNotes, setEditNotes] = useState("");
  const [editScale, setEditScale] = useState("");
  const [editTriggers, setEditTriggers] = useState("");

  const overridesQuery = useQuery({
    queryKey: ["lora-overrides"],
    queryFn: () => api.listLoraOverrides(),
    enabled: open,
  });

  const saveOverrideMut = useMutation({
    mutationFn: (payload: { loraId: string; notes: string; customScale: number | null; triggerWords: string[] }) =>
      api.saveLoraOverride(payload),
    onSuccess: () => {
      setEditingMetaId(null);
      void qc.invalidateQueries({ queryKey: ["lora-overrides"] });
    },
  });

  const overrideMap = useMemo(() => {
    const m = new Map<string, LoraOverrideRecord>();
    for (const o of overridesQuery.data?.items ?? []) m.set(o.loraId, o);
    return m;
  }, [overridesQuery.data]);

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
      const ov = overrideMap.get(l.id);
      return (
        l.id.toLowerCase().includes(q) ||
        l.name.toLowerCase().includes(q) ||
        l.summary.toLowerCase().includes(q) ||
        (ov?.notes ?? "").toLowerCase().includes(q) ||
        (l.recommended_for ?? []).some((t) => t.toLowerCase().includes(q))
      );
    });
  }, [loras, query, category, overrideMap]);

  const modelSupportsLora = activeModel?.supportsRuntimeLora ?? true;

  return (
    <ModalDialog
      open={open}
      onClose={onClose}
      title="风格与编辑 LoRA 视觉卡片墙"
      subtitle={
        activeModel
          ? `当前模型：${activeModel.label}${modelSupportsLora ? " · 支持运行时动态挂载与自定义样张封面" : " · 不支持运行时 LoRA"}`
          : "选择要挂载的 LoRA 权重"
      }
      widthClass="w-[min(94vw,980px)]"
      headerExtra={
        selectedLora ? (
          <button
            type="button"
            onClick={() => {
              onSelect(null, 0.85);
              onClose();
            }}
            className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface)] px-3 py-1.5 text-xs font-medium text-[var(--ink-primary)] hover:bg-[var(--bg-hover)]"
          >
            <XCircle className="h-4 w-4 text-[var(--danger)]" />
            卸载当前 LoRA
          </button>
        ) : null
      }
    >
      <div className="space-y-4 p-5">
        {!modelSupportsLora && (
          <div className="rounded-xl border border-[var(--warn)]/40 bg-[var(--warn-soft)] px-4 py-2.5 text-xs text-[var(--ink-primary)]">
            当前所选模型（{activeModel?.label}）暂不支持运行时挂载风格 LoRA。选择卡片前请先切换至 <strong>Qwen-Image-2.1 Turbo</strong>。
          </div>
        )}

        <div className="flex flex-wrap items-center gap-2.5">
          <div className="relative min-w-[220px] flex-1">
            <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-[var(--ink-muted)]" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="搜索 LoRA 名称、风格关键词、备注或文件名…"
              className="w-full rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-panel)] py-2 pl-9 pr-3 text-xs text-[var(--ink-primary)] outline-none focus:border-[var(--accent)]"
            />
          </div>
          <div className="flex flex-wrap items-center gap-1.5">
            {categories.map((cat) => (
              <button
                key={cat}
                type="button"
                onClick={() => setCategory(cat)}
                className={`rounded-lg px-3 py-1.5 text-xs font-medium transition-colors ${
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
          <div className="rounded-xl border border-dashed border-[var(--border-strong)] py-12 text-center text-sm text-[var(--ink-muted)]">
            未找到匹配的 LoRA，请检查集群节点 `models/loras/` 目录或清空筛选词。
          </div>
        ) : (
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
            {filtered.map((item) => {
              const ov = overrideMap.get(item.id);
              const isSelected = selectedLora === item.id;
              const compatible = !activeModel || item.compatible_models.includes(activeModel.id);
              const preferredScale = ov?.customScale ?? item.recommended_scale;
              const triggers = ov?.triggerWords?.length ? ov.triggerWords : item.trigger_words ?? [];
              const isEditing = editingMetaId === item.id;

              return (
                <div
                  key={item.id}
                  onClick={() => {
                    if (isEditing) return;
                    onSelect(item.id, isSelected ? selectedScale : preferredScale);
                    onClose();
                  }}
                  className={`group flex cursor-pointer flex-col overflow-hidden rounded-xl border text-left transition-all ${
                    isSelected
                      ? "border-[var(--accent)] bg-[var(--accent-soft)] ring-1 ring-[var(--accent)]"
                      : "border-[var(--border-hairline)] bg-[var(--bg-panel)] hover:border-[var(--border-strong)] hover:bg-[var(--bg-surface)]"
                  }`}
                >
                  {/* Visual Cover Preview */}
                  <div className="relative h-36 overflow-hidden bg-gradient-to-br from-[var(--bg-surface)] via-[var(--bg-elevated)] to-[var(--accent-soft)]">
                    {ov?.coverUrl ? (
                      <img
                        src={resolveMediaUrl(ov.coverUrl)}
                        alt={item.name}
                        className="h-full w-full object-cover transition-transform duration-300 group-hover:scale-105"
                      />
                    ) : (
                      <div className="flex h-full flex-col items-center justify-center gap-1.5 p-4 text-center">
                        <Sparkles className="h-6 w-6 text-[var(--accent)] opacity-75" />
                        <span className="text-xs font-medium text-[var(--ink-secondary)]">
                          可在成图 Lightbox 一键「设为封面」
                        </span>
                      </div>
                    )}

                    <div className="absolute left-2.5 top-2.5 flex items-center gap-1.5">
                      {item.mode && (
                        <span className="rounded-md bg-black/70 px-2 py-0.5 text-[11px] font-medium text-white backdrop-blur">
                          {item.mode === "edit" ? "修图专用" : item.mode === "t2i" ? "文生图" : "通用"}
                        </span>
                      )}
                      <span className="font-mono-num rounded-md bg-black/70 px-2 py-0.5 text-[11px] font-medium text-white backdrop-blur">
                        权重 {preferredScale}
                      </span>
                    </div>

                    <div className="absolute right-2.5 top-2.5 flex items-center gap-1.5">
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          if (isEditing) {
                            setEditingMetaId(null);
                          } else {
                            setEditingMetaId(item.id);
                            setEditNotes(ov?.notes ?? "");
                            setEditScale(String(preferredScale));
                            setEditTriggers(triggers.join(", "));
                          }
                        }}
                        title="编辑自定义默认权重与笔记"
                        className="rounded-md bg-black/70 p-1.5 text-white hover:bg-[var(--accent)]"
                      >
                        <Pencil className="h-3.5 w-3.5" />
                      </button>
                      {isSelected && (
                        <span className="inline-flex h-6 w-6 items-center justify-center rounded-full bg-[var(--accent)] text-white shadow">
                          <Check className="h-3.5 w-3.5" />
                        </span>
                      )}
                    </div>
                  </div>

                  {/* Body or Inline Metadata Editor */}
                  <div className="flex flex-1 flex-col justify-between p-3.5">
                    {isEditing ? (
                      <div
                        className="space-y-2"
                        onClick={(e) => e.stopPropagation()}
                      >
                        <input
                          type="number"
                          step={0.05}
                          min={0.1}
                          max={1.5}
                          value={editScale}
                          onChange={(e) => setEditScale(e.target.value)}
                          placeholder="默认权重"
                          className="font-mono-num w-full rounded border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2.5 py-1 text-xs"
                        />
                        <input
                          type="text"
                          value={editTriggers}
                          onChange={(e) => setEditTriggers(e.target.value)}
                          placeholder="自定义触发词（逗号分隔）"
                          className="w-full rounded border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2.5 py-1 text-xs"
                        />
                        <textarea
                          rows={2}
                          value={editNotes}
                          onChange={(e) => setEditNotes(e.target.value)}
                          placeholder="个人实测笔记…"
                          className="w-full rounded border border-[var(--border-strong)] bg-[var(--bg-surface)] p-2 text-xs"
                        />
                        <div className="flex justify-end gap-1.5">
                          <button
                            type="button"
                            onClick={() => setEditingMetaId(null)}
                            className="rounded px-2.5 py-1 text-xs text-[var(--ink-secondary)]"
                          >
                            取消
                          </button>
                          <button
                            type="button"
                            onClick={() =>
                              saveOverrideMut.mutate({
                                loraId: item.id,
                                notes: editNotes,
                                customScale: Number(editScale) > 0 ? Number(editScale) : null,
                                triggerWords: editTriggers
                                  .split(/[,，]+/)
                                  .map((s) => s.trim())
                                  .filter(Boolean),
                              })
                            }
                            className="rounded bg-[var(--accent)] px-3 py-1 text-xs font-medium text-white"
                          >
                            保存
                          </button>
                        </div>
                      </div>
                    ) : (
                      <>
                        <div className="space-y-1.5">
                          <div className="truncate text-sm font-semibold text-[var(--ink-primary)]">{item.name}</div>
                          <p className="font-mono-num truncate text-[11px] text-[var(--ink-muted)]">{item.id}</p>
                          <p className="line-clamp-2 text-xs leading-relaxed text-[var(--ink-secondary)]">
                            {ov?.notes || item.summary}
                          </p>
                          {triggers.length > 0 && (
                            <div className="flex flex-wrap items-center gap-1 pt-1">
                              {triggers.slice(0, 3).map((tw) => (
                                <span
                                  key={tw}
                                  onClick={(e) => {
                                    e.stopPropagation();
                                    onInsertTriggerWord?.(tw);
                                  }}
                                  title="点击插入触发词到提示词"
                                  className="font-mono-num rounded border border-[var(--accent-border)] bg-[var(--accent-soft)] px-1.5 py-0.5 text-[11px] text-[var(--accent)] hover:bg-[var(--accent)] hover:text-white"
                                >
                                  + {tw}
                                </span>
                              ))}
                            </div>
                          )}
                        </div>

                        <div className="mt-3 flex items-center justify-between gap-2 border-t border-[var(--border-hairline)] pt-2 text-[11px]">
                          <div className="flex flex-wrap gap-1">
                            {(item.recommended_for ?? []).slice(0, 2).map((tag) => (
                              <span
                                key={tag}
                                className="rounded bg-[var(--bg-surface)] px-1.5 py-0.5 text-[var(--ink-secondary)]"
                              >
                                {tag}
                              </span>
                            ))}
                          </div>
                          <span className={compatible ? "font-medium text-[var(--ok)]" : "font-medium text-[var(--warn)]"}>
                            {compatible ? "兼容" : "需 Qwen 2.1"}
                          </span>
                        </div>
                      </>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </ModalDialog>
  );
}
