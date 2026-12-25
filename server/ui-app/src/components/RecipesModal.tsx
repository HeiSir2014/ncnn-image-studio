import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { BookmarkPlus, Play, Trash2 } from "lucide-react";
import { api } from "../api/client";
import type { RecipeRecord } from "../api/types";
import { useWorkbenchStore } from "../stores/workbenchStore";
import { ModalDialog } from "./ModalDialog";

interface RecipesModalProps {
  open: boolean;
  onClose: () => void;
}

export function RecipesModal({ open, onClose }: RecipesModalProps) {
  const qc = useQueryClient();
  const wb = useWorkbenchStore();
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [error, setError] = useState<string | null>(null);

  const { data, isLoading } = useQuery({
    queryKey: ["recipes"],
    queryFn: () => api.listRecipes(),
    enabled: open,
  });

  const saveMut = useMutation({
    mutationFn: () => {
      const sizeStr = wb.useCustomSize ? `${wb.customWidth}x${wb.customHeight}` : `${wb.aspectRatio}`;
      return api.saveRecipe({
        name: name.trim(),
        description: description.trim(),
        model: wb.model,
        prompt: wb.prompt,
        negativePrompt: wb.negativePrompt,
        size: sizeStr,
        steps: wb.steps,
        cfg: wb.cfg,
        loraPath: wb.loraPath,
        loraScale: wb.loraPath ? wb.loraScale : null,
        srScale: wb.srScale,
        srCreativity: wb.srCreativity,
        transparent: wb.transparent,
      });
    },
    onSuccess: () => {
      setName("");
      setDescription("");
      setError(null);
      void qc.invalidateQueries({ queryKey: ["recipes"] });
    },
    onError: (err) => setError(err instanceof Error ? err.message : String(err)),
  });

  const deleteMut = useMutation({
    mutationFn: (id: string) => api.deleteRecipe(id),
    onSuccess: () => void qc.invalidateQueries({ queryKey: ["recipes"] }),
  });

  const recipes: RecipeRecord[] = data?.items ?? [];

  return (
    <ModalDialog
      open={open}
      onClose={onClose}
      title="创作配方库（Recipes）"
      subtitle="保存当前模型、LoRA、画幅、超分强度与提示词为可复用模板，一键复现最佳出图组合"
      widthClass="w-[min(92vw,760px)]"
    >
      <div className="space-y-4 p-4">
        <form
          onSubmit={(e) => {
            e.preventDefault();
            if (!name.trim()) {
              setError("请输入配方名称");
              return;
            }
            saveMut.mutate();
          }}
          className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-3.5"
        >
          <div className="mb-2 flex items-center justify-between">
            <span className="text-xs font-semibold text-[var(--ink-primary)]">
              保存当前工作台参数为新配方
            </span>
            <span className="font-mono-num text-[11px] text-[var(--ink-muted)]">
              {wb.model} {wb.loraPath ? `+ ${wb.loraPath}(${wb.loraScale})` : ""} {wb.srScale ? `+ KSR×${wb.srScale}` : ""}
            </span>
          </div>
          <div className="grid grid-cols-1 gap-2 sm:grid-cols-[1fr_1.4fr_auto]">
            <input
              type="text"
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="配方名称（如：清透胶片人像 2×）"
              className="rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-xs text-[var(--ink-primary)] outline-none focus:border-[var(--accent)]"
            />
            <input
              type="text"
              value={description}
              onChange={(e) => setDescription(e.target.value)}
              placeholder="适用场景备注（可选）"
              className="rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-xs text-[var(--ink-primary)] outline-none focus:border-[var(--accent)]"
            />
            <button
              type="submit"
              disabled={saveMut.isPending}
              className="inline-flex items-center justify-center gap-1.5 rounded-md bg-[var(--accent)] px-3 py-1.5 text-xs font-medium text-white hover:bg-[var(--accent-hover)] disabled:opacity-50"
            >
              <BookmarkPlus className="h-3.5 w-3.5" />
              保存配方
            </button>
          </div>
          {error && <p className="mt-1.5 text-xs text-[var(--danger)]">{error}</p>}
        </form>

        <div className="space-y-2">
          {isLoading ? (
            <p className="py-8 text-center text-xs text-[var(--ink-muted)]">加载配方中…</p>
          ) : recipes.length === 0 ? (
            <div className="rounded-lg border border-dashed border-[var(--border-strong)] py-10 text-center text-xs text-[var(--ink-muted)]">
              暂无已保存配方。调整好工作台参数后在上方保存，即可随时或通过 ⌘K 一键载入。
            </div>
          ) : (
            recipes.map((r) => (
              <div
                key={r.id}
                className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-3"
              >
                <div className="min-w-0 flex-1 space-y-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-sm font-semibold text-[var(--ink-primary)]">{r.name}</span>
                    <span className="font-mono-num rounded bg-[var(--bg-surface)] px-1.5 py-0.5 text-[11px] text-[var(--ink-secondary)]">
                      {r.model}
                    </span>
                    {r.loraPath && (
                      <span className="font-mono-num rounded bg-[var(--accent-soft)] px-1.5 py-0.5 text-[11px] text-[var(--accent)]">
                        LoRA {r.loraPath.replace(/\.safetensors$/i, "")} · {r.loraScale ?? 0.85}
                      </span>
                    )}
                    {r.srScale > 0 && (
                      <span className="font-mono-num rounded bg-[var(--ok-soft)] px-1.5 py-0.5 text-[11px] text-[var(--ok)]">
                        KSR ×{r.srScale} (强度 {r.srCreativity})
                      </span>
                    )}
                  </div>
                  {r.description && <p className="text-xs text-[var(--ink-secondary)]">{r.description}</p>}
                  {r.prompt && (
                    <p className="line-clamp-1 text-xs text-[var(--ink-muted)]">{r.prompt}</p>
                  )}
                </div>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => {
                      wb.applyRecipe(r);
                      onClose();
                    }}
                    className="inline-flex items-center gap-1 rounded-md bg-[var(--accent)] px-2.5 py-1.5 text-xs font-medium text-white hover:bg-[var(--accent-hover)]"
                  >
                    <Play className="h-3 w-3" />
                    载入
                  </button>
                  <button
                    type="button"
                    onClick={() => deleteMut.mutate(r.id)}
                    aria-label="删除配方"
                    className="inline-flex h-7 w-7 items-center justify-center rounded-md border border-[var(--border-hairline)] text-[var(--ink-muted)] hover:border-[var(--danger)] hover:text-[var(--danger)]"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>
            ))
          )}
        </div>
      </div>
    </ModalDialog>
  );
}
