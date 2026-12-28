import { useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Film,
  ImagePlus,
  Mic,
  Package,
  Palette,
  Plus,
  Search,
  Sparkles,
  Trash2,
  Upload,
  User,
} from "lucide-react";
import { api, resolveMediaUrl, resolveThumbUrl } from "../api/client";
import type { StudioAssetKind, StudioAssetRecord } from "../api/types";
import { ModalDialog } from "../components/ModalDialog";
import { SmartImage } from "../components/SmartImage";
import { showToast } from "../stores/toastStore";
import { useWorkbenchStore } from "../stores/workbenchStore";

const KIND_META: Record<StudioAssetKind, { label: string; icon: React.ReactNode }> = {
  character: { label: "角色卡", icon: <User className="h-3.5 w-3.5" /> },
  scene: { label: "场景卡", icon: <Palette className="h-3.5 w-3.5" /> },
  prop: { label: "道具卡", icon: <Package className="h-3.5 w-3.5" /> },
  style: { label: "风格锚点", icon: <Sparkles className="h-3.5 w-3.5" /> },
};

export function AssetsPage() {
  const qc = useQueryClient();
  const wb = useWorkbenchStore();
  const fileRef = useRef<HTMLInputElement>(null);

  const [kindFilter, setKindFilter] = useState<string>("all");
  const [query, setQuery] = useState("");
  const [editorOpen, setEditorOpen] = useState(false);

  const [editId, setEditId] = useState<string | undefined>(undefined);
  const [name, setName] = useState("");
  const [kind, setKind] = useState<StudioAssetKind>("character");
  const [imageUrl, setImageUrl] = useState("");
  const [voiceId, setVoiceId] = useState("");
  const [promptSnippet, setPromptSnippet] = useState("");
  const [description, setDescription] = useState("");
  const [tagsRaw, setTagsRaw] = useState("");
  const [uploading, setUploading] = useState(false);

  const assetsQuery = useQuery({
    queryKey: ["studio-assets"],
    queryFn: () => api.listStudioAssets(),
  });

  const voicesQuery = useQuery({
    queryKey: ["tts-voices"],
    queryFn: () => api.listTtsVoices(),
    staleTime: 30_000,
  });

  const saveMut = useMutation({
    mutationFn: () =>
      api.saveStudioAsset({
        id: editId,
        name: name.trim(),
        kind,
        imageUrl: imageUrl.trim(),
        voiceId: voiceId.trim() || null,
        promptSnippet: promptSnippet.trim(),
        description: description.trim(),
        tags: tagsRaw
          .split(/[,，\s]+/)
          .map((t) => t.trim())
          .filter(Boolean),
      }),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: ["studio-assets"] });
      showToast(editId ? `已更新资产「@${name.trim()}」` : `已创建资产「@${name.trim()}」`, "ok");
      setEditorOpen(false);
    },
    onError: (err) => {
      showToast(`保存资产失败：${err instanceof Error ? err.message : String(err)}`, "error");
    },
  });

  const deleteMut = useMutation({
    mutationFn: (id: string) => api.deleteStudioAsset(id),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: ["studio-assets"] });
      showToast("资产卡已删除", "warn");
    },
  });

  const openCreate = () => {
    setEditId(undefined);
    setName("");
    setKind("character");
    setImageUrl("");
    setVoiceId("");
    setPromptSnippet("");
    setDescription("");
    setTagsRaw("");
    setEditorOpen(true);
  };

  const openEdit = (a: StudioAssetRecord) => {
    setEditId(a.id);
    setName(a.name);
    setKind(a.kind);
    setImageUrl(a.imageUrl);
    setVoiceId(a.voiceId ?? "");
    setPromptSnippet(a.promptSnippet);
    setDescription(a.description);
    setTagsRaw(a.tags.join(", "));
    setEditorOpen(true);
  };

  const handleUpload = async (file: File) => {
    setUploading(true);
    try {
      const res = await api.uploadRefFile(file);
      setImageUrl(res.url);
    } finally {
      setUploading(false);
    }
  };

  const assets = (assetsQuery.data?.items ?? []).filter((a) => {
    if (kindFilter !== "all" && a.kind !== kindFilter) return false;
    const q = query.trim().toLowerCase();
    if (!q) return true;
    return (
      a.name.toLowerCase().includes(q) ||
      a.description.toLowerCase().includes(q) ||
      a.promptSnippet.toLowerCase().includes(q) ||
      a.tags.some((t) => t.toLowerCase().includes(q))
    );
  });

  const availableVoices = [
    ...(voicesQuery.data?.preset_speakers ?? []).map((v) => ({ id: v.id, label: `预设 · ${v.id}` })),
    ...(voicesQuery.data?.custom_voices ?? []).map((v) => ({ id: v.id, label: `克隆 · ${v.name} (${v.id})` })),
  ];

  return (
    <div className="flex min-h-0 flex-1 flex-col overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--border-hairline)] bg-[var(--bg-panel)] px-4 py-3">
        <div>
          <h1 className="text-sm font-semibold text-[var(--ink-primary)]">
            统一创作资产库（角色 · 场景 · 道具 · 风格）
          </h1>
          <p className="text-xs text-[var(--ink-secondary)]">
            在工作台提示词中输入 <code className="font-mono-num text-[var(--accent)]">@资产名</code> 即可自动挂载对应参考图与模型专属标签，并可绑定 Qwen3-TTS 声纹 ID。
          </p>
        </div>
        <button
          type="button"
          onClick={openCreate}
          className="inline-flex items-center gap-1.5 rounded-lg bg-[var(--accent)] px-3.5 py-2 text-xs font-semibold text-white hover:bg-[var(--accent-hover)]"
        >
          <Plus className="h-3.5 w-3.5" />
          新建资产卡
        </button>
      </div>

      <div className="flex flex-wrap items-center gap-2 border-b border-[var(--border-hairline)] bg-[var(--bg-panel)]/70 px-4 py-2">
        <div className="relative min-w-[220px] flex-1">
          <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--ink-muted)]" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="搜索资产名称、标签或外貌描述…"
            className="w-full rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] py-1.5 pl-8 pr-3 text-xs text-[var(--ink-primary)] outline-none focus:border-[var(--accent)]"
          />
        </div>
        {(["all", "character", "scene", "prop", "style"] as const).map((k) => (
          <button
            key={k}
            type="button"
            onClick={() => setKindFilter(k)}
            className={`rounded-md px-2.5 py-1 text-xs font-medium transition-colors ${
              kindFilter === k
                ? "bg-[var(--accent)] text-white"
                : "border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
            }`}
          >
            {k === "all" ? "全部" : KIND_META[k].label}
          </button>
        ))}
      </div>

      <div className="min-h-0 flex-1 overflow-y-auto p-4">
        {assets.length === 0 ? (
          <div className="mx-auto mt-12 flex max-w-md flex-col items-center gap-3 rounded-xl border border-dashed border-[var(--border-strong)] p-10 text-center">
            <User className="h-8 w-8 text-[var(--ink-muted)]" />
            <p className="text-sm font-semibold text-[var(--ink-primary)]">暂无资产卡</p>
            <p className="text-xs text-[var(--ink-secondary)]">
              建立你的主角三视图锚点、固定场景或专属道具卡，跨工作台与短剧分镜板通过 <code className="font-mono-num">@名称</code> 一键复用一致性。
            </p>
            <button
              type="button"
              onClick={openCreate}
              className="rounded-md bg-[var(--accent)] px-3.5 py-1.5 text-xs font-medium text-white"
            >
              创建第一张资产卡
            </button>
          </div>
        ) : (
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
            {assets.map((a) => (
              <div
                key={a.id}
                className="group flex flex-col overflow-hidden rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-panel)] transition-all hover:border-[var(--border-strong)]"
              >
                <div
                  onClick={() => openEdit(a)}
                  className="relative aspect-[4/4] cursor-pointer overflow-hidden bg-[var(--bg-stage)]"
                >
                  <SmartImage
                    src={resolveThumbUrl(a.imageUrl)}
                    fallbackSrc={resolveMediaUrl(a.imageUrl)}
                    alt={a.name}
                    className="h-full w-full object-cover transition-transform duration-300 group-hover:scale-[1.02]"
                  />
                  <span className="absolute left-2 top-2 inline-flex items-center gap-1 rounded bg-black/75 px-2 py-0.5 text-[10px] font-medium text-white">
                    {KIND_META[a.kind]?.icon}
                    {KIND_META[a.kind]?.label}
                  </span>
                  {a.voiceId && (
                    <span className="font-mono-num absolute right-2 top-2 inline-flex items-center gap-1 rounded bg-[var(--accent)]/90 px-1.5 py-0.5 text-[10px] text-white">
                      <Mic className="h-2.5 w-2.5" />
                      {a.voiceId}
                    </span>
                  )}
                </div>

                <div className="flex flex-1 flex-col justify-between gap-2 p-3">
                  <div className="space-y-1">
                    <div className="flex items-center justify-between gap-2">
                      <span className="truncate text-sm font-semibold text-[var(--ink-primary)]">
                        @{a.name}
                      </span>
                      <button
                        type="button"
                        onClick={() => {
                          if (confirm(`确认删除资产「${a.name}」？`)) deleteMut.mutate(a.id);
                        }}
                        aria-label="删除资产"
                        className="text-[var(--ink-muted)] hover:text-[var(--danger)]"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                    {a.promptSnippet && (
                      <p className="line-clamp-2 text-xs text-[var(--ink-secondary)]">{a.promptSnippet}</p>
                    )}
                    {a.tags.length > 0 && (
                      <div className="flex flex-wrap gap-1 pt-0.5">
                        {a.tags.map((t) => (
                          <span
                            key={t}
                            className="rounded bg-[var(--bg-surface)] px-1.5 py-0.5 text-[10px] text-[var(--ink-muted)]"
                          >
                            #{t}
                          </span>
                        ))}
                      </div>
                    )}
                  </div>

                  <div className="grid grid-cols-2 gap-1.5 border-t border-[var(--border-hairline)] pt-2">
                    <button
                      type="button"
                      onClick={() => {
                        wb.appendRefImage(a.imageUrl, { name: a.name, navigate: true });
                        if (a.promptSnippet && !wb.prompt.trim()) {
                          wb.patch({ prompt: a.promptSnippet });
                        }
                      }}
                      title="追加到工作台参考图槽位（保留已有参考图，方便多角色/场景组合）"
                      className="inline-flex items-center justify-center gap-1 rounded-md bg-[var(--accent-soft)] py-1.5 text-[11px] font-medium text-[var(--accent)] hover:bg-[var(--accent)] hover:text-white"
                    >
                      <ImagePlus className="h-3 w-3" />
                      送去工作台
                    </button>
                    <button
                      type="button"
                      onClick={() => wb.sendToVideo(a.imageUrl, a.promptSnippet || undefined)}
                      className="inline-flex items-center justify-center gap-1 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] py-1.5 text-[11px] font-medium text-[var(--ink-primary)] hover:bg-[var(--bg-hover)]"
                    >
                      <Film className="h-3 w-3" />
                      送去视频
                    </button>
                  </div>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      <ModalDialog
        open={editorOpen}
        onClose={() => setEditorOpen(false)}
        title={editId ? "编辑资产卡" : "新建统一资产卡"}
        subtitle="上传参考锚点图并绑定外貌描述与 Qwen3-TTS 声纹，支持全局 @名称 提及"
        widthClass="w-[min(92vw,680px)]"
      >
        <form
          onSubmit={(e) => {
            e.preventDefault();
            if (name.trim() && imageUrl.trim()) saveMut.mutate();
          }}
          className="space-y-4 p-4"
        >
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-[180px_1fr]">
            <div className="space-y-2">
              <div
                onClick={() => fileRef.current?.click()}
                onDragOver={(e) => {
                  if (e.dataTransfer.types.includes("Files")) e.preventDefault();
                }}
                onDrop={(e) => {
                  e.preventDefault();
                  const f = Array.from(e.dataTransfer.files ?? []).find((x) => x.type.startsWith("image/"));
                  if (f) void handleUpload(f);
                }}
                className="flex aspect-[3/4] cursor-pointer flex-col items-center justify-center overflow-hidden rounded-lg border border-dashed border-[var(--border-strong)] bg-[var(--bg-stage)] hover:border-[var(--accent)]"
              >
                {imageUrl ? (
                  <img src={resolveMediaUrl(imageUrl)} alt="Preview" className="h-full w-full object-cover" />
                ) : (
                  <div className="flex flex-col items-center gap-1 text-xs text-[var(--ink-muted)]">
                    <Upload className="h-5 w-5 text-[var(--accent)]" />
                    <span>{uploading ? "上传中…" : "上传主锚点图"}</span>
                  </div>
                )}
              </div>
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
              <input
                type="text"
                value={imageUrl}
                onChange={(e) => setImageUrl(e.target.value)}
                placeholder="/files/..."
                className="font-mono-num w-full rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1 text-[11px]"
              />
            </div>

            <div className="space-y-3">
              <div className="grid grid-cols-2 gap-2">
                <label className="space-y-1 text-xs">
                  <span className="text-[var(--ink-secondary)]">资产名称（用于 @提及）</span>
                  <input
                    type="text"
                    required
                    value={name}
                    onChange={(e) => setName(e.target.value)}
                    placeholder="如：林清霜"
                    className="w-full rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-xs"
                  />
                </label>
                <label className="space-y-1 text-xs">
                  <span className="text-[var(--ink-secondary)]">资产分类</span>
                  <select
                    value={kind}
                    onChange={(e) => setKind(e.target.value as StudioAssetKind)}
                    className="w-full rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-xs"
                  >
                    <option value="character">角色卡</option>
                    <option value="scene">场景卡</option>
                    <option value="prop">道具卡</option>
                    <option value="style">风格锚点</option>
                  </select>
                </label>
              </div>

              <label className="block space-y-1 text-xs">
                <span className="text-[var(--ink-secondary)]">绑定 Qwen3-TTS 音色 / 声纹 ID（可选）</span>
                <select
                  value={voiceId}
                  onChange={(e) => setVoiceId(e.target.value)}
                  className="w-full rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-xs"
                >
                  <option value="">不绑定音色</option>
                  {availableVoices.map((v) => (
                    <option key={v.id} value={v.id}>
                      {v.label}
                    </option>
                  ))}
                </select>
              </label>

              <label className="block space-y-1 text-xs">
                <span className="text-[var(--ink-secondary)]">外貌 / 风格提示词片段（@提及时可选自动补全）</span>
                <textarea
                  rows={3}
                  value={promptSnippet}
                  onChange={(e) => setPromptSnippet(e.target.value)}
                  placeholder="如：黑长直发、清冷眉眼、身着月白色宋制汉服与素纱披帛"
                  className="w-full rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2 text-xs"
                />
              </label>

              <div className="grid grid-cols-2 gap-2">
                <label className="space-y-1 text-xs">
                  <span className="text-[var(--ink-secondary)]">标签（逗号分隔）</span>
                  <input
                    type="text"
                    value={tagsRaw}
                    onChange={(e) => setTagsRaw(e.target.value)}
                    placeholder="女主, 宋制, 主锚点"
                    className="w-full rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-xs"
                  />
                </label>
                <label className="space-y-1 text-xs">
                  <span className="text-[var(--ink-secondary)]">备注</span>
                  <input
                    type="text"
                    value={description}
                    onChange={(e) => setDescription(e.target.value)}
                    placeholder="用途说明"
                    className="w-full rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-xs"
                  />
                </label>
              </div>
            </div>
          </div>

          <div className="flex justify-end gap-2 border-t border-[var(--border-hairline)] pt-3">
            <button
              type="button"
              onClick={() => setEditorOpen(false)}
              className="rounded-md border border-[var(--border-hairline)] px-3 py-1.5 text-xs text-[var(--ink-secondary)]"
            >
              取消
            </button>
            <button
              type="submit"
              disabled={!name.trim() || !imageUrl.trim() || saveMut.isPending}
              className="rounded-md bg-[var(--accent)] px-4 py-1.5 text-xs font-semibold text-white hover:bg-[var(--accent-hover)] disabled:opacity-40"
            >
              保存资产卡
            </button>
          </div>
        </form>
      </ModalDialog>
    </div>
  );
}
