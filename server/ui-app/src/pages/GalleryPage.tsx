import { useEffect, useMemo, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useVirtualizer } from "@tanstack/react-virtual";
import {
  CheckSquare,
  Columns2,
  Folder,
  FolderPlus,
  Heart,
  ImagePlus,
  Paintbrush,
  RotateCcw,
  Search,
  Sparkles,
  Square,
  Trash2,
  X,
} from "lucide-react";
import { api, resolveMediaUrl, resolveThumbUrl } from "../api/client";
import type { HealthResponse, HistoryRecord } from "../api/types";
import { CompareDiffModal } from "../components/CompareDiffModal";
import { LightboxModal } from "../components/LightboxModal";
import { SmartImage } from "../components/SmartImage";
import { formatRecordDimensionMeta } from "../lib/mediaMeta";
import { showToast } from "../stores/toastStore";
import { selectUpscaleStateForImage, useUpscaleStore } from "../stores/upscaleStore";
import { useWorkbenchStore } from "../stores/workbenchStore";

interface GalleryPageProps {
  health?: HealthResponse;
}

const BOARD_COLORS = ["#4F6EF7", "#16A34A", "#D97706", "#E11D48", "#7C3AED", "#0891B2"];

export function GalleryPage({ health }: GalleryPageProps) {
  const qc = useQueryClient();
  const wb = useWorkbenchStore();
  const scrollRef = useRef<HTMLDivElement>(null);

  const [query, setQuery] = useState("");
  const [selectedBoardId, setSelectedBoardId] = useState<string>("");
  const [favoriteOnly, setFavoriteOnly] = useState(false);
  const [modelFilter, setModelFilter] = useState("");
  const [sourceFilter, setSourceFilter] = useState("");
  const [loraFilter, setLoraFilter] = useState("");

  const [creatingBoard, setCreatingBoard] = useState(false);
  const [newBoardName, setNewBoardName] = useState("");
  const [newBoardColor, setNewBoardColor] = useState(BOARD_COLORS[0]);

  const [lightboxRecord, setLightboxRecord] = useState<HistoryRecord | null>(null);
  const [compareIds, setCompareIds] = useState<string[]>([]);
  const [compareOpen, setCompareOpen] = useState(false);
  const [cols, setCols] = useState(4);
  const upscale = useUpscaleStore();

  const upscaleAvailable = Boolean(health?.upscaleAvailable ?? health?.cluster?.upscaleAvailable);

  const enqueueCardUpscale = (rec: HistoryRecord, thumbUrl: string) => {
    if (!upscaleAvailable) return;
    upscale.enqueue({
      sourceRecordId: rec.id,
      sourceUrl: thumbUrl,
      scale: 2,
      creativity: 4,
      prompt: rec.prompt,
    });
  };

  useEffect(() => {
    const updateCols = () => {
      const w = window.innerWidth;
      if (w >= 1440) setCols(5);
      else if (w >= 1100) setCols(4);
      else if (w >= 760) setCols(3);
      else setCols(2);
    };
    updateCols();
    window.addEventListener("resize", updateCols);
    return () => window.removeEventListener("resize", updateCols);
  }, []);

  const { data: boardsData } = useQuery({
    queryKey: ["boards"],
    queryFn: () => api.listBoards(),
  });

  const { data: historyData, isLoading } = useQuery({
    queryKey: ["history", "gallery", query, selectedBoardId, favoriteOnly, modelFilter, sourceFilter, loraFilter],
    queryFn: () =>
      api.listHistory({
        limit: 300,
        q: query || undefined,
        boardId: selectedBoardId || undefined,
        favorite: favoriteOnly || undefined,
        model: modelFilter || undefined,
        source: sourceFilter || undefined,
        lora: loraFilter || undefined,
      }),
  });

  const createBoardMut = useMutation({
    mutationFn: () => api.createBoard(newBoardName.trim(), newBoardColor),
    onSuccess: () => {
      setNewBoardName("");
      setCreatingBoard(false);
      void qc.invalidateQueries({ queryKey: ["boards"] });
    },
  });

  const deleteBoardMut = useMutation({
    mutationFn: (id: string) => api.deleteBoard(id),
    onSuccess: (_res, id) => {
      if (selectedBoardId === id) setSelectedBoardId("");
      void qc.invalidateQueries({ queryKey: ["boards"] });
    },
  });

  const items = useMemo(
    () =>
      (historyData?.items ?? []).filter(
        (r) => r.status === "done" && r.files.length > 0 && r.source !== "video" && r.source !== "tts"
      ),
    [historyData]
  );

  const rows = useMemo(() => {
    const chunked: HistoryRecord[][] = [];
    for (let i = 0; i < items.length; i += cols) {
      chunked.push(items.slice(i, i + cols));
    }
    return chunked;
  }, [items, cols]);

  const virtualizer = useVirtualizer({
    count: rows.length,
    getScrollElement: () => scrollRef.current,
    estimateSize: () => (cols <= 2 ? 310 : 360),
    overscan: 3,
  });

  const toggleSelectPick = (id: string) => {
    setCompareIds((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]));
  };

  const handleBulkAddToBoard = async (boardId: string) => {
    if (!boardId || compareIds.length === 0) return;
    await Promise.all(compareIds.map((genId) => api.addToBoard(boardId, genId)));
    void qc.invalidateQueries({ queryKey: ["boards"] });
    void qc.invalidateQueries({ queryKey: ["history"] });
    setCompareIds([]);
  };

  const handleBulkDelete = async () => {
    if (compareIds.length === 0) return;
    if (!confirm(`确认永久删除已选中的 ${compareIds.length} 件作品？`)) return;
    await Promise.all(compareIds.map((genId) => api.deleteHistory(genId)));
    void qc.invalidateQueries({ queryKey: ["history"] });
    void qc.invalidateQueries({ queryKey: ["boards"] });
    setCompareIds([]);
  };

  const compareLeft = compareIds[0] ? items.find((x) => x.id === compareIds[0]) ?? null : null;
  const compareRight = compareIds[1] ? items.find((x) => x.id === compareIds[1]) ?? null : null;
  const boards = boardsData?.items ?? [];

  return (
    <div className="flex min-h-0 flex-1 flex-col overflow-hidden">
      {/* Top Filter & Boards Bar */}
      <div className="shrink-0 space-y-2 border-b border-[var(--border-hairline)] bg-[var(--bg-panel)] px-3 py-2.5 sm:px-4 sm:py-3">
        <div className="flex flex-col gap-2 md:flex-row md:flex-wrap md:items-center">
          <div className="relative min-w-0 flex-1 md:min-w-[220px]">
            <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--ink-muted)]" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="搜索提示词、模型、LoRA 名称…"
              className="w-full rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] py-1.5 pl-8 pr-3 text-xs text-[var(--ink-primary)] outline-none focus:border-[var(--accent)]"
            />
          </div>

          <div className="no-scrollbar flex items-center gap-1.5 overflow-x-auto pb-0.5 md:flex-wrap md:overflow-visible md:pb-0">
            <select
              aria-label="按模型筛选"
              value={modelFilter}
              onChange={(e) => setModelFilter(e.target.value)}
              className="shrink-0 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-xs text-[var(--ink-primary)]"
            >
              <option value="">全部模型</option>
              {(health?.presets ?? []).map((p) => (
                <option key={p.id} value={p.id}>
                  {p.label}
                </option>
              ))}
              <option value="kandinsky-sr-2b">Kandinsky-SR 2B</option>
            </select>

            <select
              aria-label="按 LoRA 筛选"
              value={loraFilter}
              onChange={(e) => setLoraFilter(e.target.value)}
              className="shrink-0 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-xs text-[var(--ink-primary)]"
            >
              <option value="">全部 LoRA</option>
              <option value="__any__">仅含 LoRA 作品</option>
              {(health?.loras ?? []).map((l) => (
                <option key={l.id} value={l.id}>
                  {l.name}
                </option>
              ))}
            </select>

            <select
              aria-label="按类型筛选"
              value={sourceFilter}
              onChange={(e) => setSourceFilter(e.target.value)}
              className="shrink-0 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-xs text-[var(--ink-primary)]"
            >
              <option value="">全部类型</option>
              <option value="studio">Studio 生成</option>
              <option value="upscale">Kandinsky-SR 超分</option>
              <option value="cutout">BiRefNet 抠图</option>
            </select>

            <button
              type="button"
              onClick={() => setFavoriteOnly((f) => !f)}
              className={`inline-flex shrink-0 items-center gap-1 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition-colors ${
                favoriteOnly
                  ? "border-rose-500/50 bg-rose-500/10 text-rose-500"
                  : "border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)]"
              }`}
            >
              <Heart className={`h-3.5 w-3.5 ${favoriteOnly ? "fill-current" : ""}`} />
              收藏
            </button>

            <span className="font-mono-num ml-auto shrink-0 text-[11px] text-[var(--ink-muted)]">
              共 {items.length} 件
            </span>
          </div>
        </div>

        {/* Boards Strip */}
        <div className="no-scrollbar flex items-center gap-1.5 overflow-x-auto pb-0.5 md:flex-wrap">
          <button
            type="button"
            onClick={() => setSelectedBoardId("")}
            className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-[11px] font-medium ${
              selectedBoardId === ""
                ? "border-[var(--accent)] bg-[var(--accent)] text-white"
                : "border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
            }`}
          >
            <Folder className="h-3 w-3" />
            全部画板
          </button>

          {boards.map((b) => (
            <div key={b.id} className="group inline-flex items-center">
              <button
                type="button"
                onClick={() => setSelectedBoardId(b.id === selectedBoardId ? "" : b.id)}
                className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-medium transition-colors ${
                  selectedBoardId === b.id
                    ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                    : "border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                }`}
              >
                <span className="h-2 w-2 rounded-full" style={{ backgroundColor: b.color }} />
                {b.name}
                <span className="font-mono-num text-[10px] opacity-70">{b.itemCount}</span>
              </button>
              <button
                type="button"
                onClick={() => {
                  if (confirm(`删除画板「${b.name}」？（不会删除图片本身）`)) {
                    deleteBoardMut.mutate(b.id);
                  }
                }}
                aria-label={`删除画板 ${b.name}`}
                className="ml-0.5 hidden rounded p-0.5 text-[var(--ink-muted)] hover:text-[var(--danger)] group-hover:inline-flex"
              >
                <Trash2 className="h-3 w-3" />
              </button>
            </div>
          ))}

          {creatingBoard ? (
            <form
              onSubmit={(e) => {
                e.preventDefault();
                if (newBoardName.trim()) createBoardMut.mutate();
              }}
              className="inline-flex items-center gap-1 rounded-full border border-[var(--accent)] bg-[var(--bg-surface)] px-2 py-0.5"
            >
              <div className="flex items-center gap-1">
                {BOARD_COLORS.map((c) => (
                  <button
                    key={c}
                    type="button"
                    onClick={() => setNewBoardColor(c)}
                    className={`h-3 w-3 rounded-full ${newBoardColor === c ? "ring-2 ring-white" : ""}`}
                    style={{ backgroundColor: c }}
                    aria-label={`选择颜色 ${c}`}
                  />
                ))}
              </div>
              <input
                type="text"
                autoFocus
                value={newBoardName}
                onChange={(e) => setNewBoardName(e.target.value)}
                placeholder="新画板名…"
                className="w-24 bg-transparent px-1 text-[11px] text-[var(--ink-primary)] outline-none"
              />
              <button type="submit" className="text-[11px] font-medium text-[var(--accent)]">
                创建
              </button>
              <button
                type="button"
                onClick={() => setCreatingBoard(false)}
                className="text-[var(--ink-muted)]"
                aria-label="取消新建画板"
              >
                <X className="h-3 w-3" />
              </button>
            </form>
          ) : (
            <button
              type="button"
              onClick={() => setCreatingBoard(true)}
              className="inline-flex items-center gap-1 rounded-full border border-dashed border-[var(--border-strong)] px-2.5 py-0.5 text-[11px] text-[var(--ink-secondary)] hover:border-[var(--accent)] hover:text-[var(--accent)]"
            >
              <FolderPlus className="h-3 w-3" />
              新建画板
            </button>
          )}
        </div>
      </div>

      {/* Virtualized Grid Viewport */}
      <div ref={scrollRef} className="relative min-h-0 flex-1 overflow-y-auto p-4">
        {isLoading ? (
          <p className="py-16 text-center text-xs text-[var(--ink-muted)]">加载作品画廊中…</p>
        ) : items.length === 0 ? (
          <div className="mx-auto mt-16 max-w-sm rounded-lg border border-dashed border-[var(--border-strong)] p-8 text-center text-xs text-[var(--ink-muted)]">
            当前筛选条件下暂无作品。
          </div>
        ) : (
          <div style={{ height: `${virtualizer.getTotalSize()}px`, position: "relative", width: "100%" }}>
            {virtualizer.getVirtualItems().map((vRow) => {
              const rowItems = rows[vRow.index] ?? [];
              return (
                <div
                  key={vRow.key}
                  data-index={vRow.index}
                  ref={virtualizer.measureElement}
                  style={{
                    position: "absolute",
                    top: 0,
                    left: 0,
                    width: "100%",
                    transform: `translateY(${vRow.start}px)`,
                    gridTemplateColumns: `repeat(${cols}, minmax(0, 1fr))`,
                  }}
                  className="grid gap-3 pb-3"
                >
                  {rowItems.map((rec) => {
                    const fullUrl = `/files/${rec.files[0]}`;
                    const pickedIdx = compareIds.indexOf(rec.id);
                    const picked = pickedIdx >= 0;
                    const srState = selectUpscaleStateForImage(upscale.items, fullUrl, rec.id);
                    const srActive = srState.activeItem;
                    return (
                      <div
                        key={rec.id}
                        onClick={() => setLightboxRecord(rec)}
                        className={`group flex cursor-pointer flex-col overflow-hidden rounded-lg border bg-[var(--bg-panel)] transition-all ${
                          picked
                            ? "border-[var(--accent)] ring-2 ring-[var(--accent)]"
                            : "border-[var(--border-hairline)] hover:border-[var(--border-strong)]"
                        }`}
                      >
                        <div className="relative aspect-[4/5] overflow-hidden bg-[var(--bg-surface)]">
                          <SmartImage
                            src={resolveThumbUrl(fullUrl)}
                            fallbackSrc={resolveMediaUrl(fullUrl)}
                            alt={rec.prompt}
                            className="h-full w-full object-cover transition-transform duration-300 group-hover:scale-[1.02]"
                          />
                          <div className="absolute left-2 top-2 flex flex-wrap gap-1">
                            {rec.source === "upscale" && (
                              <span className="rounded bg-[var(--ok)]/90 px-1.5 py-0.5 text-[10px] font-semibold text-white">
                                SR
                              </span>
                            )}
                            {rec.files.length > 1 && (
                              <span className="font-mono-num rounded bg-black/75 px-1.5 py-0.5 text-[10px] text-white">
                                {rec.files.length}P
                              </span>
                            )}
                            {rec.loraPath && (
                              <span className="rounded bg-black/75 px-1.5 py-0.5 text-[10px] text-white">
                                {rec.loraPath.replace(/\.safetensors$/i, "")}
                              </span>
                            )}
                          </div>
                          <button
                            type="button"
                            onClick={(e) => {
                              e.stopPropagation();
                              toggleSelectPick(rec.id);
                            }}
                            title="勾选进行双图对比或批量整理"
                            className={`absolute right-2 top-2 inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded px-1.5 py-0.5 text-[10px] font-semibold transition-opacity ${
                              picked
                                ? "bg-[var(--accent)] text-white opacity-100"
                                : "bg-black/65 text-white opacity-100 lg:opacity-0 lg:group-hover:opacity-100"
                            }`}
                          >
                            {picked ? <CheckSquare className="h-3 w-3" /> : <Square className="h-3 w-3" />}
                            {picked ? `#${pickedIdx + 1}` : "选择"}
                          </button>

                          {srActive && (
                            <div className="absolute inset-x-2 top-1/2 flex -translate-y-1/2 items-center justify-center gap-1.5 whitespace-nowrap rounded-lg bg-black/80 px-2.5 py-1.5 text-xs font-medium text-[var(--ok)] backdrop-blur">
                              <Sparkles className={`h-3.5 w-3.5 shrink-0 ${srActive.status === "running" ? "animate-spin" : "animate-pulse"}`} />
                              {srActive.status === "running"
                                ? `超清 ×${srActive.scale} 中…`
                                : `超分排队 #${srState.queuePosition}`}
                            </div>
                          )}

                          {/* Single-row horizontal quick action bar (zero vertical wrap & zero overlap even on 171px mobile cards) */}
                          <div
                            data-testid="gallery-card-actions"
                            className="absolute inset-x-0 bottom-0 flex flex-nowrap items-center justify-between gap-1 bg-gradient-to-t from-black/85 via-black/45 to-transparent px-1.5 pb-1.5 pt-5 opacity-100 transition-opacity sm:px-2 sm:pb-2 lg:opacity-0 lg:group-hover:opacity-100"
                          >
                            <div className="flex shrink-0 flex-nowrap items-center gap-1">
                              {upscaleAvailable && rec.source !== "upscale" && (
                                <button
                                  type="button"
                                  disabled={Boolean(srActive)}
                                  onClick={(e) => {
                                    e.stopPropagation();
                                    enqueueCardUpscale(rec, fullUrl);
                                  }}
                                  title={
                                    srActive
                                      ? srActive.status === "running"
                                        ? "当前图片正在超分中"
                                        : `当前图片已在超分队列第 ${srState.queuePosition} 位`
                                      : "加入 Kandinsky-SR ×2 超分队列（可连续多图排队）"
                                  }
                                  className="inline-flex h-6 shrink-0 items-center gap-0.5 whitespace-nowrap rounded-md bg-[var(--ok)]/90 px-1.5 text-[10px] font-semibold text-white backdrop-blur hover:bg-[var(--ok)] disabled:opacity-60 sm:h-7 sm:gap-1 sm:px-2 sm:text-[11px]"
                                >
                                  <Sparkles className="h-3 w-3 shrink-0" />
                                  {srActive ? (
                                    <span>{srActive.status === "running" ? "SR…" : `#${srState.queuePosition}`}</span>
                                  ) : (
                                    <>
                                      <span className="sm:hidden">SR</span>
                                      <span className="hidden sm:inline">超分</span>
                                    </>
                                  )}
                                </button>
                              )}
                            </div>
                            <div className="flex shrink-0 flex-nowrap items-center gap-1">
                              <button
                                type="button"
                                onClick={(e) => {
                                  e.stopPropagation();
                                  wb.applyHistoryRecord(rec);
                                }}
                                title="复用全部参数到工作台"
                                aria-label="复用参数"
                                className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-md bg-black/75 text-white backdrop-blur transition-colors hover:bg-[var(--accent)] sm:h-7 sm:w-7"
                              >
                                <RotateCcw className="h-3 w-3 sm:h-3.5 sm:w-3.5" />
                              </button>
                              <button
                                type="button"
                                onClick={(e) => {
                                  e.stopPropagation();
                                  wb.appendRefImage(fullUrl);
                                }}
                                title="追加为工作台参考图（保留现有参考图）"
                                aria-label="追加为参考图"
                                className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-md bg-black/75 text-white backdrop-blur transition-colors hover:bg-[var(--accent)] sm:h-7 sm:w-7"
                              >
                                <ImagePlus className="h-3 w-3 sm:h-3.5 sm:w-3.5" />
                              </button>
                              <button
                                type="button"
                                onClick={(e) => {
                                  e.stopPropagation();
                                  wb.sendToEdit(fullUrl, rec.id);
                                }}
                                title="作为编辑底图送去工作台精修"
                                aria-label="送去编辑"
                                className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-md bg-black/75 text-white backdrop-blur transition-colors hover:bg-[var(--accent)] sm:h-7 sm:w-7"
                              >
                                <Paintbrush className="h-3 w-3 sm:h-3.5 sm:w-3.5" />
                              </button>
                              <button
                                type="button"
                                onClick={(e) => {
                                  e.stopPropagation();
                                  void api.toggleFavorite(rec.id).then((res) => {
                                    void qc.invalidateQueries({ queryKey: ["history"] });
                                    showToast(res.favorite ? "已加入收藏" : "已取消收藏", "info", 1600);
                                  });
                                }}
                                title={rec.favorite ? "取消收藏" : "收藏作品"}
                                aria-label="收藏作品"
                                className={`inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-md bg-black/75 backdrop-blur transition-colors sm:h-7 sm:w-7 ${
                                  rec.favorite ? "text-rose-400" : "text-white hover:text-rose-300"
                                }`}
                              >
                                <Heart className={`h-3 w-3 sm:h-3.5 sm:w-3.5 ${rec.favorite ? "fill-current" : ""}`} />
                              </button>
                            </div>
                          </div>
                        </div>
                        <div className="space-y-1 p-2.5">
                          <p className="line-clamp-2 text-[11px] leading-snug text-[var(--ink-primary)]">
                            {rec.prompt}
                          </p>
                          <div className="flex items-center justify-between font-mono-num text-[10px] text-[var(--ink-muted)]">
                            <span className="truncate">{rec.model}</span>
                            {formatRecordDimensionMeta(rec) && <span>{formatRecordDimensionMeta(rec)}</span>}
                          </div>
                        </div>
                      </div>
                    );
                  })}
                </div>
              );
            })}
          </div>
        )}

        {/* Floating Batch / Compare Action Pill */}
        {compareIds.length > 0 && (
          <div className="fixed bottom-6 left-1/2 z-30 flex -translate-x-1/2 flex-wrap items-center gap-2 rounded-full border border-[var(--accent-border)] bg-[var(--bg-panel)]/95 px-4 py-2 text-xs shadow-2xl backdrop-blur">
            <span className="text-[var(--ink-secondary)]">
              已选 <strong className="font-mono-num text-[var(--accent)]">{compareIds.length}</strong> 项
            </span>
            {compareIds.length === 2 && (
              <button
                type="button"
                onClick={() => setCompareOpen(true)}
                className="inline-flex items-center gap-1.5 rounded-full bg-[var(--accent)] px-3 py-1 font-semibold text-white hover:bg-[var(--accent-hover)]"
              >
                <Columns2 className="h-3.5 w-3.5" />
                双图参数 Diff 对比
              </button>
            )}
            {boards.length > 0 && (
              <select
                aria-label="批量加入画板"
                defaultValue=""
                onChange={(e) => {
                  if (e.target.value) void handleBulkAddToBoard(e.target.value);
                  e.target.value = "";
                }}
                className="rounded-full border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2.5 py-1 text-[11px] text-[var(--ink-primary)]"
              >
                <option value="">批量归入画板…</option>
                {boards.map((b) => (
                  <option key={b.id} value={b.id}>
                    {b.name}
                  </option>
                ))}
              </select>
            )}
            <button
              type="button"
              onClick={() => void handleBulkDelete()}
              className="inline-flex items-center gap-1 rounded-full border border-[var(--danger)]/40 px-2.5 py-1 text-[11px] font-medium text-[var(--danger)] hover:bg-[var(--danger-soft)]"
            >
              <Trash2 className="h-3 w-3" />
              批量删除
            </button>
            <button
              type="button"
              onClick={() => setCompareIds([])}
              className="text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
              aria-label="清空选择"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        )}
      </div>

      <LightboxModal
        record={lightboxRecord}
        currentIndex={
          lightboxRecord ? Math.max(0, items.findIndex((x) => x.id === lightboxRecord.id)) + 1 : undefined
        }
        totalCount={items.length}
        adjacentUrls={(() => {
          if (!lightboxRecord || items.length < 2) return undefined;
          const idx = items.findIndex((x) => x.id === lightboxRecord.id);
          if (idx < 0) return undefined;
          const prev = items[(idx - 1 + items.length) % items.length];
          const next = items[(idx + 1) % items.length];
          return [
            prev?.files[0] ? `/files/${prev.files[0]}` : null,
            next?.files[0] ? `/files/${next.files[0]}` : null,
          ];
        })()}
        onClose={() => setLightboxRecord(null)}
        onSelectRecord={(rec) => setLightboxRecord(rec)}
        onNavigate={(dir) => {
          if (!lightboxRecord || items.length === 0) return;
          const idx = items.findIndex((x) => x.id === lightboxRecord.id);
          if (idx < 0) return;
          const next = (idx + dir + items.length) % items.length;
          setLightboxRecord(items[next]);
        }}
        boards={boards}
        upscaleAvailable={Boolean(health?.upscaleAvailable ?? health?.cluster?.upscaleAvailable)}
      />

      <CompareDiffModal
        open={compareOpen && Boolean(compareLeft && compareRight)}
        onClose={() => setCompareOpen(false)}
        left={compareLeft}
        right={compareRight}
      />
    </div>
  );
}
