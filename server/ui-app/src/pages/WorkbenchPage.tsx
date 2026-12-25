import { useEffect, useMemo, useRef, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  AlertTriangle,
  ArrowLeft,
  ArrowRight,
  AtSign,
  Bookmark,
  ChevronDown,
  ChevronUp,
  Clock,
  Copy,
  Dices,
  FileSearch,
  Globe,
  Heart,
  ImagePlus,
  Info,
  Layers,
  PanelRightClose,
  PanelRightOpen,
  Pause,
  Play,
  Plus,
  RotateCcw,
  SlidersHorizontal,
  Sparkles,
  Star,
  Trash2,
  Upload,
  Wand2,
  X,
} from "lucide-react";
import { api, resolveMediaUrl } from "../api/client";
import type { GenerateRequestPayload, HealthResponse, HistoryRecord, ParsedPngInfo, StudioAssetRecord } from "../api/types";
import { CanvasEditorModal } from "../components/CanvasEditorModal";
import { HeroStage } from "../components/HeroStage";
import { LightboxModal } from "../components/LightboxModal";
import { LoraDrawerModal } from "../components/LoraDrawerModal";
import { PngInfoModal } from "../components/PngInfoModal";
import { RecipesModal } from "../components/RecipesModal";
import { ThumbnailHoverZoom } from "../components/ThumbnailHoverZoom";
import { computeWorkflowAdvice, getRefTagSyntax } from "../lib/advice";
import { VISUAL_PLAYBOOKS } from "../lib/playbooks";
import {
  diffPromptClauses,
  estimatePromptMetrics,
  lintPromptSyntax,
  PROMPT_STYLE_CHIPS,
} from "../lib/promptTools";
import { useQueueStore } from "../stores/queueStore";
import { showToast } from "../stores/toastStore";
import { useWorkbenchStore } from "../stores/workbenchStore";

interface WorkbenchPageProps {
  health?: HealthResponse;
  recentHistory: HistoryRecord[];
}

const ASPECT_RATIOS = ["1:1", "3:4", "4:3", "2:3", "3:2", "9:16", "16:9", "21:9"];
const RESOLUTIONS: Array<"512" | "1K" | "2K"> = ["512", "1K", "2K"];
const STUDIO_IMAGE_MIME = "application/x-studio-image-url";
const STUDIO_REF_REORDER_MIME = "application/x-studio-ref-index";

const RESOLUTION_TABLE: Record<string, Record<"512" | "1K" | "2K", [number, number]>> = {
  "1:1": { "512": [512, 512], "1K": [1024, 1024], "2K": [1536, 1536] },
  "3:4": { "512": [448, 576], "1K": [864, 1152], "2K": [1248, 1664] },
  "4:3": { "512": [576, 448], "1K": [1152, 864], "2K": [1664, 1248] },
  "2:3": { "512": [416, 608], "1K": [832, 1248], "2K": [1216, 1824] },
  "3:2": { "512": [608, 416], "1K": [1248, 832], "2K": [1824, 1216] },
  "9:16": { "512": [384, 672], "1K": [736, 1280], "2K": [1088, 1920] },
  "16:9": { "512": [672, 384], "1K": [1280, 736], "2K": [1920, 1088] },
  "21:9": { "512": [768, 320], "1K": [1536, 640], "2K": [2048, 896] },
};

function resolveOutputPixels(
  useCustom: boolean,
  customW: number,
  customH: number,
  aspect: string,
  tier: "512" | "1K" | "2K"
): [number, number] {
  if (useCustom) return [customW || 1024, customH || 1024];
  return RESOLUTION_TABLE[aspect]?.[tier] ?? [1024, 1024];
}

export function WorkbenchPage({ health, recentHistory }: WorkbenchPageProps) {
  const qc = useQueryClient();
  const wb = useWorkbenchStore();
  const queue = useQueueStore();

  const [loraDrawerOpen, setLoraDrawerOpen] = useState(false);
  const [recipesOpen, setRecipesOpen] = useState(false);
  const [pngInfoOpen, setPngInfoOpen] = useState(false);
  const [stageLightboxRecord, setStageLightboxRecord] = useState<HistoryRecord | null>(null);
  const [canvasEditorUrl, setCanvasEditorUrl] = useState<string | null>(null);
  const [canvasEditorOpen, setCanvasEditorOpen] = useState(false);
  const [mentionOpen, setMentionOpen] = useState(false);
  const [mentionQuery, setMentionQuery] = useState("");
  const [mobileInspectorOpen, setMobileInspectorOpen] = useState(false);
  const [mobileFilmstripOpen, setMobileFilmstripOpen] = useState(false);
  const [pngInfoInitial, setPngInfoInitial] = useState<ParsedPngInfo | null>(null);
  const [promptHistoryOpen, setPromptHistoryOpen] = useState(false);
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [optimizing, setOptimizing] = useState(false);
  const [optimizeError, setOptimizeError] = useState<string | null>(null);
  const [uploadingRef, setUploadingRef] = useState(false);
  const [draggingPane, setDraggingPane] = useState<"left" | "right" | null>(null);
  const [draggingPng, setDraggingPng] = useState(false);
  const [refDropActive, setRefDropActive] = useState(false);
  const [draggingRefIdx, setDraggingRefIdx] = useState<number | null>(null);
  const [showDiffDetail, setShowDiffDetail] = useState(true);
  const [playbooksOpen, setPlaybooksOpen] = useState(false);
  const [webSearch, setWebSearch] = useState(true);
  const [pasteNotice, setPasteNotice] = useState<string | null>(null);

  const [outW, outH] = useMemo(
    () => resolveOutputPixels(wb.useCustomSize, wb.customWidth, wb.customHeight, wb.aspectRatio, wb.resolution),
    [wb.useCustomSize, wb.customWidth, wb.customHeight, wb.aspectRatio, wb.resolution]
  );

  const promptMetrics = useMemo(() => estimatePromptMetrics(wb.prompt), [wb.prompt]);
  const promptLintIssues = useMemo(
    () => lintPromptSyntax(wb.prompt, wb.refImages.length),
    [wb.prompt, wb.refImages.length]
  );
  const optimizeDiffSegments = useMemo(
    () =>
      wb.lastOptimizeDiff ? diffPromptClauses(wb.lastOptimizeDiff.before, wb.lastOptimizeDiff.after) : [],
    [wb.lastOptimizeDiff]
  );

  const promptTextareaRef = useRef<HTMLTextAreaElement>(null);
  const refFileInputRef = useRef<HTMLInputElement>(null);
  const ctrlFileInputRef = useRef<HTMLInputElement>(null);

  const presets = health?.presets ?? [];
  const loras = health?.loras ?? [];
  const activePreset = useMemo(
    () => presets.find((p) => p.id === wb.model) ?? presets[0],
    [presets, wb.model]
  );

  // Keep persisted wb.model aligned with actual online presets from /health
  useEffect(() => {
    if (presets.length > 0 && !presets.some((p) => p.id === wb.model)) {
      const preferred = presets.find((p) => p.onlineWorkers > 0) ?? presets[0];
      if (preferred) wb.patch({ model: preferred.id });
    }
  }, [presets, wb]);

  // Sync saved recipe count badge & studio assets for @mentions
  const { data: recipesData } = useQuery({
    queryKey: ["recipes"],
    queryFn: () => api.listRecipes(),
    staleTime: 30_000,
  });

  const { data: assetsData } = useQuery({
    queryKey: ["studio-assets"],
    queryFn: () => api.listStudioAssets(),
    staleTime: 30_000,
  });

  const { data: boardsData } = useQuery({
    queryKey: ["boards"],
    queryFn: () => api.listBoards(),
    staleTime: 30_000,
  });

  const studioAssets = assetsData?.items ?? [];
  const filteredMentions = useMemo(() => {
    const k = mentionQuery.trim().toLowerCase();
    if (!k) return studioAssets.slice(0, 8);
    return studioAssets
      .filter((a) => a.name.toLowerCase().includes(k) || a.tags.some((t) => t.toLowerCase().includes(k)))
      .slice(0, 8);
  }, [studioAssets, mentionQuery]);

  const applyAssetMention = (asset: StudioAssetRecord) => {
    // Auto-mount asset image as reference (deduplicated) and insert model-specific ref tag + snippet
    let refIdx = wb.refImages.findIndex((r) => r.url === asset.imageUrl);
    if (refIdx < 0) {
      refIdx = wb.refImages.length;
      wb.addRefImage({ id: crypto.randomUUID(), url: asset.imageUrl, name: asset.name });
    }
    const tag = refTagFor(refIdx + 1);
    const snippet = asset.promptSnippet ? `${tag}（${asset.name}，${asset.promptSnippet}）` : `${tag}（${asset.name}）`;
    const replaced = wb.prompt.replace(/@[^\s@]*$/, snippet);
    wb.patch({ prompt: replaced === wb.prompt ? `${wb.prompt}${wb.prompt ? " " : ""}${snippet}` : replaced });
    setMentionOpen(false);
    setMentionQuery("");
    promptTextareaRef.current?.focus();
  };

  const handleQuickSaveAsset = async (url: string, promptHint: string) => {
    const name = window.prompt("输入新资产名称（保存后可在任意提示词输入 @名称 一键引用）：", "新角色");
    if (!name || !name.trim()) return;
    await api.saveStudioAsset({
      name: name.trim(),
      kind: "character",
      imageUrl: url,
      promptSnippet: promptHint.slice(0, 200),
    });
    void qc.invalidateQueries({ queryKey: ["studio-assets"] });
    showToast(`已保存资产「@${name.trim()}」`, "ok");
  };

  const activeLoraMeta = useMemo(
    () => (wb.loraPath ? loras.find((l) => l.id === wb.loraPath) : undefined),
    [loras, wb.loraPath]
  );

  const adviceList = useMemo(
    () =>
      computeWorkflowAdvice({
        preset: activePreset,
        prompt: wb.prompt,
        loraPath: wb.loraPath,
        loraScale: wb.loraScale,
        loras,
        srScale: wb.srScale,
        srCreativity: wb.srCreativity,
        refCount: wb.refImages.length,
      }),
    [activePreset, wb.prompt, wb.loraPath, wb.loraScale, loras, wb.srScale, wb.srCreativity, wb.refImages.length]
  );

  // Keep stage strictly clean on fresh visit; only show an image when explicitly generated, selected, or reused.
  const activeRecord = useMemo(() => {
    if (wb.stage.activeRecordId) {
      const found = recentHistory.find((r) => r.id === wb.stage.activeRecordId);
      if (found) return found;
    }
    if (wb.stage.activeImageUrl) {
      const fname = wb.stage.activeImageUrl.slice(wb.stage.activeImageUrl.lastIndexOf("/") + 1);
      const byFile = recentHistory.find((r) => r.files.includes(fname));
      if (byFile) return byFile;
    }
    return null;
  }, [recentHistory, wb.stage.activeRecordId, wb.stage.activeImageUrl]);

  const openStageLightbox = () => {
    if (activeRecord) {
      setStageLightboxRecord(activeRecord);
      return;
    }
    if (wb.stage.activeImageUrl) {
      const fname = wb.stage.activeImageUrl.replace(/^\/files\//, "");
      setStageLightboxRecord({
        id: wb.stage.activeRecordId ?? `stage-${fname}`,
        source: "studio",
        model: activePreset?.id ?? wb.model,
        backend: "cluster",
        prompt: wb.prompt || "工作台当前预览图",
        negativePrompt: wb.negativePrompt || null,
        width: outW,
        height: outH,
        steps: wb.steps ?? null,
        batch: 1,
        seed: wb.seed ? Number(wb.seed) : null,
        loraPath: wb.loraPath ?? null,
        loraScale: wb.loraPath ? wb.loraScale : null,
        refCount: wb.refImages.length,
        refFiles: [],
        status: "done",
        favorite: false,
        parentId: wb.parentId,
        boardIds: [],
        workerId: null,
        timings: null,
        errorMessage: null,
        files: [fname],
        items: [
          {
            file: fname,
            seed: wb.seed ? Number(wb.seed) : 0,
            timings: { visionMs: 0, textEncoderMs: 0, transformerMs: 0, vaeEncoderMs: 0, vaeDecoderMs: 0, totalMs: 0 },
          },
        ],
        createdAt: Date.now(),
        finishedAt: Date.now(),
      });
    }
  };

  const refTagFor = getRefTagSyntax(activePreset?.id ?? wb.model, activePreset?.family);
  const supportsNegative = activePreset?.capabilities.supportsNegativePrompt ?? false;
  const supportsCfg = activePreset?.capabilities.supportsGuidanceScale ?? supportsNegative;
  const supportsLora = activePreset?.supportsRuntimeLora ?? true;
  const upscaleAvailable = Boolean(health?.upscaleAvailable ?? health?.cluster?.upscaleAvailable);
  const cutoutAvailable = Boolean(health?.cutoutAvailable ?? health?.cluster?.cutoutAvailable);
  const controlnetAvailable = Boolean(health?.controlnetAvailable ?? health?.cluster?.controlnetAvailable);

  const buildPayload = (): GenerateRequestPayload | null => {
    const cleanPrompt = wb.prompt.trim();
    if (!cleanPrompt) return null;
    const seedNum = wb.seed.trim() ? Number(wb.seed.trim()) : undefined;
    const payload: GenerateRequestPayload = {
      model: activePreset?.id ?? wb.model,
      prompt: cleanPrompt,
      n: wb.batch,
      output_format: wb.outputFormat,
      response_format: "url",
      stream: true,
    };
    if (supportsNegative && wb.negativePrompt.trim()) {
      payload.negative_prompt = wb.negativePrompt.trim();
    }
    if (wb.useCustomSize) {
      payload.size = `${wb.customWidth}x${wb.customHeight}`;
    } else {
      payload.aspect_ratio = wb.aspectRatio;
      payload.resolution = wb.resolution;
    }
    if (wb.steps && wb.steps > 0) payload.steps = wb.steps;
    if (supportsCfg && wb.cfg && wb.cfg > 0) payload.guidance_scale = wb.cfg;
    if (seedNum && Number.isFinite(seedNum) && seedNum > 0) payload.seed = Math.trunc(seedNum);
    if (supportsLora && wb.loraPath) {
      payload.lora_path = wb.loraPath;
      payload.lora_scale = wb.loraScale;
    }
    if (upscaleAvailable && wb.srScale > 0) {
      payload.sr_scale = wb.srScale;
      payload.sr_creativity = wb.srCreativity;
    }
    if (wb.transparent) {
      payload.background = "transparent";
      if (payload.output_format === "jpeg") payload.output_format = "png";
    }
    if (wb.refImages.length > 0) {
      payload.images = wb.refImages.map((r) => r.url);
    }
    if (wb.controlImageUrl) {
      payload.control_image = wb.controlImageUrl;
      payload.control_scale = wb.controlScale;
    }
    if (wb.parentId) {
      payload.parent_id = wb.parentId;
    }
    return payload;
  };

  const handleSubmitGenerate = () => {
    const payload = buildPayload();
    if (!payload) return;
    wb.pushPromptHistory(wb.prompt);
    queue.enqueue(payload, wb.prompt.trim().slice(0, 46));
    showToast(`已加入生成队列（${payload.model}）`, "ok", 2000);
  };

  const handleOptimizePrompt = async () => {
    if (!wb.prompt.trim() || optimizing) return;
    setOptimizeError(null);
    setOptimizing(true);
    const beforeText = wb.prompt;
    try {
      const res = await api.optimizePrompt({
        prompt: beforeText,
        negative_prompt: supportsNegative ? wb.negativePrompt : undefined,
        aspect: wb.useCustomSize ? `${wb.customWidth}x${wb.customHeight}` : wb.aspectRatio,
        model_id: activePreset?.id ?? wb.model,
        model_family: activePreset?.family,
        model: activePreset?.label,
        language: "zh",
        transparent: wb.transparent,
        has_control_image: Boolean(wb.controlImageUrl),
        web_search: webSearch,
        images: wb.refImages.map((r) => r.url),
      });
      const rewritten = res.prompt.trim();
      if (!rewritten) {
        throw new Error("DeepSeek 未返回有效的改写提示词");
      }
      const nextAspect =
        !wb.useCustomSize &&
        res.aspect &&
        res.aspect !== "follow_ref" &&
        ASPECT_RATIOS.includes(res.aspect)
          ? res.aspect
          : wb.aspectRatio;
      wb.patch({
        prompt: rewritten,
        negativePrompt:
          supportsNegative && res.negative_prompt ? res.negative_prompt : wb.negativePrompt,
        aspectRatio: nextAspect,
        lastOptimizeDiff: {
          before: beforeText,
          after: rewritten,
          negativeAfter: res.negative_prompt,
          reasoning: res.notes,
          searchUsed: res.web_search_used,
          costCny: res.usage?.costCny,
          durationMs: res.usage?.durationMs,
        },
      });
      showToast("DeepSeek 提示词润色完成", "ok", 2200);
    } catch (err) {
      setOptimizeError(err instanceof Error ? err.message : String(err));
    } finally {
      setOptimizing(false);
    }
  };

  const handleUploadRefs = async (files: FileList | File[]) => {
    const list = Array.from(files).slice(0, Math.max(0, 10 - wb.refImages.length));
    if (list.length === 0) return;
    setUploadingRef(true);
    try {
      for (const file of list) {
        const uploaded = await api.uploadRefFile(file);
        wb.addRefImage({ id: crypto.randomUUID(), url: uploaded.url, name: file.name || "pasted-image.png" });
      }
    } finally {
      setUploadingRef(false);
    }
  };

  // Global clipboard paste (Cmd+V / Ctrl+V) to add image directly as reference slot (Legacy parity!)
  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      const items = e.clipboardData?.items;
      if (!items) return;
      const imageFiles: File[] = [];
      for (const it of Array.from(items)) {
        if (it.type.startsWith("image/")) {
          const f = it.getAsFile();
          if (f) imageFiles.push(f);
        }
      }
      if (imageFiles.length > 0) {
        e.preventDefault();
        void handleUploadRefs(imageFiles).then(() => {
          const msg = `已从剪贴板粘贴 ${imageFiles.length} 张参考图`;
          setPasteNotice(msg);
          showToast(msg, "ok");
          window.setTimeout(() => setPasteNotice(null), 2400);
        });
      }
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  });

  const handleUploadControl = async (file: File) => {
    const uploaded = await api.uploadRefFile(file);
    wb.patch({ controlImageUrl: uploaded.url });
  };

  const insertAtCursor = (snippet: string) => {
    const el = promptTextareaRef.current;
    if (!el) {
      wb.patch({ prompt: `${wb.prompt}${wb.prompt ? " " : ""}${snippet}` });
      return;
    }
    const start = el.selectionStart ?? wb.prompt.length;
    const end = el.selectionEnd ?? wb.prompt.length;
    const next = `${wb.prompt.slice(0, start)}${snippet}${wb.prompt.slice(end)}`;
    wb.patch({ prompt: next });
    requestAnimationFrame(() => {
      el.focus();
      const pos = start + snippet.length;
      el.setSelectionRange(pos, pos);
    });
  };

  const startPaneResize = (side: "left" | "right", startX: number) => {
    setDraggingPane(side);
    const startWidth = side === "left" ? wb.leftPaneWidth : wb.rightPaneWidth;
    const onMove = (ev: PointerEvent) => {
      const dx = ev.clientX - startX;
      if (side === "left") {
        wb.patch({ leftPaneWidth: Math.max(260, Math.min(440, startWidth + dx)) });
      } else {
        wb.patch({ rightPaneWidth: Math.max(220, Math.min(400, startWidth - dx)) });
      }
    };
    const onUp = () => {
      setDraggingPane(null);
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
    };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
  };

  const handleInspectStagePng = async (url: string) => {
    try {
      const info = await api.parsePngInfoUrl(url);
      setPngInfoInitial(info);
      setPngInfoOpen(true);
    } catch {
      setPngInfoInitial(null);
      setPngInfoOpen(true);
    }
  };

  const handleDropOnRefs = async (e: React.DragEvent, targetSlotIdx?: number) => {
    e.preventDefault();
    e.stopPropagation();
    setRefDropActive(false);
    setDraggingPng(false);
    setDraggingRefIdx(null);

    // 1. Reorder existing reference slots by dragging thumbnail onto another slot
    const reorderRaw = e.dataTransfer.getData(STUDIO_REF_REORDER_MIME);
    if (reorderRaw !== "" && targetSlotIdx !== undefined) {
      const fromIdx = Number(reorderRaw);
      if (Number.isInteger(fromIdx) && fromIdx !== targetSlotIdx) {
        wb.moveRefImage(fromIdx, targetSlotIdx);
      }
      return;
    }

    // 2. Internal drag from right-hand filmstrip / queue / HeroStage
    const studioPayload = e.dataTransfer.getData(STUDIO_IMAGE_MIME);
    if (studioPayload) {
      try {
        const parsed = JSON.parse(studioPayload) as { url?: string; name?: string };
        if (parsed.url) {
          if (wb.refImages.length >= 10) {
            showToast("参考图最多支持 10 张", "warn");
            return;
          }
          wb.addRefImage({
            id: crypto.randomUUID(),
            url: parsed.url,
            name: parsed.name || parsed.url.slice(parsed.url.lastIndexOf("/") + 1) || "ref.png",
          });
          showToast("已拖入参考图槽位", "ok", 1800);
          return;
        }
      } catch {
        // fall through to file drop
      }
    }

    // 3. Local files dragged from Finder / Explorer (supports multiple files at once; never hijacked by PNG Info)
    const files = Array.from(e.dataTransfer.files ?? []).filter(
      (f) => f.type.startsWith("image/") || /\.(png|jpe?g|webp|bmp|gif)$/i.test(f.name)
    );
    if (files.length > 0) {
      if (wb.refImages.length >= 10) {
        showToast("参考图最多支持 10 张", "warn");
        return;
      }
      await handleUploadRefs(files);
      showToast(`已拖入 ${Math.min(files.length, 10 - wb.refImages.length)} 张参考图`, "ok", 2000);
    }
  };

  const handleDropPngOnWorkbench = async (files: FileList) => {
    const imgFiles = Array.from(files).filter(
      (f) => f.type.startsWith("image/") || /\.(png|jpe?g|webp|bmp|gif)$/i.test(f.name)
    );
    if (imgFiles.length === 0) return;
    // Multi-file drop always appends directly to reference images
    if (imgFiles.length > 1) {
      await handleUploadRefs(imgFiles);
      showToast(`已添加 ${imgFiles.length} 张参考图`, "ok", 2000);
      return;
    }
    const file = imgFiles[0];
    if (!file.type.includes("png") && !file.name.toLowerCase().endsWith(".png")) {
      await handleUploadRefs([file]);
      showToast("已添加为参考图", "ok", 1800);
      return;
    }
    try {
      const parsed = await api.parsePngInfoFile(file);
      if (parsed.prompt || parsed.model) {
        setPngInfoInitial(parsed);
        setPngInfoOpen(true);
        return;
      }
    } catch {
      // fallback to uploading as reference image
    }
    await handleUploadRefs([file]);
    showToast("已添加为参考图", "ok", 1800);
  };

  const recentImages = useMemo(
    () =>
      recentHistory
        .filter((r) => r.source !== "video" && r.source !== "tts" && (r.files.length > 0 || r.status === "running"))
        .slice(0, 30),
    [recentHistory]
  );

  return (
    <div
      className="flex min-h-0 flex-1 overflow-hidden"
      onDragOver={(e) => {
        if (e.dataTransfer.types.includes("Files")) {
          e.preventDefault();
          if (!refDropActive) setDraggingPng(true);
        }
      }}
      onDragLeave={(e) => {
        if (e.currentTarget === e.target) setDraggingPng(false);
      }}
      onDrop={(e) => {
        e.preventDefault();
        setDraggingPng(false);
        setRefDropActive(false);
        if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
          void handleDropPngOnWorkbench(e.dataTransfer.files);
        }
      }}
    >
      {/* LEFT PANE: Model & Pipeline Inspector (Bottom Sheet < lg, Docked Sidebar >= lg) */}
      {mobileInspectorOpen && (
        <div
          className="fixed inset-0 z-40 bg-black/55 backdrop-blur-[2px] lg:hidden"
          onClick={() => setMobileInspectorOpen(false)}
        />
      )}
      <aside
        style={{ width: mobileInspectorOpen ? undefined : wb.leftPaneWidth }}
        className={`${
          mobileInspectorOpen
            ? "mobile-bottom-sheet safe-bottom fixed inset-x-0 bottom-0 z-50 flex max-h-[86dvh] w-full rounded-t-2xl border-t border-[var(--border-strong)] shadow-2xl"
            : "hidden"
        } shrink-0 flex-col overflow-hidden bg-[var(--bg-panel)] lg:static lg:z-auto lg:flex lg:h-full lg:max-h-none lg:rounded-none lg:border-r lg:border-t-0 lg:border-[var(--border-hairline)] lg:shadow-none`}
      >
        {/* Mobile/Tablet Bottom Sheet Header with Thumb Handle */}
        <div
          className="shrink-0 border-b border-[var(--border-hairline)] bg-[var(--bg-panel)] px-4 pb-3 pt-2 lg:hidden"
          onTouchStart={(e) => {
            (e.currentTarget as HTMLElement).dataset.dragY = String(e.touches[0]?.clientY ?? 0);
          }}
          onTouchEnd={(e) => {
            const startY = Number((e.currentTarget as HTMLElement).dataset.dragY ?? 0);
            const endY = e.changedTouches[0]?.clientY ?? startY;
            if (endY - startY > 56) setMobileInspectorOpen(false);
          }}
        >
          <div className="mx-auto mb-2.5 h-1 w-10 rounded-full bg-[var(--border-strong)]" />
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <SlidersHorizontal className="h-4 w-4 text-[var(--accent)]" />
              <span className="text-sm font-semibold text-[var(--ink-primary)]">模型与参数设置</span>
            </div>
            <button
              type="button"
              onClick={() => setMobileInspectorOpen(false)}
              className="inline-flex h-8 items-center gap-1 rounded-lg bg-[var(--accent)] px-3.5 text-xs font-semibold text-white"
            >
              完成
            </button>
          </div>
        </div>
        <div className="min-h-0 flex-1 space-y-4 overflow-y-auto p-3.5">
          {/* Quick Utility Row: Recipes + Playbooks + PNG Info */}
          <div className="grid grid-cols-3 gap-1.5">
            <button
              type="button"
              onClick={() => setRecipesOpen(true)}
              className="inline-flex items-center justify-center gap-1 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-2 text-xs font-medium text-[var(--ink-primary)] hover:border-[var(--border-strong)] hover:bg-[var(--bg-hover)]"
            >
              <Bookmark className="h-3.5 w-3.5 text-[var(--accent)]" />
              配方
              {recipesData?.items?.length ? (
                <span className="font-mono-num rounded bg-[var(--accent-soft)] px-1 text-[10px] text-[var(--accent)]">
                  {recipesData.items.length}
                </span>
              ) : null}
            </button>
            <button
              type="button"
              onClick={() => setPlaybooksOpen((o) => !o)}
              className={`inline-flex items-center justify-center gap-1 rounded-lg border px-2 py-2 text-xs font-medium transition-colors ${
                playbooksOpen
                  ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                  : "border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-primary)] hover:border-[var(--border-strong)]"
              }`}
            >
              <Sparkles className="h-3.5 w-3.5 text-[var(--accent)]" />
              画风集
            </button>
            <button
              type="button"
              onClick={() => {
                setPngInfoInitial(null);
                setPngInfoOpen(true);
              }}
              className="inline-flex items-center justify-center gap-1 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-2 text-xs font-medium text-[var(--ink-primary)] hover:border-[var(--border-strong)] hover:bg-[var(--bg-hover)]"
            >
              <FileSearch className="h-3.5 w-3.5 text-[var(--accent)]" />
              PNG
            </button>
          </div>

          {playbooksOpen && (
            <div className="space-y-1.5 rounded-xl border border-[var(--accent-border)] bg-[var(--bg-surface)] p-2.5">
              <div className="flex items-center justify-between text-xs">
                <span className="font-semibold text-[var(--ink-primary)]">视觉风格 Playbooks（一键锁参数）</span>
                <button type="button" onClick={() => setPlaybooksOpen(false)} className="text-[var(--ink-muted)]">
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>
              <div className="grid grid-cols-1 gap-1.5">
                {VISUAL_PLAYBOOKS.map((pb) => (
                  <button
                    key={pb.id}
                    type="button"
                    onClick={() => {
                      wb.patch({
                        model: pb.model,
                        aspectRatio: pb.aspectRatio,
                        useCustomSize: false,
                        loraPath: pb.loraPath,
                        loraScale: pb.loraScale,
                        srScale: pb.srScale,
                        srCreativity: pb.srCreativity,
                        prompt: wb.prompt.trim()
                          ? wb.prompt.startsWith(pb.promptPrefix)
                            ? wb.prompt
                            : `${pb.promptPrefix}${wb.prompt}`
                          : pb.promptPrefix,
                      });
                      setPlaybooksOpen(false);
                    }}
                    className="flex items-center justify-between gap-2 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-2 text-left hover:border-[var(--accent)]"
                  >
                    <div className="min-w-0">
                      <div className="truncate text-xs font-semibold text-[var(--ink-primary)]">{pb.name}</div>
                      <div className="truncate text-[11px] text-[var(--ink-secondary)]">{pb.summary}</div>
                    </div>
                    <div className="flex shrink-0 gap-0.5">
                      {pb.palette.map((hex) => (
                        <span
                          key={hex}
                          className="h-3.5 w-3.5 rounded-full border border-white/20"
                          style={{ backgroundColor: hex }}
                        />
                      ))}
                    </div>
                  </button>
                ))}
              </div>
            </div>
          )}

          {/* Model Selection */}
          <section className="space-y-1.5">
            <div className="flex items-center justify-between">
              <label htmlFor="wb-model-select" className="text-xs font-semibold text-[var(--ink-primary)]">
                生成模型
              </label>
              {activePreset && (
                <span className="inline-flex items-center gap-1 font-mono-num text-[11px] text-[var(--ink-secondary)]">
                  <span
                    className={`h-1.5 w-1.5 rounded-full ${
                      activePreset.onlineWorkers > 0 ? "bg-[var(--ok)]" : "bg-[var(--warn)]"
                    }`}
                  />
                  {activePreset.onlineWorkers > 0 ? `${activePreset.onlineWorkers} 节点在线` : "离线"}
                </span>
              )}
            </div>
            <select
              id="wb-model-select"
              value={wb.model}
              onChange={(e) => wb.patch({ model: e.target.value })}
              className="w-full rounded-md border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2.5 py-2 text-xs font-medium text-[var(--ink-primary)] outline-none focus:border-[var(--accent)]"
            >
              {presets.length === 0 ? (
                <option value={wb.model}>{wb.model}</option>
              ) : (
                presets.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.label} {p.onlineWorkers === 0 ? "(离线)" : ""}
                  </option>
                ))
              )}
            </select>
          </section>

          {/* Workflow Advice Banner */}
          {adviceList.length > 0 && (
            <section className="space-y-1.5">
              {adviceList.map((tip) => (
                <div
                  key={tip.id}
                  className={`rounded-lg border px-2.5 py-2 text-[11px] leading-relaxed ${
                    tip.tone === "warn"
                      ? "border-[var(--warn)]/40 bg-[var(--warn-soft)]"
                      : tip.tone === "tip"
                        ? "border-[var(--accent-border)] bg-[var(--accent-soft)]"
                        : "border-[var(--border-hairline)] bg-[var(--bg-surface)]"
                  }`}
                >
                  <div className="flex items-start gap-1.5">
                    {tip.tone === "warn" ? (
                      <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[var(--warn)]" />
                    ) : (
                      <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[var(--accent)]" />
                    )}
                    <div className="min-w-0 flex-1">
                      <p className="font-semibold text-[var(--ink-primary)]">{tip.title}</p>
                      <p className="mt-0.5 text-[var(--ink-secondary)]">{tip.detail}</p>
                      {tip.actionLabel && tip.actionPatch && (
                        <button
                          type="button"
                          onClick={() => wb.patch(tip.actionPatch!)}
                          className="mt-1.5 rounded bg-[var(--accent)] px-2 py-0.5 text-[10px] font-medium text-white hover:bg-[var(--accent-hover)]"
                        >
                          {tip.actionLabel}
                        </button>
                      )}
                    </div>
                  </div>
                </div>
              ))}
            </section>
          )}

          {/* Visual LoRA Card Slot */}
          <section className="space-y-2 border-t border-[var(--border-hairline)] pt-3">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold text-[var(--ink-primary)]">风格 / 编辑 LoRA</span>
              <span className="font-mono-num text-[11px] text-[var(--ink-muted)]">
                {loras.length} 可用
              </span>
            </div>
            <button
              type="button"
              onClick={() => setLoraDrawerOpen(true)}
              className={`flex w-full items-center justify-between gap-2 rounded-lg border px-3 py-2 text-left transition-colors ${
                wb.loraPath
                  ? "border-[var(--accent-border)] bg-[var(--accent-soft)]"
                  : "border-[var(--border-hairline)] bg-[var(--bg-surface)] hover:border-[var(--border-strong)]"
              }`}
            >
              <div className="min-w-0">
                <div className="truncate text-xs font-semibold text-[var(--ink-primary)]">
                  {activeLoraMeta?.name ?? wb.loraPath ?? "未挂载 LoRA（原汁原味）"}
                </div>
                <div className="truncate text-[11px] text-[var(--ink-secondary)]">
                  {activeLoraMeta?.summary ?? "点击打开 LoRA 视觉卡片抽屉挑选风格"}
                </div>
              </div>
              <SlidersHorizontal className="h-3.5 w-3.5 shrink-0 text-[var(--accent)]" />
            </button>

            {wb.loraPath && (
              <div className="space-y-1 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-2">
                <div className="flex items-center justify-between text-[11px]">
                  <span className="text-[var(--ink-secondary)]">LoRA 强度</span>
                  <div className="flex items-center gap-2">
                    <span className="font-mono-num font-semibold text-[var(--accent)]">
                      {wb.loraScale.toFixed(2)}
                    </span>
                    <button
                      type="button"
                      onClick={() => wb.patch({ loraPath: null })}
                      className="text-[var(--ink-muted)] hover:text-[var(--danger)]"
                      aria-label="移除 LoRA"
                    >
                      <X className="h-3 w-3" />
                    </button>
                  </div>
                </div>
                <input
                  type="range"
                  min={0.1}
                  max={1.5}
                  step={0.05}
                  value={wb.loraScale}
                  onChange={(e) => wb.patch({ loraScale: Number(e.target.value) })}
                  className="studio-range"
                />
              </div>
            )}
          </section>

          {/* Aspect Ratio & Resolution */}
          <section className="space-y-2 border-t border-[var(--border-hairline)] pt-3">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-1.5">
                <span className="text-xs font-semibold text-[var(--ink-primary)]">画幅与分辨率</span>
                <span className="font-mono-num rounded bg-[var(--bg-surface)] px-1.5 py-0.5 text-[11px] text-[var(--ink-secondary)]">
                  {outW}×{outH}
                  {wb.srScale > 1 ? ` → ${outW * wb.srScale}×${outH * wb.srScale}` : ""}
                </span>
              </div>
              <button
                type="button"
                onClick={() => wb.patch({ useCustomSize: !wb.useCustomSize })}
                className="shrink-0 text-[11px] font-medium text-[var(--accent)] hover:underline"
              >
                {wb.useCustomSize ? "切回预设比例" : "自定义像素"}
              </button>
            </div>

            {!wb.useCustomSize ? (
              <>
                <div className="grid grid-cols-4 gap-1">
                  {ASPECT_RATIOS.map((r) => (
                    <button
                      key={r}
                      type="button"
                      onClick={() => wb.patch({ aspectRatio: r })}
                      className={`font-mono-num rounded border py-1 text-[11px] font-medium transition-colors ${
                        wb.aspectRatio === r
                          ? "border-[var(--accent)] bg-[var(--accent)] text-white"
                          : "border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                      }`}
                    >
                      {r}
                    </button>
                  ))}
                </div>
                <div className="grid grid-cols-3 gap-1">
                  {RESOLUTIONS.map((tier) => (
                    <button
                      key={tier}
                      type="button"
                      onClick={() => wb.patch({ resolution: tier })}
                      className={`font-mono-num rounded border py-1 text-[11px] font-medium transition-colors ${
                        wb.resolution === tier
                          ? "border-[var(--accent-border)] bg-[var(--accent-soft)] text-[var(--accent)]"
                          : "border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                      }`}
                    >
                      {tier}
                    </button>
                  ))}
                </div>
              </>
            ) : (
              <div className="grid grid-cols-2 gap-2">
                <label className="space-y-1 text-[11px] text-[var(--ink-secondary)]">
                  <span>宽度 W</span>
                  <input
                    type="number"
                    min={256}
                    max={2048}
                    step={32}
                    value={wb.customWidth}
                    onChange={(e) => wb.patch({ customWidth: Number(e.target.value) || 1024 })}
                    className="font-mono-num w-full rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1 text-xs text-[var(--ink-primary)]"
                  />
                </label>
                <label className="space-y-1 text-[11px] text-[var(--ink-secondary)]">
                  <span>高度 H</span>
                  <input
                    type="number"
                    min={256}
                    max={2048}
                    step={32}
                    value={wb.customHeight}
                    onChange={(e) => wb.patch({ customHeight: Number(e.target.value) || 1024 })}
                    className="font-mono-num w-full rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1 text-xs text-[var(--ink-primary)]"
                  />
                </label>
              </div>
            )}
          </section>

          {/* Linear Post-Processing Pipeline (Kandinsky-SR + Transparent) */}
          <section className="space-y-2 border-t border-[var(--border-hairline)] pt-3">
            <div className="flex items-center justify-between">
              <span className="inline-flex items-center gap-1 text-xs font-semibold text-[var(--ink-primary)]">
                <Layers className="h-3.5 w-3.5 text-[var(--accent)]" />
                一体化后处理流水线
              </span>
              {!upscaleAvailable && (
                <span className="text-[10px] text-[var(--ink-muted)]">超分节点离线</span>
              )}
            </div>

            <div className="space-y-2 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2.5">
              <div className="flex items-center justify-between text-[11px]">
                <span className="font-medium text-[var(--ink-primary)]">Kandinsky-SR 2B 自动超分</span>
                <span className="font-mono-num text-[var(--accent)]">
                  {wb.srScale === 0 ? "关闭" : `×${wb.srScale}`}
                </span>
              </div>
              <div className="grid grid-cols-4 gap-1">
                {([0, 1, 2, 4] as const).map((sc) => (
                  <button
                    key={sc}
                    type="button"
                    disabled={sc > 0 && !upscaleAvailable}
                    onClick={() => wb.patch({ srScale: sc })}
                    className={`font-mono-num rounded border py-1 text-[11px] font-medium transition-colors disabled:opacity-35 ${
                      wb.srScale === sc
                        ? "border-[var(--accent)] bg-[var(--accent)] text-white"
                        : "border-[var(--border-hairline)] bg-[var(--bg-panel)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                    }`}
                  >
                    {sc === 0 ? "关闭" : `×${sc}`}
                  </button>
                ))}
              </div>
              {wb.srScale > 0 && (
                <div className="space-y-1.5 pt-1">
                  <div className="flex items-center justify-between text-[11px]">
                    <span className="text-[var(--ink-secondary)]">重绘强度 (Creativity)</span>
                    <span className="font-mono-num font-semibold text-[var(--ink-primary)]">
                      {wb.srCreativity} / 8
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={8}
                    step={1}
                    value={wb.srCreativity}
                    onChange={(e) => wb.patch({ srCreativity: Number(e.target.value) })}
                    className="studio-range"
                  />
                  <div className="grid grid-cols-3 gap-1">
                    {[
                      { label: "动漫/字 2", val: 2 },
                      { label: "人像 4", val: 4 },
                      { label: "微距 5", val: 5 },
                    ].map((p) => (
                      <button
                        key={p.val}
                        type="button"
                        onClick={() => wb.patch({ srCreativity: p.val })}
                        className={`rounded border py-0.5 text-[10px] ${
                          wb.srCreativity === p.val
                            ? "border-[var(--accent-border)] bg-[var(--accent-soft)] text-[var(--accent)]"
                            : "border-[var(--border-hairline)] text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
                        }`}
                      >
                        {p.label}
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </div>

            <label className="flex cursor-pointer items-center justify-between rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-2 text-xs">
              <span className="text-[var(--ink-primary)]">原生透明背景 (RGBA PNG)</span>
              <input
                type="checkbox"
                checked={wb.transparent}
                onChange={(e) => wb.patch({ transparent: e.target.checked })}
                className="h-3.5 w-3.5 accent-[var(--accent)]"
              />
            </label>
          </section>

          {/* Reference Images (1..10) + ControlNet (Independent drag-and-drop hotzone) */}
          <section
            onDragOver={(e) => {
              const types = e.dataTransfer.types;
              if (
                types.includes("Files") ||
                types.includes(STUDIO_IMAGE_MIME) ||
                types.includes(STUDIO_REF_REORDER_MIME)
              ) {
                e.preventDefault();
                e.stopPropagation();
                setDraggingPng(false);
                setRefDropActive(true);
              }
            }}
            onDragLeave={(e) => {
              if (!e.currentTarget.contains(e.relatedTarget as Node | null)) {
                setRefDropActive(false);
              }
            }}
            onDrop={(e) => void handleDropOnRefs(e)}
            className={`space-y-2 rounded-xl border-t pt-3 transition-colors ${
              refDropActive
                ? "border-2 border-dashed border-[var(--accent)] bg-[var(--accent-soft)] p-2.5"
                : "border-[var(--border-hairline)]"
            }`}
          >
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold text-[var(--ink-primary)]">
                参考图编辑 ({wb.refImages.length}/10)
              </span>
              <div className="flex items-center gap-2">
                {refDropActive && (
                  <span className="rounded bg-[var(--accent)] px-1.5 py-0.5 text-[10px] font-semibold text-white">
                    松手添加参考图
                  </span>
                )}
                {wb.refImages.length > 0 && (
                  <button
                    type="button"
                    onClick={() => wb.clearRefImages()}
                    className="text-[11px] text-[var(--ink-muted)] hover:text-[var(--danger)]"
                  >
                    清空
                  </button>
                )}
                <button
                  type="button"
                  disabled={uploadingRef || wb.refImages.length >= 10}
                  onClick={() => refFileInputRef.current?.click()}
                  className="inline-flex items-center gap-1 text-[11px] font-medium text-[var(--accent)] hover:underline disabled:opacity-40"
                >
                  <Plus className="h-3 w-3" />
                  添加
                </button>
              </div>
            </div>
            <input
              ref={refFileInputRef}
              type="file"
              accept="image/*"
              multiple
              className="hidden"
              onChange={(e) => {
                if (e.target.files) void handleUploadRefs(e.target.files);
                e.target.value = "";
              }}
            />

            {wb.refImages.length === 0 ? (
              <button
                type="button"
                onClick={() => refFileInputRef.current?.click()}
                className={`flex w-full flex-col items-center justify-center gap-1 rounded-lg border border-dashed py-3.5 text-xs transition-colors ${
                  refDropActive
                    ? "border-[var(--accent)] bg-[var(--bg-panel)] text-[var(--accent)]"
                    : "border-[var(--border-strong)] bg-[var(--bg-surface)] text-[var(--ink-secondary)] hover:border-[var(--accent)] hover:text-[var(--ink-primary)]"
                }`}
              >
                <span className="inline-flex items-center gap-1.5 font-medium">
                  <ImagePlus className="h-3.5 w-3.5" />
                  {refDropActive ? "松手即可添加到参考图" : "点击上传，或直接拖入本地/历史图片"}
                </span>
                <span className="text-[11px] text-[var(--ink-muted)]">支持 1~10 张参考图、Cmd+V 粘贴与拖拽排序</span>
              </button>
            ) : (
              <div className="grid grid-cols-3 gap-1.5">
                {wb.refImages.map((slot, idx) => {
                  const tag = refTagFor(idx + 1);
                  return (
                    <div
                      key={slot.id}
                      draggable
                      onDragStart={(e) => {
                        setDraggingRefIdx(idx);
                        e.dataTransfer.setData(STUDIO_REF_REORDER_MIME, String(idx));
                        e.dataTransfer.effectAllowed = "move";
                      }}
                      onDragEnd={() => setDraggingRefIdx(null)}
                      onDragOver={(e) => {
                        e.preventDefault();
                        e.stopPropagation();
                      }}
                      onDrop={(e) => void handleDropOnRefs(e, idx)}
                      className={`group relative overflow-hidden rounded-md border bg-[var(--bg-stage)] transition-opacity ${
                        draggingRefIdx === idx
                          ? "border-[var(--accent)] opacity-50"
                          : "border-[var(--border-hairline)]"
                      }`}
                    >
                      <img
                        src={slot.url}
                        alt={slot.name}
                        onClick={() => {
                          setCanvasEditorUrl(slot.url);
                          setCanvasEditorOpen(true);
                        }}
                        title="点击打开画布标注/裁切，或拖动调整参考图顺序"
                        className="aspect-square w-full cursor-pointer object-cover"
                      />
                      <button
                        type="button"
                        onClick={() => insertAtCursor(tag)}
                        title={`点击插入 ${tag} 到提示词`}
                        className="font-mono-num absolute bottom-1 left-1 rounded bg-black/75 px-1 py-0.5 text-[9px] text-white hover:bg-[var(--accent)]"
                      >
                        {tag}
                      </button>
                      <div className="absolute right-1 top-1 flex gap-0.5 opacity-100 transition-opacity lg:opacity-0 lg:group-hover:opacity-100">
                        {idx > 0 && (
                          <button
                            type="button"
                            onClick={() => wb.moveRefImage(idx, idx - 1)}
                            className="rounded bg-black/75 p-0.5 text-white hover:bg-[var(--accent)]"
                            aria-label="左移"
                          >
                            <ArrowLeft className="h-2.5 w-2.5" />
                          </button>
                        )}
                        {idx < wb.refImages.length - 1 && (
                          <button
                            type="button"
                            onClick={() => wb.moveRefImage(idx, idx + 1)}
                            className="rounded bg-black/75 p-0.5 text-white hover:bg-[var(--accent)]"
                            aria-label="右移"
                          >
                            <ArrowRight className="h-2.5 w-2.5" />
                          </button>
                        )}
                        <button
                          type="button"
                          onClick={() => wb.removeRefImage(slot.id)}
                          className="rounded bg-black/75 p-0.5 text-white hover:bg-[var(--danger)]"
                          aria-label="移除参考图"
                        >
                          <X className="h-2.5 w-2.5" />
                        </button>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}

            {controlnetAvailable && (
              <div className="rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2">
                <div className="flex items-center justify-between text-[11px]">
                  <span className="font-medium text-[var(--ink-secondary)]">ControlNet 结构约束</span>
                  <input
                    ref={ctrlFileInputRef}
                    type="file"
                    accept="image/*"
                    className="hidden"
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      if (f) void handleUploadControl(f);
                    }}
                  />
                  {wb.controlImageUrl ? (
                    <button
                      type="button"
                      onClick={() => wb.patch({ controlImageUrl: null })}
                      className="text-[var(--danger)] hover:underline"
                    >
                      清除
                    </button>
                  ) : (
                    <button
                      type="button"
                      onClick={() => ctrlFileInputRef.current?.click()}
                      className="text-[var(--accent)] hover:underline"
                    >
                      上传白模/线稿
                    </button>
                  )}
                </div>
                {wb.controlImageUrl && (
                  <div className="mt-2 flex items-center gap-2">
                    <img
                      src={wb.controlImageUrl}
                      alt="ControlNet"
                      className="h-12 w-12 rounded border border-[var(--border-hairline)] object-cover"
                    />
                    <div className="flex-1 space-y-1">
                      <div className="flex justify-between text-[10px]">
                        <span>控制强度</span>
                        <span className="font-mono-num">{wb.controlScale.toFixed(2)}</span>
                      </div>
                      <input
                        type="range"
                        min={0.1}
                        max={2}
                        step={0.05}
                        value={wb.controlScale}
                        onChange={(e) => wb.patch({ controlScale: Number(e.target.value) })}
                        className="studio-range"
                      />
                    </div>
                  </div>
                )}
              </div>
            )}
          </section>

          {/* Capability-Adaptive Advanced Parameters */}
          <section className="border-t border-[var(--border-hairline)] pt-3">
            <button
              type="button"
              onClick={() => setAdvancedOpen((o) => !o)}
              className="flex w-full items-center justify-between text-xs font-semibold text-[var(--ink-primary)]"
            >
              <span>高级参数（Seed / 批次 / 步数）</span>
              {advancedOpen ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
            </button>

            {advancedOpen && (
              <div className="mt-3 space-y-3">
                <div className="grid grid-cols-2 gap-2">
                  <label className="space-y-1 text-[11px] text-[var(--ink-secondary)]">
                    <span>生成张数 (Batch)</span>
                    <select
                      value={wb.batch}
                      onChange={(e) => wb.patch({ batch: Number(e.target.value) })}
                      className="font-mono-num w-full rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1 text-xs text-[var(--ink-primary)]"
                    >
                      {[1, 2, 3, 4].map((n) => (
                        <option key={n} value={n}>
                          {n} 张
                        </option>
                      ))}
                    </select>
                  </label>

                  <label className="space-y-1 text-[11px] text-[var(--ink-secondary)]">
                    <span>输出格式</span>
                    <select
                      value={wb.outputFormat}
                      onChange={(e) => wb.patch({ outputFormat: e.target.value as "png" | "jpeg" | "webp" })}
                      className="font-mono-num w-full rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1 text-xs text-[var(--ink-primary)]"
                    >
                      <option value="png">PNG (含配方元数据)</option>
                      <option value="webp">WebP</option>
                      <option value="jpeg">JPEG</option>
                    </select>
                  </label>
                </div>

                <div className="space-y-1">
                  <div className="flex items-center justify-between text-[11px] text-[var(--ink-secondary)]">
                    <span>随机种子 (Seed，留空随机)</span>
                    <div className="flex items-center gap-2">
                      {activeRecord?.seed != null && activeRecord.seed > 0 && (
                        <button
                          type="button"
                          onClick={() => wb.patch({ seed: String(activeRecord.seed) })}
                          title="复用当前预览图的 Seed"
                          className="inline-flex items-center gap-1 text-[var(--ink-secondary)] hover:text-[var(--accent)]"
                        >
                          <RotateCcw className="h-3 w-3" />
                          复用当前
                        </button>
                      )}
                      <button
                        type="button"
                        onClick={() => wb.patch({ seed: "" })}
                        className="inline-flex items-center gap-1 text-[var(--accent)] hover:underline"
                      >
                        <Dices className="h-3 w-3" />
                        随机
                      </button>
                    </div>
                  </div>
                  <input
                    type="text"
                    value={wb.seed}
                    onChange={(e) => wb.patch({ seed: e.target.value.replace(/[^\d]/g, "") })}
                    placeholder="自动随机"
                    className="font-mono-num w-full rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-xs text-[var(--ink-primary)] outline-none focus:border-[var(--accent)]"
                  />
                </div>

                <div className="grid grid-cols-2 gap-2">
                  <label className="space-y-1 text-[11px] text-[var(--ink-secondary)]">
                    <span>推理步数 (默认 {activePreset?.defaultSteps ?? 8})</span>
                    <input
                      type="number"
                      min={1}
                      max={60}
                      value={wb.steps ?? ""}
                      placeholder={String(activePreset?.defaultSteps ?? 8)}
                      onChange={(e) =>
                        wb.patch({ steps: e.target.value ? Number(e.target.value) : null })
                      }
                      className="font-mono-num w-full rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1 text-xs text-[var(--ink-primary)]"
                    />
                  </label>

                  {supportsCfg && (
                    <label className="space-y-1 text-[11px] text-[var(--ink-secondary)]">
                      <span>CFG 引导系数</span>
                      <input
                        type="number"
                        min={1}
                        max={12}
                        step={0.5}
                        value={wb.cfg ?? ""}
                        placeholder="4.0"
                        onChange={(e) => wb.patch({ cfg: e.target.value ? Number(e.target.value) : null })}
                        className="font-mono-num w-full rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1 text-xs text-[var(--ink-primary)]"
                      />
                    </label>
                  )}
                </div>

                {supportsNegative && (
                  <label className="block space-y-1 text-[11px] text-[var(--ink-secondary)]">
                    <span>负向提示词 (Negative Prompt)</span>
                    <textarea
                      rows={2}
                      value={wb.negativePrompt}
                      onChange={(e) => wb.patch({ negativePrompt: e.target.value })}
                      placeholder="仅非蒸馏 Base 模型生效…"
                      className="w-full rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2 text-xs text-[var(--ink-primary)] outline-none focus:border-[var(--accent)]"
                    />
                  </label>
                )}
              </div>
            )}
          </section>
        </div>
      </aside>

      {/* Left Pane Resizer */}
      <div
        className="pane-resizer hidden lg:block"
        data-dragging={draggingPane === "left"}
        onPointerDown={(e) => startPaneResize("left", e.clientX)}
      />

      {/* CENTER PANE: Hero Optical Stage + Enhanced Prompt Composer */}
      <main className="relative flex min-w-0 flex-1 flex-col overflow-y-auto md:overflow-hidden">
        {/* Mobile & iPad Quick-Control Strip (< xl) + Desktop Right-Pane Expand Button */}
        <div className={`no-scrollbar flex shrink-0 items-center gap-1.5 overflow-x-auto border-b border-[var(--border-hairline)] bg-[var(--bg-panel)] px-3 py-2 ${wb.rightPaneCollapsed ? "" : "xl:hidden"}`}>
          <button
            type="button"
            onClick={() => setMobileInspectorOpen(true)}
            className="inline-flex shrink-0 items-center gap-1.5 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-xs font-medium text-[var(--ink-primary)] lg:hidden"
          >
            <SlidersHorizontal className="h-3.5 w-3.5 text-[var(--accent)]" />
            <span className="max-w-[110px] truncate">{activePreset?.label ?? wb.model}</span>
          </button>

          {/* 1-tap Mobile Aspect Ratio cycle chip (Legacy parity) */}
          <button
            type="button"
            onClick={() => {
              const quickRatios = ["1:1", "3:4", "9:16", "16:9", "4:3"];
              const idx = quickRatios.indexOf(wb.aspectRatio);
              wb.patch({ useCustomSize: false, aspectRatio: quickRatios[(idx + 1) % quickRatios.length] });
            }}
            title="点击快捷切换画幅比例"
            className="font-mono-num inline-flex shrink-0 items-center gap-1 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1.5 text-xs font-medium text-[var(--ink-primary)] lg:hidden"
          >
            <span>{wb.resolution}</span>
            <span className="text-[var(--accent)]">{wb.useCustomSize ? `${outW}×${outH}` : wb.aspectRatio}</span>
          </button>

          <button
            type="button"
            onClick={() => setLoraDrawerOpen(true)}
            className={`inline-flex shrink-0 items-center gap-1 rounded-lg border px-2.5 py-1.5 text-xs font-medium lg:hidden ${
              wb.loraPath
                ? "border-[var(--accent-border)] bg-[var(--accent-soft)] text-[var(--accent)]"
                : "border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)]"
            }`}
          >
            <span>LoRA: {activeLoraMeta?.name ?? (wb.loraPath ? wb.loraPath.replace(/\.safetensors$/i, "") : "原味")}</span>
          </button>

          <button
            type="button"
            onClick={() => {
              setPlaybooksOpen(true);
              setMobileInspectorOpen(true);
            }}
            className="inline-flex shrink-0 items-center gap-1 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-xs text-[var(--ink-secondary)] lg:hidden"
          >
            <Sparkles className="h-3.5 w-3.5 text-[var(--accent)]" />
            画风集
          </button>

          <button
            type="button"
            onClick={() => setMobileFilmstripOpen(true)}
            className="ml-auto inline-flex shrink-0 items-center gap-1.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-xs font-medium text-[var(--ink-primary)] xl:hidden"
          >
            <Layers className="h-3.5 w-3.5 text-[var(--accent)]" />
            <span>最近 / 队列</span>
            <span className="font-mono-num rounded-full bg-[var(--accent-soft)] px-1.5 text-[11px] font-semibold text-[var(--accent)]">
              {recentImages.length}
            </span>
          </button>

          {wb.rightPaneCollapsed && (
            <button
              type="button"
              onClick={() => wb.patch({ rightPaneCollapsed: false })}
              className="ml-auto hidden shrink-0 items-center gap-1.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-xs font-medium text-[var(--ink-primary)] hover:border-[var(--accent)] xl:inline-flex"
            >
              <PanelRightOpen className="h-3.5 w-3.5 text-[var(--accent)]" />
              展开最近生成 ({recentImages.length})
            </button>
          )}
        </div>

        {draggingPng && (
          <div className="pointer-events-none absolute inset-3 z-30 flex items-center justify-center rounded-xl border-2 border-dashed border-[var(--accent)] bg-[var(--bg-panel)]/90 backdrop-blur">
            <div className="flex flex-col items-center gap-2 text-center">
              <Upload className="h-7 w-7 text-[var(--accent)]" />
              <p className="text-sm font-semibold text-[var(--ink-primary)]">
                松手解析 PNG Info 配方，或作为参考图添加到工作台
              </p>
            </div>
          </div>
        )}

        <HeroStage
          activeRecord={activeRecord}
          upscaleAvailable={upscaleAvailable}
          cutoutAvailable={cutoutAvailable}
          onOpenRecipes={() => setRecipesOpen(true)}
          onInspectPngInfo={(url) => void handleInspectStagePng(url)}
          onOpenCanvasEditor={(url) => {
            setCanvasEditorUrl(url);
            setCanvasEditorOpen(true);
          }}
          onQuickSaveAsset={(url, hint) => void handleQuickSaveAsset(url, hint)}
          onOpenLightbox={openStageLightbox}
          onClearStage={() =>
            wb.setStage({
              activeRecordId: null,
              activeImageUrl: null,
              compareBeforeUrl: null,
              compareMode: false,
              zoom2x: false,
            })
          }
        />

        {/* Bottom Prompt Composer Dock */}
        <div className="relative shrink-0 border-t border-[var(--border-hairline)] bg-[var(--bg-panel)] p-2.5 sm:p-3.5">
          {/* DeepSeek Word-Level Red/Green Diff Bar */}
          {wb.lastOptimizeDiff && (
            <div className="mb-2.5 space-y-1.5 rounded-xl border border-[var(--accent-border)] bg-[var(--accent-soft)] px-3 py-2 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2 text-[var(--ink-primary)]">
                  <Wand2 className="h-3.5 w-3.5 text-[var(--accent)]" />
                  <span>
                    DeepSeek 已按 <strong>{activePreset?.label ?? wb.model}</strong> 规范润色
                    {wb.lastOptimizeDiff.searchUsed ? " · 已联网核实" : ""}
                    {wb.lastOptimizeDiff.durationMs
                      ? ` (${(wb.lastOptimizeDiff.durationMs / 1000).toFixed(1)}s)`
                      : ""}
                  </span>
                </div>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => setShowDiffDetail((v) => !v)}
                    className="rounded px-2 py-0.5 text-xs text-[var(--accent)] hover:underline"
                  >
                    {showDiffDetail ? "收起 Diff" : "查看 Diff"}
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      wb.patch({
                        prompt: wb.lastOptimizeDiff!.before,
                        lastOptimizeDiff: null,
                      })
                    }
                    className="inline-flex items-center gap-1 rounded-md border border-[var(--border-strong)] bg-[var(--bg-panel)] px-2.5 py-0.5 text-xs font-medium text-[var(--ink-primary)] hover:bg-[var(--bg-hover)]"
                  >
                    <RotateCcw className="h-3 w-3" />
                    撤销还原
                  </button>
                  <button
                    type="button"
                    onClick={() => wb.patch({ lastOptimizeDiff: null })}
                    className="text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
                    aria-label="关闭润色提示"
                  >
                    <X className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>
              {wb.lastOptimizeDiff.reasoning && (
                <p className="text-[11px] leading-relaxed text-[var(--ink-secondary)]">
                  {wb.lastOptimizeDiff.reasoning}
                </p>
              )}
              {showDiffDetail && optimizeDiffSegments.length > 0 && (
                <div className="max-h-24 overflow-y-auto rounded-lg bg-[var(--bg-panel)]/90 p-2 text-xs leading-relaxed">
                  {optimizeDiffSegments.map((seg, idx) => (
                    <span
                      key={idx}
                      className={
                        seg.kind === "add"
                          ? "rounded bg-[var(--ok-soft)] px-0.5 text-[var(--ok)]"
                          : seg.kind === "del"
                            ? "rounded bg-[var(--danger-soft)] px-0.5 text-[var(--danger)] line-through opacity-75"
                            : "text-[var(--ink-secondary)]"
                      }
                    >
                      {seg.text}
                    </span>
                  ))}
                </div>
              )}
            </div>
          )}

          {promptLintIssues.length > 0 && (
            <div className="mb-2 flex flex-wrap items-center gap-2 rounded-lg border border-[var(--warn)]/40 bg-[var(--warn-soft)] px-3 py-1.5 text-xs text-[var(--warn)]">
              <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
              {promptLintIssues.map((iss, i) => (
                <span key={i}>{iss.message}</span>
              ))}
            </div>
          )}

          {pasteNotice && (
            <div className="mb-2 rounded-lg border border-[var(--ok)]/40 bg-[var(--ok-soft)] px-3 py-1.5 text-xs text-[var(--ok)]">
              {pasteNotice}
            </div>
          )}

          {optimizeError && (
            <div className="mb-2 rounded-md border border-[var(--danger)]/40 bg-[var(--danger-soft)] px-2.5 py-1 text-xs text-[var(--danger)]">
              AI 润色失败：{optimizeError}
            </div>
          )}

          {/* Toolbar above Prompt Textarea (Single clean horizontal strip on mobile, wraps cleanly on desktop when many <imageN> tags exist) */}
          <div className="no-scrollbar mb-2 flex flex-nowrap items-center gap-1.5 overflow-x-auto pb-0.5 sm:flex-wrap sm:justify-between sm:overflow-visible sm:pb-0">
            <div className="flex shrink-0 items-center gap-1.5 sm:shrink sm:flex-wrap">
              {wb.refImages.map((slot, idx) => {
                const tag = refTagFor(idx + 1);
                return (
                  <button
                    key={slot.id}
                    type="button"
                    onClick={() => insertAtCursor(tag)}
                    className="font-mono-num shrink-0 whitespace-nowrap rounded-md border border-[var(--accent-border)] bg-[var(--accent-soft)] px-2 py-1 text-[11px] font-medium text-[var(--accent)] hover:bg-[var(--accent)] hover:text-white"
                  >
                    + {tag}
                  </button>
                );
              })}

              <button
                type="button"
                aria-expanded={mentionOpen}
                onClick={() => {
                  setPromptHistoryOpen(false);
                  setMentionOpen((o) => !o);
                }}
                className={`inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-md border px-2.5 py-1 text-[11px] font-medium transition-colors ${
                  mentionOpen
                    ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                    : "border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)] hover:border-[var(--accent)] hover:text-[var(--accent)]"
                }`}
              >
                <AtSign className="h-3.5 w-3.5" />
                <span>资产 ({studioAssets.length})</span>
              </button>

              <button
                type="button"
                aria-expanded={promptHistoryOpen}
                onClick={() => {
                  setMentionOpen(false);
                  setPromptHistoryOpen((o) => !o);
                }}
                className={`inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-md border px-2.5 py-1 text-[11px] font-medium transition-colors ${
                  promptHistoryOpen
                    ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                    : "border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                }`}
              >
                <Clock className="h-3.5 w-3.5" />
                <span>历史/收藏 ({wb.promptHistory.length})</span>
              </button>
            </div>

            <div className="flex shrink-0 items-center gap-1.5 text-xs text-[var(--ink-muted)] sm:ml-auto">
              <label
                className="inline-flex shrink-0 cursor-pointer items-center gap-1 whitespace-nowrap rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1 text-[11px] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                title="允许 DeepSeek 在遇到特定角色、地标或服饰时自动联网核实视觉细节"
              >
                <input
                  type="checkbox"
                  checked={webSearch}
                  onChange={(e) => setWebSearch(e.target.checked)}
                  className="h-3.5 w-3.5 accent-[var(--accent)]"
                />
                <Globe className="h-3.5 w-3.5 text-[var(--accent)]" />
                <span>联网常识</span>
              </label>
              <span
                className={`font-mono-num shrink-0 whitespace-nowrap rounded-md px-2 py-1 text-[11px] ${
                  promptMetrics.zone === "sweet"
                    ? "bg-[var(--ok-soft)] text-[var(--ok)]"
                    : promptMetrics.zone === "long"
                      ? "bg-[var(--warn-soft)] text-[var(--warn)]"
                      : "bg-[var(--bg-surface)] text-[var(--ink-muted)]"
                }`}
                title={promptMetrics.zoneLabel}
              >
                {promptMetrics.chars} 字 · ~{promptMetrics.estTokens} tok
              </span>
              {(wb.prompt || wb.refImages.length > 0 || wb.controlImageUrl) && (
                <button
                  type="button"
                  onClick={() => wb.clearDraft()}
                  title="清空提示词、参考图与控图草稿"
                  className="shrink-0 whitespace-nowrap rounded-md border border-[var(--border-hairline)] px-2 py-1 text-[11px] text-[var(--ink-secondary)] hover:border-[var(--danger)]/40 hover:text-[var(--danger)]"
                >
                  清空草稿
                </button>
              )}
            </div>
          </div>

          {/* Full-width mobile-safe floating drawers for @资产 and 历史/收藏 (never clip off phone right edge) */}
          {mentionOpen && (
            <div className="absolute inset-x-2.5 bottom-full z-30 mb-1.5 max-h-64 overflow-y-auto rounded-xl border border-[var(--border-strong)] bg-[var(--bg-elevated)] p-2 shadow-2xl sm:inset-x-auto sm:left-3.5 sm:w-80">
              <div className="mb-1.5 flex items-center justify-between px-1 text-[11px] font-semibold text-[var(--ink-secondary)]">
                <span>选择角色 / 场景资产</span>
                <button
                  type="button"
                  onClick={() => setMentionOpen(false)}
                  aria-label="关闭资产选择"
                  className="rounded p-0.5 text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>
              {filteredMentions.length === 0 ? (
                <div className="space-y-1.5 p-3 text-center text-xs text-[var(--ink-muted)]">
                  <p>暂无匹配资产</p>
                  <button
                    type="button"
                    onClick={() => {
                      setMentionOpen(false);
                      wb.setRoute("assets");
                    }}
                    className="text-[var(--accent)] hover:underline"
                  >
                    前往资产库新建角色/场景卡 →
                  </button>
                </div>
              ) : (
                filteredMentions.map((a) => (
                  <button
                    key={a.id}
                    type="button"
                    onClick={() => applyAssetMention(a)}
                    className="flex w-full items-center gap-2 rounded-lg p-1.5 text-left hover:bg-[var(--bg-hover)]"
                  >
                    <img
                      src={resolveMediaUrl(a.imageUrl)}
                      alt={a.name}
                      className="h-9 w-9 shrink-0 rounded object-cover"
                    />
                    <div className="min-w-0 flex-1">
                      <div className="truncate text-xs font-semibold text-[var(--ink-primary)]">
                        @{a.name}
                      </div>
                      <div className="truncate text-[11px] text-[var(--ink-muted)]">
                        {a.promptSnippet || a.kind}
                      </div>
                    </div>
                  </button>
                ))
              )}
            </div>
          )}

          {promptHistoryOpen && (
            <div className="absolute inset-x-2.5 bottom-full z-30 mb-1.5 max-h-64 overflow-y-auto rounded-xl border border-[var(--border-strong)] bg-[var(--bg-elevated)] p-2 shadow-2xl sm:inset-x-auto sm:left-3.5 sm:w-96">
              <div className="mb-1.5 flex items-center justify-between px-1 text-[11px] font-semibold text-[var(--ink-secondary)]">
                <span>历史提示词与收藏</span>
                <button
                  type="button"
                  onClick={() => setPromptHistoryOpen(false)}
                  aria-label="关闭历史记录"
                  className="rounded p-0.5 text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>
              {wb.promptHistory.length === 0 ? (
                <p className="py-4 text-center text-xs text-[var(--ink-muted)]">暂无历史提示词</p>
              ) : (
                wb.promptHistory.map((item) => (
                  <div
                    key={item.id}
                    className="flex items-start gap-2 rounded-lg px-2 py-1.5 hover:bg-[var(--bg-hover)]"
                  >
                    <button
                      type="button"
                      onClick={() => wb.togglePromptFavorite(item.id)}
                      className={`mt-0.5 shrink-0 ${
                        item.favorite ? "text-[var(--warn)]" : "text-[var(--ink-muted)]"
                      }`}
                      aria-label="收藏提示词"
                    >
                      <Star className={`h-3.5 w-3.5 ${item.favorite ? "fill-current" : ""}`} />
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        wb.patch({ prompt: item.text });
                        setPromptHistoryOpen(false);
                      }}
                      className="line-clamp-2 flex-1 text-left text-xs text-[var(--ink-primary)]"
                    >
                      {item.text}
                    </button>
                  </div>
                ))
              )}
            </div>
          )}

          {/* Prompt Style Quick Chips */}
          <div className="no-scrollbar mb-2 flex items-center gap-1.5 overflow-x-auto pb-0.5">
            {PROMPT_STYLE_CHIPS.map((chip) => (
              <button
                key={chip.label}
                type="button"
                onClick={() => insertAtCursor(chip.snippet)}
                className="shrink-0 rounded-full border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-0.5 text-[11px] text-[var(--ink-secondary)] transition-colors hover:border-[var(--accent)] hover:text-[var(--accent)]"
              >
                + {chip.label}
              </button>
            ))}
          </div>

          <div className="flex flex-col gap-2.5 sm:flex-row">
            <textarea
              ref={promptTextareaRef}
              rows={3}
              value={wb.prompt}
              onChange={(e) => {
                const val = e.target.value;
                wb.patch({ prompt: val });
                const atMatch = val.match(/@([^\s@]{0,20})$/);
                if (atMatch && studioAssets.length > 0) {
                  setMentionOpen(true);
                  setMentionQuery(atMatch[1]);
                } else if (mentionOpen && !val.includes("@")) {
                  setMentionOpen(false);
                }
              }}
              onKeyDown={(e) => {
                if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
                  e.preventDefault();
                  handleSubmitGenerate();
                }
              }}
              placeholder="描述主体、景别、光影、材质与媒介质感…（⌘+Enter 立即生成；输入 @ 引用资产；拖入 PNG 自动还原配方）"
              className="min-h-[84px] flex-1 resize-none rounded-xl border border-[var(--border-strong)] bg-[var(--bg-surface)] px-3.5 py-2.5 text-sm leading-relaxed text-[var(--ink-primary)] outline-none focus:border-[var(--accent)]"
            />

            <div className="flex shrink-0 flex-row gap-2 sm:w-40 sm:flex-col">
              <button
                type="button"
                disabled={!wb.prompt.trim() || optimizing || !health?.deepseekConfigured}
                onClick={() => void handleOptimizePrompt()}
                title={health?.deepseekConfigured ? "使用 DeepSeek 按当前模型美学规范润色提示词" : "请先在设置中配置 DeepSeek API Key"}
                className="inline-flex flex-1 items-center justify-center gap-1.5 rounded-xl border border-[var(--border-strong)] bg-[var(--bg-surface)] px-3.5 py-2 text-xs font-medium text-[var(--ink-primary)] transition-colors hover:border-[var(--accent)] hover:text-[var(--accent)] disabled:opacity-40 sm:flex-none"
              >
                <Wand2 className={`h-4 w-4 ${optimizing ? "animate-spin" : ""}`} />
                {optimizing ? "润色中…" : "AI 润色"}
              </button>

              <button
                type="button"
                disabled={!wb.prompt.trim()}
                onClick={handleSubmitGenerate}
                className="btn-primary-glow inline-flex flex-1 items-center justify-center gap-1.5 rounded-xl px-4 py-2.5 text-sm font-semibold disabled:opacity-45"
              >
                <Sparkles className="h-4 w-4" />
                {queue.runningId ? "加入队列" : "立即生成"}
                <kbd className="font-mono-num hidden rounded bg-white/20 px-1.5 py-0.5 text-[11px] sm:inline">
                  ⌘↵
                </kbd>
              </button>
            </div>
          </div>
        </div>
      </main>

      {/* Right Pane Resizer */}
      {!wb.rightPaneCollapsed && (
        <div
          className="pane-resizer hidden xl:block"
          data-dragging={draggingPane === "right"}
          onPointerDown={(e) => startPaneResize("right", e.clientX)}
        />
      )}

      {/* RIGHT PANE: Live Queue + Recent Filmstrip (Bottom Sheet < xl, Collapsible Sidebar >= xl) */}
      {mobileFilmstripOpen && (
        <div
          className="fixed inset-0 z-40 bg-black/55 backdrop-blur-[2px] xl:hidden"
          onClick={() => setMobileFilmstripOpen(false)}
        />
      )}
      <aside
        style={{ width: mobileFilmstripOpen ? undefined : wb.rightPaneWidth }}
        className={`${
          mobileFilmstripOpen
            ? "mobile-bottom-sheet safe-bottom fixed inset-x-0 bottom-0 z-50 flex max-h-[82dvh] w-full rounded-t-2xl border-t border-[var(--border-strong)] shadow-2xl"
            : wb.rightPaneCollapsed
              ? "hidden"
              : "hidden xl:flex"
        } shrink-0 flex-col overflow-hidden bg-[var(--bg-panel)] xl:static xl:z-auto xl:h-full xl:max-h-none xl:rounded-none xl:border-l xl:border-t-0 xl:border-[var(--border-hairline)] xl:shadow-none`}
      >
        {/* Compact Queue Header with Mobile Sheet Drag Handle */}
        <div
          className="shrink-0 border-b border-[var(--border-hairline)] px-3 pb-2.5 pt-2 xl:pt-2.5"
          onTouchStart={(e) => {
            (e.currentTarget as HTMLElement).dataset.dragY = String(e.touches[0]?.clientY ?? 0);
          }}
          onTouchEnd={(e) => {
            const startY = Number((e.currentTarget as HTMLElement).dataset.dragY ?? 0);
            const endY = e.changedTouches[0]?.clientY ?? startY;
            if (endY - startY > 56) setMobileFilmstripOpen(false);
          }}
        >
          <div className="mx-auto mb-2 h-1 w-10 rounded-full bg-[var(--border-strong)] xl:hidden" />
          <div className="flex items-center justify-between">
          <div className="flex items-center gap-1.5">
            <span className="text-xs font-semibold text-[var(--ink-primary)]">队列与胶片条</span>
            {queue.items.filter((x) => x.status === "queued" || x.status === "running").length > 0 && (
              <span className="font-mono-num rounded-full bg-[var(--accent)] px-1.5 py-0.5 text-[10px] font-semibold text-white">
                {queue.items.filter((x) => x.status === "queued" || x.status === "running").length}
              </span>
            )}
          </div>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => queue.togglePause()}
              className="inline-flex items-center gap-1 rounded border border-[var(--border-hairline)] px-2 py-1 text-[11px] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
            >
              {queue.paused ? <Play className="h-3 w-3 text-[var(--ok)]" /> : <Pause className="h-3 w-3" />}
              {queue.paused ? "继续" : "暂停"}
            </button>
            <button
              type="button"
              onClick={() => wb.patch({ rightPaneCollapsed: true })}
              aria-label="收起最近生成面板"
              title="收起最近生成面板以扩大舞台"
              className="hidden h-7 w-7 items-center justify-center rounded-md border border-[var(--border-hairline)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] xl:inline-flex"
            >
              <PanelRightClose className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={() => setMobileFilmstripOpen(false)}
              aria-label="关闭胶片条"
              className="inline-flex h-8 w-8 items-center justify-center rounded-lg border border-[var(--border-hairline)] text-[var(--ink-secondary)] xl:hidden"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
          </div>
        </div>

        {/* Active / Queued Local Jobs with Visual Thumbnails */}
        {queue.items.some((x) => x.status === "running" || x.status === "queued") && (
          <div className="max-h-56 space-y-2 overflow-y-auto border-b border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2.5">
            {queue.items
              .filter((x) => x.status === "running" || x.status === "queued")
              .map((item) => {
                const qThumb = item.outputUrls[0] || item.payload.images?.[0] || null;
                return (
                  <div
                    key={item.id}
                    className="flex items-center gap-2.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-2 text-xs"
                  >
                    <ThumbnailHoverZoom src={qThumb} alt={item.label} caption={item.payload.prompt} meta={item.payload.model}>
                      <div className="h-11 w-11 shrink-0 overflow-hidden rounded-md border border-[var(--border-hairline)] bg-[var(--bg-stage)]">
                        {qThumb ? (
                          <img src={resolveMediaUrl(qThumb)} alt={item.label} className="h-full w-full object-cover" />
                        ) : (
                          <div className="flex h-full w-full items-center justify-center text-[var(--accent)]">
                            <Sparkles className={`h-4 w-4 ${item.status === "running" ? "animate-pulse" : "opacity-40"}`} />
                          </div>
                        )}
                      </div>
                    </ThumbnailHoverZoom>
                    <div className="min-w-0 flex-1">
                      <div className="flex items-center justify-between gap-1">
                        <span className="truncate font-medium text-[var(--ink-primary)]">{item.label}</span>
                        {item.status === "queued" && (
                          <div className="flex items-center gap-0.5">
                            <button
                              type="button"
                              onClick={() => queue.duplicateItem(item.id)}
                              aria-label="复制任务"
                              className="p-0.5 text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
                            >
                              <Copy className="h-3.5 w-3.5" />
                            </button>
                            <button
                              type="button"
                              onClick={() => queue.removeItem(item.id)}
                              aria-label="移除排队"
                              className="p-0.5 text-[var(--ink-muted)] hover:text-[var(--danger)]"
                            >
                              <Trash2 className="h-3.5 w-3.5" />
                            </button>
                          </div>
                        )}
                      </div>
                      <div className="mt-0.5 flex items-center justify-between text-[11px] text-[var(--ink-muted)]">
                        <span className="font-mono-num truncate">{item.payload.model}</span>
                        <span className={item.status === "running" ? "font-medium text-[var(--accent)]" : ""}>
                          {item.status === "running" ? item.progressText || "推理中…" : "排队中"}
                        </span>
                      </div>
                    </div>
                  </div>
                );
              })}
          </div>
        )}

        {/* Recent Filmstrip */}
        <div className="min-h-0 flex-1 space-y-2 overflow-y-auto p-2.5">
          {recentImages.length === 0 ? (
            <p className="py-10 text-center text-xs text-[var(--ink-muted)]">暂无最近出图</p>
          ) : (
            recentImages.map((rec) => {
              const firstFile = rec.files[0];
              const thumbUrl = firstFile ? `/files/${firstFile}` : null;
              const isSelected = activeRecord?.id === rec.id;
              return (
                <div
                  key={rec.id}
                  draggable={Boolean(thumbUrl)}
                  onDragStart={(e) => {
                    if (!thumbUrl) return;
                    e.dataTransfer.setData(
                      STUDIO_IMAGE_MIME,
                      JSON.stringify({ url: thumbUrl, name: firstFile || "history.png" })
                    );
                    e.dataTransfer.setData("text/uri-list", resolveMediaUrl(thumbUrl));
                    e.dataTransfer.effectAllowed = "copy";
                  }}
                  onClick={() => {
                    if (thumbUrl) {
                      wb.setStage({
                        activeRecordId: rec.id,
                        activeImageUrl: thumbUrl,
                        compareMode: false,
                      });
                      setMobileFilmstripOpen(false);
                    }
                  }}
                  title={thumbUrl ? "点击在舞台查看，或直接拖入左侧参考图区域" : undefined}
                  className={`group cursor-pointer overflow-hidden rounded-lg border transition-all ${
                    isSelected
                      ? "border-[var(--accent)] ring-1 ring-[var(--accent)]"
                      : "border-[var(--border-hairline)] bg-[var(--bg-surface)] hover:border-[var(--border-strong)]"
                  }`}
                >
                  <div className="relative aspect-[4/3] bg-[var(--bg-stage)]">
                    {thumbUrl ? (
                      <img
                        src={thumbUrl}
                        alt={rec.prompt}
                        loading="lazy"
                        className="h-full w-full object-cover"
                      />
                    ) : (
                      <div className="flex h-full items-center justify-center text-[11px] text-[var(--accent)]">
                        推理中…
                      </div>
                    )}
                    <div className="absolute left-1.5 top-1.5 flex flex-wrap gap-1">
                      {rec.source === "upscale" && (
                        <span className="rounded bg-[var(--ok)]/90 px-1.5 py-0.5 text-[9px] font-semibold text-white">
                          SR
                        </span>
                      )}
                      {rec.loraPath && (
                        <span className="rounded bg-black/70 px-1.5 py-0.5 text-[9px] text-white">
                          LoRA
                        </span>
                      )}
                    </div>
                    {thumbUrl && (
                      <div className="absolute right-1.5 top-1.5 flex gap-1 opacity-100 transition-opacity lg:opacity-0 lg:group-hover:opacity-100">
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            if (wb.refImages.length >= 10) {
                              showToast("参考图最多支持 10 张", "warn");
                              return;
                            }
                            wb.addRefImage({
                              id: crypto.randomUUID(),
                              url: thumbUrl,
                              name: firstFile || "ref.png",
                            });
                            showToast("已追加到参考图槽位", "ok", 1800);
                          }}
                          title="追加为参考图（不清空现有参考图）"
                          className="rounded bg-black/75 px-1.5 py-0.5 text-[10px] text-white hover:bg-[var(--accent)]"
                        >
                          +参考
                        </button>
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            wb.applyHistoryRecord(rec);
                          }}
                          title="复用全部参数"
                          className="rounded bg-black/75 px-1.5 py-0.5 text-[10px] text-white hover:bg-[var(--accent)]"
                        >
                          复用
                        </button>
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            void api.toggleFavorite(rec.id).then(() => {
                              window.dispatchEvent(new CustomEvent("studio:history-refresh"));
                            });
                          }}
                          aria-label="收藏"
                          className={`rounded bg-black/75 p-1 ${
                            rec.favorite ? "text-rose-400" : "text-white hover:text-rose-300"
                          }`}
                        >
                          <Heart className={`h-3 w-3 ${rec.favorite ? "fill-current" : ""}`} />
                        </button>
                      </div>
                    )}
                  </div>
                  <div className="p-2">
                    <p className="line-clamp-2 text-[11px] leading-snug text-[var(--ink-primary)]">
                      {rec.prompt}
                    </p>
                    <div className="mt-1 flex items-center justify-between font-mono-num text-[10px] text-[var(--ink-muted)]">
                      <span className="truncate">{rec.model}</span>
                      {rec.width > 0 && (
                        <span>
                          {rec.width}×{rec.height}
                        </span>
                      )}
                    </div>
                  </div>
                </div>
              );
            })
          )}
        </div>
      </aside>

      {/* Modals */}
      <LoraDrawerModal
        open={loraDrawerOpen}
        onClose={() => setLoraDrawerOpen(false)}
        loras={loras}
        activeModel={activePreset}
        selectedLora={wb.loraPath}
        selectedScale={wb.loraScale}
        onSelect={(loraId, scale) => wb.patch({ loraPath: loraId, loraScale: scale })}
        onInsertTriggerWord={(tw) => insertAtCursor(tw)}
      />
      <RecipesModal open={recipesOpen} onClose={() => setRecipesOpen(false)} />
      <PngInfoModal
        open={pngInfoOpen}
        onClose={() => setPngInfoOpen(false)}
        initialInfo={pngInfoInitial}
      />
      <CanvasEditorModal
        open={canvasEditorOpen}
        onClose={() => setCanvasEditorOpen(false)}
        sourceImageUrl={canvasEditorUrl}
        onExportAsRef={(url) => wb.addRefImage({ id: crypto.randomUUID(), url, name: "canvas-annotated.png" })}
        onExportAsControl={(url) => wb.patch({ controlImageUrl: url })}
      />
      <LightboxModal
        record={stageLightboxRecord}
        currentIndex={(() => {
          if (!stageLightboxRecord) return undefined;
          const doneList = recentImages.filter((r) => r.status === "done" && r.files.length > 0);
          const idx = doneList.findIndex((x) => x.id === stageLightboxRecord.id);
          return idx >= 0 ? idx + 1 : undefined;
        })()}
        totalCount={(() => {
          const doneList = recentImages.filter((r) => r.status === "done" && r.files.length > 0);
          return doneList.length > 0 ? doneList.length : undefined;
        })()}
        adjacentUrls={(() => {
          const doneList = recentImages.filter((r) => r.status === "done" && r.files.length > 0);
          if (!stageLightboxRecord || doneList.length < 2) return undefined;
          const idx = doneList.findIndex((x) => x.id === stageLightboxRecord.id);
          if (idx < 0) return undefined;
          const prev = doneList[(idx - 1 + doneList.length) % doneList.length];
          const next = doneList[(idx + 1) % doneList.length];
          return [
            prev?.files[0] ? `/files/${prev.files[0]}` : null,
            next?.files[0] ? `/files/${next.files[0]}` : null,
          ];
        })()}
        onClose={() => setStageLightboxRecord(null)}
        onSelectRecord={(rec) => {
          setStageLightboxRecord(rec);
          if (rec.files[0]) {
            wb.setStage({
              activeRecordId: rec.id,
              activeImageUrl: `/files/${rec.files[0]}`,
              compareMode: false,
            });
          }
        }}
        onNavigate={(() => {
          const doneList = recentImages.filter((r) => r.status === "done" && r.files.length > 0);
          if (doneList.length <= 1) return undefined;
          return (dir: -1 | 1) => {
            if (!stageLightboxRecord) return;
            const idx = doneList.findIndex((x) => x.id === stageLightboxRecord.id);
            if (idx < 0) return;
            const next = doneList[(idx + dir + doneList.length) % doneList.length];
            setStageLightboxRecord(next);
            if (next.files[0]) {
              wb.setStage({
                activeRecordId: next.id,
                activeImageUrl: `/files/${next.files[0]}`,
                compareMode: false,
              });
            }
          };
        })()}
        boards={boardsData?.items ?? []}
        upscaleAvailable={upscaleAvailable}
      />
    </div>
  );
}
