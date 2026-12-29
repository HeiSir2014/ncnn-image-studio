import { useEffect, useMemo, useRef, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  AlertTriangle,
  ArrowLeft,
  ArrowRight,
  AtSign,
  Bookmark,
  Check,
  ChevronDown,
  Clock,
  Copy,
  Crop,
  Dices,
  FileSearch,
  Globe,
  Heart,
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
import { api, resolveMediaUrl, resolveThumbUrl } from "../api/client";
import {
  isPresetAvailable,
  type GenerateRequestPayload,
  type HealthResponse,
  type HistoryRecord,
  type ParsedPngInfo,
  type StudioAssetRecord,
} from "../api/types";
import { AnchoredPopover } from "../components/AnchoredPopover";
import { CanvasEditorModal } from "../components/CanvasEditorModal";
import { HeroStage } from "../components/HeroStage";
import { LightboxModal } from "../components/LightboxModal";
import { LoraDrawerModal } from "../components/LoraDrawerModal";
import { PngInfoModal } from "../components/PngInfoModal";
import { RecipesModal } from "../components/RecipesModal";
import { SmartImage } from "../components/SmartImage";
import { ThumbnailHoverZoom } from "../components/ThumbnailHoverZoom";
import { computeWorkflowAdvice, getRefTagSyntax } from "../lib/advice";
import { VISUAL_PLAYBOOKS } from "../lib/playbooks";
import { SHOWCASE_GALLERY_ITEMS } from "../lib/showcaseGallery";
import {
  diffPromptClauses,
  estimatePromptMetrics,
  lintPromptSyntax,
  PROMPT_STYLE_CHIPS,
} from "../lib/promptTools";
import {
  clampDimensionsToPixelBudget,
  computeWorkbenchTrialClamp,
  getMaxAllowedImageTier,
  IMAGE_RESOLUTION_TABLE,
  isImageTierAllowed,
  isModelAllowedForTrial,
  useTrialPolicyStore,
} from "../lib/trialPolicy";
import { useQueueStore } from "../stores/queueStore";
import { showToast } from "../stores/toastStore";
import { useWorkbenchStore } from "../stores/workbenchStore";

interface WorkbenchPageProps {
  health?: HealthResponse;
  recentHistory: HistoryRecord[];
}

const ASPECT_RATIOS = ["16:9", "4:3", "1:1", "3:4", "9:16", "21:9", "3:2", "2:3"];
const RESOLUTIONS: Array<"512" | "1K" | "2K"> = ["512", "1K", "2K"];
const STUDIO_IMAGE_MIME = "application/x-studio-image-url";
const STUDIO_REF_REORDER_MIME = "application/x-studio-ref-index";

const RATIO_ICON_BOX: Record<string, [number, number]> = {
  "16:9": [18, 11],
  "4:3": [16, 12],
  "1:1": [13, 13],
  "3:4": [12, 16],
  "9:16": [11, 18],
  "21:9": [20, 9],
  "3:2": [17, 12],
  "2:3": [12, 17],
};

const RESOLUTION_TABLE = IMAGE_RESOLUTION_TABLE;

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
  const trialPolicy = useTrialPolicyStore((s) => s.policy);
  const maxRefImages = trialPolicy ? trialPolicy.maxRefImages : 10;

  const [loraDrawerOpen, setLoraDrawerOpen] = useState(false);
  const [recipesOpen, setRecipesOpen] = useState(false);
  const [pngInfoOpen, setPngInfoOpen] = useState(false);
  const [stageLightboxRecord, setStageLightboxRecord] = useState<HistoryRecord | null>(null);
  const [canvasEditorUrl, setCanvasEditorUrl] = useState<string | null>(null);
  const [canvasEditorRefId, setCanvasEditorRefId] = useState<string | null>(null);
  const [canvasEditorRefLabel, setCanvasEditorRefLabel] = useState<string | null>(null);
  const [canvasEditorOpen, setCanvasEditorOpen] = useState(false);
  const [mentionOpen, setMentionOpen] = useState(false);
  const [mentionQuery, setMentionQuery] = useState("");
  const [mobileFilmstripOpen, setMobileFilmstripOpen] = useState(false);
  const [pngInfoInitial, setPngInfoInitial] = useState<ParsedPngInfo | null>(null);
  const [promptHistoryOpen, setPromptHistoryOpen] = useState(false);
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [optimizing, setOptimizing] = useState(false);
  const [optimizeError, setOptimizeError] = useState<string | null>(null);
  const [uploadingRef, setUploadingRef] = useState(false);
  const [draggingRightPane, setDraggingRightPane] = useState(false);
  const [draggingPng, setDraggingPng] = useState(false);
  const [refDropActive, setRefDropActive] = useState(false);
  const [draggingRefIdx, setDraggingRefIdx] = useState<number | null>(null);
  const [showDiffDetail, setShowDiffDetail] = useState(true);
  const [playbooksOpen, setPlaybooksOpen] = useState(false);
  const [emptyFeedTab, setEmptyFeedTab] = useState<"inspire" | "graphic" | "recent">("inspire");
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

  // Keep persisted wb.model aligned with actual online presets from /health (and trial allowlist)
  useEffect(() => {
    if (presets.length === 0) return;
    const currentPreset = presets.find((p) => p.id === wb.model);
    if (!currentPreset || !isModelAllowedForTrial(currentPreset.id, trialPolicy)) {
      const preferred =
        presets.find((p) => isPresetAvailable(p) && isModelAllowedForTrial(p.id, trialPolicy)) ??
        presets.find((p) => isModelAllowedForTrial(p.id, trialPolicy)) ??
        presets[0];
      if (preferred && preferred.id !== wb.model) wb.patch({ model: preferred.id });
    }
  }, [presets, wb.model, trialPolicy]);

  // Proactively clamp workbench params to active trial policy so user never hits post-submit 403
  useEffect(() => {
    if (!trialPolicy) return;
    const clamp = computeWorkbenchTrialClamp(
      {
        aspectRatio: wb.aspectRatio,
        resolution: wb.resolution,
        useCustomSize: wb.useCustomSize,
        customWidth: wb.customWidth,
        customHeight: wb.customHeight,
        batch: wb.batch,
        srScale: wb.srScale,
        steps: wb.steps,
        refImagesCount: wb.refImages.length,
      },
      trialPolicy,
      activePreset?.defaultSteps
    );
    if (!clamp) return;
    const nextPatch: Parameters<typeof wb.patch>[0] = { ...clamp.patch };
    if (clamp.trimRefsTo !== undefined) {
      nextPatch.refImages = wb.refImages.slice(0, clamp.trimRefsTo);
    }
    wb.patch(nextPatch);
  }, [
    trialPolicy,
    activePreset?.defaultSteps,
    wb.aspectRatio,
    wb.resolution,
    wb.useCustomSize,
    wb.batch,
    wb.srScale,
    wb.steps,
    wb.refImages.length,
  ]);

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

  const refTagFor = getRefTagSyntax(activePreset?.id ?? wb.model, activePreset?.family);

  const applyAssetMention = (asset: StudioAssetRecord) => {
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

  const currentStageUrl =
    wb.stage.activeImageUrl || (activeRecord?.files[0] ? `/files/${activeRecord.files[0]}` : null);
  const isRunning = Boolean(queue.runningId);
  // Chat-UI dual state: keep main page centered on the flat composer until generating or viewing an image
  const hasStageContent = isRunning || Boolean(currentStageUrl);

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

  const supportsNegative = activePreset?.capabilities.supportsNegativePrompt ?? false;
  const supportsCfg = activePreset?.capabilities.supportsGuidanceScale ?? supportsNegative;
  const supportsLora = activePreset?.supportsRuntimeLora ?? true;
  const upscaleAvailable = Boolean(health?.upscaleAvailable ?? health?.cluster?.upscaleAvailable);
  const cutoutAvailable = Boolean(health?.cutoutAvailable ?? health?.cluster?.cutoutAvailable);
  const controlnetAvailable = Boolean(health?.controlnetAvailable ?? health?.cluster?.controlnetAvailable);

  const advancedActiveCount = useMemo(() => {
    let count = 0;
    if (wb.transparent) count += 1;
    if (wb.controlImageUrl) count += 1;
    if (wb.steps !== null) count += 1;
    if (supportsCfg && wb.cfg !== null) count += 1;
    if (wb.seed.trim()) count += 1;
    if (supportsNegative && wb.negativePrompt.trim()) count += 1;
    if (wb.outputFormat !== "png") count += 1;
    return count;
  }, [
    wb.transparent,
    wb.controlImageUrl,
    wb.steps,
    supportsCfg,
    wb.cfg,
    wb.seed,
    supportsNegative,
    wb.negativePrompt,
    wb.outputFormat,
  ]);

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
    if (trialPolicy) {
      const clamp = computeWorkbenchTrialClamp(
        {
          aspectRatio: wb.aspectRatio,
          resolution: wb.resolution,
          useCustomSize: wb.useCustomSize,
          customWidth: wb.customWidth,
          customHeight: wb.customHeight,
          batch: wb.batch,
          srScale: wb.srScale,
          steps: wb.steps,
          refImagesCount: wb.refImages.length,
        },
        trialPolicy,
        activePreset?.defaultSteps
      );
      if (clamp) {
        const nextPatch: Parameters<typeof wb.patch>[0] = { ...clamp.patch };
        if (clamp.trimRefsTo !== undefined) {
          nextPatch.refImages = wb.refImages.slice(0, clamp.trimRefsTo);
        }
        wb.patch(nextPatch);
        showToast(`公网试用已自动适配：${clamp.reasons.join("；")}`, "info", 3200);
        // Build payload with clamped values immediately so this click still submits cleanly
        const clampedState = useWorkbenchStore.getState();
        const cleanPrompt = clampedState.prompt.trim();
        if (!cleanPrompt) return;
        const seedNum = clampedState.seed.trim() ? Number(clampedState.seed.trim()) : undefined;
        const payload: GenerateRequestPayload = {
          model: activePreset?.id ?? clampedState.model,
          prompt: cleanPrompt,
          n: clampedState.batch,
          output_format: clampedState.outputFormat,
          response_format: "url",
          stream: true,
        };
        if (supportsNegative && clampedState.negativePrompt.trim()) {
          payload.negative_prompt = clampedState.negativePrompt.trim();
        }
        if (clampedState.useCustomSize) {
          payload.size = `${clampedState.customWidth}x${clampedState.customHeight}`;
        } else {
          payload.aspect_ratio = clampedState.aspectRatio;
          payload.resolution = clampedState.resolution;
        }
        if (clampedState.steps && clampedState.steps > 0) payload.steps = clampedState.steps;
        if (supportsCfg && clampedState.cfg && clampedState.cfg > 0) payload.guidance_scale = clampedState.cfg;
        if (seedNum && Number.isFinite(seedNum) && seedNum > 0) payload.seed = Math.trunc(seedNum);
        if (supportsLora && clampedState.loraPath) {
          payload.lora_path = clampedState.loraPath;
          payload.lora_scale = clampedState.loraScale;
        }
        if (upscaleAvailable && clampedState.srScale > 0) {
          payload.sr_scale = clampedState.srScale;
          payload.sr_creativity = clampedState.srCreativity;
        }
        if (clampedState.transparent) {
          payload.background = "transparent";
          if (payload.output_format === "jpeg") payload.output_format = "png";
        }
        if (clampedState.refImages.length > 0) {
          payload.images = clampedState.refImages.map((r) => r.url);
        }
        if (clampedState.controlImageUrl) {
          payload.control_image = clampedState.controlImageUrl;
          payload.control_scale = clampedState.controlScale;
        }
        if (clampedState.parentId) {
          payload.parent_id = clampedState.parentId;
        }
        wb.pushPromptHistory(clampedState.prompt);
        queue.enqueue(payload, cleanPrompt.slice(0, 46));
        return;
      }
      if (!isModelAllowedForTrial(activePreset?.id ?? wb.model, trialPolicy)) {
        showToast("当前模型未在公网试用中开放，请先切换可用模型", "warn", 2800);
        return;
      }
    }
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
    const remaining = Math.max(0, maxRefImages - wb.refImages.length);
    if (remaining === 0) {
      showToast(
        trialPolicy ? `公网试用最多支持 ${maxRefImages} 张参考图` : `参考图最多支持 ${maxRefImages} 张`,
        "warn"
      );
      return;
    }
    const list = Array.from(files).slice(0, remaining);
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

  // Global clipboard paste (Cmd+V / Ctrl+V) adds image directly into inline reference strip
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

  const startRightPaneResize = (startX: number) => {
    setDraggingRightPane(true);
    const startWidth = wb.rightPaneWidth;
    const onMove = (ev: PointerEvent) => {
      const dx = ev.clientX - startX;
      wb.patch({ rightPaneWidth: Math.max(220, Math.min(400, startWidth - dx)) });
    };
    const onUp = () => {
      setDraggingRightPane(false);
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
          if (wb.refImages.length >= maxRefImages) {
            showToast(
              trialPolicy ? `公网试用最多支持 ${maxRefImages} 张参考图` : `参考图最多支持 ${maxRefImages} 张`,
              "warn"
            );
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

    // 3. Local files dragged from Finder / Explorer (directly appended as refs)
    const files = Array.from(e.dataTransfer.files ?? []).filter(
      (f) => f.type.startsWith("image/") || /\.(png|jpe?g|webp|bmp|gif)$/i.test(f.name)
    );
    if (files.length > 0) {
      if (wb.refImages.length >= maxRefImages) {
        showToast(
          trialPolicy ? `公网试用最多支持 ${maxRefImages} 张参考图` : `参考图最多支持 ${maxRefImages} 张`,
          "warn"
        );
        return;
      }
      await handleUploadRefs(files);
      showToast(`已拖入 ${Math.min(files.length, maxRefImages - wb.refImages.length)} 张参考图`, "ok", 2000);
    }
  };

  const handleDropPngOnWorkbench = async (files: FileList) => {
    const imgFiles = Array.from(files).filter(
      (f) => f.type.startsWith("image/") || /\.(png|jpe?g|webp|bmp|gif)$/i.test(f.name)
    );
    if (imgFiles.length === 0) return;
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

  const activeQueueCount = queue.items.filter((x) => x.status === "queued" || x.status === "running").length;
  const activeRatioBox = RATIO_ICON_BOX[wb.aspectRatio] ?? [13, 13];
  const specLabel = wb.useCustomSize
    ? `${outW}×${outH}`
    : `${wb.resolution} · ${wb.aspectRatio}`;
  const loraShortName = activeLoraMeta?.name ?? (wb.loraPath ? wb.loraPath.replace(/\.safetensors$/i, "") : null);
  const actionableAdvice = useMemo(
    () => adviceList.filter((tip) => tip.tone !== "info" || Boolean(tip.actionLabel)),
    [adviceList]
  );

  // Unified Minimal Chat-UI Composer (inspired by clean 3-zone pill card: conditional top thumbs -> prompt -> minimal ghost bar + circular CTA)
  const renderComposerCard = (compact: boolean) => (
    <div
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
      className={`relative w-full rounded-[24px] transition-colors ${
        refDropActive
          ? "border-2 border-dashed border-[var(--accent)] bg-[var(--accent-soft)] shadow-xl"
          : "studio-composer-shell"
      }`}
    >
      {/* Hidden native file inputs for reference images & ControlNet */}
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
      <input
        ref={ctrlFileInputRef}
        type="file"
        accept="image/*"
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) void handleUploadControl(f);
          e.target.value = "";
        }}
      />

      {/* Floating popups for @资产 and 历史/收藏 anchored safely above composer */}
      {mentionOpen && (
        <div className="absolute inset-x-2 bottom-full z-30 mb-2.5 max-h-64 overflow-y-auto rounded-2xl border border-[var(--border-strong)] bg-[var(--bg-elevated)] p-2 shadow-2xl sm:inset-x-auto sm:left-3 sm:w-80">
          <div className="mb-1.5 flex items-center justify-between px-1.5 text-[11px] font-semibold text-[var(--ink-secondary)]">
            <span>选择角色 / 场景资产（自动挂载参考图）</span>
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
                className="flex w-full items-center gap-2 rounded-xl p-1.5 text-left hover:bg-[var(--bg-hover)]"
              >
                <img
                  src={resolveMediaUrl(a.imageUrl)}
                  alt={a.name}
                  className="h-9 w-9 shrink-0 rounded-lg object-cover"
                />
                <div className="min-w-0 flex-1">
                  <div className="truncate text-xs font-semibold text-[var(--ink-primary)]">@{a.name}</div>
                  <div className="truncate text-[11px] text-[var(--ink-muted)]">{a.promptSnippet || a.kind}</div>
                </div>
              </button>
            ))
          )}
        </div>
      )}

      {promptHistoryOpen && (
        <div className="absolute inset-x-2 bottom-full z-30 mb-2.5 max-h-64 overflow-y-auto rounded-2xl border border-[var(--border-strong)] bg-[var(--bg-elevated)] p-2 shadow-2xl sm:inset-x-auto sm:right-3 sm:w-96">
          <div className="mb-1.5 flex items-center justify-between px-1.5 text-[11px] font-semibold text-[var(--ink-secondary)]">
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
              <div key={item.id} className="flex items-start gap-2 rounded-xl px-2 py-1.5 hover:bg-[var(--bg-hover)]">
                <button
                  type="button"
                  onClick={() => wb.togglePromptFavorite(item.id)}
                  className={`mt-0.5 shrink-0 ${item.favorite ? "text-[var(--warn)]" : "text-[var(--ink-muted)]"}`}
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

      {/* ZONE 1: Conditional Attached Reference Thumbnails (Zero clutter when empty — mirrors Chat UI attachment bar) */}
      {(wb.refImages.length > 0 || wb.controlImageUrl || refDropActive) && (
        <div className="border-b border-[var(--border-hairline)] px-4 pb-2.5 pt-3">
          {wb.refImages.length === 0 && !wb.controlImageUrl && refDropActive ? (
            <div className="flex items-center gap-2 py-1 text-xs font-medium text-[var(--accent)]">
              <Upload className="h-4 w-4" />
              <span>松手即可添加到参考图（支持多张）</span>
            </div>
          ) : (
            <div className="no-scrollbar flex items-center gap-2.5 overflow-x-auto pt-1.5 pb-0.5">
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
                    className={`group flex shrink-0 flex-col items-center gap-1 transition-opacity ${
                      draggingRefIdx === idx ? "opacity-45" : ""
                    }`}
                  >
                    <div className="relative h-14 w-14 sm:h-16 sm:w-16">
                      <div className="h-full w-full overflow-hidden rounded-xl border border-[var(--border-strong)] bg-[var(--bg-surface)]">
                        <SmartImage
                          src={resolveThumbUrl(slot.url)}
                          fallbackSrc={resolveMediaUrl(slot.url)}
                          alt={slot.name}
                          onClick={() => {
                            setCanvasEditorUrl(slot.url);
                            setCanvasEditorRefId(slot.id);
                            setCanvasEditorRefLabel(tag);
                            setCanvasEditorOpen(true);
                          }}
                          title={`点击裁切/标注 ${tag}，拖动可调整参考图顺序`}
                          className="h-full w-full cursor-pointer object-cover"
                        />
                      </div>
                      {/* Floating circular close badge at top-right corner */}
                      <button
                        type="button"
                        onClick={() => wb.removeRefImage(slot.id)}
                        aria-label={`移除参考图 ${tag}`}
                        className="absolute -right-1.5 -top-1.5 z-10 inline-flex h-5 w-5 items-center justify-center rounded-full border border-[var(--border-strong)] bg-[var(--bg-panel)] text-[var(--ink-secondary)] shadow-sm transition-colors hover:border-[var(--danger)] hover:bg-[var(--danger)] hover:text-white"
                      >
                        <X className="h-3 w-3" />
                      </button>
                      {/* Clickable <imageN> tag badge */}
                      <button
                        type="button"
                        onClick={() => insertAtCursor(tag)}
                        title={`点击插入 ${tag} 到提示词`}
                        className="font-mono-num absolute bottom-0.5 left-0.5 rounded-md bg-black/80 px-1 py-0.5 text-[9px] text-white hover:bg-[var(--accent)]"
                      >
                        {tag}
                      </button>
                    </div>
                    {/* Clean tactile micro-toolbar below thumbnail: reorder & crop/annotate (always touch-accessible) */}
                    <div className="flex items-center gap-0.5">
                      {wb.refImages.length > 1 && (
                        <button
                          type="button"
                          disabled={idx === 0}
                          onClick={() => wb.moveRefImage(idx, idx - 1)}
                          aria-label={`左移 ${tag}`}
                          title="左移一位"
                          className="inline-flex h-5 w-5 items-center justify-center rounded text-[var(--ink-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink-primary)] disabled:opacity-25"
                        >
                          <ArrowLeft className="h-3 w-3" />
                        </button>
                      )}
                      <button
                        type="button"
                        onClick={() => {
                          setCanvasEditorUrl(slot.url);
                          setCanvasEditorRefId(slot.id);
                          setCanvasEditorRefLabel(tag);
                          setCanvasEditorOpen(true);
                        }}
                        aria-label={`裁切标注 ${tag}`}
                        title="裁切 / 人脸安全裁切 / 标注 / 导出"
                        className="inline-flex h-5 w-5 items-center justify-center rounded text-[var(--ink-muted)] hover:bg-[var(--accent-soft)] hover:text-[var(--accent)]"
                      >
                        <Crop className="h-3 w-3" />
                      </button>
                      {wb.refImages.length > 1 && (
                        <button
                          type="button"
                          disabled={idx === wb.refImages.length - 1}
                          onClick={() => wb.moveRefImage(idx, idx + 1)}
                          aria-label={`右移 ${tag}`}
                          title="右移一位"
                          className="inline-flex h-5 w-5 items-center justify-center rounded text-[var(--ink-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink-primary)] disabled:opacity-25"
                        >
                          <ArrowRight className="h-3 w-3" />
                        </button>
                      )}
                    </div>
                  </div>
                );
              })}

              {wb.refImages.length < maxRefImages && (
                <button
                  type="button"
                  disabled={uploadingRef}
                  onClick={() => refFileInputRef.current?.click()}
                  title={`继续添加参考图（最多 ${maxRefImages} 张${trialPolicy ? " · 试用上限" : ""}）`}
                  className="flex h-13 w-13 shrink-0 items-center justify-center rounded-xl border border-dashed border-[var(--border-strong)] bg-[var(--bg-surface)] text-[var(--ink-muted)] transition-colors hover:border-[var(--accent)] hover:text-[var(--accent)] disabled:opacity-40 sm:h-14 sm:w-14"
                >
                  <Plus className="h-4 w-4" />
                </button>
              )}

              {wb.controlImageUrl && (
                <div className="relative flex h-13 shrink-0 items-center gap-1.5 rounded-xl border border-[var(--accent-border)] bg-[var(--accent-soft)] p-1 pr-2.5 sm:h-14">
                  <img
                    src={resolveMediaUrl(wb.controlImageUrl)}
                    alt="ControlNet"
                    className="h-full aspect-square rounded-lg object-cover"
                  />
                  <div className="text-[10px] leading-tight">
                    <div className="font-semibold text-[var(--accent)]">控图</div>
                    <div className="font-mono-num text-[var(--ink-secondary)]">{wb.controlScale.toFixed(2)}</div>
                  </div>
                  <button
                    type="button"
                    onClick={() => wb.patch({ controlImageUrl: null })}
                    aria-label="移除控图"
                    className="absolute -right-1.5 -top-1.5 inline-flex h-5 w-5 items-center justify-center rounded-full border border-[var(--border-strong)] bg-[var(--bg-panel)] text-[var(--ink-secondary)] shadow-sm hover:border-[var(--danger)] hover:bg-[var(--danger)] hover:text-white"
                  >
                    <X className="h-3 w-3" />
                  </button>
                </div>
              )}

              {wb.refImages.length > 1 && (
                <button
                  type="button"
                  onClick={() => wb.clearRefImages()}
                  className="ml-auto shrink-0 rounded-lg px-2 py-1 text-[11px] text-[var(--ink-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--danger)]"
                >
                  清空全部
                </button>
              )}
            </div>
          )}
        </div>
      )}

      {/* ZONE 2: Clean, Spacious Prompt Input + Transient Banners Only */}
      <div className={compact ? "px-4 pb-1.5 pt-2.5" : "px-4 pb-2 pt-3.5"}>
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
                  className="inline-flex items-center gap-1 rounded-md border border-[var(--border-strong)] bg-[var(--bg-panel)] px-2 py-0.5 text-xs font-medium text-[var(--ink-primary)] hover:bg-[var(--bg-hover)]"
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
          <div className="mb-2 flex flex-wrap items-center gap-2 rounded-xl border border-[var(--warn)]/40 bg-[var(--warn-soft)] px-3 py-1.5 text-xs text-[var(--warn)]">
            <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
            {promptLintIssues.map((iss, i) => (
              <span key={i}>{iss.message}</span>
            ))}
          </div>
        )}

        {pasteNotice && (
          <div className="mb-2 rounded-xl border border-[var(--ok)]/40 bg-[var(--ok-soft)] px-3 py-1.5 text-xs text-[var(--ok)]">
            {pasteNotice}
          </div>
        )}

        {optimizeError && (
          <div className="mb-2 rounded-xl border border-[var(--danger)]/40 bg-[var(--danger-soft)] px-3 py-1.5 text-xs text-[var(--danger)]">
            AI 润色失败：{optimizeError}
          </div>
        )}

        <label htmlFor="wb-prompt-input" className="sr-only">
          正向提示词 Prompt
        </label>
        <textarea
          id="wb-prompt-input"
          ref={promptTextareaRef}
          rows={compact ? 2 : 3}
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
          placeholder="描述你想创作的画面，输入 @ 引用资产，拖入或粘贴图片参考…"
          className={`${
            compact ? "studio-prompt-input--compact" : "studio-prompt-input"
          } resize-none border-0 bg-transparent px-0 py-0.5 text-[15px] leading-relaxed text-[var(--ink-primary)] placeholder:text-[var(--ink-muted)] outline-none`}
        />

        {/* Quick <imageN> insert pills + subtle char count/clear (only shown when user has refs or prompt text) */}
        {(wb.refImages.length > 0 || wb.prompt.length > 0) && (
          <div className="mt-1 flex flex-wrap items-center justify-between gap-1.5">
            <div className="no-scrollbar flex min-w-0 flex-1 items-center gap-1 overflow-x-auto">
              {wb.refImages.map((slot, idx) => {
                const tag = refTagFor(idx + 1);
                return (
                  <button
                    key={slot.id}
                    type="button"
                    onClick={() => insertAtCursor(tag)}
                    className="font-mono-num shrink-0 whitespace-nowrap rounded-full bg-[var(--accent-soft)] px-2 py-0.5 text-[11px] font-medium text-[var(--accent)] hover:bg-[var(--accent)] hover:text-white"
                  >
                    + {tag}
                  </button>
                );
              })}
            </div>
            {wb.prompt.length > 0 && (
              <div className="flex shrink-0 items-center gap-2 text-[11px] text-[var(--ink-muted)]">
                <span
                  className={`font-mono-num ${
                    promptMetrics.zone === "sweet"
                      ? "text-[var(--ok)]"
                      : promptMetrics.zone === "long"
                        ? "text-[var(--warn)]"
                        : "text-[var(--ink-muted)]"
                  }`}
                  title={promptMetrics.zoneLabel}
                >
                  {promptMetrics.chars} 字
                </span>
                <button
                  type="button"
                  onClick={() => wb.clearDraft()}
                  className="hover:text-[var(--danger)]"
                >
                  清空
                </button>
              </div>
            )}
          </div>
        )}
      </div>

      {/* INLINE LORA STRENGTH BAR (Only shown when a LoRA is active) */}
      {supportsLora && wb.loraPath && (
        <div className="mx-3.5 mb-2 flex flex-wrap items-center gap-3 rounded-xl bg-[var(--accent-soft)] px-3 py-1.5 text-xs">
          <span className="font-medium text-[var(--accent)]">LoRA · {loraShortName}</span>
          <div className="flex min-w-[130px] flex-1 items-center gap-2">
            <input
              type="range"
              min={0.1}
              max={1.5}
              step={0.05}
              value={wb.loraScale}
              aria-label="LoRA 强度"
              onChange={(e) => wb.patch({ loraScale: Number(e.target.value) })}
              className="studio-range max-w-[170px]"
            />
            <span className="font-mono-num text-[11px] font-semibold text-[var(--accent)]">
              {wb.loraScale.toFixed(2)}
            </span>
          </div>
          <div className="flex items-center gap-1">
            <button
              type="button"
              onClick={() => setLoraDrawerOpen(true)}
              className="rounded-lg px-2 py-0.5 text-[11px] font-medium text-[var(--accent)] hover:bg-[var(--bg-panel)]"
            >
              更换
            </button>
            <button
              type="button"
              onClick={() => wb.patch({ loraPath: null })}
              aria-label="移除 LoRA"
              className="rounded-lg p-1 text-[var(--ink-secondary)] hover:text-[var(--danger)]"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      )}

      {/* ACTIONABLE ADVICE BANNERS ONLY (Warnings or 1-click fixes — zero static info clutter) */}
      {actionableAdvice.length > 0 && (
        <div className="mx-3.5 mb-2 space-y-1.5">
          {actionableAdvice.map((tip) => (
            <div
              key={tip.id}
              className={`flex flex-wrap items-center justify-between gap-2 rounded-xl border px-3 py-1.5 text-[11px] leading-snug ${
                tip.tone === "warn"
                  ? "border-[var(--warn)]/40 bg-[var(--warn-soft)]"
                  : "border-[var(--accent-border)] bg-[var(--accent-soft)]"
              }`}
            >
              <div className="flex min-w-0 flex-1 items-start gap-1.5">
                {tip.tone === "warn" ? (
                  <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[var(--warn)]" />
                ) : (
                  <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[var(--accent)]" />
                )}
                <p className="min-w-0 flex-1 text-[var(--ink-secondary)]">
                  <strong className="mr-1.5 font-semibold text-[var(--ink-primary)]">{tip.title}</strong>
                  <span>{tip.detail}</span>
                </p>
              </div>
              {tip.actionLabel && tip.actionPatch && (
                <button
                  type="button"
                  onClick={() => wb.patch(tip.actionPatch!)}
                  className="shrink-0 rounded-md bg-[var(--accent)] px-2 py-0.5 text-[10px] font-medium text-white hover:bg-[var(--accent-hover)]"
                >
                  {tip.actionLabel}
                </button>
              )}
            </div>
          ))}
        </div>
      )}

      {/* COLLAPSIBLE INLINE ADVANCED PARAMETERS DRAWER */}
      {advancedOpen && (
        <div className="mx-3.5 mb-2.5 space-y-3 rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3">
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
            <div className="space-y-1">
              <div className="flex items-center justify-between text-[11px] text-[var(--ink-secondary)]">
                <label htmlFor="wb-seed-input">随机种子 Seed</label>
                <div className="flex items-center gap-1.5">
                  {activeRecord?.seed != null && activeRecord.seed > 0 && (
                    <button
                      type="button"
                      onClick={() => wb.patch({ seed: String(activeRecord.seed) })}
                      className="inline-flex items-center gap-0.5 text-[var(--ink-secondary)] hover:text-[var(--accent)]"
                    >
                      <RotateCcw className="h-3 w-3" />
                      当前
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => wb.patch({ seed: "" })}
                    className="inline-flex items-center gap-0.5 text-[var(--accent)] hover:underline"
                  >
                    <Dices className="h-3 w-3" />
                    随机
                  </button>
                </div>
              </div>
              <input
                id="wb-seed-input"
                type="text"
                value={wb.seed}
                onChange={(e) => wb.patch({ seed: e.target.value.replace(/[^\d]/g, "") })}
                placeholder="自动随机"
                className="font-mono-num w-full rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-panel)] px-2.5 py-1.5 text-xs text-[var(--ink-primary)] outline-none focus:border-[var(--accent)]"
              />
            </div>

            <label className="space-y-1 text-[11px] text-[var(--ink-secondary)]">
              <span>
                推理步数 (默认 {activePreset?.defaultSteps ?? 8}
                {trialPolicy ? ` · 试用上限 ${activePreset?.defaultSteps ?? 8}` : ""})
              </span>
              <input
                type="number"
                min={1}
                max={trialPolicy ? (activePreset?.defaultSteps ?? 8) : 60}
                value={wb.steps ?? ""}
                placeholder={String(activePreset?.defaultSteps ?? 8)}
                onChange={(e) => {
                  if (!e.target.value) {
                    wb.patch({ steps: null });
                    return;
                  }
                  const raw = Number(e.target.value);
                  const maxSteps = trialPolicy ? (activePreset?.defaultSteps ?? 8) : 60;
                  wb.patch({ steps: Math.max(1, Math.min(maxSteps, raw)) });
                }}
                className="font-mono-num w-full rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-panel)] px-2.5 py-1.5 text-xs text-[var(--ink-primary)] outline-none focus:border-[var(--accent)]"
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
                  className="font-mono-num w-full rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-panel)] px-2.5 py-1.5 text-xs text-[var(--ink-primary)] outline-none focus:border-[var(--accent)]"
                />
              </label>
            )}

            <label className="space-y-1 text-[11px] text-[var(--ink-secondary)]">
              <span>输出格式</span>
              <select
                value={wb.outputFormat}
                onChange={(e) => wb.patch({ outputFormat: e.target.value as "png" | "jpeg" | "webp" })}
                className="font-mono-num w-full rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-panel)] px-2.5 py-1.5 text-xs text-[var(--ink-primary)] outline-none focus:border-[var(--accent)]"
              >
                <option value="png">PNG (含配方元数据)</option>
                <option value="webp">WebP</option>
                <option value="jpeg">JPEG</option>
              </select>
            </label>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <label className="inline-flex cursor-pointer items-center gap-2 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-panel)] px-3 py-1.5 text-xs text-[var(--ink-primary)]">
              <input
                type="checkbox"
                checked={wb.transparent}
                onChange={(e) => wb.patch({ transparent: e.target.checked })}
                className="h-3.5 w-3.5 accent-[var(--accent)]"
              />
              <span>原生透明背景 (RGBA PNG)</span>
            </label>

            {controlnetAvailable && (
              <div className="flex flex-wrap items-center gap-2 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-panel)] px-3 py-1.5 text-xs">
                <span className="font-medium text-[var(--ink-secondary)]">ControlNet 控图</span>
                {wb.controlImageUrl ? (
                  <>
                    <input
                      type="range"
                      min={0.1}
                      max={2}
                      step={0.05}
                      value={wb.controlScale}
                      aria-label="ControlNet 控制强度"
                      onChange={(e) => wb.patch({ controlScale: Number(e.target.value) })}
                      className="studio-range w-24"
                    />
                    <span className="font-mono-num text-[11px] text-[var(--accent)]">
                      {wb.controlScale.toFixed(2)}
                    </span>
                    <button
                      type="button"
                      onClick={() => wb.patch({ controlImageUrl: null })}
                      className="text-[11px] text-[var(--danger)] hover:underline"
                    >
                      移除
                    </button>
                  </>
                ) : (
                  <button
                    type="button"
                    onClick={() => ctrlFileInputRef.current?.click()}
                    className="font-medium text-[var(--accent)] hover:underline"
                  >
                    上传白模 / 线稿 / 深度图
                  </button>
                )}
              </div>
            )}
          </div>

          {supportsNegative && (
            <label className="block space-y-1 text-[11px] text-[var(--ink-secondary)]">
              <span>负向提示词 (Negative Prompt)</span>
              <textarea
                rows={2}
                value={wb.negativePrompt}
                onChange={(e) => wb.patch({ negativePrompt: e.target.value })}
                placeholder="不想出现的元素，仅非蒸馏 Base 模型生效…"
                className="w-full rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-2 text-xs text-[var(--ink-primary)] outline-none focus:border-[var(--accent)]"
              />
            </label>
          )}
        </div>
      )}

      {/* ZONE 3: Minimal Ghost Bottom Bar + Signature Circular Submit Button (2 balanced rows on phone, 1 unified row on >= sm) */}
      <div className="flex flex-col gap-1 px-2.5 pb-2.5 pt-1 sm:flex-row sm:flex-wrap sm:items-center sm:justify-between sm:gap-1.5 sm:px-3">
        {/* Left Ghost Controls: + Upload · ✦ Model ⌄ · Spec ⌄ · LoRA · SR ⌄ · Advanced */}
        <div className="no-scrollbar flex min-w-0 flex-nowrap items-center gap-0.5 overflow-x-auto sm:flex-1 sm:flex-wrap sm:gap-1 sm:overflow-visible">
          {/* 1-tap + Add Reference Image */}
          <button
            type="button"
            disabled={uploadingRef || wb.refImages.length >= maxRefImages}
            onClick={() => refFileInputRef.current?.click()}
            aria-label="添加参考图"
            title={`添加参考图（最多 ${maxRefImages} 张${trialPolicy ? " · 试用上限" : ""}，支持拖拽或 ⌘V 粘贴）`}
            className="inline-flex h-9 w-9 shrink-0 items-center justify-center rounded-full text-[var(--ink-secondary)] transition-colors hover:bg-[var(--bg-hover)] hover:text-[var(--ink-primary)] disabled:opacity-40"
          >
            <Plus className="h-4.5 w-4.5" />
          </button>

          {/* Clean Borderless Model Picker Trigger (✦ Model Name ⌄) */}
          <AnchoredPopover
            placement={compact ? "top" : "bottom"}
            align="start"
            ariaLabel="选择生成模型"
            panelClassName="w-[min(92vw,320px)] p-1.5"
            renderTrigger={({ id, open, triggerRef }) => (
              <button
                ref={triggerRef}
                type="button"
                popoverTarget={id}
                aria-controls={id}
                aria-expanded={open}
                title={activePreset?.label ?? wb.model}
                className={`inline-flex h-9 max-w-[145px] shrink-0 items-center gap-1 rounded-full px-2 text-xs font-medium transition-colors sm:max-w-[235px] sm:gap-1.5 sm:px-2.5 ${
                  open
                    ? "bg-[var(--bg-hover)] text-[var(--ink-primary)]"
                    : "text-[var(--ink-primary)] hover:bg-[var(--bg-hover)]"
                }`}
              >
                <Sparkles
                  className={`h-3.5 w-3.5 shrink-0 ${
                    isPresetAvailable(activePreset) ? "text-[var(--accent)]" : "text-[var(--warn)]"
                  }`}
                />
                <span className="truncate">{activePreset?.label ?? wb.model}</span>
                <ChevronDown
                  className={`h-3.5 w-3.5 shrink-0 text-[var(--ink-muted)] transition-transform ${open ? "rotate-180" : ""}`}
                />
              </button>
            )}
          >
            {({ close }) => (
              <div className="space-y-0.5">
                <div className="px-2.5 py-1 text-[10px] font-semibold tracking-wide text-[var(--ink-muted)]">
                  选择生图模型
                </div>
                {presets.length === 0 ? (
                  <div className="px-2.5 py-2 text-xs text-[var(--ink-muted)]">{wb.model}</div>
                ) : (
                  presets.map((p) => {
                    const selected = p.id === wb.model;
                    const trialAllowed = isModelAllowedForTrial(p.id, trialPolicy);
                    return (
                      <button
                        key={p.id}
                        type="button"
                        disabled={!trialAllowed}
                        title={trialAllowed ? undefined : "公网试用模式暂未开放该模型"}
                        onClick={() => {
                          if (!trialAllowed) return;
                          wb.patch({ model: p.id });
                          close();
                        }}
                        className={`flex w-full items-center gap-2.5 rounded-xl px-2.5 py-2 text-left transition-colors disabled:cursor-not-allowed disabled:opacity-45 ${
                          selected
                            ? "bg-[var(--accent-soft)] text-[var(--accent)]"
                            : "text-[var(--ink-primary)] hover:bg-[var(--bg-hover)]"
                        }`}
                      >
                        <span
                          className={`h-2 w-2 shrink-0 rounded-full ${
                            !trialAllowed
                              ? "bg-[var(--ink-muted)]/35"
                              : isPresetAvailable(p)
                                ? "bg-[var(--ok)]"
                                : "bg-[var(--ink-muted)]/40"
                          }`}
                        />
                        <div className="min-w-0 flex-1">
                          <div className="flex items-center gap-1.5">
                            <span className="truncate text-xs font-medium">{p.label}</span>
                            {!trialAllowed && (
                              <span className="shrink-0 rounded bg-[var(--bg-surface)] px-1 py-0.5 text-[10px] text-[var(--ink-muted)]">
                                试用未开放
                              </span>
                            )}
                          </div>
                          <div className="font-mono-num truncate text-[10px] text-[var(--ink-muted)]">
                            {typeof p.onlineWorkers === "number"
                              ? p.onlineWorkers > 0
                                ? `${p.onlineWorkers} 节点在线`
                                : "当前离线"
                              : isPresetAvailable(p)
                                ? "在线可用"
                                : "暂不可用"}{" "}
                            · 默认 {p.defaultSteps} 步
                          </div>
                        </div>
                        {selected && <Check className="h-3.5 w-3.5 shrink-0 text-[var(--accent)]" />}
                      </button>
                    );
                  })
                )}
              </div>
            )}
          </AnchoredPopover>

          {/* Clean Ghost Spec Capsule (1K · 3:4 ⌄) */}
          <AnchoredPopover
            placement={compact ? "top" : "bottom"}
            align="start"
            ariaLabel="画幅比例、分辨率与批次设置"
            panelClassName="w-[min(92vw,340px)] p-3.5"
            renderTrigger={({ id, open, triggerRef }) => (
              <button
                ref={triggerRef}
                type="button"
                popoverTarget={id}
                aria-controls={id}
                aria-expanded={open}
                title={`输出尺寸 ${outW}×${outH}${wb.srScale > 1 ? ` → 超分后 ${outW * wb.srScale}×${outH * wb.srScale}` : ""}`}
                className={`inline-flex h-9 shrink-0 items-center gap-1 rounded-full px-2 text-xs font-medium transition-colors sm:gap-1.5 sm:px-2.5 ${
                  open
                    ? "bg-[var(--bg-hover)] text-[var(--ink-primary)]"
                    : "text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink-primary)]"
                }`}
              >
                <span
                  aria-hidden="true"
                  className="inline-block shrink-0 rounded-[2px] border border-current opacity-75"
                  style={{
                    width: `${Math.round(activeRatioBox[0] * 0.65)}px`,
                    height: `${Math.round(activeRatioBox[1] * 0.65)}px`,
                  }}
                />
                <span className="font-mono-num whitespace-nowrap">{specLabel}</span>
                {wb.batch > 1 && (
                  <span className="font-mono-num rounded-full bg-[var(--accent-soft)] px-1.5 text-[10px] font-semibold text-[var(--accent)]">
                    ×{wb.batch}
                  </span>
                )}
                <ChevronDown className={`h-3 w-3 opacity-65 transition-transform ${open ? "rotate-180" : ""}`} />
              </button>
            )}
          >
            {({ close }) => {
              const customOverTrialLimit = Boolean(
                trialPolicy && wb.useCustomSize && wb.customWidth * wb.customHeight > trialPolicy.maxImagePixels
              );
              const clampedPreview =
                trialPolicy && customOverTrialLimit
                  ? clampDimensionsToPixelBudget(wb.customWidth, wb.customHeight, trialPolicy.maxImagePixels, 32)
                  : null;
              return (
              <div className="space-y-3.5">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold text-[var(--ink-primary)]">画幅与分辨率</span>
                  <span className="font-mono-num rounded bg-[var(--bg-surface)] px-2 py-0.5 text-[11px] text-[var(--accent)]">
                    {outW} × {outH}
                    {wb.srScale > 1 ? ` → ${outW * wb.srScale}×${outH * wb.srScale}` : ""}
                  </span>
                </div>

                {trialPolicy && (
                  <div className="rounded-lg border border-[var(--accent-border)] bg-[var(--accent-soft)] px-2.5 py-1.5 text-[11px] leading-snug text-[var(--ink-primary)]">
                    公网试用上限：单张最高 <strong>1K</strong>（≤ {Math.round(trialPolicy.maxImagePixels / 10000) / 100}MP）· 单次 1 张
                  </div>
                )}

                <div className="space-y-1.5">
                  <div className="flex items-center justify-between text-[11px] font-medium text-[var(--ink-secondary)]">
                    <span>分辨率档位</span>
                    {trialPolicy && <span className="text-[10px] text-[var(--ink-muted)]">2K 仅正式密钥可用</span>}
                  </div>
                  <div className="ui-segmented w-full grid-cols-4">
                    {RESOLUTIONS.map((tier) => {
                      const active = !wb.useCustomSize && wb.resolution === tier;
                      const allowed = isImageTierAllowed(tier, wb.aspectRatio, trialPolicy);
                      return (
                        <button
                          key={tier}
                          type="button"
                          disabled={!allowed}
                          aria-pressed={active}
                          data-active={active ? "true" : "false"}
                          data-tone="accent"
                          title={allowed ? undefined : "公网试用最高支持 1K 分辨率（可配合 ×2 超分获得高清图）"}
                          onClick={() => {
                            if (!allowed) return;
                            wb.patch({ useCustomSize: false, resolution: tier });
                          }}
                          className="ui-segmented-item font-mono-num"
                        >
                          {tier === "512" ? "512 极速" : tier}
                        </button>
                      );
                    })}
                    <button
                      type="button"
                      aria-pressed={wb.useCustomSize}
                      data-active={wb.useCustomSize ? "true" : "false"}
                      data-tone="accent"
                      onClick={() => wb.patch({ useCustomSize: true })}
                      className="ui-segmented-item"
                    >
                      自定义
                    </button>
                  </div>
                </div>

                {wb.useCustomSize ? (
                  <div className="space-y-2">
                    <div className="grid grid-cols-2 gap-2">
                      <label className="space-y-1 text-[11px] text-[var(--ink-secondary)]">
                        <span>宽度 W</span>
                        <input
                          type="number"
                          min={256}
                          max={trialPolicy ? 1536 : 2048}
                          step={32}
                          value={wb.customWidth}
                          onChange={(e) => wb.patch({ customWidth: Number(e.target.value) || 1024 })}
                          className="font-mono-num w-full rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-xs text-[var(--ink-primary)]"
                        />
                      </label>
                      <label className="space-y-1 text-[11px] text-[var(--ink-secondary)]">
                        <span>高度 H</span>
                        <input
                          type="number"
                          min={256}
                          max={trialPolicy ? 1536 : 2048}
                          step={32}
                          value={wb.customHeight}
                          onChange={(e) => wb.patch({ customHeight: Number(e.target.value) || 1024 })}
                          className="font-mono-num w-full rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-xs text-[var(--ink-primary)]"
                        />
                      </label>
                    </div>
                    {customOverTrialLimit && clampedPreview && (
                      <div className="flex items-center justify-between gap-2 rounded-lg border border-[var(--warn)]/45 bg-[var(--warn-soft)] px-2.5 py-1.5 text-[11px] text-[var(--ink-primary)]">
                        <span>超出试用 1K 像素上限</span>
                        <button
                          type="button"
                          onClick={() => wb.patch({ customWidth: clampedPreview[0], customHeight: clampedPreview[1] })}
                          className="shrink-0 whitespace-nowrap rounded-md bg-[var(--accent)] px-2 py-0.5 text-[10px] font-medium text-white hover:bg-[var(--accent-hover)]"
                        >
                          适配为 {clampedPreview[0]}×{clampedPreview[1]}
                        </button>
                      </div>
                    )}
                  </div>
                ) : (
                  <div className="space-y-1.5">
                    <div className="text-[11px] font-medium text-[var(--ink-secondary)]">宽高比</div>
                    <div className="grid grid-cols-4 gap-1.5">
                      {ASPECT_RATIOS.map((r) => {
                        const [rw, rh] = RATIO_ICON_BOX[r] ?? [14, 14];
                        const active = wb.aspectRatio === r;
                        return (
                          <button
                            key={r}
                            type="button"
                            onClick={() => wb.patch({ aspectRatio: r })}
                            className={`flex flex-col items-center justify-center gap-1 rounded-lg border py-2 text-[11px] font-medium transition-colors ${
                              active
                                ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                                : "border-[var(--border-hairline)] bg-[var(--bg-panel)] text-[var(--ink-secondary)] hover:border-[var(--border-strong)] hover:bg-[var(--bg-surface)] hover:text-[var(--ink-primary)]"
                            }`}
                          >
                            <span className="flex h-5 items-center justify-center">
                              <span
                                aria-hidden="true"
                                className="rounded-[2px] border border-current"
                                style={{ width: `${rw}px`, height: `${rh}px` }}
                              />
                            </span>
                            <span className="font-mono-num">{r}</span>
                          </button>
                        );
                      })}
                    </div>
                  </div>
                )}

                <div className="space-y-1.5">
                  <div className="flex items-center justify-between text-[11px] font-medium text-[var(--ink-secondary)]">
                    <span>单次生成张数 (Batch)</span>
                    {trialPolicy && <span className="text-[10px] text-[var(--ink-muted)]">试用模式仅支持单张</span>}
                  </div>
                  <div className="ui-segmented w-full grid-cols-4">
                    {[1, 2, 3, 4].map((n) => {
                      const batchAllowed = !trialPolicy || n === 1;
                      const active = wb.batch === n;
                      return (
                        <button
                          key={n}
                          type="button"
                          disabled={!batchAllowed}
                          aria-pressed={active}
                          data-active={active ? "true" : "false"}
                          data-tone="accent"
                          title={batchAllowed ? undefined : "公网试用单次仅支持生成 1 张"}
                          onClick={() => {
                            if (!batchAllowed) return;
                            wb.patch({ batch: n });
                          }}
                          className="ui-segmented-item font-mono-num"
                        >
                          {n} 张
                        </button>
                      );
                    })}
                  </div>
                </div>

                <div className="flex justify-end border-t border-[var(--border-hairline)] pt-2">
                  <button
                    type="button"
                    onClick={() => {
                      if (customOverTrialLimit && clampedPreview) {
                        wb.patch({ customWidth: clampedPreview[0], customHeight: clampedPreview[1] });
                      }
                      close();
                    }}
                    className="ui-btn ui-btn-primary ui-btn-sm"
                  >
                    完成
                  </button>
                </div>
              </div>
              );
            }}
          </AnchoredPopover>

          {/* Clean Ghost LoRA Trigger */}
          {supportsLora && (
            <button
              type="button"
              onClick={() => setLoraDrawerOpen(true)}
              className={`inline-flex h-9 max-w-[140px] items-center gap-1 rounded-full px-2.5 text-xs font-medium transition-colors ${
                wb.loraPath
                  ? "bg-[var(--accent-soft)] text-[var(--accent)]"
                  : "text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink-primary)]"
              }`}
            >
              <span className="truncate">{loraShortName ? `LoRA · ${loraShortName}` : "LoRA"}</span>
            </button>
          )}

          {/* Clean Ghost Kandinsky-SR Trigger */}
          <AnchoredPopover
            placement={compact ? "top" : "bottom"}
            align="start"
            ariaLabel="Kandinsky-SR 自动超分设置"
            panelClassName="w-[min(92vw,310px)] p-3.5"
            renderTrigger={({ id, open, triggerRef }) => (
              <button
                ref={triggerRef}
                type="button"
                popoverTarget={id}
                aria-controls={id}
                aria-expanded={open}
                className={`inline-flex h-9 items-center gap-1 rounded-full px-2.5 text-xs font-medium transition-colors ${
                  wb.srScale > 0
                    ? "bg-[var(--accent-soft)] text-[var(--accent)]"
                    : open
                      ? "bg-[var(--bg-hover)] text-[var(--ink-primary)]"
                      : "text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink-primary)]"
                }`}
              >
                <Layers className="h-3.5 w-3.5 shrink-0" />
                <span className="font-mono-num whitespace-nowrap">
                  {wb.srScale === 0 ? "超分" : `×${wb.srScale}`}
                </span>
              </button>
            )}
          >
            {({ close }) => (
              <div className="space-y-3">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold text-[var(--ink-primary)]">Kandinsky-SR 2B 自动超分</span>
                  {!upscaleAvailable && <span className="text-[10px] text-[var(--warn)]">超分节点离线</span>}
                </div>

                <div className="ui-segmented w-full grid-cols-4">
                  {([0, 1, 2, 4] as const).map((sc) => {
                    const srTrialDisabled = Boolean(trialPolicy && sc > 2);
                    const disabled = (sc > 0 && !upscaleAvailable) || srTrialDisabled;
                    const active = wb.srScale === sc;
                    return (
                      <button
                        key={sc}
                        type="button"
                        disabled={disabled}
                        aria-pressed={active}
                        data-active={active ? "true" : "false"}
                        data-tone="accent"
                        title={srTrialDisabled ? "公网试用最高支持 ×2 超分" : undefined}
                        onClick={() => {
                          if (disabled) return;
                          wb.patch({ srScale: sc });
                        }}
                        className="ui-segmented-item font-mono-num"
                      >
                        {sc === 0 ? "关闭" : `×${sc}`}
                      </button>
                    );
                  })}
                </div>
                {trialPolicy && (
                  <p className="text-[10px] text-[var(--ink-muted)]">
                    公网试用支持 ×1 精修 / ×2 超清（与生图连跑共消耗 2 点）。
                  </p>
                )}

                {wb.srScale > 0 && (
                  <div className="space-y-2 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2.5">
                    <div className="flex items-center justify-between text-[11px]">
                      <span className="text-[var(--ink-secondary)]">重绘强度 (Creativity)</span>
                      <span className="font-mono-num font-semibold text-[var(--accent)]">
                        {wb.srCreativity} / 8
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={8}
                      step={1}
                      value={wb.srCreativity}
                      aria-label="超分重绘强度"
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
                          className={`rounded-md border py-1 text-[10px] font-medium ${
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

                <p className="text-[11px] leading-relaxed text-[var(--ink-muted)]">
                  ×1 原尺寸精修皮肤/发丝质感；×2 无缝两倍超清（输出 {outW * Math.max(1, wb.srScale)}×
                  {outH * Math.max(1, wb.srScale)}）。
                </p>

                <div className="flex justify-end border-t border-[var(--border-hairline)] pt-2">
                  <button
                    type="button"
                    onClick={close}
                    className="ui-btn ui-btn-primary ui-btn-sm"
                  >
                    完成
                  </button>
                </div>
              </div>
            )}
          </AnchoredPopover>

          {/* Clean Ghost Advanced Parameters Toggle */}
          <button
            type="button"
            aria-expanded={advancedOpen}
            onClick={() => setAdvancedOpen((o) => !o)}
            title="高级参数（Seed / 步数 / ControlNet / 透明背景 / 负向词）"
            className={`relative inline-flex h-9 items-center gap-1 rounded-full px-2.5 text-xs font-medium transition-colors ${
              advancedOpen || advancedActiveCount > 0
                ? "bg-[var(--accent-soft)] text-[var(--accent)]"
                : "text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink-primary)]"
            }`}
          >
            <SlidersHorizontal className="h-3.5 w-3.5" />
            <span className="hidden sm:inline">高级</span>
            {advancedActiveCount > 0 && (
              <span className="font-mono-num rounded-full bg-[var(--accent)] px-1.5 text-[10px] font-semibold text-white">
                {advancedActiveCount}
              </span>
            )}
          </button>
        </div>

        {/* Right Ghost Utilities + Signature Circular Primary Send Button */}
        <div className="flex w-full shrink-0 items-center justify-between gap-1 border-t border-[var(--border-hairline)]/60 pt-1 sm:ml-auto sm:w-auto sm:justify-end sm:border-t-0 sm:pt-0">
          <div className="flex items-center gap-0.5 sm:gap-1">
          <button
            type="button"
            aria-expanded={mentionOpen}
            onClick={() => {
              setPromptHistoryOpen(false);
              setMentionOpen((o) => !o);
            }}
            aria-label="引用角色或场景资产"
            title={`引用角色/场景资产 (${studioAssets.length})`}
            className={`inline-flex h-9 w-9 items-center justify-center rounded-full transition-colors ${
              mentionOpen
                ? "bg-[var(--accent-soft)] text-[var(--accent)]"
                : "text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink-primary)]"
            }`}
          >
            <AtSign className="h-4 w-4" />
          </button>

          <button
            type="button"
            aria-expanded={promptHistoryOpen}
            onClick={() => {
              setMentionOpen(false);
              setPromptHistoryOpen((o) => !o);
            }}
            aria-label="历史提示词与收藏"
            title={`历史提示词与收藏 (${wb.promptHistory.length})`}
            className={`inline-flex h-9 w-9 items-center justify-center rounded-full transition-colors ${
              promptHistoryOpen
                ? "bg-[var(--accent-soft)] text-[var(--accent)]"
                : "text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink-primary)]"
            }`}
          >
            <Clock className="h-4 w-4" />
          </button>

          {health?.deepseekConfigured && (
            <button
              type="button"
              aria-pressed={webSearch}
              onClick={() => setWebSearch((v) => !v)}
              aria-label="AI 润色联网常识开关"
              title={webSearch ? "联网常识：已开启（点击关闭）" : "联网常识：已关闭（点击开启）"}
              className={`hidden h-9 w-9 items-center justify-center rounded-full transition-colors sm:inline-flex ${
                webSearch
                  ? "text-[var(--accent)] hover:bg-[var(--accent-soft)]"
                  : "text-[var(--ink-muted)] hover:bg-[var(--bg-hover)]"
              }`}
            >
              <Globe className="h-4 w-4" />
            </button>
          )}

          <button
            type="button"
            disabled={!wb.prompt.trim() || optimizing || !health?.deepseekConfigured}
            onClick={() => void handleOptimizePrompt()}
            title={
              health?.deepseekConfigured
                ? `DeepSeek AI 润色${webSearch ? "（已开启联网常识）" : ""}`
                : "请先在设置中配置 DeepSeek API Key"
            }
            className="inline-flex h-9 items-center gap-1 rounded-full px-2.5 text-xs font-medium text-[var(--ink-secondary)] transition-colors hover:bg-[var(--bg-hover)] hover:text-[var(--accent)] disabled:opacity-35"
          >
            <Wand2 className={`h-4 w-4 ${optimizing ? "animate-spin text-[var(--accent)]" : ""}`} />
            <span>{optimizing ? "润色中" : "润色"}</span>
          </button>
          </div>

          {/* Signature Circular Send / Generate Button (mirrors Chat UI primary → button) */}
          <button
            type="button"
            disabled={!wb.prompt.trim()}
            onClick={handleSubmitGenerate}
            aria-label={isRunning ? "加入生成队列" : "立即生成"}
            title={isRunning ? "加入生成队列 (⌘↵)" : "立即生成 (⌘↵)"}
            className="btn-primary-glow ml-0.5 inline-flex h-9 w-9 shrink-0 items-center justify-center rounded-full disabled:opacity-35"
          >
            <ArrowRight className="h-4.5 w-4.5" />
          </button>
        </div>
      </div>
    </div>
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
      {/* MAIN COLUMN: Chat-UI Dual-State Workspace (No Left Sidebar!) */}
      <main
        className={`relative flex min-w-0 flex-1 flex-col ${
          hasStageContent ? "overflow-y-auto md:overflow-hidden" : "overflow-y-auto"
        }`}
      >
        {/* Top Compact Utility Bar (blends cleanly into empty desktop canvas without double-header bar) */}
        <div
          className={`no-scrollbar flex shrink-0 items-center justify-between gap-2 overflow-x-auto px-3 py-2 sm:px-4 ${
            hasStageContent
              ? "border-b border-[var(--border-hairline)] bg-[var(--bg-panel)]/85 backdrop-blur"
              : "border-b border-[var(--border-hairline)] bg-[var(--bg-panel)]/85 lg:border-b-0 lg:bg-transparent lg:pt-3"
          }`}
        >
          <div className="flex shrink-0 items-center gap-1.5">
            <button
              type="button"
              onClick={() => setRecipesOpen(true)}
              className="ui-btn ui-btn-secondary ui-btn-xs"
            >
              <Bookmark className="h-3.5 w-3.5 text-[var(--accent)]" />
              <span>配方</span>
              {recipesData?.items?.length ? (
                <span className="font-mono-num rounded bg-[var(--accent-soft)] px-1 text-[10px] text-[var(--accent)]">
                  {recipesData.items.length}
                </span>
              ) : null}
            </button>
            <button
              type="button"
              onClick={() => setPlaybooksOpen((o) => !o)}
              className={`ui-btn ui-btn-xs ${playbooksOpen ? "ui-btn-soft" : "ui-btn-secondary"}`}
            >
              <Sparkles className="h-3.5 w-3.5 text-[var(--accent)]" />
              <span>画风集</span>
            </button>
            <button
              type="button"
              onClick={() => {
                setPngInfoInitial(null);
                setPngInfoOpen(true);
              }}
              className="ui-btn ui-btn-secondary ui-btn-xs"
            >
              <FileSearch className="h-3.5 w-3.5 text-[var(--accent)]" />
              <span>
                PNG<span className="hidden sm:inline"> 读取</span>
              </span>
            </button>
          </div>

          <div className="flex shrink-0 items-center gap-1.5">
            <button
              type="button"
              onClick={() => setMobileFilmstripOpen(true)}
              className="ui-btn ui-btn-secondary ui-btn-xs xl:hidden"
            >
              <Layers className="h-3.5 w-3.5 text-[var(--accent)]" />
              <span>
                最近<span className="hidden sm:inline"> / 队列</span>
              </span>
              <span className="font-mono-num rounded-full bg-[var(--accent-soft)] px-1.5 text-[11px] font-semibold text-[var(--accent)]">
                {activeQueueCount > 0 ? `${activeQueueCount}·${recentImages.length}` : recentImages.length}
              </span>
            </button>

            {wb.rightPaneCollapsed && (
              <button
                type="button"
                onClick={() => wb.patch({ rightPaneCollapsed: false })}
                className="hidden items-center gap-1.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1 text-xs font-medium text-[var(--ink-primary)] hover:border-[var(--accent)] xl:inline-flex"
              >
                <PanelRightOpen className="h-3.5 w-3.5 text-[var(--accent)]" />
                <span>展开最近生成 ({recentImages.length})</span>
              </button>
            )}
          </div>
        </div>

        {/* Collapsible Visual Playbooks Strip (when opened) */}
        {playbooksOpen && (
          <div className="shrink-0 border-b border-[var(--accent-border)] bg-[var(--bg-panel)] px-3 py-3 sm:px-4">
            <div className="mx-auto max-w-4xl space-y-2">
              <div className="flex items-center justify-between text-xs">
                <span className="font-semibold text-[var(--ink-primary)]">
                  视觉风格 Playbooks（一键锁模型、画幅、LoRA 与超分参数）
                </span>
                <button
                  type="button"
                  onClick={() => setPlaybooksOpen(false)}
                  aria-label="收起画风集"
                  className="rounded p-1 text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>
              <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-3">
                {VISUAL_PLAYBOOKS.map((pb) => (
                  <button
                    key={pb.id}
                    type="button"
                    onClick={() => {
                      wb.patch({
                        model: pb.model,
                        aspectRatio: pb.aspectRatio,
                        resolution: trialPolicy ? getMaxAllowedImageTier(pb.aspectRatio, trialPolicy) : wb.resolution,
                        useCustomSize: false,
                        loraPath: pb.loraPath,
                        loraScale: pb.loraScale,
                        srScale: trialPolicy && pb.srScale > 2 ? 2 : pb.srScale,
                        srCreativity: pb.srCreativity,
                        prompt: wb.prompt.trim()
                          ? wb.prompt.startsWith(pb.promptPrefix)
                            ? wb.prompt
                            : `${pb.promptPrefix}${wb.prompt}`
                          : pb.promptPrefix,
                      });
                      setPlaybooksOpen(false);
                      showToast(`已套用画风：${pb.name}`, "ok", 1800);
                    }}
                    className="flex items-center gap-2.5 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2 text-left transition-colors hover:border-[var(--accent)]"
                  >
                    <img
                      src={resolveMediaUrl(pb.previewUrl)}
                      alt={pb.name}
                      loading="lazy"
                      decoding="async"
                      className="h-12 w-12 shrink-0 rounded-lg object-cover"
                    />
                    <div className="min-w-0 flex-1">
                      <div className="truncate text-xs font-semibold text-[var(--ink-primary)]">{pb.name}</div>
                      <div className="truncate text-[11px] text-[var(--ink-secondary)]">{pb.summary}</div>
                    </div>
                    <div className="flex shrink-0 gap-0.5">
                      {pb.palette.map((hex) => (
                        <span
                          key={hex}
                          className="h-3 w-3 rounded-full border border-white/20"
                          style={{ backgroundColor: hex }}
                        />
                      ))}
                    </div>
                  </button>
                ))}
              </div>
            </div>
          </div>
        )}

        {draggingPng && (
          <div className="pointer-events-none absolute inset-3 z-30 flex items-center justify-center rounded-2xl border-2 border-dashed border-[var(--accent)] bg-[var(--bg-panel)]/92 backdrop-blur">
            <div className="flex flex-col items-center gap-2 text-center">
              <Upload className="h-7 w-7 text-[var(--accent)]" />
              <p className="text-sm font-semibold text-[var(--ink-primary)]">
                松手解析 PNG Info 配方，或直接添加到参考图
              </p>
            </div>
          </div>
        )}

        {hasStageContent ? (
          /* STATE B: Active Generation / Result Inspection (Optical Stage Top + Flat Composer Bottom) */
          <>
            <HeroStage
              activeRecord={activeRecord}
              upscaleAvailable={upscaleAvailable}
              cutoutAvailable={cutoutAvailable}
              livePreviewEnabled={health?.role === "standalone"}
              onOpenRecipes={() => setRecipesOpen(true)}
              onInspectPngInfo={(url) => void handleInspectStagePng(url)}
              onOpenCanvasEditor={(url) => {
                setCanvasEditorUrl(url);
                setCanvasEditorRefId(null);
                setCanvasEditorRefLabel(null);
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
            <div className="shrink-0 border-t border-[var(--border-hairline)] bg-[var(--bg-canvas)]/95 p-2.5 sm:p-3">
              <div className="mx-auto max-w-5xl">{renderComposerCard(true)}</div>
            </div>
          </>
        ) : (
          /* STATE A: Visual-First Creation Deck (Compact Composer + Immediate Artwork Gallery Above the Fold) */
          <div className="flex flex-1 flex-col items-center justify-start px-3 py-3 sm:px-6 sm:py-6">
            <div className="w-full max-w-5xl space-y-4 sm:space-y-5">
              {/* Quiet Single-Line Title (Zero Eyebrow Clutter / Zero Wall of Text on Mobile) */}
              <div className="mx-auto max-w-3xl text-center">
                <h1 className="text-lg font-semibold tracking-tight text-[var(--ink-primary)] sm:text-2xl">
                  今天想创作什么画面？
                </h1>
              </div>

              {/* Hero Unified Minimal Composer */}
              <div className="mx-auto max-w-3xl">{renderComposerCard(false)}</div>

              {/* Quiet Style Modifier Row */}
              <div className="no-scrollbar mx-auto flex max-w-3xl items-center justify-start gap-1.5 overflow-x-auto pb-0.5 sm:flex-wrap sm:justify-center">
                {PROMPT_STYLE_CHIPS.map((chip) => (
                  <button
                    key={chip.label}
                    type="button"
                    onClick={() => insertAtCursor(chip.snippet)}
                    className="shrink-0 whitespace-nowrap rounded-full border border-[var(--border-hairline)] bg-[var(--bg-panel)] px-2.5 py-1 text-[11px] text-[var(--ink-secondary)] transition-colors hover:border-[var(--accent-border)] hover:bg-[var(--accent-soft)] hover:text-[var(--accent)] sm:px-3 sm:text-xs"
                  >
                    + {chip.label}
                  </button>
                ))}
              </div>

              {/* MidLibrary-Inspired Zero-Overlay Visual Feed (Visible Above the Fold on Mobile & Desktop) */}
              <section className="space-y-3 pt-1">
                <div className="flex items-center justify-between gap-2 px-0.5">
                  <div className="no-scrollbar flex items-center gap-4 overflow-x-auto text-xs">
                    <button
                      type="button"
                      onClick={() => setEmptyFeedTab("inspire")}
                      className={`shrink-0 whitespace-nowrap border-b-2 pb-1 font-medium transition-colors ${
                        emptyFeedTab === "inspire" || (emptyFeedTab === "recent" && recentImages.length === 0)
                          ? "border-[var(--ink-primary)] text-[var(--ink-primary)]"
                          : "border-transparent text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
                      }`}
                    >
                      灵感精选
                      <span className="font-mono-num ml-1 text-[11px] text-[var(--ink-muted)]">
                        {SHOWCASE_GALLERY_ITEMS.length}
                      </span>
                    </button>
                    <button
                      type="button"
                      onClick={() => setEmptyFeedTab("graphic")}
                      className={`shrink-0 whitespace-nowrap border-b-2 pb-1 font-medium transition-colors ${
                        emptyFeedTab === "graphic"
                          ? "border-[var(--ink-primary)] text-[var(--ink-primary)]"
                          : "border-transparent text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
                      }`}
                    >
                      平面与品牌
                      <span className="font-mono-num ml-1 text-[11px] text-[var(--ink-muted)]">
                        {SHOWCASE_GALLERY_ITEMS.filter((x) => x.category === "brand" || x.category === "poster").length}
                      </span>
                    </button>
                    {recentImages.length > 0 && (
                      <button
                        type="button"
                        onClick={() => setEmptyFeedTab("recent")}
                        className={`shrink-0 whitespace-nowrap border-b-2 pb-1 font-medium transition-colors ${
                          emptyFeedTab === "recent"
                            ? "border-[var(--ink-primary)] text-[var(--ink-primary)]"
                            : "border-transparent text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
                        }`}
                      >
                        最近创作
                        <span className="font-mono-num ml-1 text-[11px] text-[var(--ink-muted)]">
                          {recentImages.length}
                        </span>
                      </button>
                    )}
                  </div>
                  <div className="flex shrink-0 items-center gap-2 text-[11px] text-[var(--ink-muted)]">
                    {emptyFeedTab === "recent" && recentImages.length > 0 ? (
                      <button
                        type="button"
                        onClick={() => wb.setRoute("gallery")}
                        className="font-medium text-[var(--accent)] hover:underline"
                      >
                        全部画廊
                      </button>
                    ) : (
                      <span className="hidden sm:inline">点击任意作品一键填入同款提示词</span>
                    )}
                  </div>
                </div>

                {emptyFeedTab === "recent" && recentImages.length > 0 ? (
                  <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
                    {recentImages.slice(0, 8).map((rec) => {
                      const firstFile = rec.files[0];
                      if (!firstFile) return null;
                      const thumbUrl = `/files/${firstFile}`;
                      return (
                        <div
                          key={rec.id}
                          className="group relative aspect-[4/3] overflow-hidden rounded-lg bg-[var(--bg-stage)]"
                        >
                          <button
                            type="button"
                            onClick={() =>
                              wb.setStage({
                                activeRecordId: rec.id,
                                activeImageUrl: thumbUrl,
                                compareMode: false,
                              })
                            }
                            className="h-full w-full"
                            title={rec.prompt}
                          >
                            <SmartImage
                              src={resolveThumbUrl(thumbUrl)}
                              fallbackSrc={resolveMediaUrl(thumbUrl)}
                              alt={rec.prompt}
                              className="h-full w-full object-cover transition-transform duration-300 group-hover:scale-[1.03]"
                            />
                          </button>
                          <button
                            type="button"
                            onClick={(e) => {
                              e.stopPropagation();
                              if (wb.refImages.length >= maxRefImages) {
                                showToast(
                                  trialPolicy ? `公网试用最多支持 ${maxRefImages} 张参考图` : `参考图最多支持 ${maxRefImages} 张`,
                                  "warn"
                                );
                                return;
                              }
                              wb.addRefImage({
                                id: crypto.randomUUID(),
                                url: thumbUrl,
                                name: firstFile,
                              });
                              showToast("已添加到参考图", "ok", 1800);
                            }}
                            className="absolute bottom-1.5 right-1.5 rounded-full bg-black/75 px-2 py-0.5 text-[10px] font-medium text-white backdrop-blur hover:bg-[var(--accent)]"
                          >
                            + 参考
                          </button>
                        </div>
                      );
                    })}
                  </div>
                ) : (
                  <div className="grid grid-cols-2 gap-x-2.5 gap-y-4 sm:grid-cols-3 lg:grid-cols-4">
                    {(emptyFeedTab === "graphic"
                      ? SHOWCASE_GALLERY_ITEMS.filter((x) => x.category === "brand" || x.category === "poster")
                      : SHOWCASE_GALLERY_ITEMS.slice(0, 12)
                    ).map((item, idx) => (
                      <button
                        key={item.id}
                        type="button"
                        onClick={() => {
                          const targetModel =
                            presets.find((p) => p.id === item.modelId && isModelAllowedForTrial(p.id, trialPolicy))?.id ??
                            wb.model;
                          const safeRes = trialPolicy ? getMaxAllowedImageTier(item.aspect, trialPolicy) : "1K";
                          wb.patch({
                            prompt: item.prompt,
                            model: targetModel,
                            aspectRatio: item.aspect,
                            resolution: safeRes,
                            useCustomSize: false,
                            loraPath: item.loraPath ?? null,
                            ...(item.loraPath && item.loraScale ? { loraScale: item.loraScale } : {}),
                          });
                          showToast(`已填入「${item.title}」同款提示词`, "ok", 1800);
                          promptTextareaRef.current?.focus();
                        }}
                        className="group flex flex-col gap-1.5 text-left focus-visible:outline-2 focus-visible:outline-[var(--accent)]"
                      >
                        <div className="aspect-[4/3] w-full overflow-hidden rounded-lg bg-[var(--bg-surface)]">
                          <img
                            src={resolveMediaUrl(item.src)}
                            alt={item.title}
                            width={item.width}
                            height={item.height}
                            loading={idx < 4 ? "eager" : "lazy"}
                            decoding="async"
                            className="h-full w-full object-cover transition-transform duration-300 group-hover:scale-[1.03]"
                          />
                        </div>
                        <div className="flex items-baseline justify-between gap-2 px-0.5">
                          <span className="truncate text-xs font-medium text-[var(--ink-primary)] transition-colors group-hover:text-[var(--accent)]">
                            {item.title}
                          </span>
                          <span className="shrink-0 text-[10px] text-[var(--ink-muted)]">{item.styleLabel}</span>
                        </div>
                      </button>
                    ))}
                  </div>
                )}
              </section>
            </div>
          </div>
        )}
      </main>

      {/* Right Pane Resizer */}
      {!wb.rightPaneCollapsed && (
        <div
          className="pane-resizer hidden xl:block"
          data-dragging={draggingRightPane}
          onPointerDown={(e) => startRightPaneResize(e.clientX)}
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
              <span className="text-xs font-semibold text-[var(--ink-primary)]">队列与最近生成</span>
              {activeQueueCount > 0 && (
                <span className="font-mono-num rounded-full bg-[var(--accent)] px-1.5 py-0.5 text-[10px] font-semibold text-white">
                  {activeQueueCount}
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
                title="收起最近生成面板"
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

        {/* Active / Queued Local Jobs */}
        {queue.items.some((x) => x.status === "running" || x.status === "queued") && (
          <div className="max-h-56 space-y-2 overflow-y-auto border-b border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2.5">
            {queue.items
              .filter((x) => x.status === "running" || x.status === "queued")
              .map((item) => {
                const qThumb = item.outputUrls[0] || item.payload.images?.[0] || null;
                const qThumbSmall = qThumb ? resolveThumbUrl(qThumb) : null;
                return (
                  <div
                    key={item.id}
                    className="flex items-center gap-2.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-2 text-xs"
                  >
                    <ThumbnailHoverZoom
                      src={qThumb}
                      thumbSrc={qThumbSmall}
                      alt={item.label}
                      caption={item.payload.prompt}
                      meta={item.payload.model}
                    >
                      <div className="h-11 w-11 shrink-0 overflow-hidden rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)]">
                        <SmartImage
                          src={qThumbSmall}
                          fallbackSrc={qThumb ? resolveMediaUrl(qThumb) : null}
                          alt={item.label}
                          className="h-full w-full object-cover"
                          fallbackIcon={
                            <Sparkles className={`h-4 w-4 text-[var(--accent)] ${item.status === "running" ? "animate-pulse" : "opacity-40"}`} />
                          }
                        />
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
                  title={thumbUrl ? "点击在舞台查看，或直接拖入创作框作为参考图" : undefined}
                  className={`group cursor-pointer overflow-hidden rounded-lg border transition-all ${
                    isSelected
                      ? "border-[var(--accent)] ring-1 ring-[var(--accent)]"
                      : "border-[var(--border-hairline)] bg-[var(--bg-surface)] hover:border-[var(--border-strong)]"
                  }`}
                >
                  <div className="relative aspect-[4/3] bg-[var(--bg-surface)]">
                    {thumbUrl ? (
                      <SmartImage
                        src={resolveThumbUrl(thumbUrl)}
                        fallbackSrc={resolveMediaUrl(thumbUrl)}
                        alt={rec.prompt}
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
                            if (wb.refImages.length >= maxRefImages) {
                              showToast(
                                trialPolicy ? `公网试用最多支持 ${maxRefImages} 张参考图` : `参考图最多支持 ${maxRefImages} 张`,
                                "warn"
                              );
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
        onClose={() => {
          setCanvasEditorOpen(false);
          setCanvasEditorRefId(null);
          setCanvasEditorRefLabel(null);
        }}
        sourceImageUrl={canvasEditorUrl}
        editingRefLabel={canvasEditorRefLabel}
        onReplaceRef={
          canvasEditorRefId
            ? (url) => wb.replaceRefImage(canvasEditorRefId, url, "canvas-edited.png")
            : undefined
        }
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
