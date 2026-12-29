import { Suspense, useCallback, useEffect, useRef, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  BookOpen,
  Bot,
  Box,
  Clapperboard,
  Command,
  Film,
  Grid3x3,
  Home,
  Images,
  KeyRound,
  Keyboard,
  LayoutGrid,
  ListChecks,
  Mic,
  Moon,
  PanelLeftClose,
  PanelLeftOpen,
  ScanFace,
  Scissors,
  Search,
  Sparkles,
  Sun,
  Ticket,
  Users,
  X,
} from "lucide-react";
import { api, resolveMediaUrl, setUnauthorizedHandler } from "./api/client";
import { CommandPalette } from "./components/CommandPalette";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { FloatingDirector } from "./components/FloatingDirector";
import { ShortcutsModal } from "./components/ShortcutsModal";
import { ToastViewport } from "./components/ToastViewport";
import { TrialStatusModal } from "./components/TrialStatusModal";
import { lazyWithRetry } from "./lib/chunkRecovery";
import { getBrandName, trackStudioEvent, trackStudioRouteView } from "./lib/analytics";
import { collectBrowserFingerprint } from "./lib/fingerprint";
import { useColorScheme } from "./lib/theme";
import {
  computeVideoTrialClamp,
  computeWorkbenchTrialClamp,
  useTrialPolicyStore,
  VALID_ASPECT_RATIOS,
} from "./lib/trialPolicy";
import { WorkbenchPage } from "./pages/WorkbenchPage";
import { useMatrixStore } from "./stores/matrixStore";
import { useQueueStore } from "./stores/queueStore";
import { showToast } from "./stores/toastStore";
import { useUpscaleStore } from "./stores/upscaleStore";
import { useVideoStore } from "./stores/videoStore";
import { routeFromPathname, useWorkbenchStore, type StudioRoute } from "./stores/workbenchStore";

// Public Trial Studio bundle: ONLY creative studio pages are imported here.
// Admin pages (Nodes, Settings, Legacy UI, cluster controls) do NOT exist in this bundle graph.
const AssetsPage = lazyWithRetry(() => import("./pages/AssetsPage").then((m) => ({ default: m.AssetsPage })));
const FacesPage = lazyWithRetry(() => import("./pages/FacesPage").then((m) => ({ default: m.FacesPage })));
const CutoutPage = lazyWithRetry(() => import("./pages/CutoutPage").then((m) => ({ default: m.CutoutPage })));
const DocsPage = lazyWithRetry(() => import("./pages/DocsPage").then((m) => ({ default: m.DocsPage })));
const GalleryPage = lazyWithRetry(() => import("./pages/GalleryPage").then((m) => ({ default: m.GalleryPage })));
const MatrixPage = lazyWithRetry(() => import("./pages/MatrixPage").then((m) => ({ default: m.MatrixPage })));
const QueuePage = lazyWithRetry(() => import("./pages/QueuePage").then((m) => ({ default: m.QueuePage })));
const Stage3DPage = lazyWithRetry(() => import("./pages/Stage3DPage").then((m) => ({ default: m.Stage3DPage })));
const StoryboardPage = lazyWithRetry(() => import("./pages/StoryboardPage").then((m) => ({ default: m.StoryboardPage })));
const TtsPage = lazyWithRetry(() => import("./pages/TtsPage").then((m) => ({ default: m.TtsPage })));
const VideoPage = lazyWithRetry(() => import("./pages/VideoPage").then((m) => ({ default: m.VideoPage })));

const TRIAL_KEY_STORAGE = "ncnn-studio-trial-key-v1";

interface SidebarNavItem {
  id: StudioRoute;
  label: string;
  shortLabel?: string;
  desc: string;
  icon: React.ReactNode;
  badge?: number | string;
  badgePulse?: boolean;
}

export function PublicApp() {
  const brandName = getBrandName();
  const qc = useQueryClient();
  const wb = useWorkbenchStore();
  const queue = useQueueStore();
  const matrix = useMatrixStore();
  const upscale = useUpscaleStore();
  const video = useVideoStore();
  const { resolved, toggle } = useColorScheme();

  const [cmdOpen, setCmdOpen] = useState(false);
  const [shortcutsOpen, setShortcutsOpen] = useState(false);
  const [mobileMoreOpen, setMobileMoreOpen] = useState(false);
  const [directorOpen, setDirectorOpen] = useState(false);
  const [trialModalOpen, setTrialModalOpen] = useState(false);
  const [trialModalFocusLogin, setTrialModalFocusLogin] = useState(false);
  const [trialInitError, setTrialInitError] = useState<string | null>(null);
  const [trialBooting, setTrialBooting] = useState(false);
  const [rotatingKey, setRotatingKey] = useState(false);
  const [trialApiKey, setTrialApiKey] = useState<string | null>(() => {
    try {
      return sessionStorage.getItem(TRIAL_KEY_STORAGE);
    } catch {
      return null;
    }
  });
  const initAttemptedRef = useRef(false);

  const authQuery = useQuery({
    queryKey: ["auth-me"],
    queryFn: () => api.authMe(),
    retry: false,
  });

  const bootstrapTrialSession = useCallback(
    async (rotateKey = false) => {
      if (rotateKey) setRotatingKey(true);
      else setTrialBooting(true);
      setTrialInitError(null);
      try {
        const fp = await collectBrowserFingerprint();
        const res = await api.initPublicTrialSession(fp, rotateKey);
        if (res.api_key) {
          setTrialApiKey(res.api_key);
          try {
            sessionStorage.setItem(TRIAL_KEY_STORAGE, res.api_key);
          } catch {
            // ignore storage errors
          }
        }
        await qc.invalidateQueries({ queryKey: ["auth-me"] });
        await qc.invalidateQueries({ queryKey: ["health"] });
        if (rotateKey) {
          trackStudioEvent("trial_key_rotate");
          showToast("已生成新的临时 API Key（原有历史与剩余点数保留）", "ok");
        } else {
          trackStudioEvent("trial_session_init", { meta: { resumed: Boolean(res.resumed) } });
        }
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        setTrialInitError(msg);
        if (rotateKey) {
          showToast(`轮换 Key 失败：${msg}`, "error");
        }
      } finally {
        if (rotateKey) setRotatingKey(false);
        else setTrialBooting(false);
      }
    },
    [qc]
  );

  // Hydrate initial prompt / model / aspect / remix state passed from landing showcase or share page
  useEffect(() => {
    if (typeof window === "undefined") return;
    const sp = new URLSearchParams(window.location.search);
    const initialPrompt = sp.get("prompt")?.trim();
    const initialModel = sp.get("model")?.trim();
    const initialAspect = sp.get("aspect")?.trim();
    const initialRes = sp.get("resolution")?.trim();
    const initialLora = sp.get("lora")?.trim();
    const initialLoraScaleRaw = sp.get("lora_scale")?.trim();
    const initialLoraScale = initialLoraScaleRaw ? Number(initialLoraScaleRaw) : NaN;
    const isRemix = sp.get("remix") === "1";
    if (initialPrompt || initialModel || initialAspect || initialRes || initialLora || isRemix) {
      const patch: Parameters<ReturnType<typeof useWorkbenchStore.getState>["patch"]>[0] = {};
      if (initialPrompt) patch.prompt = initialPrompt;
      if (initialModel) patch.model = initialModel;
      if (initialAspect && (VALID_ASPECT_RATIOS as readonly string[]).includes(initialAspect)) {
        patch.aspectRatio = initialAspect;
        patch.useCustomSize = false;
      }
      if (initialRes === "512" || initialRes === "1K" || initialRes === "2K") {
        patch.resolution = initialRes;
        patch.useCustomSize = false;
      }
      if (isRemix) {
        patch.useCustomSize = false;
        patch.resolution = initialRes === "512" ? "512" : "1K";
        patch.batch = 1;
        patch.srScale = 0;
        patch.seed = "";
        patch.loraPath = initialLora || null;
        if (initialLora && Number.isFinite(initialLoraScale) && initialLoraScale > 0 && initialLoraScale <= 2) {
          patch.loraScale = initialLoraScale;
        }
        patch.refImages = [];
        patch.controlImageUrl = null;
        patch.transparent = false;
        patch.parentId = null;
      } else if (initialLora) {
        patch.loraPath = initialLora;
        if (Number.isFinite(initialLoraScale) && initialLoraScale > 0 && initialLoraScale <= 2) {
          patch.loraScale = initialLoraScale;
        }
      }
      useWorkbenchStore.getState().patch(patch);
      sp.delete("prompt");
      sp.delete("model");
      sp.delete("aspect");
      sp.delete("resolution");
      sp.delete("lora");
      sp.delete("lora_scale");
      sp.delete("remix");
      const cleanQs = sp.toString();
      const nextUrl = `${window.location.pathname}${cleanQs ? `?${cleanQs}` : ""}${window.location.hash}`;
      window.history.replaceState(null, "", nextUrl);
    }
  }, []);

  // Sync active trial policy to global store & proactively sanitize persisted workbench/video defaults
  const activeTrialSnapshot = authQuery.data?.trial ?? null;
  useEffect(() => {
    useTrialPolicyStore.getState().setPolicy(activeTrialSnapshot);
    if (!activeTrialSnapshot) return;
    const wbState = useWorkbenchStore.getState();
    const wbClamp = computeWorkbenchTrialClamp(
      {
        aspectRatio: wbState.aspectRatio,
        resolution: wbState.resolution,
        useCustomSize: wbState.useCustomSize,
        customWidth: wbState.customWidth,
        customHeight: wbState.customHeight,
        batch: wbState.batch,
        srScale: wbState.srScale,
        steps: wbState.steps,
        refImagesCount: wbState.refImages.length,
      },
      activeTrialSnapshot
    );
    if (wbClamp) {
      const nextPatch: Parameters<typeof wbState.patch>[0] = { ...wbClamp.patch };
      if (wbClamp.trimRefsTo !== undefined) {
        nextPatch.refImages = wbState.refImages.slice(0, wbClamp.trimRefsTo);
      }
      wbState.patch(nextPatch);
    }

    const vidState = useVideoStore.getState();
    const vidClamp = computeVideoTrialClamp(
      {
        resolution: vidState.resolution,
        useCustomSize: vidState.useCustomSize,
        customWidth: vidState.customWidth,
        customHeight: vidState.customHeight,
        durationSec: vidState.durationSec,
      },
      activeTrialSnapshot,
      [{ sec: 2.3 }, { sec: 3.0 }, { sec: 3.7 }, { sec: 5.2 }, { sec: 6.6 }]
    );
    if (vidClamp) {
      vidState.patch(vidClamp.patch);
    }
  }, [activeTrialSnapshot]);

  // Zero-login browser trial auto-initialization via fingerprint + IP
  useEffect(() => {
    if (authQuery.isLoading || !authQuery.data) return;
    if (!authQuery.data.authenticated && authQuery.data.publicTrialEnabled && !initAttemptedRef.current) {
      initAttemptedRef.current = true;
      void bootstrapTrialSession(false);
    }
  }, [authQuery.isLoading, authQuery.data, bootstrapTrialSession]);

  useEffect(() => {
    setUnauthorizedHandler(() => {
      initAttemptedRef.current = false;
      void qc.invalidateQueries({ queryKey: ["auth-me"] });
    });
  }, [qc]);

  const isAuthenticated = Boolean(
    authQuery.data && (!authQuery.data.authRequired || authQuery.data.authenticated)
  );

  const healthQuery = useQuery({
    queryKey: ["health"],
    queryFn: () => api.health(),
    enabled: isAuthenticated && !authQuery.isLoading,
    staleTime: 30_000,
    refetchInterval: 60_000,
    refetchIntervalInBackground: false,
    refetchOnWindowFocus: false,
  });

  const historyQuery = useQuery({
    queryKey: ["history", "recent"],
    queryFn: () => api.listHistory({ limit: 80 }),
    enabled: isAuthenticated && !authQuery.isLoading,
    staleTime: 15_000,
    // SSE (/api/events) pushes instant history invalidations; 60s poll is a calm fallback.
    refetchInterval: 60_000,
    refetchIntervalInBackground: false,
    refetchOnWindowFocus: false,
  });

  // Tenant-isolated live SSE subscription
  useEffect(() => {
    if (!isAuthenticated || authQuery.isLoading) return;
    let es: EventSource | null = null;
    try {
      es = new EventSource(resolveMediaUrl("/api/events"));
      es.addEventListener("history", () => {
        void qc.invalidateQueries({ queryKey: ["history"] });
      });
    } catch {
      // ignore EventSource init failure
    }
    const onRefresh = () => {
      void qc.invalidateQueries({ queryKey: ["history"] });
      void qc.invalidateQueries({ queryKey: ["health"] });
    };
    window.addEventListener("studio:history-refresh", onRefresh);
    return () => {
      es?.close();
      window.removeEventListener("studio:history-refresh", onRefresh);
    };
  }, [isAuthenticated, authQuery.isLoading, qc]);

  // Track SPA route views for GA4, Baidu Tongji & first-party funnel telemetry
  useEffect(() => {
    trackStudioRouteView(`/${wb.route === "workbench" ? "workbench" : wb.route}`);
  }, [wb.route]);

  // Global keyboard shortcuts & browser history sync
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setCmdOpen((o) => !o);
        return;
      }
      if ((e.metaKey || e.ctrlKey) && !e.shiftKey && !e.altKey && e.key.toLowerCase() === "b") {
        e.preventDefault();
        const current = useWorkbenchStore.getState().sidebarCollapsed;
        useWorkbenchStore.getState().patch({ sidebarCollapsed: !current });
        return;
      }
      const tag = (e.target as HTMLElement | null)?.tagName ?? "";
      const typing = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";
      if (!typing && e.key === "?" && !e.metaKey && !e.ctrlKey && !e.altKey) {
        e.preventDefault();
        setShortcutsOpen((o) => !o);
      }
    };
    const onPopState = () => {
      wb.patch({ route: routeFromPathname(window.location.pathname) });
    };
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("popstate", onPopState);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("popstate", onPopState);
    };
  }, [wb]);

  if (authQuery.isLoading || trialBooting) {
    return (
      <div className="flex h-full items-center justify-center bg-[var(--bg-canvas)] text-xs text-[var(--ink-muted)]">
        正在初始化免登录公网试用工作台…
      </div>
    );
  }

  if (!isAuthenticated) {
    return (
      <div className="flex h-full items-center justify-center bg-[var(--bg-canvas)] p-4">
        <div className="w-full max-w-sm space-y-4 rounded-xl border border-[var(--border-strong)] bg-[var(--bg-panel)] p-6 text-center shadow-2xl">
          <img src="/assets/logo-sm.webp" alt={brandName} className="mx-auto h-10 w-10 rounded-lg object-contain" />
          <h1 className="text-base font-semibold text-[var(--ink-primary)]">{brandName} 公网试用</h1>
          <p className="text-xs text-[var(--ink-secondary)]">
            {trialInitError || "无法建立试用会话，请稍后重试。"}
          </p>
          <button
            type="button"
            onClick={() => void bootstrapTrialSession(false)}
            className="inline-flex w-full items-center justify-center gap-1.5 rounded-lg bg-[var(--accent)] py-2 text-xs font-semibold text-white hover:bg-[var(--accent-hover)]"
          >
            <Sparkles className="h-3.5 w-3.5" />
            重新连接试用工作台
          </button>
        </div>
      </div>
    );
  }

  const health = healthQuery.data;
  const trial = health?.trial ?? authQuery.data?.trial ?? null;
  const activeGenQueueCount = queue.items.filter((x) => x.status === "queued" || x.status === "running").length;
  const activeUpscaleCount = upscale.items.filter((x) => x.status === "queued" || x.status === "running").length;
  const activeQueueCount = activeGenQueueCount + activeUpscaleCount;
  const matrixTotal = matrix.gridMeta.xs.length * matrix.gridMeta.ys.length * matrix.gridMeta.zs.length;
  const matrixDone = Object.values(matrix.cells).filter((c) => c.status === "done").length;
  const matrixBadge = matrix.running && matrixTotal > 0 ? `${matrixDone}/${matrixTotal}` : undefined;
  const collapsed = wb.sidebarCollapsed;

  const sidebarGroups: Array<{ title: string; items: SidebarNavItem[] }> = [
    {
      title: "创作中心",
      items: [
        { id: "workbench", label: "工作台", desc: "文生图与多参考图编辑", icon: <Sparkles className="h-4 w-4" /> },
        { id: "gallery", label: "我的画廊", shortLabel: "画廊", desc: "仅展示当前试用 Key 作品", icon: <Images className="h-4 w-4" /> },
        {
          id: "video",
          label: "视频工坊",
          shortLabel: "视频",
          desc: "H3 音画同步与首尾帧",
          icon: <Film className="h-4 w-4" />,
          badge: video.generating ? "渲染" : undefined,
          badgePulse: video.generating,
        },
        { id: "storyboard", label: "分镜 / 导演", shortLabel: "分镜", desc: "剧集分镜与节点画布", icon: <Clapperboard className="h-4 w-4" /> },
        {
          id: "queue",
          label: "我的队列",
          shortLabel: "队列",
          desc: "当前会话任务进度",
          icon: <ListChecks className="h-4 w-4" />,
          badge: activeQueueCount || undefined,
        },
      ],
    },
    {
      title: "资产与工坊",
      items: [
        { id: "assets", label: "角色/场景资产", shortLabel: "资产库", desc: "@角色锚点与音色绑定", icon: <Users className="h-4 w-4" /> },
        { id: "faces", label: "人脸资产库", shortLabel: "人脸库", desc: "临时隔离人脸特征库", icon: <ScanFace className="h-4 w-4" /> },
        {
          id: "matrix",
          label: "X/Y 矩阵",
          shortLabel: "矩阵",
          desc: "Prompt S/R 与参数对比",
          icon: <Grid3x3 className="h-4 w-4" />,
          badge: matrixBadge,
          badgePulse: matrix.running,
        },
        { id: "tts", label: "语音工坊", shortLabel: "语音", desc: "Qwen3 情感合成与声纹克隆", icon: <Mic className="h-4 w-4" /> },
        { id: "cutout", label: "智能抠图", shortLabel: "抠图", desc: "BiRefNet 透明抠图（WASM 免费）", icon: <Scissors className="h-4 w-4" /> },
        { id: "legacy-3dbox", label: "3D 白模舞台", shortLabel: "3D舞台", desc: "白模机位与打光预设", icon: <Box className="h-4 w-4" /> },
      ],
    },
    {
      title: "开发与 Agent",
      items: [
        { id: "docs", label: "OpenAPI / Agent", shortLabel: "API文档", desc: "免 Key 注册与接口试调", icon: <BookOpen className="h-4 w-4" /> },
      ],
    },
  ];

  const allNavItems = sidebarGroups.flatMap((g) => g.items);
  const activeRouteItem = allNavItems.find((n) => n.id === wb.route);
  const activeRouteLabel = activeRouteItem?.shortLabel ?? activeRouteItem?.label ?? "工作台";

  const mobilePrimaryTabs: Array<{ id: StudioRoute; label: string; icon: React.ReactNode; badge?: number; hideOnPhone?: boolean }> = [
    { id: "workbench", label: "工作台", icon: <Sparkles className="h-4 w-4" /> },
    { id: "gallery", label: "画廊", icon: <Images className="h-4 w-4" /> },
    { id: "video", label: "视频", icon: <Film className="h-4 w-4" />, hideOnPhone: true },
    { id: "storyboard", label: "分镜", icon: <Clapperboard className="h-4 w-4" /> },
    { id: "queue", label: "队列", icon: <ListChecks className="h-4 w-4" />, badge: activeQueueCount || undefined },
  ];

  const mobilePrimaryIds = new Set<StudioRoute>(["workbench", "gallery", "storyboard", "queue"]);
  const mobileSheetItems = allNavItems.filter((item) => !mobilePrimaryIds.has(item.id));

  return (
    <div className="flex h-[100dvh] flex-col overflow-hidden bg-[var(--bg-canvas)] text-[var(--ink-primary)] lg:flex-row">
      {/* DESKTOP LEFT SIDEBAR */}
      <aside
        aria-label="主侧边导航"
        className={`hidden shrink-0 flex-col border-r border-[var(--border-hairline)] bg-[var(--bg-surface)] transition-[width] duration-150 lg:flex ${
          collapsed ? "w-16" : "w-56"
        }`}
      >
        <div
          className={`flex h-13 shrink-0 items-center border-b border-[var(--border-hairline)] ${
            collapsed ? "justify-center px-2" : "justify-between gap-2 px-3"
          }`}
        >
          <a
            href="/"
            title={`${brandName} · 返回门户首页`}
            className="flex min-w-0 items-center gap-2 rounded-lg py-1 text-left hover:opacity-90"
          >
            <img src="/assets/logo-sm.webp" alt={brandName} className="h-7 w-7 shrink-0 rounded-lg object-contain" />
            {!collapsed && (
              <div className="min-w-0">
                <div className="truncate text-sm font-semibold tracking-tight text-[var(--ink-primary)]">
                  {brandName}
                </div>
              </div>
            )}
          </a>

          {!collapsed && (
            <button
              type="button"
              onClick={() => wb.patch({ sidebarCollapsed: true })}
              aria-label="收起左侧导航栏"
              title="收起导航栏 (⌘B)"
              className="inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-lg text-[var(--ink-muted)] transition-colors hover:bg-[var(--bg-hover)] hover:text-[var(--ink-primary)]"
            >
              <PanelLeftClose className="h-4 w-4" />
            </button>
          )}
        </div>

        <div className={`shrink-0 pt-2.5 pb-1 ${collapsed ? "flex flex-col items-center gap-1.5 px-2" : "space-y-1.5 px-2.5"}`}>
          {collapsed && (
            <button
              type="button"
              onClick={() => wb.patch({ sidebarCollapsed: false })}
              aria-label="展开左侧导航栏"
              title="展开导航栏 (⌘B)"
              className="inline-flex h-9 w-9 items-center justify-center rounded-xl text-[var(--ink-secondary)] transition-colors hover:bg-[var(--bg-hover)] hover:text-[var(--ink-primary)]"
            >
              <PanelLeftOpen className="h-4 w-4" />
            </button>
          )}

          {/* Trial Quota Pill */}
          {trial && (
            <button
              type="button"
              onClick={() => {
                trackStudioEvent("trial_modal_open");
                setTrialModalOpen(true);
              }}
              title="查看试用点数、临时 API Key 与 Agent 接入指南"
              className={
                collapsed
                  ? "inline-flex h-9 w-9 items-center justify-center rounded-xl border border-[var(--accent-border)] bg-[var(--accent-soft)] text-[var(--accent)]"
                  : "flex w-full items-center justify-between gap-2 rounded-xl border border-[var(--accent-border)] bg-[var(--accent-soft)] px-2.5 py-1.5 text-left text-xs text-[var(--accent)] transition-colors hover:bg-[var(--accent)] hover:text-white"
              }
            >
              <span className="inline-flex min-w-0 items-center gap-1.5 font-medium">
                <Ticket className="h-3.5 w-3.5 shrink-0" />
                {!collapsed && <span className="truncate">公网试用</span>}
              </span>
              {!collapsed && (
                <span className="font-mono-num shrink-0 text-[11px] font-semibold">
                  {trial.pointsRemaining}/{trial.pointsTotal}点
                </span>
              )}
            </button>
          )}

          <button
            type="button"
            onClick={() => setCmdOpen(true)}
            aria-label="打开命令面板"
            title="快速搜索与命令 (⌘K)"
            className={
              collapsed
                ? "inline-flex h-9 w-9 items-center justify-center rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)] transition-colors hover:border-[var(--border-strong)] hover:text-[var(--ink-primary)]"
                : "flex w-full items-center justify-between gap-2 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-xs text-[var(--ink-muted)] transition-colors hover:border-[var(--border-strong)] hover:text-[var(--ink-primary)]"
            }
          >
            <span className="inline-flex items-center gap-2">
              <Search className="h-3.5 w-3.5 shrink-0" />
              {!collapsed && <span>搜索 / 命令…</span>}
            </span>
            {!collapsed && (
              <kbd className="font-mono-num rounded border border-[var(--border-hairline)] bg-[var(--bg-panel)] px-1.5 py-0.5 text-[10px] text-[var(--ink-muted)]">
                ⌘K
              </kbd>
            )}
          </button>
        </div>

        <nav
          aria-label="主工作区"
          className={`min-h-0 flex-1 overflow-y-auto py-1.5 ${collapsed ? "space-y-1.5 px-2" : "space-y-4 px-2.5"}`}
        >
          {sidebarGroups.map((group, groupIdx) => (
            <div
              key={group.title}
              className={collapsed && groupIdx > 0 ? "border-t border-[var(--border-hairline)] pt-1.5" : ""}
            >
              {!collapsed && (
                <div className="mb-1 px-2.5 text-[10px] font-semibold tracking-wider text-[var(--ink-muted)]">
                  {group.title}
                </div>
              )}
              <div className={collapsed ? "flex flex-col items-center gap-0.5" : "space-y-0.5"}>
                {group.items.map((item) => {
                  const active = wb.route === item.id;
                  return (
                    <button
                      key={item.id}
                      type="button"
                      aria-current={active ? "page" : undefined}
                      title={collapsed ? `${item.label} · ${item.desc}` : undefined}
                      onClick={() => wb.setRoute(item.id)}
                      className={`group relative flex items-center transition-colors ${
                        collapsed
                          ? "h-8 w-8 justify-center rounded-lg"
                          : "w-full justify-between gap-2 rounded-xl px-2.5 py-1.5 text-left"
                      } ${
                        active
                          ? "bg-[var(--accent-soft)] font-semibold text-[var(--accent)] ring-1 ring-inset ring-[var(--accent-border)]"
                          : "font-medium text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink-primary)]"
                      }`}
                    >
                      <span className="flex min-w-0 items-center gap-2.5">
                        <span
                          className={`shrink-0 ${
                            active ? "text-[var(--accent)]" : "text-[var(--ink-muted)] group-hover:text-[var(--ink-primary)]"
                          }`}
                        >
                          {item.icon}
                        </span>
                        {!collapsed && <span className="truncate text-xs">{item.label}</span>}
                      </span>

                      {!collapsed && item.badge ? (
                        <span
                          className={`font-mono-num shrink-0 rounded-full bg-[var(--accent)] px-1.5 py-0.5 text-[10px] font-semibold leading-none text-white ${
                            item.badgePulse ? "animate-pulse" : ""
                          }`}
                        >
                          {item.badge}
                        </span>
                      ) : null}
                    </button>
                  );
                })}
              </div>
            </div>
          ))}
        </nav>

        <div className={`shrink-0 border-t border-[var(--border-hairline)] p-2.5 ${collapsed ? "flex flex-col items-center gap-1.5" : "space-y-2"}`}>
          <button
            type="button"
            onClick={() => setDirectorOpen((o) => !o)}
            aria-label="打开 AI 导演助手与审片官"
            title="AI 导演与视觉审片"
            className={`relative flex items-center justify-center gap-2 rounded-xl border border-[var(--accent-border)] bg-[var(--accent-soft)] text-xs font-medium text-[var(--accent)] transition-colors hover:bg-[var(--accent)] hover:text-white ${
              collapsed ? "h-9 w-9" : "w-full px-3 py-2"
            }`}
          >
            <Bot className="h-4 w-4 shrink-0" />
            {!collapsed && <span>AI 导演与审片</span>}
            {wb.stage.activeImageUrl && (
              <span className="absolute right-1.5 top-1.5 h-2 w-2 rounded-full bg-[var(--ok)] ring-2 ring-[var(--bg-panel)]" />
            )}
          </button>

          <div
            className={
              collapsed
                ? "flex flex-col items-center gap-0.5"
                : "flex items-center justify-around gap-1 rounded-xl bg-[var(--bg-surface)] p-1"
            }
          >
            <a
              href="/"
              aria-label="返回门户首页"
              title="返回门户首页与灵感画廊 (/)"
              className="inline-flex h-8 w-8 items-center justify-center rounded-lg text-[var(--ink-secondary)] transition-colors hover:bg-[var(--bg-hover)] hover:text-[var(--ink-primary)]"
            >
              <Home className="h-4 w-4" />
            </a>

            <button
              type="button"
              onClick={() => {
                const nextTheme = resolved === "dark" ? "浅色" : "深色";
                toggle();
                showToast(`已切换为${nextTheme}主题`, "info", 2400);
              }}
              aria-label="切换浅色/深色主题"
              title={`切换主题（当前：${resolved === "dark" ? "深色" : "浅色"}）`}
              className="inline-flex h-8 w-8 items-center justify-center rounded-lg text-[var(--ink-secondary)] transition-colors hover:bg-[var(--bg-hover)] hover:text-[var(--ink-primary)]"
            >
              {resolved === "dark" ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>

            <button
              type="button"
              onClick={() => {
                setTrialModalFocusLogin(false);
                setTrialModalOpen(true);
              }}
              aria-label="试用配额与临时 Key"
              title="试用配额与临时 API Key"
              className="inline-flex h-8 w-8 items-center justify-center rounded-lg text-[var(--ink-secondary)] transition-colors hover:bg-[var(--bg-hover)] hover:text-[var(--accent)]"
            >
              <Ticket className="h-4 w-4" />
            </button>

            <button
              type="button"
              onClick={() => {
                setTrialModalFocusLogin(true);
                setTrialModalOpen(true);
              }}
              aria-label="正式 API Key 登录"
              title="使用正式 API Key 切换完整版登录"
              className="inline-flex h-8 w-8 items-center justify-center rounded-lg text-[var(--ink-secondary)] transition-colors hover:bg-[var(--bg-hover)] hover:text-[var(--accent)]"
            >
              <KeyRound className="h-4 w-4" />
            </button>

            <button
              type="button"
              onClick={() => setShortcutsOpen(true)}
              aria-label="快捷键速查"
              title="快捷键速查 (?)"
              className="inline-flex h-8 w-8 items-center justify-center rounded-lg text-[var(--ink-secondary)] transition-colors hover:bg-[var(--bg-hover)] hover:text-[var(--ink-primary)]"
            >
              <Keyboard className="h-4 w-4" />
            </button>
          </div>
        </div>
      </aside>

      {/* RIGHT WORKSPACE COLUMN */}
      <div className="flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden">
        <header className="safe-top flex min-h-13 shrink-0 items-center justify-between gap-2 border-b border-[var(--border-hairline)] bg-[var(--bg-panel)] px-3 lg:hidden">
          <div className="flex min-w-0 items-center gap-2">
            <a
              href="/"
              aria-label="返回门户首页"
              title="返回门户首页 (/)"
              className="inline-flex shrink-0 items-center rounded-lg hover:opacity-90"
            >
              <img src="/assets/logo-sm.webp" alt={brandName} className="h-7 w-7 shrink-0 rounded-lg object-contain" />
            </a>
            <button
              type="button"
              onClick={() => wb.setRoute("workbench")}
              className="min-w-0 truncate text-left text-sm font-semibold tracking-tight text-[var(--ink-primary)]"
            >
              {activeRouteLabel}
            </button>
          </div>

          <div className="flex shrink-0 items-center gap-1.5">
            {trial && (
              <button
                type="button"
                onClick={() => {
                  setTrialModalFocusLogin(false);
                  setTrialModalOpen(true);
                }}
                className="inline-flex items-center gap-1 rounded-full border border-[var(--accent-border)] bg-[var(--accent-soft)] px-2.5 py-1 font-mono-num text-[11px] font-semibold text-[var(--accent)]"
              >
                <Ticket className="h-3 w-3" />
                <span>{trial.pointsRemaining}/{trial.pointsTotal}点</span>
              </button>
            )}

            <button
              type="button"
              onClick={() => setDirectorOpen((o) => !o)}
              aria-label="打开 AI 导演助手与审片官"
              className="relative inline-flex h-9 items-center gap-1 rounded-lg border border-[var(--accent-border)] bg-[var(--accent-soft)] px-2.5 text-xs font-medium text-[var(--accent)]"
            >
              <Bot className="h-4 w-4" />
              <span className="hidden sm:inline">AI 导演</span>
            </button>

            <button
              type="button"
              onClick={() => setCmdOpen(true)}
              aria-label="打开命令面板"
              className="inline-flex h-9 w-9 items-center justify-center rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)]"
            >
              <Command className="h-3.5 w-3.5" />
            </button>

            <button
              type="button"
              onClick={() => {
                const nextTheme = resolved === "dark" ? "浅色" : "深色";
                toggle();
                showToast(`已切换为${nextTheme}主题`, "info", 2400);
              }}
              aria-label="切换浅色/深色主题"
              className="inline-flex h-9 w-9 items-center justify-center rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)]"
            >
              {resolved === "dark" ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>
          </div>
        </header>

        <ErrorBoundary resetKey={wb.route} onBackHome={() => wb.setRoute("workbench")}>
          <Suspense
            fallback={
              <div className="flex min-h-0 flex-1 items-center justify-center text-xs text-[var(--ink-muted)]">
                加载工作区中…
              </div>
            }
          >
            {wb.route === "workbench" && (
              <WorkbenchPage health={health} recentHistory={historyQuery.data?.items ?? []} />
            )}
            {wb.route === "gallery" && <GalleryPage health={health} />}
            {wb.route === "assets" && <AssetsPage />}
            {wb.route === "faces" && <FacesPage />}
            {wb.route === "video" && (
              <VideoPage health={health} recentHistory={historyQuery.data?.items ?? []} />
            )}
            {wb.route === "storyboard" && <StoryboardPage health={health} />}
            {wb.route === "tts" && <TtsPage recentHistory={historyQuery.data?.items ?? []} />}
            {wb.route === "cutout" && <CutoutPage health={health} />}
            {wb.route === "matrix" && <MatrixPage health={health} />}
            {wb.route === "queue" && <QueuePage health={health} recentHistory={historyQuery.data?.items ?? []} />}
            {wb.route === "docs" && <DocsPage />}
            {wb.route === "legacy-3dbox" && <Stage3DPage theme={resolved} />}
          </Suspense>
        </ErrorBoundary>

        <nav
          aria-label="移动端主导航"
          className="safe-bottom-bar flex shrink-0 items-center justify-around gap-1 border-t border-[var(--border-hairline)] bg-[var(--bg-panel)]/95 pt-1.5 backdrop-blur lg:hidden"
        >
          {mobilePrimaryTabs.map((item) => {
            const active = wb.route === item.id;
            return (
              <button
                key={item.id}
                type="button"
                aria-current={active ? "page" : undefined}
                onClick={() => {
                  wb.setRoute(item.id);
                  setMobileMoreOpen(false);
                }}
                className={`relative flex min-h-11 min-w-12 flex-1 flex-col items-center justify-center gap-0.5 rounded-xl px-1.5 py-1 text-[11px] font-medium transition-colors ${
                  item.hideOnPhone ? "hidden sm:flex" : "flex"
                } ${
                  active
                    ? "bg-[var(--accent-soft)] text-[var(--accent)]"
                    : "text-[var(--ink-secondary)] active:bg-[var(--bg-hover)]"
                }`}
              >
                {item.icon}
                <span>{item.label}</span>
                {item.badge ? (
                  <span className="font-mono-num absolute right-2 top-0.5 rounded-full bg-[var(--accent)] px-1.5 text-[10px] font-semibold text-white">
                    {item.badge}
                  </span>
                ) : null}
              </button>
            );
          })}

          <button
            type="button"
            aria-expanded={mobileMoreOpen}
            onClick={() => setMobileMoreOpen((o) => !o)}
            className={`flex min-h-11 min-w-12 flex-1 flex-col items-center justify-center gap-0.5 rounded-xl px-1.5 py-1 text-[11px] font-medium transition-colors ${
              mobileMoreOpen || !mobilePrimaryIds.has(wb.route)
                ? "bg-[var(--accent-soft)] text-[var(--accent)]"
                : "text-[var(--ink-secondary)] active:bg-[var(--bg-hover)]"
            }`}
          >
            <LayoutGrid className="h-4 w-4" />
            <span>全部</span>
          </button>
        </nav>
      </div>

      {mobileMoreOpen && (
        <div className="fixed inset-0 z-50 flex flex-col justify-end lg:hidden">
          <div
            className="absolute inset-0 bg-black/55 backdrop-blur-[2px]"
            onClick={() => setMobileMoreOpen(false)}
          />
          <div className="safe-bottom relative z-10 max-h-[82dvh] overflow-y-auto rounded-t-2xl border-t border-[var(--border-strong)] bg-[var(--bg-panel)] p-4 shadow-2xl">
            <div className="mb-3 flex items-center justify-between">
              <div>
                <h2 className="text-sm font-semibold text-[var(--ink-primary)]">全部创作工坊</h2>
                <p className="text-xs text-[var(--ink-muted)]">公网免登录试用 · 严格隔离会话数据</p>
              </div>
              <button
                type="button"
                onClick={() => setMobileMoreOpen(false)}
                aria-label="关闭模块菜单"
                className="inline-flex h-9 w-9 items-center justify-center rounded-lg border border-[var(--border-hairline)] text-[var(--ink-secondary)]"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
              {mobileSheetItems.map((m) => {
                const active = wb.route === m.id;
                return (
                  <button
                    key={m.id}
                    type="button"
                    aria-current={active ? "page" : undefined}
                    onClick={() => {
                      wb.setRoute(m.id);
                      setMobileMoreOpen(false);
                    }}
                    className={`flex items-start gap-2.5 rounded-xl border p-3 text-left transition-colors ${
                      active
                        ? "border-[var(--accent)] bg-[var(--accent-soft)]"
                        : "border-[var(--border-hairline)] bg-[var(--bg-surface)] active:bg-[var(--bg-hover)]"
                    }`}
                  >
                    <span className={`mt-0.5 shrink-0 ${active ? "text-[var(--accent)]" : "text-[var(--ink-secondary)]"}`}>
                      {m.icon}
                    </span>
                    <div className="min-w-0">
                      <div className="truncate text-xs font-semibold text-[var(--ink-primary)]">{m.label}</div>
                      <div className="mt-0.5 line-clamp-1 text-[11px] text-[var(--ink-muted)]">{m.desc}</div>
                    </div>
                  </button>
                );
              })}
            </div>
            <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border-hairline)] pt-3 text-xs">
              <a
                href="/"
                className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 py-1.5 font-medium text-[var(--ink-primary)] active:bg-[var(--bg-hover)]"
              >
                <Home className="h-3.5 w-3.5 text-[var(--accent)]" />
                返回门户首页
              </a>
              <button
                type="button"
                onClick={() => {
                  setMobileMoreOpen(false);
                  setTrialModalFocusLogin(true);
                  setTrialModalOpen(true);
                }}
                className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--accent-border)] bg-[var(--accent-soft)] px-3 py-1.5 font-medium text-[var(--accent)]"
              >
                <KeyRound className="h-3.5 w-3.5" />
                正式密钥登录
              </button>
            </div>
          </div>
        </div>
      )}

      <CommandPalette open={cmdOpen} onClose={() => setCmdOpen(false)} health={health} />
      <ShortcutsModal open={shortcutsOpen} onClose={() => setShortcutsOpen(false)} />
      <FloatingDirector health={health} open={directorOpen} onOpenChange={setDirectorOpen} />
      <TrialStatusModal
        open={trialModalOpen}
        onClose={() => {
          setTrialModalOpen(false);
          setTrialModalFocusLogin(false);
        }}
        trial={trial}
        apiKey={trialApiKey}
        rotating={rotatingKey}
        onRotateKey={() => bootstrapTrialSession(true)}
        focusLogin={trialModalFocusLogin}
      />
      <ToastViewport />
    </div>
  );
}
