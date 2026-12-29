import { Suspense, useEffect, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Activity,
  BookOpen,
  Bot,
  Box,
  Clapperboard,
  Command,
  Film,
  Grid3x3,
  History,
  Home,
  Images,
  Keyboard,
  LayoutGrid,
  ListChecks,
  LogOut,
  Mic,
  Moon,
  PanelLeftClose,
  PanelLeftOpen,
  ScanFace,
  Scissors,
  Search,
  Settings,
  Sparkles,
  Sun,
  Users,
  X,
  Zap,
} from "lucide-react";
import { adminApi } from "./api/adminApi";
import { api, resolveMediaUrl, setUnauthorizedHandler } from "./api/client";
import { AuthGate } from "./components/AuthGate";
import { CommandPalette } from "./components/CommandPalette";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { FloatingDirector } from "./components/FloatingDirector";
import { ShortcutsModal } from "./components/ShortcutsModal";
import { ToastViewport } from "./components/ToastViewport";
import { lazyWithRetry } from "./lib/chunkRecovery";
import { getBrandName } from "./lib/analytics";
import { useColorScheme } from "./lib/theme";
import { useTrialPolicyStore, VALID_ASPECT_RATIOS } from "./lib/trialPolicy";
import { WorkbenchPage } from "./pages/WorkbenchPage";
import { useMatrixStore } from "./stores/matrixStore";
import { useQueueStore } from "./stores/queueStore";
import { useUpscaleStore } from "./stores/upscaleStore";
import { useVideoStore } from "./stores/videoStore";
import { showToast } from "./stores/toastStore";
import { routeFromPathname, useWorkbenchStore, type StudioRoute } from "./stores/workbenchStore";

const AssetsPage = lazyWithRetry(() => import("./pages/AssetsPage").then((m) => ({ default: m.AssetsPage })));
const FacesPage = lazyWithRetry(() => import("./pages/FacesPage").then((m) => ({ default: m.FacesPage })));
const CutoutPage = lazyWithRetry(() => import("./pages/CutoutPage").then((m) => ({ default: m.CutoutPage })));
const DocsPage = lazyWithRetry(() => import("./pages/DocsPage").then((m) => ({ default: m.DocsPage })));
const GalleryPage = lazyWithRetry(() => import("./pages/GalleryPage").then((m) => ({ default: m.GalleryPage })));
const MatrixPage = lazyWithRetry(() => import("./pages/MatrixPage").then((m) => ({ default: m.MatrixPage })));
const NodesPage = lazyWithRetry(() => import("./pages/NodesPage").then((m) => ({ default: m.NodesPage })));
const QueuePage = lazyWithRetry(() => import("./pages/QueuePage").then((m) => ({ default: m.QueuePage })));
const SettingsPage = lazyWithRetry(() => import("./pages/SettingsPage").then((m) => ({ default: m.SettingsPage })));
const Stage3DPage = lazyWithRetry(() => import("./pages/Stage3DPage").then((m) => ({ default: m.Stage3DPage })));
const StoryboardPage = lazyWithRetry(() => import("./pages/StoryboardPage").then((m) => ({ default: m.StoryboardPage })));
const TtsPage = lazyWithRetry(() => import("./pages/TtsPage").then((m) => ({ default: m.TtsPage })));
const VideoPage = lazyWithRetry(() => import("./pages/VideoPage").then((m) => ({ default: m.VideoPage })));

interface SidebarNavItem {
  id: StudioRoute;
  label: string;
  shortLabel?: string;
  desc: string;
  icon: React.ReactNode;
  badge?: number | string;
  badgePulse?: boolean;
  statusDot?: "ok" | "offline";
  statusText?: string;
}

export function App() {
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
  const [unloadingVram, setUnloadingVram] = useState(false);
  const [authNeeded, setAuthNeeded] = useState(false);

  const handleUnloadVram = async () => {
    if (unloadingVram) return;
    setUnloadingVram(true);
    try {
      await adminApi.unloadVram();
      void qc.invalidateQueries({ queryKey: ["health"] });
      showToast("已通知节点释放显存 (VRAM)", "ok");
    } catch (err) {
      showToast(`释放显存失败：${err instanceof Error ? err.message : String(err)}`, "error");
    } finally {
      setUnloadingVram(false);
    }
  };

  const authQuery = useQuery({
    queryKey: ["auth-me"],
    queryFn: () => api.authMe(),
    retry: false,
  });

  useEffect(() => {
    setUnauthorizedHandler(() => setAuthNeeded(true));
  }, []);

  // Hydrate initial prompt / model / aspect / lora / remix state passed from landing showcase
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

  const isAuthenticated =
    !authNeeded && (authQuery.data ? !authQuery.data.authRequired || authQuery.data.authenticated : true);

  const activeTrialSnapshot = authQuery.data?.trial ?? null;
  useEffect(() => {
    useTrialPolicyStore.getState().setPolicy(activeTrialSnapshot);
  }, [activeTrialSnapshot]);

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
    // SSE (/api/events) pushes instant history invalidations on every job change; 60s poll is a calm safety net.
    refetchInterval: 60_000,
    refetchIntervalInBackground: false,
    refetchOnWindowFocus: false,
  });

  // Live SSE subscription to /api/events for instant cross-tab/worker updates
  useEffect(() => {
    if (!isAuthenticated || authQuery.isLoading) return;
    let es: EventSource | null = null;
    try {
      es = new EventSource(resolveMediaUrl("/api/events"));
      es.addEventListener("history", () => {
        void qc.invalidateQueries({ queryKey: ["history"] });
      });
    } catch {
      // ignore EventSource init failure in restricted environments
    }
    const onRefresh = () => {
      void qc.invalidateQueries({ queryKey: ["history"] });
    };
    window.addEventListener("studio:history-refresh", onRefresh);
    return () => {
      es?.close();
      window.removeEventListener("studio:history-refresh", onRefresh);
    };
  }, [isAuthenticated, authQuery.isLoading, qc]);

  // Global Cmd+K / Cmd+B / `?` shortcuts & browser back/forward sync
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

  if (authQuery.isLoading) {
    return (
      <div className="flex h-full items-center justify-center bg-[var(--bg-canvas)] text-xs text-[var(--ink-muted)]">
        正在连接 {brandName}…
      </div>
    );
  }

  if (!isAuthenticated) {
    return (
      <AuthGate
        onSuccess={() => {
          setAuthNeeded(false);
          void qc.invalidateQueries();
        }}
      />
    );
  }

  const health = healthQuery.data;
  const onlineWorkers = health?.cluster?.onlineWorkers ?? (health?.ok ? 1 : 0);
  const activeGenQueueCount = queue.items.filter((x) => x.status === "queued" || x.status === "running").length;
  const activeUpscaleCount = upscale.items.filter((x) => x.status === "queued" || x.status === "running").length;
  const activeQueueCount = activeGenQueueCount + activeUpscaleCount;
  const matrixTotal = matrix.gridMeta.xs.length * matrix.gridMeta.ys.length * matrix.gridMeta.zs.length;
  const matrixDone = Object.values(matrix.cells).filter((c) => c.status === "done").length;
  const matrixBadge = matrix.running && matrixTotal > 0 ? `${matrixDone}/${matrixTotal}` : undefined;
  const collapsed = wb.sidebarCollapsed;

  // Complete 14-module navigation grouped semantically — zero hidden pages on Desktop widescreen
  const sidebarGroups: Array<{ title: string; items: SidebarNavItem[] }> = [
    {
      title: "创作中心",
      items: [
        { id: "workbench", label: "工作台", desc: "文生图与多参考图编辑", icon: <Sparkles className="h-4 w-4" /> },
        { id: "gallery", label: "画廊", desc: "作品浏览、筛选与对比", icon: <Images className="h-4 w-4" /> },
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
          label: "任务队列",
          shortLabel: "队列",
          desc: "排队调度与批量进度",
          icon: <ListChecks className="h-4 w-4" />,
          badge: activeQueueCount || undefined,
        },
      ],
    },
    {
      title: "资产与工坊",
      items: [
        { id: "assets", label: "角色/场景资产", shortLabel: "资产库", desc: "@角色锚点与音色绑定", icon: <Users className="h-4 w-4" /> },
        { id: "faces", label: "双核人脸库", shortLabel: "人脸库", desc: "LVFace-B + glintr100 门禁", icon: <ScanFace className="h-4 w-4" /> },
        {
          id: "matrix",
          label: "X/Y 矩阵",
          shortLabel: "矩阵",
          desc: "Prompt S/R 与批量跑批",
          icon: <Grid3x3 className="h-4 w-4" />,
          badge: matrixBadge,
          badgePulse: matrix.running,
        },
        { id: "tts", label: "语音工坊", shortLabel: "语音", desc: "Qwen3 情感合成与声纹克隆", icon: <Mic className="h-4 w-4" /> },
        { id: "cutout", label: "智能抠图", shortLabel: "抠图", desc: "BiRefNet 发丝级透明抠图", icon: <Scissors className="h-4 w-4" /> },
        { id: "legacy-3dbox", label: "3D 白模舞台", shortLabel: "3D舞台", desc: "白模机位与打光预设", icon: <Box className="h-4 w-4" /> },
      ],
    },
    {
      title: "集群与开发",
      items: [
        {
          id: "nodes",
          label: "算力节点",
          shortLabel: "节点",
          desc: "GPU 集群与效能看板",
          icon: <Activity className="h-4 w-4" />,
          statusDot: onlineWorkers > 0 ? "ok" : "offline",
          statusText: onlineWorkers > 0 ? `${onlineWorkers}G` : "离线",
        },
        { id: "docs", label: "OpenAPI 文档", shortLabel: "API文档", desc: "接口规范与在线试调", icon: <BookOpen className="h-4 w-4" /> },
        { id: "settings", label: "系统设置", shortLabel: "设置", desc: "模型预设、密钥与主题", icon: <Settings className="h-4 w-4" /> },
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
      {/* =====================================================================
       * DESKTOP WIDESCREEN LEFT NAVIGATION SIDEBAR (>= lg, 2-Column App Shell)
       * Collapsible 224px <-> 64px icon rail (⌘B), all 14 modules directly visible
       * ===================================================================== */}
      <aside
        aria-label="主侧边导航"
        className={`hidden shrink-0 flex-col border-r border-[var(--border-hairline)] bg-[var(--bg-surface)] transition-[width] duration-150 lg:flex ${
          collapsed ? "w-16" : "w-56"
        }`}
      >
        {/* Brand Row + Collapse Toggle */}
        <div
          className={`flex h-13 shrink-0 items-center border-b border-[var(--border-hairline)] ${
            collapsed ? "justify-center px-2" : "justify-between gap-2 px-3"
          }`}
        >
          <button
            type="button"
            onClick={() => wb.setRoute("workbench")}
            title={collapsed ? `${brandName} · 返回工作台` : undefined}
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
          </button>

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

        {/* Expand Trigger (when collapsed) + Quick Command Palette Search Bar */}
        <div className={`shrink-0 pt-2.5 pb-1 ${collapsed ? "flex flex-col items-center gap-1.5 px-2" : "px-2.5"}`}>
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

        {/* Grouped Navigation Links (All 14 modules directly reachable) */}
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
                        <span className={`shrink-0 ${active ? "text-[var(--accent)]" : "text-[var(--ink-muted)] group-hover:text-[var(--ink-primary)]"}`}>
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

                      {!collapsed && item.statusDot ? (
                        <span className="inline-flex shrink-0 items-center gap-1 rounded-full border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0.5 font-mono-num text-[10px] text-[var(--ink-secondary)]">
                          <span
                            className={`h-1.5 w-1.5 rounded-full ${
                              item.statusDot === "ok" ? "bg-[var(--ok)]" : "bg-[var(--danger)]"
                            }`}
                          />
                          <span>{item.statusText}</span>
                          {health?.upscaleAvailable && (
                            <span className="text-[9px] font-semibold text-[var(--accent)]">SR</span>
                          )}
                        </span>
                      ) : null}

                      {collapsed && item.badge ? (
                        <span
                          className={`font-mono-num absolute -right-0.5 -top-0.5 rounded-full bg-[var(--accent)] px-1 text-[9px] font-semibold leading-tight text-white ${
                            item.badgePulse ? "animate-pulse" : ""
                          }`}
                        >
                          {item.badge}
                        </span>
                      ) : null}

                      {collapsed && item.statusDot ? (
                        <span
                          className={`absolute right-1.5 top-1.5 h-2 w-2 rounded-full ring-2 ring-[var(--bg-panel)] ${
                            item.statusDot === "ok" ? "bg-[var(--ok)]" : "bg-[var(--danger)]"
                          }`}
                        />
                      ) : null}
                    </button>
                  );
                })}
              </div>
            </div>
          ))}
        </nav>

        {/* Sticky Sidebar Footer: AI Director + Theme / VRAM / Shortcuts / Legacy / Logout */}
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
                : "flex items-center justify-between gap-1 rounded-xl bg-[var(--bg-surface)] p-1"
            }
          >
            <a
              href="/home"
              aria-label="查看门户落地页"
              title="查看门户落地页 (/home)"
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
              disabled={unloadingVram}
              onClick={() => void handleUnloadVram()}
              aria-label="释放显存 (VRAM)"
              title={unloadingVram ? "释放显存中…" : "释放节点显存 (VRAM)"}
              className="inline-flex h-8 w-8 items-center justify-center rounded-lg text-[var(--ink-secondary)] transition-colors hover:bg-[var(--bg-hover)] hover:text-[var(--warn)] disabled:opacity-40"
            >
              <Zap className={`h-4 w-4 ${unloadingVram ? "animate-pulse text-[var(--warn)]" : ""}`} />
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

            <a
              href="/legacy"
              aria-label="切回经典旧版 UI"
              title="切回经典旧版 UI (/legacy)"
              className="inline-flex h-8 w-8 items-center justify-center rounded-lg text-[var(--ink-secondary)] transition-colors hover:bg-[var(--bg-hover)] hover:text-[var(--ink-primary)]"
            >
              <History className="h-4 w-4" />
            </a>

            {health?.authRequired && (
              <button
                type="button"
                onClick={() => {
                  void api.logout().then(() => {
                    setAuthNeeded(true);
                  });
                }}
                aria-label="退出登录"
                title="退出登录"
                className="inline-flex h-8 w-8 items-center justify-center rounded-lg text-[var(--ink-secondary)] transition-colors hover:bg-[var(--bg-hover)] hover:text-[var(--danger)]"
              >
                <LogOut className="h-4 w-4" />
              </button>
            )}
          </div>
        </div>
      </aside>

      {/* =====================================================================
       * RIGHT WORKSPACE COLUMN (Mobile Header + Active Page + Mobile Tab Bar)
       * ===================================================================== */}
      <div className="flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden">
        {/* Compact Mobile & Tablet Top Header (< lg only) */}
        <header className="safe-top flex min-h-13 shrink-0 items-center justify-between gap-2 border-b border-[var(--border-hairline)] bg-[var(--bg-panel)] px-3 lg:hidden">
          <button
            type="button"
            onClick={() => wb.setRoute("workbench")}
            className="flex min-w-0 items-center gap-2 rounded-lg py-1 pr-1 text-left hover:opacity-90"
          >
            <img src="/assets/logo-sm.webp" alt={brandName} className="h-7 w-7 shrink-0 rounded-lg object-contain" />
            <span className="truncate text-sm font-semibold tracking-tight text-[var(--ink-primary)]">
              {activeRouteLabel}
            </span>
          </button>

          <div className="flex shrink-0 items-center gap-1.5">
            <button
              type="button"
              onClick={() => wb.setRoute("nodes")}
              title="查看集群 GPU 节点与效能统计"
              className="inline-flex items-center gap-1.5 rounded-full border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1 text-[11px] text-[var(--ink-secondary)]"
            >
              <span
                className={`h-2 w-2 rounded-full ${
                  onlineWorkers > 0 ? "bg-[var(--ok)]" : "bg-[var(--danger)]"
                }`}
              />
              <span className="font-mono-num">{onlineWorkers > 0 ? `${onlineWorkers}G` : "离线"}</span>
            </button>

            <button
              type="button"
              onClick={() => setDirectorOpen((o) => !o)}
              aria-label="打开 AI 导演助手与审片官"
              className="relative inline-flex h-9 items-center gap-1 rounded-lg border border-[var(--accent-border)] bg-[var(--accent-soft)] px-2.5 text-xs font-medium text-[var(--accent)]"
            >
              <Bot className="h-4 w-4" />
              <span className="hidden sm:inline">AI 导演</span>
              {wb.stage.activeImageUrl && (
                <span className="absolute -right-0.5 -top-0.5 h-2 w-2 rounded-full bg-[var(--ok)]" />
              )}
            </button>

            <button
              type="button"
              onClick={() => setCmdOpen(true)}
              aria-label="打开命令面板"
              className="inline-flex h-9 w-9 items-center justify-center rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)]"
            >
              <Command className="h-3.5 w-3.5" />
            </button>

            <a
              href="/home"
              aria-label="查看门户落地页"
              title="查看门户落地页 (/home)"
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
              className="inline-flex h-9 w-9 items-center justify-center rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)]"
            >
              {resolved === "dark" ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>

            {health?.authRequired && (
              <button
                type="button"
                onClick={() => {
                  void api.logout().then(() => {
                    setAuthNeeded(true);
                  });
                }}
                aria-label="退出登录"
                className="inline-flex h-9 w-9 items-center justify-center rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)] hover:text-[var(--danger)]"
              >
                <LogOut className="h-4 w-4" />
              </button>
            )}
          </div>
        </header>

        {/* Main Active Native Workspace */}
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
            {wb.route === "nodes" && <NodesPage />}
            {wb.route === "settings" && <SettingsPage />}
            {wb.route === "docs" && <DocsPage />}
            {wb.route === "legacy-3dbox" && <Stage3DPage theme={resolved} />}
          </Suspense>
        </ErrorBoundary>

        {/* Mobile & iPad Portrait Thumb-Reachable Bottom Tab Bar (< lg) */}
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

      {/* Mobile & Tablet "All Modules" Bottom Sheet (< lg) */}
      {mobileMoreOpen && (
        <div className="fixed inset-0 z-50 flex flex-col justify-end lg:hidden">
          <div
            className="absolute inset-0 bg-black/55 backdrop-blur-[2px]"
            onClick={() => setMobileMoreOpen(false)}
          />
          <div className="safe-bottom relative z-10 max-h-[82dvh] overflow-y-auto rounded-t-2xl border-t border-[var(--border-strong)] bg-[var(--bg-panel)] p-4 shadow-2xl">
            <div className="mb-3 flex items-center justify-between">
              <div>
                <h2 className="text-sm font-semibold text-[var(--ink-primary)]">全部创作工坊与工具</h2>
                <p className="text-xs text-[var(--ink-muted)]">适配手机与 iPad 触控操作</p>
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
              <div className="flex flex-wrap items-center gap-3">
                <a href="/home" className="inline-flex items-center gap-1 font-medium text-[var(--accent)] hover:underline">
                  <Home className="h-3.5 w-3.5" />
                  门户落地页
                </a>
                <a href="/legacy" className="text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]">
                  旧版 UI (/legacy)
                </a>
                <button
                  type="button"
                  disabled={unloadingVram}
                  onClick={() => void handleUnloadVram()}
                  className="text-[var(--warn)] hover:underline disabled:opacity-40"
                >
                  {unloadingVram ? "释放中…" : "释放显存"}
                </button>
                {health?.authRequired && (
                  <button
                    type="button"
                    onClick={() => {
                      setMobileMoreOpen(false);
                      void api.logout().then(() => setAuthNeeded(true));
                    }}
                    className="text-[var(--danger)] hover:underline"
                  >
                    退出登录
                  </button>
                )}
              </div>
              <button
                type="button"
                onClick={() => {
                  setMobileMoreOpen(false);
                  setDirectorOpen(true);
                }}
                className="inline-flex items-center gap-1 rounded-lg bg-[var(--accent-soft)] px-3 py-1.5 font-medium text-[var(--accent)]"
              >
                <Bot className="h-3.5 w-3.5" />
                打开 AI 导演
              </button>
            </div>
          </div>
        </div>
      )}

      <FloatingDirector health={health} open={directorOpen} onOpenChange={setDirectorOpen} />
      <CommandPalette open={cmdOpen} onClose={() => setCmdOpen(false)} health={health} />
      <ShortcutsModal open={shortcutsOpen} onClose={() => setShortcutsOpen(false)} />
      <ToastViewport />
    </div>
  );
}
