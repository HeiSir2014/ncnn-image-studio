import { Suspense, useEffect, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Activity,
  BookOpen,
  Bot,
  Box,
  ChevronDown,
  Clapperboard,
  Command,
  Film,
  Grid3x3,
  Images,
  Keyboard,
  LayoutGrid,
  ListChecks,
  LogOut,
  Mic,
  Moon,
  Scissors,
  ScanFace,
  Settings,
  Sparkles,
  Sun,
  Users,
  X,
} from "lucide-react";
import { api, resolveMediaUrl, setUnauthorizedHandler } from "./api/client";
import { AuthGate } from "./components/AuthGate";
import { CommandPalette } from "./components/CommandPalette";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { FloatingDirector } from "./components/FloatingDirector";
import { ShortcutsModal } from "./components/ShortcutsModal";
import { ToastViewport } from "./components/ToastViewport";
import { lazyWithRetry } from "./lib/chunkRecovery";
import { useColorScheme } from "./lib/theme";
import { WorkbenchPage } from "./pages/WorkbenchPage";
import { showToast } from "./stores/toastStore";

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
import { useQueueStore } from "./stores/queueStore";
import { routeFromPathname, useWorkbenchStore, type StudioRoute } from "./stores/workbenchStore";

export function App() {
  const qc = useQueryClient();
  const wb = useWorkbenchStore();
  const queue = useQueueStore();
  const { resolved, toggle } = useColorScheme();

  const [cmdOpen, setCmdOpen] = useState(false);
  const [shortcutsOpen, setShortcutsOpen] = useState(false);
  const [moreOpen, setMoreOpen] = useState(false);
  const [mobileMoreOpen, setMobileMoreOpen] = useState(false);
  const [directorOpen, setDirectorOpen] = useState(false);
  const [unloadingVram, setUnloadingVram] = useState(false);
  const [authNeeded, setAuthNeeded] = useState(false);

  const handleUnloadVram = async () => {
    if (unloadingVram) return;
    setUnloadingVram(true);
    try {
      await api.unloadVram();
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

  const isAuthenticated =
    !authNeeded && (authQuery.data ? !authQuery.data.authRequired || authQuery.data.authenticated : true);

  const healthQuery = useQuery({
    queryKey: ["health"],
    queryFn: () => api.health(),
    enabled: isAuthenticated && !authQuery.isLoading,
    refetchInterval: 15_000,
  });

  const historyQuery = useQuery({
    queryKey: ["history", "recent"],
    queryFn: () => api.listHistory({ limit: 80 }),
    enabled: isAuthenticated && !authQuery.isLoading,
    refetchInterval: 20_000,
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

  // Global Cmd+K / Ctrl+K, `?` shortcuts modal & browser back/forward sync
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setCmdOpen((o) => !o);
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
        正在连接 NCNN Image Studio…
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
  const activeQueueCount = queue.items.filter((x) => x.status === "queued" || x.status === "running").length;

  const navItems: Array<{ id: StudioRoute; label: string; icon: React.ReactNode; badge?: number }> = [
    { id: "workbench", label: "工作台", icon: <Sparkles className="h-3.5 w-3.5" /> },
    { id: "gallery", label: "画廊", icon: <Images className="h-3.5 w-3.5" /> },
    { id: "assets", label: "资产库", icon: <Users className="h-3.5 w-3.5" /> },
    { id: "video", label: "视频", icon: <Film className="h-3.5 w-3.5" /> },
    { id: "storyboard", label: "分镜/导演", icon: <Clapperboard className="h-3.5 w-3.5" /> },
    { id: "matrix", label: "X/Y 矩阵", icon: <Grid3x3 className="h-3.5 w-3.5" /> },
    { id: "queue", label: "队列", icon: <ListChecks className="h-3.5 w-3.5" />, badge: activeQueueCount || undefined },
  ];

  const moreMenuItems: Array<{ id: StudioRoute; label: string; shortLabel: string; icon: React.ReactNode }> = [
    { id: "faces", label: "双核人脸资产库", shortLabel: "人脸库", icon: <ScanFace className="h-3.5 w-3.5" /> },
    { id: "tts", label: "Qwen3 语音工坊", shortLabel: "语音", icon: <Mic className="h-3.5 w-3.5" /> },
    { id: "cutout", label: "BiRefNet 智能抠图", shortLabel: "抠图", icon: <Scissors className="h-3.5 w-3.5" /> },
    { id: "legacy-3dbox", label: "3D 白模导演舞台", shortLabel: "3D舞台", icon: <Box className="h-3.5 w-3.5" /> },
    { id: "nodes", label: "算力节点与统计", shortLabel: "节点", icon: <Activity className="h-3.5 w-3.5" /> },
    { id: "settings", label: "系统与外观设置", shortLabel: "设置", icon: <Settings className="h-3.5 w-3.5" /> },
    { id: "docs", label: "OpenAPI 开发者文档", shortLabel: "API文档", icon: <BookOpen className="h-3.5 w-3.5" /> },
  ];

  const activeMoreItem = moreMenuItems.find((m) => m.id === wb.route);
  const activeRouteLabel =
    navItems.find((n) => n.id === wb.route)?.label ?? activeMoreItem?.shortLabel ?? "工作台";

  const mobilePrimaryTabs: Array<{ id: StudioRoute; label: string; icon: React.ReactNode; badge?: number; hideOnPhone?: boolean }> = [
    { id: "workbench", label: "工作台", icon: <Sparkles className="h-4 w-4" /> },
    { id: "gallery", label: "画廊", icon: <Images className="h-4 w-4" /> },
    { id: "video", label: "视频", icon: <Film className="h-4 w-4" />, hideOnPhone: true },
    { id: "storyboard", label: "分镜", icon: <Clapperboard className="h-4 w-4" /> },
    { id: "queue", label: "队列", icon: <ListChecks className="h-4 w-4" />, badge: activeQueueCount || undefined },
  ];

  const mobileSheetItems: Array<{ id: StudioRoute; label: string; desc: string; icon: React.ReactNode }> = [
    { id: "video", label: "H3 音画视频", desc: "文生/首尾帧/角色参考", icon: <Film className="h-4 w-4" /> },
    { id: "assets", label: "角色/场景资产库", desc: "@角色锚点与音色绑定", icon: <Users className="h-4 w-4" /> },
    { id: "faces", label: "双核人脸资产库", desc: "LVFace-B + glintr100 门禁", icon: <ScanFace className="h-4 w-4" /> },
    { id: "matrix", label: "X/Y/Z 矩阵实验室", desc: "Prompt S/R 与批量跑批", icon: <Grid3x3 className="h-4 w-4" /> },
    { id: "tts", label: "Qwen3 语音工坊", desc: "情感合成与声纹克隆", icon: <Mic className="h-4 w-4" /> },
    { id: "cutout", label: "BiRefNet 抠图", desc: "发丝级透明通道抠图", icon: <Scissors className="h-4 w-4" /> },
    { id: "legacy-3dbox", label: "3D 白模舞台", desc: "白模机位与打光预设", icon: <Box className="h-4 w-4" /> },
    { id: "nodes", label: "算力节点与统计", desc: "GPU 集群与耗时分析", icon: <Activity className="h-4 w-4" /> },
    { id: "settings", label: "系统与外观设置", desc: "DeepSeek 密钥与主题", icon: <Settings className="h-4 w-4" /> },
    { id: "docs", label: "OpenAPI 文档", desc: "接口规范与 LoRA 指南", icon: <BookOpen className="h-4 w-4" /> },
  ];

  return (
    <div className="flex h-[100dvh] flex-col overflow-hidden bg-[var(--bg-canvas)] text-[var(--ink-primary)]">
      {/* Precision Darkroom Top Navigation Bar (Adaptive: clean title bar < lg, full inline tabs >= lg) */}
      <header className="safe-top flex min-h-13 shrink-0 items-center justify-between gap-2 border-b border-[var(--border-hairline)] bg-[var(--bg-panel)] px-3 lg:h-14 lg:gap-3 lg:px-4">
        {/* Brand + Mobile Current Title + Desktop Inline Tabs */}
        <div className="flex min-w-0 flex-1 items-center gap-2.5 lg:gap-4">
          <button
            type="button"
            onClick={() => wb.setRoute("workbench")}
            className="flex shrink-0 items-center gap-2 rounded-lg py-1 pr-1 text-left hover:opacity-90"
          >
            <img src="/assets/logo.png" alt="NCNN Studio" className="h-7 w-7 rounded-lg object-contain" />
            <span className="text-sm font-semibold tracking-tight text-[var(--ink-primary)]">
              <span className="hidden xl:inline">NCNN Studio</span>
              <span className="lg:hidden">{activeRouteLabel}</span>
            </span>
          </button>

          <nav aria-label="主工作区" className="hidden min-w-0 items-center gap-1 overflow-x-auto lg:flex">
            {navItems.map((item) => {
              const active = wb.route === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  aria-current={active ? "page" : undefined}
                  onClick={() => wb.setRoute(item.id)}
                  className={`inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap rounded-lg border px-2 py-1.5 text-xs font-medium transition-colors xl:px-3 ${
                    active
                      ? "border-[var(--accent-border)] bg-[var(--accent-soft)] text-[var(--accent)]"
                      : "border-transparent text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink-primary)]"
                  }`}
                >
                  {item.icon}
                  <span>{item.label}</span>
                  {item.badge ? (
                    <span className="font-mono-num rounded-full bg-[var(--accent)] px-1.5 text-[11px] font-semibold text-white">
                      {item.badge}
                    </span>
                  ) : null}
                </button>
              );
            })}

            {/* Secondary Native Modules & Tools Dropdown */}
            <div className="relative shrink-0">
              <button
                type="button"
                aria-expanded={moreOpen}
                onClick={() => setMoreOpen((o) => !o)}
                className={`inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-lg border px-3 py-1.5 text-xs font-medium transition-colors ${
                  activeMoreItem
                    ? "border-[var(--accent-border)] bg-[var(--accent-soft)] text-[var(--accent)]"
                    : "border-transparent text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink-primary)]"
                }`}
              >
                <span>{activeMoreItem ? activeMoreItem.shortLabel : "更多"}</span>
                <ChevronDown className="h-3.5 w-3.5" />
              </button>
              {moreOpen && (
                <>
                  <div className="fixed inset-0 z-20" onClick={() => setMoreOpen(false)} />
                  <div className="absolute left-0 top-10 z-30 w-52 rounded-xl border border-[var(--border-strong)] bg-[var(--bg-elevated)] p-1.5 shadow-2xl">
                    {moreMenuItems.map((m) => (
                      <button
                        key={m.id}
                        type="button"
                        aria-current={wb.route === m.id ? "page" : undefined}
                        onClick={() => {
                          wb.setRoute(m.id);
                          setMoreOpen(false);
                        }}
                        className={`flex w-full items-center gap-2 rounded-lg px-2.5 py-2 text-left text-xs transition-colors ${
                          wb.route === m.id
                            ? "bg-[var(--accent-soft)] font-medium text-[var(--accent)]"
                            : "text-[var(--ink-primary)] hover:bg-[var(--bg-hover)]"
                        }`}
                      >
                        <span className="text-[var(--ink-secondary)]">{m.icon}</span>
                        {m.label}
                      </button>
                    ))}
                    <div className="my-1 border-t border-[var(--border-hairline)]" />
                    <button
                      type="button"
                      disabled={unloadingVram}
                      onClick={() => {
                        setMoreOpen(false);
                        void handleUnloadVram();
                      }}
                      className="flex w-full items-center gap-2 rounded-lg px-2.5 py-2 text-left text-xs text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink-primary)] disabled:opacity-40"
                    >
                      <Activity className="h-3.5 w-3.5 text-[var(--warn)]" />
                      {unloadingVram ? "释放显存中…" : "释放显存 (VRAM)"}
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setMoreOpen(false);
                        setShortcutsOpen(true);
                      }}
                      className="flex w-full items-center gap-2 rounded-lg px-2.5 py-2 text-left text-xs text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink-primary)]"
                    >
                      <Keyboard className="h-3.5 w-3.5" />
                      快捷键速查 (?)
                    </button>
                    <a
                      href="/legacy"
                      className="block rounded-lg px-2.5 py-2 text-xs text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink-primary)]"
                    >
                      切回经典旧版 UI (/legacy)
                    </a>
                  </div>
                </>
              )}
            </div>
          </nav>
        </div>

        {/* Right Telemetry + Mobile AI Director + Command Palette + Theme + Auth */}
        <div className="flex shrink-0 items-center gap-1.5 sm:gap-2">
          <button
            type="button"
            onClick={() => wb.setRoute("nodes")}
            title="查看集群 GPU 节点与效能统计"
            className="inline-flex items-center gap-1.5 rounded-full border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1 text-[11px] text-[var(--ink-secondary)] hover:border-[var(--border-strong)] sm:px-2.5"
          >
            <span
              className={`h-2 w-2 rounded-full ${
                onlineWorkers > 0 ? "bg-[var(--ok)]" : "bg-[var(--danger)]"
              }`}
            />
            <span className="font-mono-num hidden sm:inline">
              {onlineWorkers > 0 ? `${onlineWorkers} GPU 在线` : "算力离线"}
            </span>
            <span className="font-mono-num sm:hidden">{onlineWorkers > 0 ? `${onlineWorkers}G` : "离线"}</span>
            {health?.upscaleAvailable && (
              <span className="hidden rounded bg-[var(--accent-soft)] px-1 text-[10px] font-medium text-[var(--accent)] sm:inline">
                SR
              </span>
            )}
          </button>

          {/* Global AI Director trigger in header (zero overlap with stage/CTA/MiniMap at any screen size) */}
          <button
            type="button"
            onClick={() => setDirectorOpen((o) => !o)}
            aria-label="打开 AI 导演助手与审片官"
            className="relative inline-flex h-9 items-center gap-1 rounded-lg border border-[var(--accent-border)] bg-[var(--accent-soft)] px-2.5 text-xs font-medium text-[var(--accent)] hover:bg-[var(--accent)] hover:text-white lg:h-8"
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
            className="inline-flex h-9 shrink-0 items-center justify-center gap-1.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 text-xs text-[var(--ink-secondary)] hover:border-[var(--border-strong)] hover:text-[var(--ink-primary)] lg:h-8"
          >
            <Command className="h-3.5 w-3.5" />
            <span className="hidden sm:inline">命令</span>
            <kbd className="font-mono-num hidden rounded bg-[var(--bg-panel)] px-1 text-[10px] lg:inline">⌘K</kbd>
          </button>

          <button
            type="button"
            onClick={() => {
              const nextTheme = resolved === "dark" ? "浅色" : "深色";
              toggle();
              showToast(`已切换为${nextTheme}主题`, "info", 2400);
            }}
            aria-label="切换浅色/深色主题"
            className="inline-flex h-9 w-9 items-center justify-center rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] lg:h-8 lg:w-8"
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
              className="inline-flex h-9 w-9 items-center justify-center rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)] hover:text-[var(--danger)] lg:h-8 lg:w-8"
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

      {/* Mobile & iPad Portrait Thumb-Reachable Bottom Tab Bar */}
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
            mobileMoreOpen || Boolean(activeMoreItem) || wb.route === "assets" || wb.route === "matrix" || wb.route === "video"
              ? "bg-[var(--accent-soft)] text-[var(--accent)]"
              : "text-[var(--ink-secondary)] active:bg-[var(--bg-hover)]"
          }`}
        >
          <LayoutGrid className="h-4 w-4" />
          <span>全部</span>
        </button>
      </nav>

      {/* Mobile & Tablet "All Modules" Bottom Sheet */}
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
              <div className="flex items-center gap-3">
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
