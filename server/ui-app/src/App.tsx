import { lazy, Suspense, useEffect, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Activity,
  BookOpen,
  Box,
  ChevronDown,
  Clapperboard,
  Command,
  Film,
  Grid3x3,
  Images,
  Keyboard,
  ListChecks,
  LogOut,
  Mic,
  Moon,
  Scissors,
  Settings,
  Sparkles,
  Sun,
  Users,
} from "lucide-react";
import { api, resolveMediaUrl, setUnauthorizedHandler } from "./api/client";
import { AuthGate } from "./components/AuthGate";
import { CommandPalette } from "./components/CommandPalette";
import { FloatingDirector } from "./components/FloatingDirector";
import { ShortcutsModal } from "./components/ShortcutsModal";
import { useColorScheme } from "./lib/theme";
import { WorkbenchPage } from "./pages/WorkbenchPage";

const AssetsPage = lazy(() => import("./pages/AssetsPage").then((m) => ({ default: m.AssetsPage })));
const CutoutPage = lazy(() => import("./pages/CutoutPage").then((m) => ({ default: m.CutoutPage })));
const DocsPage = lazy(() => import("./pages/DocsPage").then((m) => ({ default: m.DocsPage })));
const GalleryPage = lazy(() => import("./pages/GalleryPage").then((m) => ({ default: m.GalleryPage })));
const MatrixPage = lazy(() => import("./pages/MatrixPage").then((m) => ({ default: m.MatrixPage })));
const NodesPage = lazy(() => import("./pages/NodesPage").then((m) => ({ default: m.NodesPage })));
const QueuePage = lazy(() => import("./pages/QueuePage").then((m) => ({ default: m.QueuePage })));
const SettingsPage = lazy(() => import("./pages/SettingsPage").then((m) => ({ default: m.SettingsPage })));
const Stage3DPage = lazy(() => import("./pages/Stage3DPage").then((m) => ({ default: m.Stage3DPage })));
const StoryboardPage = lazy(() => import("./pages/StoryboardPage").then((m) => ({ default: m.StoryboardPage })));
const TtsPage = lazy(() => import("./pages/TtsPage").then((m) => ({ default: m.TtsPage })));
const VideoPage = lazy(() => import("./pages/VideoPage").then((m) => ({ default: m.VideoPage })));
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
  const [authNeeded, setAuthNeeded] = useState(false);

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
    { id: "tts", label: "Qwen3 语音工坊", shortLabel: "语音", icon: <Mic className="h-3.5 w-3.5" /> },
    { id: "cutout", label: "BiRefNet 智能抠图", shortLabel: "抠图", icon: <Scissors className="h-3.5 w-3.5" /> },
    { id: "legacy-3dbox", label: "3D 白模导演舞台", shortLabel: "3D舞台", icon: <Box className="h-3.5 w-3.5" /> },
    { id: "nodes", label: "算力节点与统计", shortLabel: "节点", icon: <Activity className="h-3.5 w-3.5" /> },
    { id: "settings", label: "系统与外观设置", shortLabel: "设置", icon: <Settings className="h-3.5 w-3.5" /> },
    { id: "docs", label: "OpenAPI 开发者文档", shortLabel: "API文档", icon: <BookOpen className="h-3.5 w-3.5" /> },
  ];

  const activeMoreItem = moreMenuItems.find((m) => m.id === wb.route);

  return (
    <div className="flex h-full flex-col overflow-hidden bg-[var(--bg-canvas)] text-[var(--ink-primary)]">
      {/* Precision Darkroom Top Navigation Bar */}
      <header className="flex h-14 shrink-0 items-center justify-between gap-3 border-b border-[var(--border-hairline)] bg-[var(--bg-panel)] px-4">
        {/* Brand + Workspace Tabs */}
        <div className="flex min-w-0 flex-1 items-center gap-3 sm:gap-4">
          <button
            type="button"
            onClick={() => wb.setRoute("workbench")}
            className="flex shrink-0 items-center gap-2.5 rounded-lg py-1 pr-1 text-left hover:opacity-90"
          >
            <img src="/assets/logo.png" alt="NCNN Studio" className="h-7 w-7 rounded-lg object-contain" />
            <span className="hidden text-sm font-semibold tracking-tight text-[var(--ink-primary)] sm:inline">
              NCNN Studio
            </span>
          </button>

          <nav aria-label="主工作区" className="flex min-w-0 items-center gap-1 overflow-x-auto">
            {navItems.map((item) => {
              const active = wb.route === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => wb.setRoute(item.id)}
                  className={`inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap rounded-lg px-3 py-2 text-xs font-medium transition-colors ${
                    active
                      ? "bg-[var(--accent-soft)] text-[var(--accent)]"
                      : "text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink-primary)]"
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
                onClick={() => setMoreOpen((o) => !o)}
                className={`inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-lg px-3 py-2 text-xs font-medium transition-colors ${
                  activeMoreItem
                    ? "bg-[var(--accent-soft)] text-[var(--accent)]"
                    : "text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink-primary)]"
                }`}
              >
                <span>{activeMoreItem ? activeMoreItem.shortLabel : "更多"}</span>
                <ChevronDown className="h-3.5 w-3.5" />
              </button>
              {moreOpen && (
                <>
                  <div className="fixed inset-0 z-20" onClick={() => setMoreOpen(false)} />
                  <div className="absolute left-0 top-9 z-30 w-52 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-elevated)] p-1.5 shadow-2xl">
                    {moreMenuItems.map((m) => (
                      <button
                        key={m.id}
                        type="button"
                        onClick={() => {
                          wb.setRoute(m.id);
                          setMoreOpen(false);
                        }}
                        className={`flex w-full items-center gap-2 rounded-md px-2.5 py-1.5 text-left text-xs transition-colors ${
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
                      onClick={() => {
                        setMoreOpen(false);
                        setShortcutsOpen(true);
                      }}
                      className="flex w-full items-center gap-2 rounded-md px-2.5 py-1.5 text-left text-xs text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink-primary)]"
                    >
                      <Keyboard className="h-3.5 w-3.5" />
                      快捷键速查 (?)
                    </button>
                    <a
                      href="/legacy"
                      className="block rounded-md px-2.5 py-1.5 text-xs text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink-primary)]"
                    >
                      切回经典旧版 UI (/legacy)
                    </a>
                  </div>
                </>
              )}
            </div>
          </nav>
        </div>

        {/* Right Telemetry + Command Palette + Theme + Auth */}
        <div className="flex shrink-0 items-center gap-2">
          <button
            type="button"
            onClick={() => wb.setRoute("nodes")}
            title="查看集群 GPU 节点与效能统计"
            className="hidden items-center gap-1.5 rounded-full border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1 text-[11px] text-[var(--ink-secondary)] hover:border-[var(--border-strong)] md:inline-flex"
          >
            <span
              className={`h-2 w-2 rounded-full ${
                onlineWorkers > 0 ? "bg-[var(--ok)]" : "bg-[var(--danger)]"
              }`}
            />
            <span className="font-mono-num">
              {onlineWorkers > 0 ? `${onlineWorkers} GPU 在线` : "算力离线"}
            </span>
            {health?.upscaleAvailable && (
              <span className="rounded bg-[var(--accent-soft)] px-1 text-[10px] font-medium text-[var(--accent)]">
                SR
              </span>
            )}
          </button>

          <button
            type="button"
            onClick={() => setCmdOpen(true)}
            aria-label="打开命令面板"
            className="inline-flex shrink-0 items-center gap-1.5 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1 text-[11px] text-[var(--ink-secondary)] hover:border-[var(--border-strong)] hover:text-[var(--ink-primary)] sm:px-2.5"
          >
            <Command className="h-3 w-3" />
            <span className="hidden sm:inline">命令</span>
            <kbd className="font-mono-num hidden rounded bg-[var(--bg-panel)] px-1 text-[10px] sm:inline">⌘K</kbd>
          </button>

          <button
            type="button"
            onClick={toggle}
            aria-label="切换浅色/深色主题"
            className="inline-flex h-7 w-7 items-center justify-center rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
          >
            {resolved === "dark" ? <Sun className="h-3.5 w-3.5" /> : <Moon className="h-3.5 w-3.5" />}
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
              className="inline-flex h-7 w-7 items-center justify-center rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)] hover:text-[var(--danger)]"
            >
              <LogOut className="h-3.5 w-3.5" />
            </button>
          )}
        </div>
      </header>

      {/* Main Active Native Workspace */}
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
        {wb.route === "video" && (
          <VideoPage health={health} recentHistory={historyQuery.data?.items ?? []} />
        )}
        {wb.route === "storyboard" && <StoryboardPage health={health} />}
        {wb.route === "tts" && <TtsPage recentHistory={historyQuery.data?.items ?? []} />}
        {wb.route === "cutout" && <CutoutPage health={health} />}
        {wb.route === "matrix" && <MatrixPage health={health} />}
        {wb.route === "queue" && <QueuePage recentHistory={historyQuery.data?.items ?? []} />}
        {wb.route === "nodes" && <NodesPage />}
        {wb.route === "settings" && <SettingsPage />}
        {wb.route === "docs" && <DocsPage />}
        {wb.route === "legacy-3dbox" && <Stage3DPage theme={resolved} />}
      </Suspense>

      <FloatingDirector health={health} />
      <CommandPalette open={cmdOpen} onClose={() => setCmdOpen(false)} health={health} />
      <ShortcutsModal open={shortcutsOpen} onClose={() => setShortcutsOpen(false)} />
    </div>
  );
}
