import { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import {
  Bookmark,
  Cpu,
  Grid3x3,
  Images,
  Layers,
  ListChecks,
  Moon,
  Search,
  Sparkles,
  Sun,
  Trash2,
} from "lucide-react";
import { api } from "../api/client";
import { isPresetAvailable, type HealthResponse } from "../api/types";
import { useColorScheme } from "../lib/theme";
import { showToast } from "../stores/toastStore";
import { useWorkbenchStore } from "../stores/workbenchStore";
import { ModalDialog } from "./ModalDialog";

interface CommandPaletteProps {
  open: boolean;
  onClose: () => void;
  health?: HealthResponse;
}

interface CommandItem {
  id: string;
  group: string;
  label: string;
  hint?: string;
  icon: "view" | "model" | "recipe" | "action";
  run: () => void;
}

export function CommandPalette({ open, onClose, health }: CommandPaletteProps) {
  const wb = useWorkbenchStore();
  const { resolved, toggle } = useColorScheme();
  const [q, setQ] = useState("");
  const [activeIdx, setActiveIdx] = useState(0);

  const { data: recipesData } = useQuery({
    queryKey: ["recipes"],
    queryFn: () => api.listRecipes(),
    enabled: open,
  });

  const commands = useMemo<CommandItem[]>(() => {
    const list: CommandItem[] = [
      {
        id: "nav-workbench",
        group: "工作区切换",
        label: "生图与修图工作台 (Workbench)",
        hint: "/",
        icon: "view",
        run: () => wb.setRoute("workbench"),
      },
      {
        id: "nav-gallery",
        group: "工作区切换",
        label: "作品画廊 · 画板 · 参数 Diff 对比 (Gallery)",
        hint: "/gallery",
        icon: "view",
        run: () => wb.setRoute("gallery"),
      },
      {
        id: "nav-matrix",
        group: "工作区切换",
        label: "X/Y/Z 参数矩阵实验室 (Matrix Plot)",
        hint: "/matrix",
        icon: "view",
        run: () => wb.setRoute("matrix"),
      },
      {
        id: "nav-queue",
        group: "工作区切换",
        label: "本地队列与集群任务流 (Queue)",
        hint: "/queue",
        icon: "view",
        run: () => wb.setRoute("queue"),
      },
      {
        id: "nav-assets",
        group: "工作区切换",
        label: "统一创作资产库 (@角色 / 场景 / 道具)",
        hint: "/assets",
        icon: "view",
        run: () => wb.setRoute("assets"),
      },
      {
        id: "nav-video",
        group: "工作区切换",
        label: "H3 音画同步视频工坊",
        hint: "/video",
        icon: "view",
        run: () => wb.setRoute("video"),
      },
      {
        id: "nav-storyboard",
        group: "工作区切换",
        label: "项目分镜板与 OpenMontage 导演流水线",
        hint: "/storyboard",
        icon: "view",
        run: () => wb.setRoute("storyboard"),
      },
      {
        id: "nav-tts",
        group: "创意工具",
        label: "Qwen3-TTS 语音合成与声纹克隆",
        hint: "/tts",
        icon: "view",
        run: () => wb.setRoute("tts"),
      },
      {
        id: "nav-cutout",
        group: "创意工具",
        label: "BiRefNet 智能抠图与 Alpha Mask",
        hint: "/cutout",
        icon: "view",
        run: () => wb.setRoute("cutout"),
      },
      {
        id: "nav-3dbox",
        group: "创意工具",
        label: "3D 白模导演舞台",
        hint: "/3dbox",
        icon: "view",
        run: () => wb.setRoute("legacy-3dbox"),
      },
      ...(!(typeof __PUBLIC_BUILD__ !== "undefined" && __PUBLIC_BUILD__)
        ? ([
            {
              id: "nav-nodes",
              group: "系统与运维",
              label: "GPU 算力节点监控与效能看板",
              hint: "/nodes",
              icon: "view",
              run: () => wb.setRoute("nodes"),
            },
            {
              id: "nav-settings",
              group: "系统与运维",
              label: "系统与 DeepSeek 润色设置",
              hint: "/settings",
              icon: "view",
              run: () => wb.setRoute("settings"),
            },
          ] as CommandItem[])
        : []),
      {
        id: "nav-docs",
        group: "系统与开发",
        label: "OpenAPI 开发者文档与 LoRA 指南",
        hint: "/docs",
        icon: "view",
        run: () => wb.setRoute("docs"),
      },
      {
        id: "action-theme",
        group: "快捷操作",
        label: resolved === "dark" ? "切换到浅色纸感主题 (Light)" : "切换到深色暗房主题 (Dark)",
        icon: "action",
        run: () => toggle(),
      },
      ...(!(typeof __PUBLIC_BUILD__ !== "undefined" && __PUBLIC_BUILD__)
        ? ([
            {
              id: "action-unload",
              group: "快捷操作",
              label: "释放所有节点 GPU 显存 (Unload VRAM)",
              icon: "action",
              run: () =>
                void import("../api/adminApi")
                  .then(({ adminApi }) => adminApi.unloadVram())
                  .then(() => showToast("已通知所有节点释放 GPU 显存", "ok"))
                  .catch((err) => showToast(`释放显存失败：${err instanceof Error ? err.message : String(err)}`, "error")),
            },
            {
              id: "action-legacy",
              group: "快捷操作",
              label: "打开旧版经典 Studio UI (/legacy)",
              icon: "action",
              run: () => {
                window.location.href = "/legacy";
              },
            },
          ] as CommandItem[])
        : []),
    ];

    for (const p of health?.presets ?? []) {
      const online = isPresetAvailable(p);
      const hintStatus =
        typeof p.onlineWorkers === "number"
          ? p.onlineWorkers > 0
            ? `${p.onlineWorkers} 在线`
            : "离线"
          : online
            ? "在线可用"
            : "暂不可用";
      list.push({
        id: `model-${p.id}`,
        group: "切换生成模型",
        label: p.label,
        hint: `${p.id} · ${hintStatus}`,
        icon: "model",
        run: () => {
          wb.patch({ model: p.id });
          wb.setRoute("workbench");
        },
      });
    }

    for (const r of recipesData?.items ?? []) {
      list.push({
        id: `recipe-${r.id}`,
        group: "载入创作配方",
        label: r.name,
        hint: `${r.model}${r.loraPath ? ` + ${r.loraPath}` : ""}`,
        icon: "recipe",
        run: () => wb.applyRecipe(r),
      });
    }

    return list;
  }, [health?.presets, recipesData?.items, resolved, toggle, wb]);

  const filtered = useMemo(() => {
    const k = q.trim().toLowerCase();
    if (!k) return commands;
    return commands.filter(
      (c) =>
        c.label.toLowerCase().includes(k) ||
        c.group.toLowerCase().includes(k) ||
        (c.hint ?? "").toLowerCase().includes(k)
    );
  }, [commands, q]);

  const renderIcon = (cmd: CommandItem) => {
    if (cmd.id === "nav-gallery") return <Images className="h-3.5 w-3.5 text-[var(--accent)]" />;
    if (cmd.id === "nav-matrix") return <Grid3x3 className="h-3.5 w-3.5 text-[var(--accent)]" />;
    if (cmd.id === "nav-queue") return <ListChecks className="h-3.5 w-3.5 text-[var(--accent)]" />;
    if (cmd.id === "action-theme")
      return resolved === "dark" ? <Sun className="h-3.5 w-3.5" /> : <Moon className="h-3.5 w-3.5" />;
    if (cmd.id === "action-unload") return <Trash2 className="h-3.5 w-3.5 text-[var(--warn)]" />;
    if (cmd.icon === "model") return <Cpu className="h-3.5 w-3.5 text-[var(--ok)]" />;
    if (cmd.icon === "recipe") return <Bookmark className="h-3.5 w-3.5 text-[var(--accent)]" />;
    if (cmd.icon === "view") return <Layers className="h-3.5 w-3.5 text-[var(--ink-secondary)]" />;
    return <Sparkles className="h-3.5 w-3.5 text-[var(--accent)]" />;
  };

  const safeActiveIdx = filtered.length > 0 ? Math.min(activeIdx, filtered.length - 1) : 0;

  return (
    <ModalDialog
      open={open}
      onClose={() => {
        setQ("");
        setActiveIdx(0);
        onClose();
      }}
      title="全局命令面板 (⌘K)"
      subtitle="↑↓ 选择 · Enter 执行 · 快速切换视图、模型、配方与集群操作"
      widthClass="w-[min(92vw,600px)]"
    >
      <div className="p-3">
        <div className="relative mb-3">
          <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-[var(--ink-muted)]" />
          <input
            type="text"
            autoFocus
            value={q}
            onChange={(e) => {
              setQ(e.target.value);
              setActiveIdx(0);
            }}
            onKeyDown={(e) => {
              if (e.key === "ArrowDown" && filtered.length > 0) {
                e.preventDefault();
                setActiveIdx((i) => (i + 1) % filtered.length);
              } else if (e.key === "ArrowUp" && filtered.length > 0) {
                e.preventDefault();
                setActiveIdx((i) => (i - 1 + filtered.length) % filtered.length);
              } else if (e.key === "Enter" && filtered[safeActiveIdx]) {
                e.preventDefault();
                filtered[safeActiveIdx].run();
                setQ("");
                setActiveIdx(0);
                onClose();
              }
            }}
            placeholder="输入命令、模型名、配方名或页面…"
            className="w-full rounded-lg border border-[var(--border-strong)] bg-[var(--bg-panel)] py-2 pl-9 pr-3 text-xs text-[var(--ink-primary)] outline-none focus:border-[var(--accent)]"
          />
        </div>

        <div className="max-h-[55vh] space-y-1 overflow-y-auto">
          {filtered.length === 0 ? (
            <p className="py-8 text-center text-xs text-[var(--ink-muted)]">未匹配到命令</p>
          ) : (
            filtered.map((cmd, idx) => (
              <button
                key={cmd.id}
                type="button"
                onMouseEnter={() => setActiveIdx(idx)}
                onClick={() => {
                  cmd.run();
                  setQ("");
                  setActiveIdx(0);
                  onClose();
                }}
                className={`flex w-full items-center justify-between gap-2 rounded-md px-2.5 py-2 text-left text-xs transition-colors ${
                  idx === safeActiveIdx
                    ? "bg-[var(--accent-soft)] text-[var(--ink-primary)] ring-1 ring-[var(--accent-border)]"
                    : "hover:bg-[var(--bg-hover)]"
                }`}
              >
                <div className="flex min-w-0 items-center gap-2.5">
                  {renderIcon(cmd)}
                  <div className="min-w-0">
                    <div className="truncate font-medium text-[var(--ink-primary)]">{cmd.label}</div>
                    <div className="text-[10px] text-[var(--ink-muted)]">{cmd.group}</div>
                  </div>
                </div>
                {cmd.hint && (
                  <span className="font-mono-num shrink-0 rounded bg-[var(--bg-surface)] px-1.5 py-0.5 text-[10px] text-[var(--ink-secondary)]">
                    {cmd.hint}
                  </span>
                )}
              </button>
            ))
          )}
        </div>
      </div>
    </ModalDialog>
  );
}
